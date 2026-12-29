"""Offline teacher top-K logit cache stored as sharded safetensors."""

from __future__ import annotations

import json
import random
from collections import OrderedDict, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor


def _normalize_layer_map(
    values: Mapping[int | str, Tensor] | Sequence[Tensor] | None,
    prefix: str,
) -> dict[int, Tensor]:
    if values is None:
        return {}
    if isinstance(values, Mapping):
        out: dict[int, Tensor] = {}
        for key, val in values.items():
            if isinstance(key, str):
                cleaned = key.lstrip("L")
                try:
                    idx = int(cleaned)
                except ValueError as exc:
                    raise ValueError(f"{prefix} layer key must be an int, got {key!r}") from exc
            else:
                idx = int(key)
            out[idx] = val
        return out
    if isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
        return {i: val for i, val in enumerate(values)}
    raise TypeError(f"{prefix} must be a mapping or sequence of tensors")


class TeacherTopKCache:
    """Directory-backed cache of teacher top-K distributions."""

    def __init__(self, directory: str | Path, *, max_cached_shards: int = 96) -> None:
        self.directory = Path(directory)
        self.max_cached_shards = max(1, int(max_cached_shards))
        self.manifest_path = self.directory / "manifest.json"
        if self.manifest_path.exists():
            self.manifest = json.loads(self.manifest_path.read_text())
        else:
            self.manifest = {
                "format": "exl3_qad_teacher_topk",
                "version": 1,
                "num_shards": 0,
                "num_samples": 0,
                "seq_len": None,
                "top_k": None,
                "shards": [],
            }

    def _save_manifest(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        tmp = self.manifest_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.manifest, indent=2, sort_keys=True) + "\n")
        tmp.replace(self.manifest_path)

    def write_shard(
        self,
        input_ids: Tensor,
        topk_indices: Tensor,
        topk_probs: Tensor,
        attention_mask: Tensor | None = None,
        router_logits: Mapping[int | str, Tensor] | Sequence[Tensor] | None = None,
        hidden_states: Mapping[int | str, Tensor] | Sequence[Tensor] | None = None,
        tail_mass: Tensor | None = None,
        assistant_mask: Tensor | None = None,
        router_topk_ids: Tensor | None = None,
        router_topk_probs: Tensor | None = None,
    ) -> Path:
        self.directory.mkdir(parents=True, exist_ok=True)

        input_ids = torch.as_tensor(input_ids).detach().to(torch.int32).cpu().contiguous()
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must be 2D [N, T], got {tuple(input_ids.shape)}")
        n_samples, seq_len = input_ids.shape
        topk_indices = torch.as_tensor(topk_indices).detach().to(torch.int32).cpu().contiguous()
        topk_probs = (
            torch.as_tensor(topk_probs).detach().to(torch.float16).cpu().contiguous()
        )
        if topk_indices.ndim != 3 or topk_probs.ndim != 3:
            raise ValueError(
                "topk_indices and topk_probs must be 3D [N, T, K], got "
                f"{tuple(topk_indices.shape)} and {tuple(topk_probs.shape)}"
            )
        if topk_indices.shape != topk_probs.shape:
            raise ValueError(
                f"topk shape mismatch: indices {tuple(topk_indices.shape)} vs "
                f"probs {tuple(topk_probs.shape)}"
            )
        if topk_indices.shape[0] != n_samples or topk_indices.shape[1] != seq_len:
            raise ValueError(
                f"topk leading shape {tuple(topk_indices.shape[:2])} does not match "
                f"input_ids {(n_samples, seq_len)}"
            )
        top_k = topk_indices.shape[2]

        manifest = self.manifest
        if manifest.get("seq_len") is not None and manifest["seq_len"] != seq_len:
            raise ValueError(
                f"seq_len mismatch: manifest has {manifest['seq_len']}, shard has {seq_len}"
            )
        if manifest.get("top_k") is not None and manifest["top_k"] != top_k:
            raise ValueError(
                f"top_k mismatch: manifest has {manifest['top_k']}, shard has {top_k}"
            )

        tensors: dict[str, Tensor] = {
            "input_ids": input_ids,
            "topk_indices": topk_indices,
            "topk_probs": topk_probs,
        }
        has_mask = False
        if attention_mask is not None:
            mask = (
                torch.as_tensor(attention_mask)
                .detach()
                .to(torch.uint8)
                .cpu()
                .contiguous()
            )
            if tuple(mask.shape) != (n_samples, seq_len):
                raise ValueError(
                    f"attention_mask shape {tuple(mask.shape)} != {(n_samples, seq_len)}"
                )
            tensors["attention_mask"] = mask
            has_mask = True

        has_tail_mass = False
        if tail_mass is not None:
            tm = (
                torch.as_tensor(tail_mass)
                .detach()
                .to(torch.float32)
                .cpu()
                .contiguous()
            )
            if tuple(tm.shape) != (n_samples, seq_len):
                raise ValueError(
                    f"tail_mass shape {tuple(tm.shape)} != {(n_samples, seq_len)}"
                )
            tensors["tail_mass"] = tm
            has_tail_mass = True

        has_assistant_mask = False
        if assistant_mask is not None:
            am = (
                torch.as_tensor(assistant_mask)
                .detach()
                .to(torch.uint8)
                .cpu()
                .contiguous()
            )
            if tuple(am.shape) != (n_samples, seq_len):
                raise ValueError(
                    f"assistant_mask shape {tuple(am.shape)} != {(n_samples, seq_len)}"
                )
            tensors["assistant_mask"] = am
            has_assistant_mask = True

        if (router_topk_ids is None) != (router_topk_probs is None):
            raise ValueError(
                "router_topk_ids and router_topk_probs must both be provided or both be None"
            )
        has_router_topk = False
        shard_router_k: int | None = None
        if router_topk_ids is not None and router_topk_probs is not None:
            r_ids = (
                torch.as_tensor(router_topk_ids)
                .detach()
                .to(torch.int16)
                .cpu()
                .contiguous()
            )
            r_probs = (
                torch.as_tensor(router_topk_probs)
                .detach()
                .to(torch.float16)
                .cpu()
                .contiguous()
            )
            if r_ids.ndim != 4 or r_probs.ndim != 4:
                raise ValueError(
                    "router_topk_ids and router_topk_probs must be 4D [N, L_moe, T_s, K], "
                    f"got {tuple(r_ids.shape)} and {tuple(r_probs.shape)}"
                )
            if tuple(r_ids.shape) != tuple(r_probs.shape):
                raise ValueError(
                    f"router_topk shape mismatch: ids {tuple(r_ids.shape)} vs "
                    f"probs {tuple(r_probs.shape)}"
                )
            if int(r_ids.shape[0]) != n_samples:
                raise ValueError(
                    f"router_topk leading dim {int(r_ids.shape[0])} != {n_samples}"
                )
            tensors["router_topk_ids"] = r_ids
            tensors["router_topk_probs"] = r_probs
            has_router_topk = True
            shard_router_k = int(r_ids.shape[-1])

        router_map = _normalize_layer_map(router_logits, "router_logits")
        hidden_map = _normalize_layer_map(hidden_states, "hidden_states")
        for idx, val in sorted(router_map.items()):
            t = torch.as_tensor(val).detach().to(torch.float16).cpu().contiguous()
            if t.ndim < 2 or tuple(t.shape[:2]) != (n_samples, seq_len):
                raise ValueError(
                    f"router_logits layer {idx} shape {tuple(t.shape)} does not start "
                    f"with {(n_samples, seq_len)}"
                )
            tensors[f"router_logits_L{idx}"] = t
        for idx, val in sorted(hidden_map.items()):
            t = torch.as_tensor(val).detach().to(torch.float16).cpu().contiguous()
            if t.ndim < 2 or tuple(t.shape[:2]) != (n_samples, seq_len):
                raise ValueError(
                    f"hidden layer {idx} shape {tuple(t.shape)} does not start with "
                    f"{(n_samples, seq_len)}"
                )
            tensors[f"hidden_L{idx}"] = t

        shard_index = len(manifest["shards"])
        shard_name = f"shard_{shard_index:05d}.safetensors"
        shard_path = self.directory / shard_name
        save_file(
            tensors,
            shard_path,
            metadata={"format": "exl3_qad_teacher_topk", "version": "1"},
        )

        manifest["seq_len"] = seq_len
        manifest["top_k"] = top_k
        manifest["num_shards"] = len(manifest["shards"]) + 1
        manifest["num_samples"] = int(manifest.get("num_samples", 0)) + n_samples
        manifest["shards"].append(
            {
                "file": shard_name,
                "num_samples": n_samples,
                "seq_len": seq_len,
                "top_k": top_k,
                "has_attention_mask": has_mask,
                "has_tail_mass": has_tail_mass,
                "has_assistant_mask": has_assistant_mask,
                "has_router_topk": has_router_topk,
                "router_topk": shard_router_k,
                "router_logit_layers": sorted(router_map.keys()),
                "hidden_layers": sorted(hidden_map.keys()),
            }
        )
        self._save_manifest()
        return shard_path

    @property
    def top_k(self) -> int | None:
        value = self.manifest.get("top_k")
        return int(value) if value is not None else None

    @property
    def seq_len(self) -> int | None:
        value = self.manifest.get("seq_len")
        return int(value) if value is not None else None

    def num_samples(self) -> int:
        return int(self.manifest.get("num_samples", 0))

    def _sample_lengths(self) -> list[int]:
        cached = getattr(self, "_cached_lengths", None)
        if isinstance(cached, list) and len(cached) == self.num_samples():
            return cached
        from safetensors import safe_open

        lengths: list[int] = []
        shards = self.manifest.get("shards", [])
        default_len = int(self.seq_len or 0)
        for entry in shards:
            count = int(entry.get("num_samples", entry.get("samples", 0)))
            path = self.directory / entry["file"]
            with safe_open(str(path), framework="pt", device="cpu") as f:
                if "attention_mask" in f.keys():
                    am = f.get_tensor("attention_mask").bool()
                    lengths.extend(int(x) for x in am.sum(dim=-1).tolist())
                else:
                    lengths.extend([default_len] * count)
        self._cached_lengths = lengths
        return lengths

    def iter_batches(
        self,
        batch_size: int,
        shuffle: bool = False,
        seed: int = 0,
        device: str | torch.device | None = None,
        *,
        group_by_length: bool = False,
        ddp_world_size: int = 1,
    ) -> Iterator[dict[str, Tensor]]:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        target_device = torch.device(device) if device is not None else torch.device("cpu")

        shards = self.manifest.get("shards", [])
        samples: list[tuple[int, int]] = []
        for shard_idx, entry in enumerate(shards):
            count = int(entry.get("num_samples", entry.get("samples", 0)))
            for row in range(count):
                samples.append((shard_idx, row))
        if not samples:
            return

        lengths = self._sample_lengths() if group_by_length else None
        if lengths is not None and min(lengths) < max(lengths):
            rng = random.Random(seed)
            # Sort with mild jitter so pairings vary each epoch while matching lengths.
            sorted_idx = sorted(
                range(len(samples)),
                key=lambda i: lengths[i] + (rng.uniform(0.0, 64.0) if shuffle else 0.0),
            )
            # Group into DDP-aligned super-batches so all ranks get identical seq lengths.
            super_bs = batch_size * max(1, int(ddp_world_size))
            super_batches = [
                sorted_idx[pos : pos + super_bs]
                for pos in range(0, len(sorted_idx), super_bs)
            ]
            if shuffle:
                rng.shuffle(super_batches)
            order = [idx for sb in super_batches for idx in sb]
        else:
            order = list(range(len(samples)))
            if shuffle:
                random.Random(seed).shuffle(order)

        max_cached_shards = self.max_cached_shards
        loaded_shards: OrderedDict[int, dict[str, Tensor]] = OrderedDict()

        def load_shard(idx: int) -> dict[str, Tensor]:
            if idx in loaded_shards:
                loaded_shards.move_to_end(idx)
                return loaded_shards[idx]
            path = self.directory / shards[idx]["file"]
            loaded_shards[idx] = load_file(str(path), device="cpu")
            while len(loaded_shards) > max_cached_shards:
                loaded_shards.popitem(last=False)
            return loaded_shards[idx]

        for start in range(0, len(order), batch_size):
            batch_order = order[start : start + batch_size]
            entries = [samples[i] for i in batch_order]
            by_shard: dict[int, list[tuple[int, int]]] = defaultdict(list)
            for pos, (shard_idx, row) in enumerate(entries):
                by_shard[shard_idx].append((pos, row))

            shard_tensors = {idx: load_shard(idx) for idx in by_shard}
            key_sets = [set(t.keys()) for t in shard_tensors.values()]
            common_keys = set.intersection(*key_sets) if key_sets else set()
            # Preserve a stable key order with the core fields first.
            preferred = [
                "input_ids",
                "topk_indices",
                "topk_probs",
                "tail_mass",
                "attention_mask",
                "assistant_mask",
                "router_topk_ids",
                "router_topk_probs",
            ]
            keys = [k for k in preferred if k in common_keys] + sorted(
                k for k in common_keys if k not in preferred
            )

            gathered: dict[str, list[Tensor | None]] = {
                k: [None] * len(entries) for k in keys
            }
            for shard_idx, pos_rows in by_shard.items():
                tensors = shard_tensors[shard_idx]
                rows = [row for _, row in pos_rows]
                row_idx = torch.tensor(rows, dtype=torch.long)
                positions = [pos for pos, _ in pos_rows]
                for key in keys:
                    sub = tensors[key][row_idx]
                    for j, pos in enumerate(positions):
                        gathered[key][pos] = sub[j]

            batch: dict[str, Tensor] = {}
            for key in keys:
                parts = gathered[key]
                if any(p is None for p in parts):
                    raise RuntimeError(f"internal error gathering key {key}")
                batch[key] = torch.stack([p for p in parts if p is not None], dim=0).to(
                    device=target_device
                )
            yield batch
