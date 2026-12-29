"""Model-agnostic layer-streaming BF16 teacher cache engine."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from torch import Tensor

from ..adapters.base import ModelAdapter, ModelArchSummary
from .slab import DEFAULT_SLAB_BYTES, PinnedSlabAllocator
from .stats import (
    PassSpec,
    build_pass_specs,
    build_seq_group_ids,
    group_pending_passes,
    pending_passes_for_worker,
    save_safetensors_atomic,
    write_pass_stats_atomic,
)


@dataclass(frozen=True)
class TeacherCacheConfig:
    """Configuration for exact lossless BF16 layer-streaming teacher cache builds."""

    teacher_dir: Path
    data_dir: Path
    out_dir: Path
    seq_len: int = 4096
    eval_seq_len: int = 4096
    eval_pack_mode: str = "intact"  # intact (1 doc/row from token 0) or chunks
    topk: int = 128
    router_topk: int = 16
    router_stride: int = 8
    train_passes: int = 16
    pass_seqs: int = 768
    pass_group_size: int = 2
    shard_seqs: int = 16
    micro_batch_size: int = 4
    slab_bytes: int = DEFAULT_SLAB_BYTES
    worker_rank: int = 0
    worker_world: int = 1
    resume: bool = True


class BF16ShardReader:
    """Bounded-handle safetensors reader for streaming 100B+ BF16 checkpoints off SSD."""

    def __init__(self, model_dir: Path, *, max_open_handles: int = 12) -> None:
        self.root = Path(model_dir)
        idx_path = self.root / "model.safetensors.index.json"
        if idx_path.is_file():
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            self.weight_map: dict[str, str] = dict(idx["weight_map"])
        else:
            single = self.root / "model.safetensors"
            if not single.is_file():
                raise FileNotFoundError(
                    f"no model.safetensors.index.json or model.safetensors in {self.root}"
                )
            with safe_open(str(single), framework="pt", device="cpu") as fh:
                self.weight_map = {k: "model.safetensors" for k in fh.keys()}
        self._max_handles = max(1, int(max_open_handles))
        self._handles: dict[str, Any] = {}

    def get(self, key: str) -> Tensor:
        shard = self.weight_map[key]
        fh = self._handles.get(shard)
        if fh is None:
            if len(self._handles) >= self._max_handles:
                self._handles.clear()
            fh = safe_open(str(self.root / shard), framework="pt", device="cpu")
            self._handles[shard] = fh
        return fh.get_tensor(key)

    def keys_with_prefix(self, prefix: str) -> list[str]:
        return [k for k in self.weight_map if k.startswith(prefix)]

    def read_layer_state_dict(
        self,
        layer_prefix: str,
        layer_idx: int,
        *,
        skip_substrings: tuple[str, ...] = (".ple.ple_embedding.",),
    ) -> dict[str, Tensor]:
        prefix = f"{layer_prefix}{layer_idx}."
        sd: dict[str, Tensor] = {}
        for full_k in self.keys_with_prefix(prefix):
            if any(s in full_k for s in skip_substrings):
                continue
            sd[full_k[len(prefix) :]] = self.get(full_k)
        return sd

    def close(self) -> None:
        self._handles.clear()


def compute_sorted_orig_order(attn_mask: Tensor) -> tuple[list[int], list[int]]:
    """Return ``(valid_lens, sorted_orig)`` sorted descending by valid token length.

    Sorting descending enables tight variable-length micro-batches and trimmed
    batched PLE precomputation without padding waste.
    """
    n_seq = int(attn_mask.shape[0])
    valid_lens = [max(1, int(attn_mask[i].sum().item())) for i in range(n_seq)]
    sorted_orig = sorted(range(n_seq), key=lambda i: valid_lens[i], reverse=True)
    return valid_lens, sorted_orig


def precompute_trimmed_ple_batched(
    input_ids: Tensor,
    attn_mask: Tensor,
    *,
    eos_token_id: int,
    context_len: int,
    ple_forward_fn: Callable[[Tensor], Tensor],
    batch_size: int = 64,
) -> list[Tensor]:
    """Batched, trimmed PLE n-gram feature precomputation ordered by ``sorted_orig``."""
    n_seq = int(input_ids.shape[0])
    valid_lens, sorted_orig = compute_sorted_orig_order(attn_mask)
    ple_embeds: list[Tensor] = [torch.empty(0)] * n_seq
    bs = max(1, int(batch_size))
    for s in range(0, n_seq, bs):
        chunk_origs = sorted_orig[s : s + bs]
        chunk_max_len = valid_lens[chunk_origs[0]]
        idx_t = torch.tensor(chunk_origs, dtype=torch.long)
        ids_b = input_ids[idx_t, :chunk_max_len].long()
        m_b = attn_mask[idx_t, :chunk_max_len].bool()
        ple_ids = torch.where(m_b, ids_b, int(eos_token_id))
        pad = ple_ids.new_full((ple_ids.shape[0], int(context_len)), int(eos_token_id))
        history = torch.cat([pad, ple_ids], dim=1).contiguous()
        out_b = ple_forward_fn(history).to(device="cpu", dtype=torch.bfloat16)
        for bi, orig_i in enumerate(chunk_origs):
            ple_embeds[orig_i] = out_b[bi, : valid_lens[orig_i]].contiguous()
    return ple_embeds


def record_layer_tensors_on_stream(layer: torch.nn.Module, compute_stream: Any) -> None:
    """Prevent CUDACachingAllocator from recycling copy_stream blocks mid-compute."""
    for t in (*layer.parameters(), *layer.buffers()):
        if t.is_cuda:
            t.record_stream(compute_stream)


def commit_pass_group_outputs(
    *,
    group: Sequence[PassSpec],
    outputs: dict[str, Tensor],
    train_dir: Path,
    shard_seqs: int,
    hit_counts: Tensor | None = None,
    prob_mass: Tensor | None = None,
) -> list[Path]:
    """Atomically write shards first, then per-pass ``expert_stats_pass_XXXX.safetensors``.

    Writing per-pass stats strictly AFTER all shards of that pass are atomically
    replaced ensures crash-resume never skips a pass whose shards are incomplete
    or double-counts a pass's routing statistics.
    """
    written: list[Path] = []
    offset = 0
    for gi, spec in enumerate(group):
        s_idx = spec.shard_start
        n_this = spec.num_seqs
        for s in range(0, n_this, shard_seqs):
            e = min(n_this, s + shard_seqs)
            dst = train_dir / f"shard_{s_idx:05d}.safetensors"
            shard_payload = {
                k: v[offset + s : offset + e].contiguous() for k, v in outputs.items()
            }
            save_safetensors_atomic(shard_payload, dst)
            written.append(dst)
            s_idx += 1
        offset += n_this

        if hit_counts is not None and prob_mass is not None:
            if len(group) > 1 and (hit_counts.ndim != 3 or prob_mass.ndim != 3):
                raise ValueError(
                    f"grouped pass commit with len(group)={len(group)} requires 3D [G, L, E] "
                    f"hit_counts/prob_mass, got {tuple(hit_counts.shape)} / {tuple(prob_mass.shape)}"
                )
            hc_i = hit_counts[gi] if hit_counts.ndim == 3 else hit_counts
            pm_i = prob_mass[gi] if prob_mass.ndim == 3 else prob_mass
            write_pass_stats_atomic(spec.stats_path, hit_counts=hc_i, prob_mass=pm_i)
            written.append(spec.stats_path)
    return written


def plan_teacher_cache_run(
    cfg: TeacherCacheConfig,
    *,
    adapter: ModelAdapter,
    arch_summary: ModelArchSummary,
    total_train_seqs: int | None = None,
) -> dict[str, Any]:
    """Return a deterministic execution plan for dry-run inspection or execution."""
    n_seqs = (
        int(total_train_seqs)
        if total_train_seqs is not None
        else int(cfg.train_passes * cfg.pass_seqs)
    )
    train_dir = cfg.out_dir / "train"
    specs, shard_names = build_pass_specs(
        n_seqs,
        pass_seqs=cfg.pass_seqs,
        shard_seqs=cfg.shard_seqs,
        train_dir=train_dir,
    )
    require_stats = arch_summary.is_moe and cfg.router_topk > 0
    pending = pending_passes_for_worker(
        specs,
        worker_rank=cfg.worker_rank,
        worker_world=cfg.worker_world,
        resume=cfg.resume,
        require_router_stats=require_stats,
    )
    groups = group_pending_passes(pending, cfg.pass_group_size)
    return {
        "adapter": adapter.name,
        "num_layers": arch_summary.num_hidden_layers,
        "is_moe": arch_summary.is_moe,
        "has_ple": arch_summary.has_ple,
        "total_seqs": n_seqs,
        "total_passes": len(specs),
        "total_shards": len(shard_names),
        "pending_passes": [s.pass_num for s in pending],
        "pass_groups": [[s.pass_num for s in g] for g in groups],
        "slab_bytes": cfg.slab_bytes,
    }


__all__ = [
    "BF16ShardReader",
    "PinnedSlabAllocator",
    "TeacherCacheConfig",
    "build_pass_specs",
    "build_seq_group_ids",
    "commit_pass_group_outputs",
    "compute_sorted_orig_order",
    "group_pending_passes",
    "pending_passes_for_worker",
    "plan_teacher_cache_run",
    "precompute_trimmed_ple_batched",
    "record_layer_tensors_on_stream",
]
