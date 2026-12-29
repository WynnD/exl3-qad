"""Lossless EXL3 checkpoint export with byte-preserving frozen tensors."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor

PRESERVED_PREFIXES = (
    "model.vision_tower.",
    "model.multi_modal_projector.",
    "mtp.",
)

_FROZEN_SUFFIXES = (".trellis", ".mul1", ".mcg", ".signs")
_EXL3_QUANT_SUFFIXES = (".trellis", ".mul1", ".mcg", ".signs", ".suh", ".svh")
_BACKBONE_SHARD_NAME = "model-bf16-backbone.safetensors"
_EXTRA_PROTECTED_PREFIXES = ("embed_tokens.", "embed_tokens")
_SMALL_CARRIER_EXACT_NAMES = frozenset(
    {
        "A_log",
        "dt_bias",
        "read_logit",
        "write_logit",
        "retention_logit",
        "router_biases",
        "o_norm",
        "norm.weight",
    }
)
_SMALL_CARRIER_EXACT_SUFFIXES = (
    ".A_log",
    ".dt_bias",
    ".read_logit",
    ".write_logit",
    ".retention_logit",
    ".router_biases",
    ".o_norm",
    "_norm.weight",
    ".norm.weight",
)


def is_small_fp32_carrier_key(key: str, tensor: Tensor | None = None) -> bool:
    """Return True for 1D carrier/norm/decay tensors kept in FP32 on export."""
    if tensor is not None and tensor.ndim != 1:
        return False
    if key in _SMALL_CARRIER_EXACT_NAMES:
        return True
    return key.endswith(_SMALL_CARRIER_EXACT_SUFFIXES)


def is_protected_key(key: str) -> bool:
    """Return True if a checkpoint tensor must never be modified by QAD."""
    if key.endswith(_FROZEN_SUFFIXES):
        return True
    if ".embed_tokens." in key:
        return True
    return key.startswith(PRESERVED_PREFIXES) or any(
        key == p or key.startswith(p) for p in _EXTRA_PROTECTED_PREFIXES
    )


def _is_replaceable_exl3_base(base: str) -> bool:
    """Return True iff an EXL3 base key may be replaced by a dense ``.weight`` tensor.

    Vision towers, multimodal projectors, MTP heads, token embeddings, and routed
    MoE experts (``.experts.``) are never replaceable.
    """
    if not base:
        return False
    if base.startswith(PRESERVED_PREFIXES):
        return False
    if (
        base.startswith(("vision_tower.", "multi_modal_projector."))
        or ".vision_tower." in base
        or ".multi_modal_projector." in base
    ):
        return False
    if base == "mtp" or base.startswith("mtp."):
        return False
    if (
        base == "embed_tokens"
        or base.startswith("embed_tokens.")
        or ".embed_tokens." in base
        or base.endswith(".embed_tokens")
    ):
        return False
    if base.startswith("experts.") or ".experts." in base:
        return False
    return True


def split_fused_conv1d(
    weight: Tensor,
    d_q: int,
    d_k: int,
    d_v: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Split a fused ``mixer.conv1d.weight`` into ``(q, k, v)`` components."""
    if weight.ndim < 1:
        raise ValueError("conv1d weight must have at least one dimension")
    if d_q < 0 or d_k < 0 or d_v < 0:
        raise ValueError("conv1d split sizes must be non-negative")
    total = d_q + d_k + d_v
    if weight.shape[0] != total:
        raise ValueError(
            f"conv1d weight first dim is {weight.shape[0]}, expected "
            f"d_q + d_k + d_v = {total}"
        )
    q = weight[:d_q].contiguous()
    k = weight[d_q : d_q + d_k].contiguous()
    v = weight[d_q + d_k :].contiguous()
    return q, k, v


def fuse_conv1d(q_c: Tensor, k_c: Tensor, v_c: Tensor) -> Tensor:
    """Fuse separate ``(q, k, v)`` conv1d weights back into one tensor."""
    tensors = [q_c, k_c, v_c]
    for t in tensors:
        if t.ndim != q_c.ndim:
            raise ValueError("q/k/v conv1d weights must have the same rank")
        if t.shape[1:] != q_c.shape[1:]:
            raise ValueError("q/k/v conv1d weights must have matching trailing shapes")
    return torch.cat(tensors, dim=0).contiguous()


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Tensor):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def export_exl3_checkpoint(
    src_dir: Path | str,
    dst_dir: Path | str,
    updated_tensors: dict[str, Tensor],
    qad_manifest: dict | None = None,
    allow_new_keys: bool = False,
    keep_fp32_small_carriers: bool = False,
    replace_exl3_with_weights: bool = False,
) -> dict:
    """Export an EXL3 checkpoint with updated trainable tensors.

    Frozen trellis/sign/scale-marker tensors, embeddings, vision/MTP modules
    and all non-updated tensors are copied bit-for-bit. When
    ``replace_exl3_with_weights=True``, non-protected dense/attention/shared/
    latent/``lm_head`` bases that provide a ``.weight`` tensor have their stale
    ``.trellis/.mul1/.mcg/.signs/.suh/.svh`` keys stripped from the exported
    shards and index so ExLlamaV3/Flare loads the updated ``.weight`` tensors.
    """
    src_dir = Path(src_dir)
    dst_dir = Path(dst_dir)
    if not src_dir.is_dir():
        raise FileNotFoundError(f"source checkpoint directory not found: {src_dir}")

    index_path = src_dir / "model.safetensors.index.json"
    index_data: dict[str, Any] | None = None
    if index_path.exists():
        index_data = json.loads(index_path.read_text())
        weight_map = index_data.get("weight_map", {})
        shard_files = sorted(set(weight_map.values()))
        source_keys = set(weight_map.keys())
    else:
        shard_files = sorted(p.name for p in src_dir.glob("*.safetensors"))
        source_keys = set()
        for fname in shard_files:
            with safe_open(str(src_dir / fname), framework="pt", device="cpu") as sf:
                source_keys.update(sf.keys())

    prepared: dict[str, Tensor] = {}
    for key, value in updated_tensors.items():
        if is_protected_key(key):
            raise ValueError(
                f"Refusing to modify protected/frozen checkpoint tensor {key!r}"
            )
        if key not in source_keys and not allow_new_keys:
            raise ValueError(
                f"updated tensor {key!r} does not exist in the source checkpoint "
                f"(set allow_new_keys=True to add new tensors)"
            )
        prepared[key] = torch.as_tensor(value).detach().cpu()

    source_shapes: dict[str, tuple[int, ...]] = {}
    for fname in shard_files:
        src_path = src_dir / fname
        if not src_path.exists():
            raise FileNotFoundError(f"source shard listed in index is missing: {src_path}")
        with safe_open(str(src_path), framework="pt", device="cpu") as sf:
            for key in sf.keys():
                source_shapes[key] = tuple(sf.get_slice(key).get_shape())

    for key, tensor in prepared.items():
        if key in source_shapes and tuple(tensor.shape) != source_shapes[key]:
            raise ValueError(
                f"shape mismatch for {key!r}: updated {tuple(tensor.shape)} vs "
                f"source {source_shapes[key]}"
            )

    replaced_bases: set[str] = set()
    omitted_keys: set[str] = set()
    if replace_exl3_with_weights:
        for key in prepared:
            if not key.endswith(".weight"):
                continue
            base = key[: -len(".weight")]
            quant_keys = [
                f"{base}{suffix}"
                for suffix in _EXL3_QUANT_SUFFIXES
                if f"{base}{suffix}" in source_shapes
            ]
            if not quant_keys:
                continue
            if not _is_replaceable_exl3_base(base):
                raise ValueError(
                    f"Refusing to replace protected EXL3 base {base!r}"
                )
            replaced_bases.add(base)
            omitted_keys.update(quant_keys)

    def _format_new_tensor(key: str, upd: Tensor) -> Tensor:
        if key.endswith((".suh", ".svh")):
            return upd.to(torch.float16).contiguous()
        if keep_fp32_small_carriers and is_small_fp32_carrier_key(key, upd):
            return upd.to(torch.float32).contiguous()
        return upd.contiguous()

    new_keys = [
        key for key in prepared if key not in source_shapes and key not in omitted_keys
    ]
    dst_dir.mkdir(parents=True, exist_ok=True)

    shards_written = 0
    tensors_updated = 0
    tensors_preserved = 0
    total_size_bytes = 0
    dtype_or_size_changed = bool(new_keys) or bool(omitted_keys)
    use_dedicated_new_shard = bool(new_keys) and index_data is not None
    new_key_shard = (
        _BACKBONE_SHARD_NAME
        if use_dedicated_new_shard
        else (shard_files[0] if shard_files else "model.safetensors")
    )
    dedicated_already_in_source = use_dedicated_new_shard and (
        new_key_shard in shard_files
    )
    for shard_index, fname in enumerate(shard_files):
        src_path = src_dir / fname
        out_path = dst_dir / fname
        with safe_open(str(src_path), framework="pt", device="cpu") as sf:
            metadata = sf.metadata()
            keys = list(sf.keys())
            out_tensors: dict[str, Tensor] = {}
            for key in keys:
                if key in omitted_keys:
                    continue
                src_tensor = sf.get_tensor(key)
                if key in prepared:
                    upd = prepared[key]
                    if key.endswith((".suh", ".svh")):
                        new_tensor = upd.to(torch.float16)
                    elif keep_fp32_small_carriers and is_small_fp32_carrier_key(key, upd):
                        new_tensor = upd.to(torch.float32)
                    else:
                        new_tensor = upd.to(src_tensor.dtype)
                    if new_tensor.dtype != src_tensor.dtype:
                        dtype_or_size_changed = True
                    out_tensors[key] = new_tensor.contiguous()
                    tensors_updated += 1
                else:
                    out_tensors[key] = src_tensor
                    tensors_preserved += 1
            write_new_here = bool(new_keys) and (
                (use_dedicated_new_shard and dedicated_already_in_source and fname == new_key_shard)
                or (not use_dedicated_new_shard and shard_index == 0)
            )
            if write_new_here:
                for key in new_keys:
                    out_tensors[key] = _format_new_tensor(key, prepared[key])
                    tensors_updated += 1
        if not out_tensors:
            continue
        for tensor in out_tensors.values():
            total_size_bytes += int(tensor.numel()) * int(tensor.element_size())
        save_file(out_tensors, out_path, metadata=metadata)
        shards_written += 1

    if use_dedicated_new_shard and not dedicated_already_in_source:
        backbone_tensors: dict[str, Tensor] = {}
        for key in new_keys:
            tensor = _format_new_tensor(key, prepared[key])
            backbone_tensors[key] = tensor
            total_size_bytes += int(tensor.numel()) * int(tensor.element_size())
            tensors_updated += 1
        save_file(
            backbone_tensors,
            dst_dir / new_key_shard,
            metadata={"format": "pt"},
        )
        shards_written += 1

    rewrite_index = index_data is not None and dtype_or_size_changed
    # Copy all non-safetensors files verbatim (index.json rewritten only if keys/dtypes changed).
    for src_path in sorted(src_dir.iterdir()):
        if not src_path.is_file():
            continue
        name = src_path.name
        if name == "qad_manifest.json" or name.endswith(".safetensors"):
            continue
        if name == "model.safetensors.index.json" and rewrite_index:
            continue
        shutil.copy2(src_path, dst_dir / name)

    if rewrite_index and index_data is not None:
        updated_index = dict(index_data)
        updated_weight_map = dict(index_data.get("weight_map", {}))
        for key in omitted_keys:
            updated_weight_map.pop(key, None)
        for key in new_keys:
            updated_weight_map[key] = new_key_shard
        updated_meta = dict(index_data.get("metadata") or {})
        updated_meta["total_size"] = int(total_size_bytes)
        updated_index["metadata"] = updated_meta
        updated_index["weight_map"] = updated_weight_map
        (dst_dir / "model.safetensors.index.json").write_text(
            json.dumps(updated_index, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    if qad_manifest is not None:
        (dst_dir / "qad_manifest.json").write_text(
            json.dumps(qad_manifest, indent=2, sort_keys=True, default=_json_default) + "\n"
        )

    return {
        "shards_written": shards_written,
        "tensors_updated": tensors_updated,
        "tensors_preserved": tensors_preserved,
        "replaced_exl3_bases": sorted(replaced_bases),
    }
