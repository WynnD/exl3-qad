"""Unified post-QAD serving bundle: Hessian dense requant, dead-pair zeroing, MTP transplant."""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor

from ..adapters.base import ModelAdapter
from ..exl3_ptq_guards import install_exl3_ptq_guards, load_dead_neuron_mask_map


@dataclass(frozen=True)
class ServingBundleConfig:
    """Configuration for post-QAD dense Hessian requantization and serving export."""

    src_dir: Path
    dst_dir: Path
    dense_bits: float = 5.0
    head_bits: float = 5.0
    keep_lm_head_bf16: bool = False
    cal_seqs: int = 64
    transplant_mtp_from: Path | None = None
    dead_pair_mask_path: Path | None = None
    symlink_sidecars: tuple[str, ...] = ("ngram_embedding.safetensors",)


def collect_dense_requant_targets(
    model: nn.Module,
    adapter: ModelAdapter,
    *,
    keep_lm_head_bf16: bool = False,
    key_prefix: str = "model.language_model.",
) -> list[tuple[str, str, nn.Linear]]:
    """Collect ``(module_attr_name, hf_key_prefix, nn.Linear)`` for post-QAD dense Hessian requant."""
    suffixes = adapter.dense_requant_suffixes()
    targets: list[tuple[str, str, nn.Linear]] = []
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if name == "lm_head":
            if not keep_lm_head_bf16:
                targets.append((name, "lm_head", mod))
            continue
        if any(f".{name}".endswith(suf) for suf in suffixes):
            if name.startswith(key_prefix) or name.startswith("model."):
                hf_key = name
            else:
                hf_key = f"{key_prefix}{name}"
            targets.append((name, hf_key, mod))
    return targets


def group_shared_hessian_targets(
    targets: Sequence[tuple[str, str, nn.Linear]],
    adapter: ModelAdapter,
) -> dict[str, str]:
    """Map each target ``hf_key`` to a canonical Hessian capture key.

    Projections sharing identical input activations (for example ``q_proj``,
    ``k_proj``, ``v_proj``, and ``gate_proj`` after ``input_layernorm``) reuse
    a single ``H = sum(x^T x)`` accumulator to cut Hessian capture overhead.
    """
    groups = adapter.shared_hessian_groups()
    key_set = {hf_key for _attr, hf_key, _mod in targets}
    canonical: dict[str, str] = {}
    for _attr, hf_key, _mod in targets:
        mapped = hf_key
        for grp in groups:
            for suf in grp:
                if hf_key.endswith(suf):
                    stem = hf_key[: -len(suf)]
                    for leader_suf in grp:
                        cand = f"{stem}{leader_suf}"
                        if cand in key_set:
                            mapped = cand
                            break
                    break
        canonical[hf_key] = mapped
    return canonical


def transplant_bf16_mtp_tensors(
    *,
    teacher_dir: Path,
    dst_dir: Path,
    adapter: ModelAdapter,
    shard_name: str = "model-mtp-bf16.safetensors",
) -> list[str]:
    """Copy lossless BF16 MTP tensors from *teacher_dir* into *dst_dir* atomically."""
    prefixes = adapter.mtp_bf16_prefixes()
    if not prefixes:
        return []

    idx_path = teacher_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        wmap: dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
    else:
        single = teacher_dir / "model.safetensors"
        if not single.is_file():
            raise FileNotFoundError(
                f"neither model.safetensors.index.json nor model.safetensors found in {teacher_dir}"
            )
        with safe_open(str(single), framework="pt", device="cpu") as fh:
            wmap = {k: "model.safetensors" for k in fh.keys()}

    wanted_by_shard: dict[str, list[str]] = {}
    for k, shard in wmap.items():
        if any(k.startswith(p) for p in prefixes):
            wanted_by_shard.setdefault(shard, []).append(k)

    if not wanted_by_shard:
        return []

    mtp_tensors: dict[str, Tensor] = {}
    for shard, keys in sorted(wanted_by_shard.items()):
        with safe_open(str(teacher_dir / shard), framework="pt", device="cpu") as fh:
            for k in keys:
                mtp_tensors[k] = fh.get_tensor(k).contiguous()

    dst_dir.mkdir(parents=True, exist_ok=True)
    out_shard = dst_dir / shard_name
    tmp_shard = dst_dir / f".{shard_name}.tmp"
    save_file(mtp_tensors, str(tmp_shard))
    tmp_shard.replace(out_shard)

    dst_idx_path = dst_dir / "model.safetensors.index.json"
    dst_single = dst_dir / "model.safetensors"
    if dst_idx_path.is_file():
        dst_idx = json.loads(dst_idx_path.read_text(encoding="utf-8"))
        dst_wmap = dst_idx.setdefault("weight_map", {})
        exl3_suffixes = (".trellis", ".suh", ".svh", ".su", ".sv", ".mul1", ".mcg")
        for existing_k in list(dst_wmap.keys()):
            if any(existing_k.startswith(p) for p in prefixes) and existing_k.endswith(exl3_suffixes):
                del dst_wmap[existing_k]
        for k in mtp_tensors:
            dst_wmap[k] = shard_name
        tmp_idx = dst_dir / ".model.safetensors.index.json.tmp"
        tmp_idx.write_text(json.dumps(dst_idx, indent=2) + "\n", encoding="utf-8")
        tmp_idx.replace(dst_idx_path)
    elif dst_single.is_file():
        with safe_open(str(dst_single), framework="pt", device="cpu") as fh:
            dst_wmap = {k: "model.safetensors" for k in fh.keys()}
        for k in mtp_tensors:
            dst_wmap[k] = shard_name
        tmp_idx = dst_dir / ".model.safetensors.index.json.tmp"
        tmp_idx.write_text(
            json.dumps({"metadata": {}, "weight_map": dst_wmap}, indent=2) + "\n",
            encoding="utf-8",
        )
        tmp_idx.replace(dst_idx_path)

    return sorted(mtp_tensors.keys())


def link_or_copy_sidecars(
    src_dir: Path,
    dst_dir: Path,
    filenames: Iterable[str],
    *,
    prefer_symlink: bool = True,
) -> list[Path]:
    """Attach large sidecar files (e.g., ``ngram_embedding.safetensors``) cross-filesystem safely."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    linked: list[Path] = []
    for name in filenames:
        src = src_dir / name
        if not src.exists():
            continue
        dst = dst_dir / name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        if prefer_symlink:
            dst.symlink_to(src.resolve())
        else:
            shutil.copy2(src, dst)
        linked.append(dst)
    return linked


__all__ = [
    "ServingBundleConfig",
    "collect_dense_requant_targets",
    "group_shared_hessian_targets",
    "install_exl3_ptq_guards",
    "link_or_copy_sidecars",
    "load_dead_neuron_mask_map",
    "transplant_bf16_mtp_tensors",
]
