"""Crash-safe per-pass routing statistics and pass-group planning for teacher caches."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor


@dataclass(frozen=True)
class PassSpec:
    """Exact sequence slice, shard file list, and stats file for one teacher pass."""

    pass_num: int
    seq_start: int
    seq_end: int
    shard_start: int
    expected_shards: tuple[Path, ...]
    stats_path: Path

    @property
    def num_seqs(self) -> int:
        return self.seq_end - self.seq_start


def build_pass_specs(
    total_seqs: int,
    *,
    pass_seqs: int,
    shard_seqs: int,
    train_dir: Path,
) -> tuple[list[PassSpec], list[str]]:
    """Precompute exact deterministic shard & per-pass stats paths.

    Precomputing this table guarantees that ``--pass-group-size > 1`` and
    multi-worker sharding preserve identical shard numbering and crash-resume
    semantics across restarts.
    """
    if pass_seqs <= 0 or shard_seqs <= 0:
        raise ValueError("pass_seqs and shard_seqs must be positive")
    specs: list[PassSpec] = []
    all_shards: list[str] = []
    shard_idx = 0
    for pass_num, seq_start in enumerate(range(0, total_seqs, pass_seqs)):
        seq_end = min(total_seqs, seq_start + pass_seqs)
        n_this = seq_end - seq_start
        n_shards = (n_this + shard_seqs - 1) // shard_seqs
        files = tuple(
            train_dir / f"shard_{shard_idx + k:05d}.safetensors"
            for k in range(n_shards)
        )
        for f in files:
            all_shards.append(f.name)
        specs.append(
            PassSpec(
                pass_num=pass_num,
                seq_start=seq_start,
                seq_end=seq_end,
                shard_start=shard_idx,
                expected_shards=files,
                stats_path=train_dir / f"expert_stats_pass_{pass_num:04d}.safetensors",
            )
        )
        shard_idx += n_shards
    return specs, all_shards


def pending_passes_for_worker(
    specs: Sequence[PassSpec],
    *,
    worker_rank: int = 0,
    worker_world: int = 1,
    resume: bool = True,
    require_router_stats: bool = True,
) -> list[PassSpec]:
    """Filter *specs* for one worker, skipping passes with all shards + stats on disk."""
    if worker_world <= 0 or not (0 <= worker_rank < worker_world):
        raise ValueError(
            f"invalid worker_rank={worker_rank} for worker_world={worker_world}"
        )
    pending: list[PassSpec] = []
    for spec in specs:
        if (spec.pass_num % worker_world) != worker_rank:
            continue
        if resume:
            shards_ok = all(f.is_file() for f in spec.expected_shards)
            stats_ok = (not require_router_stats) or spec.stats_path.is_file()
            if shards_ok and stats_ok:
                continue
        pending.append(spec)
    return pending


def group_pending_passes(
    pending: Sequence[PassSpec], pass_group_size: int = 1
) -> list[list[PassSpec]]:
    """Chunk *pending* passes into groups of up to *pass_group_size*."""
    g = max(1, int(pass_group_size))
    return [list(pending[i : i + g]) for i in range(0, len(pending), g)]


def build_seq_group_ids(group: Sequence[PassSpec]) -> list[int]:
    """Map each concatenated sequence in a pass group back to its per-pass group index."""
    return [gi for gi, spec in enumerate(group) for _ in range(spec.num_seqs)]


def save_safetensors_atomic(tensors: dict[str, Tensor], dst_path: Path) -> None:
    """Write a safetensors file via same-directory temporary file + atomic ``replace()``."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.parent / f".{dst_path.name}.tmp"
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(tmp_path))
    tmp_path.replace(dst_path)


def write_pass_stats_atomic(
    stats_path: Path,
    *,
    hit_counts: Tensor,
    prob_mass: Tensor,
) -> None:
    """Atomically write exact per-pass ``expert_stats_pass_XXXX.safetensors``."""
    save_safetensors_atomic(
        {
            "hit_counts": hit_counts.to(dtype=torch.int64).contiguous(),
            "prob_mass": prob_mass.to(dtype=torch.float64).contiguous(),
        },
        stats_path,
    )


def merge_pass_stats(
    stats_paths: Sequence[Path],
    *,
    out_path: Path | None = None,
) -> dict[str, Tensor]:
    """Sum per-pass ``hit_counts`` and ``prob_mass`` tensors into a unified stats file."""
    if not stats_paths:
        raise ValueError("stats_paths must be non-empty")
    total_hits: Tensor | None = None
    total_mass: Tensor | None = None
    for p in stats_paths:
        data = load_file(str(p), device="cpu")
        hc = data["hit_counts"].to(dtype=torch.int64)
        pm = data["prob_mass"].to(dtype=torch.float64)
        if total_hits is None:
            total_hits = hc.clone()
            total_mass = pm.clone()
        else:
            assert total_mass is not None
            total_hits += hc
            total_mass += pm
    assert total_hits is not None and total_mass is not None
    merged = {"hit_counts": total_hits, "prob_mass": total_mass}
    if out_path is not None:
        save_safetensors_atomic(merged, out_path)
    return merged
