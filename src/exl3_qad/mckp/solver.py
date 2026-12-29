"""Unified global O(N log N) convex-hull MCKP solver for per-expert EXL3 recipes."""

from __future__ import annotations

import heapq
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml
from safetensors import safe_open
from torch import Tensor


@dataclass(frozen=True)
class ExpertRate:
    """One discrete EXL3 MUL1 bitrate option for a routed MoE expert."""

    name: str
    gate_bits: float
    up_bits: float
    down_bits: float
    avg_bpw: float
    rel_mse: float


# Standard 4-tier EXL3 MUL1 rate table (calibrated on MoE experts)
DEFAULT_EXPERT_RATES_4TIER: tuple[ExpertRate, ...] = (
    ExpertRate("r0_100", 1.0, 1.0, 1.0, 1.0, 0.275),
    ExpertRate("r1_117", 1.0, 1.0, 1.5, 7.0 / 6.0, 0.215),
    ExpertRate("r2_150", 1.5, 1.5, 1.5, 1.5, 0.125),
    ExpertRate("r3_200", 2.0, 2.0, 2.0, 2.0, 0.055),
)

# Standard 3-tier EXL3 MUL1 rate table (e.g. ReLU^2 / 2-projection MoEs)
DEFAULT_EXPERT_RATES_3TIER: tuple[ExpertRate, ...] = (
    ExpertRate("r0_125", 1.25, 1.25, 1.25, 1.25, 0.220),
    ExpertRate("r1_150", 1.5, 1.5, 1.5, 1.5, 0.125),
    ExpertRate("r2_200", 2.0, 2.0, 2.0, 2.0, 0.055),
)


@dataclass(frozen=True)
class MCKPSolveResult:
    """Result of global per-expert bitrate allocation."""

    assignments: Tensor  # [L, E] int64 rate index
    achieved_bpw: float
    rate_counts: dict[str, int]
    used_uniform_fast_path: bool
    mode: str


def _upper_convex_hull_segments(
    costs: Sequence[float], distortions: Sequence[float]
) -> list[tuple[int, int, float]]:
    """Return strictly decreasing-slope ``(from_r, to_r, gain_per_cost)`` upgrades."""
    hull: list[int] = [0]
    for r in range(1, len(costs)):
        if distortions[r] >= distortions[hull[-1]]:
            continue
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            slope_ab = (distortions[a] - distortions[b]) / max(costs[b] - costs[a], 1e-12)
            slope_br = (distortions[b] - distortions[r]) / max(costs[r] - costs[b], 1e-12)
            if slope_br >= slope_ab:
                hull.pop()
            else:
                break
        hull.append(r)
    segs: list[tuple[int, int, float]] = []
    for i in range(len(hull) - 1):
        a, b = hull[i], hull[i + 1]
        gain = (distortions[a] - distortions[b]) / max(costs[b] - costs[a], 1e-12)
        segs.append((a, b, gain))
    return segs


def validate_rate_table_convexity(rates: Sequence[ExpertRate]) -> None:
    """Fail closed if an EXL3 rate table has collinear or non-convex distortion points.

    Collinear or concave rate points cause the lower convex hull to skip interior
    rates silently, collapsing mixed allocations to binary endpoints.
    """
    if len(rates) < 2:
        return
    for i in range(1, len(rates)):
        if rates[i].avg_bpw <= rates[i - 1].avg_bpw:
            raise ValueError(
                f"rates must have strictly increasing avg_bpw: {rates[i - 1]} -> {rates[i]}"
            )
        if rates[i].rel_mse >= rates[i - 1].rel_mse:
            raise ValueError(
                f"rates must have strictly decreasing rel_mse: {rates[i - 1]} -> {rates[i]}"
            )
    prev_slope: float | None = None
    for i in range(1, len(rates)):
        slope = (rates[i - 1].rel_mse - rates[i].rel_mse) / (
            rates[i].avg_bpw - rates[i - 1].avg_bpw
        )
        if prev_slope is not None and slope >= prev_slope - 1e-12:
            raise ValueError(
                f"non-convex rate table at {rates[i - 1].name}->{rates[i].name}: "
                f"slope {slope:.6f} >= prev_slope {prev_slope:.6f}"
            )
        prev_slope = slope


def detect_uniform_rate_index(
    target_bpw: float,
    rates: Sequence[ExpertRate],
    *,
    min_rate_idx: int = 0,
    min_layer_rate: Mapping[int, int] | None = None,
    uniform_rate_idx: int | None = None,
    tol: float = 1e-6,
) -> int | None:
    """Return a single pinned rate index if the allocation is trivially uniform.

    When uniform, callers can skip the expensive BF16 Frobenius norm scan over
    multi-hundred-gigabyte checkpoints.
    """
    if uniform_rate_idx is not None:
        idx = int(uniform_rate_idx)
        if not (0 <= idx < len(rates)):
            raise ValueError(f"uniform_rate_idx={idx} out of range [0, {len(rates) - 1}]")
        return idx

    floor_max = int(min_rate_idx)
    if min_layer_rate:
        floor_max = max(floor_max, max(int(v) for v in min_layer_rate.values()))

    if abs(target_bpw - rates[min_rate_idx].avg_bpw) <= tol and floor_max <= min_rate_idx:
        return int(min_rate_idx)
    if abs(target_bpw - rates[-1].avg_bpw) <= tol:
        return len(rates) - 1
    return None


def compute_expert_sensitivities(
    prob_mass: Tensor,
    weight_norms_sq: Tensor,
    *,
    prob_power: float = 0.30,
    eps: float = 1e-12,
) -> Tensor:
    """Compute damped per-expert sensitivity ``(prob_mass + eps)^prob_power * ||W||_F^2``."""
    p = prob_mass.to(dtype=torch.float64).clamp_min(0.0)
    w = weight_norms_sq.to(dtype=torch.float64).clamp_min(0.0)
    if p.shape != w.shape:
        raise ValueError(
            f"prob_mass shape {tuple(p.shape)} != weight_norms_sq shape {tuple(w.shape)}"
        )
    return (p + float(eps)).pow(float(prob_power)) * w


def compute_weight_frobenius_norms(
    teacher_dir: Path,
    num_layers: int,
    num_experts: int,
    *,
    layer_prefix: str = "model.language_model.layers.",
    expert_containers: Sequence[str] = ("mlp.experts", "ffn.experts", "ffn"),
    moe_layer_indices: Sequence[int] | None = None,
) -> Tensor:
    """Compute per-expert combined ``||W||_F^2`` from a sharded or single-file BF16 checkpoint.

    Supports fused 3D expert tensors (``gate_up_proj`` + ``down_proj`` or ``w1`` + ``w2``)
    and unpacked per-expert ``.weight`` tensors across both ``mlp.experts`` (Qwen-style)
    and ``ffn.experts`` / ``ffn`` (Mistral5-style). Fails closed if any active MoE expert
    norm is zero.
    """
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

    active_layers = (
        list(moe_layer_indices) if moe_layer_indices is not None else list(range(num_layers))
    )
    norms_sq = torch.zeros((num_layers, num_experts), dtype=torch.float64)

    fused_by_shard: dict[str, list[tuple[int, str]]] = {}
    for l_idx in active_layers:
        for container in expert_containers:
            for suffix in ("gate_up_proj", "down_proj", "w1", "w2"):
                k = f"{layer_prefix}{l_idx}.{container}.{suffix}"
                if k in wmap:
                    fused_by_shard.setdefault(wmap[k], []).append((l_idx, k))

    if fused_by_shard:
        for shard, items in sorted(fused_by_shard.items()):
            with safe_open(str(teacher_dir / shard), framework="pt", device="cpu") as fh:
                for l_idx, k in items:
                    t = fh.get_tensor(k).float()
                    if t.ndim != 3 or int(t.shape[0]) != num_experts:
                        raise ValueError(
                            f"unexpected fused expert tensor shape for {k}: {tuple(t.shape)}"
                        )
                    norms_sq[l_idx] += t.square().sum(dim=(1, 2)).double()
    else:
        by_shard: dict[str, list[tuple[int, int, str]]] = {}
        for l_idx in active_layers:
            for container in expert_containers:
                for e_idx in range(num_experts):
                    for proj in ("gate_proj", "up_proj", "down_proj", "w1", "w2"):
                        k = f"{layer_prefix}{l_idx}.{container}.{e_idx}.{proj}.weight"
                        if k in wmap:
                            by_shard.setdefault(wmap[k], []).append((l_idx, e_idx, k))
        for shard, items in sorted(by_shard.items()):
            with safe_open(str(teacher_dir / shard), framework="pt", device="cpu") as fh:
                for l_idx, e_idx, k in items:
                    t = fh.get_tensor(k).float()
                    norms_sq[l_idx, e_idx] += float((t * t).sum().item())

    if not bool((norms_sq > 0.0).all().item()):
        n_zero = int((norms_sq <= 0.0).sum().item())
        raise RuntimeError(
            f"compute_weight_frobenius_norms failed closed: {n_zero}/{num_layers * num_experts} "
            f"experts had zero Frobenius norm in {teacher_dir}"
        )
    return norms_sq


def solve_global_mckp(
    *,
    num_layers: int,
    num_experts: int,
    target_bpw: float,
    sensitivities: Tensor | None = None,
    rates: Sequence[ExpertRate] = DEFAULT_EXPERT_RATES_4TIER,
    min_rate_idx: int = 0,
    min_layer_rate: Mapping[int, int] | None = None,
    protect_boundaries: bool = False,
    boundary_rate_idx: int = 2,
    layer_uniform: bool = False,
    uniform_rate_idx: int | None = None,
) -> MCKPSolveResult:
    """Solve global O(N log N) convex-hull MCKP with uniform-bitrate fast path.

    When ``uniform_rate_idx`` is provided or ``target_bpw`` pins every expert to
    a single rate, skips sensitivity optimization entirely (allowing callers to
    bypass Frobenius norm scanning on large BF16 checkpoints).
    """
    if not (0 <= int(min_rate_idx) < len(rates)):
        raise ValueError(
            f"min_rate_idx={min_rate_idx} out of range [0, {len(rates) - 1}]"
        )
    validate_rate_table_convexity(rates)
    min_rate_idx = int(min_rate_idx)
    effective_layer_min: dict[int, int] = {
        int(k): int(v) for k, v in (min_layer_rate or {}).items()
    }
    if protect_boundaries and num_layers > 0:
        b_idx = max(min_rate_idx, min(len(rates) - 1, int(boundary_rate_idx)))
        effective_layer_min.setdefault(0, b_idx)
        effective_layer_min.setdefault(num_layers - 1, b_idx)

    pinned_idx = detect_uniform_rate_index(
        target_bpw,
        rates,
        min_rate_idx=min_rate_idx,
        min_layer_rate=effective_layer_min,
        uniform_rate_idx=uniform_rate_idx,
    )
    if pinned_idx is not None:
        assign = torch.full((num_layers, num_experts), pinned_idx, dtype=torch.int64)
        counts = {
            r.name: (num_layers * num_experts if idx == pinned_idx else 0)
            for idx, r in enumerate(rates)
        }
        return MCKPSolveResult(
            assignments=assign,
            achieved_bpw=float(rates[pinned_idx].avg_bpw),
            rate_counts=counts,
            used_uniform_fast_path=True,
            mode=f"uniform_fast_path_{rates[pinned_idx].name}",
        )

    if sensitivities is None:
        raise ValueError("sensitivities tensor [L, E] is required for non-uniform MCKP")
    if tuple(sensitivities.shape) != (num_layers, num_experts):
        raise ValueError(
            f"sensitivities shape {tuple(sensitivities.shape)} != ({num_layers}, {num_experts})"
        )

    work_sens = (
        sensitivities.double().sum(dim=1, keepdim=True)
        if layer_uniform
        else sensitivities.double()
    )
    w_layers, w_experts = work_sens.shape
    n_total = w_layers * w_experts
    costs = [float(r.avg_bpw) for r in rates]
    min_bpw = costs[min_rate_idx]
    max_bpw = costs[-1]
    if target_bpw < min_bpw - 1e-6 or target_bpw > max_bpw + 1e-6:
        raise ValueError(f"target_bpw={target_bpw} out of [{min_bpw}, {max_bpw}]")

    assign = torch.full((w_layers, w_experts), min_rate_idx, dtype=torch.int64)
    for l_idx, r_min in effective_layer_min.items():
        if 0 <= l_idx < w_layers:
            assign[l_idx, :] = max(min_rate_idx, min(len(rates) - 1, int(r_min)))

    budget_total = float(target_bpw) * n_total
    used = float(
        sum(
            costs[int(assign[l, e])]
            for l in range(w_layers)
            for e in range(w_experts)
        )
    )
    if used > budget_total + 1e-6:
        raise ValueError(
            f"floor baseline ({used / n_total:.4f} bpw) exceeds target_bpw={target_bpw:.4f}"
        )

    heap: list[tuple[float, int, int, int, int]] = []
    segs_by_item: dict[tuple[int, int], list[tuple[int, int, float]]] = {}
    for l_idx in range(w_layers):
        for e_idx in range(w_experts):
            s = max(float(work_sens[l_idx, e_idx].item()), 1e-12)
            r0 = int(assign[l_idx, e_idx].item())
            sub_costs = costs[r0:]
            sub_dist = [s * float(rates[r].rel_mse) for r in range(r0, len(rates))]
            raw_segs = _upper_convex_hull_segments(sub_costs, sub_dist)
            segs = [(r0 + a, r0 + b, g) for (a, b, g) in raw_segs]
            if segs:
                segs_by_item[(l_idx, e_idx)] = segs
                _, b, g = segs[0]
                heapq.heappush(heap, (-g, l_idx, e_idx, 0, b))

    while heap:
        _neg_g, l_idx, e_idx, seg_i, next_r = heapq.heappop(heap)
        cur_r = int(assign[l_idx, e_idx].item())
        delta_cost = costs[next_r] - costs[cur_r]
        if used + delta_cost <= budget_total + 1e-9:
            assign[l_idx, e_idx] = next_r
            used += delta_cost
            segs = segs_by_item[(l_idx, e_idx)]
            if seg_i + 1 < len(segs):
                _, b2, g2 = segs[seg_i + 1]
                heapq.heappush(heap, (-g2, l_idx, e_idx, seg_i + 1, b2))

    if layer_uniform:
        assign = assign.expand(num_layers, num_experts).clone()

    achieved_bpw = used / n_total
    counts = {r.name: int((assign == idx).sum().item()) for idx, r in enumerate(rates)}
    return MCKPSolveResult(
        assignments=assign,
        achieved_bpw=float(achieved_bpw),
        rate_counts=counts,
        used_uniform_fast_path=False,
        mode="convex_hull_layer_uniform" if layer_uniform else "convex_hull_per_expert",
    )


def emit_exl3_recipe_yaml(
    result: MCKPSolveResult,
    *,
    rates: Sequence[ExpertRate] = DEFAULT_EXPERT_RATES_4TIER,
    layer_prefix: str = "model.language_model.layers.",
    expert_container: str = "mlp.experts",
    projection_names: tuple[str, ...] = ("gate_proj", "up_proj", "down_proj"),
    moe_layer_indices: Sequence[int] | None = None,
    dense_bits: int = 16,
    head_bits: int = 16,
    out_yaml: Path | None = None,
) -> dict[str, Any]:
    """Emit a standard ExLlamaV3 YAML recipe dict from an ``MCKPSolveResult``.

    Supports both 3-projection SwiGLU MoE (``("gate_proj", "up_proj", "down_proj")``)
    and 2-projection ReLU^2 MoE (``("w1", "w2")`` with ``expert_container="ffn.experts"``).
    """
    num_layers, num_experts = result.assignments.shape
    active_layers = (
        list(moe_layer_indices) if moe_layer_indices is not None else list(range(num_layers))
    )
    tensors: dict[str, float | int] = {
        "*": int(dense_bits),
        "lm_head": int(head_bits),
    }
    for l_idx in active_layers:
        for e_idx in range(num_experts):
            r = rates[int(result.assignments[l_idx, e_idx].item())]
            base = f"{layer_prefix}{l_idx}.{expert_container}.{e_idx}"
            if len(projection_names) == 3:
                tensors[f"{base}.{projection_names[0]}"] = r.gate_bits
                tensors[f"{base}.{projection_names[1]}"] = r.up_bits
                tensors[f"{base}.{projection_names[2]}"] = r.down_bits
            elif len(projection_names) == 2:
                tensors[f"{base}.{projection_names[0]}"] = r.gate_bits
                tensors[f"{base}.{projection_names[1]}"] = r.down_bits
            else:
                raise ValueError(
                    f"projection_names must have 2 or 3 entries, got {projection_names!r}"
                )

    payload = {
        "achieved_bpw": round(result.achieved_bpw, 6),
        "mode": result.mode,
        "rate_counts": result.rate_counts,
        "tensors": tensors,
    }
    if out_yaml is not None:
        out_yaml.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_yaml.parent / f".{out_yaml.name}.tmp"
        tmp.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
        tmp.replace(out_yaml)
    return payload
