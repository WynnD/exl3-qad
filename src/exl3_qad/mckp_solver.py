"""Per-expert global O(N log N) convex-hull MCKP solver and post-Stage-1 MC-Fisher swap.

Implements the bit-allocation rules from the sub-2-bit MoE quantization playbook:
  1. Cross-expert ``H_bar`` shrinkage (``shrink_expert_hessians``, ``shrink_expert_distortions``)
     so rare/unseen experts are pulled toward the token-weighted layer mean rather than starved
     at the lowest bitrate.
  2. Global ``O(N log N)`` lower-convex-hull Multiple-Choice Knapsack solver
     (``solve_mckp_convex_hull``) with optional ``+headroom_bpw`` Stage-1 budget headroom and
     exact Pareto final-gap fill.
  3. Post-Stage-1 unbiased 1-pass Monte Carlo Teacher Fisher estimation
     (``compute_mc_fisher_step``), 1st-order directional KL dot product
     (``compute_directional_kl_dot``), and hysteresis-guarded swap planning
     (``plan_mc_fisher_swap``) with ``promote_hysteresis``, ``max_promote_frac``, and the
     directional KL veto (``<G_KL, W_new - W_old> < 0``).
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F

_SLOPE_TOL = 1e-12


@dataclass(frozen=True)
class ExpertCandidate:
    """One bitrate option for an expert (or expert projection).

    ``distortion`` is the measured Hessian-weighted distortion ``Tr(dW H dW^T)`` (or
    equivalent base distortion metric before optional Fisher weighting).
    """

    bits: float
    nbytes: int
    distortion: float

    def __post_init__(self) -> None:
        if isinstance(self.bits, bool) or not math.isfinite(float(self.bits)) or self.bits < 0:
            raise ValueError(f"bits must be finite and non-negative, got {self.bits!r}")
        if isinstance(self.nbytes, bool) or int(self.nbytes) != self.nbytes or self.nbytes < 0:
            raise ValueError(f"nbytes must be a non-negative integer, got {self.nbytes!r}")
        if not math.isfinite(float(self.distortion)):
            raise ValueError(f"distortion must be finite, got {self.distortion!r}")


@dataclass
class ExpertGroup:
    """Candidate bitrate menu and token count for one routed expert or projection."""

    key: str
    candidates: list[ExpertCandidate]
    token_count: float = 0.0

    def __post_init__(self) -> None:
        if not self.key:
            raise ValueError("ExpertGroup.key must be non-empty")
        if not self.candidates:
            raise ValueError(f"ExpertGroup {self.key!r} must have at least one candidate")
        if not math.isfinite(float(self.token_count)) or self.token_count < 0:
            raise ValueError(
                f"token_count must be finite and non-negative, got {self.token_count!r}"
            )


@dataclass(frozen=True)
class MCKPResult:
    """Solution returned by :func:`solve_mckp_convex_hull`."""

    assignment: dict[str, float]
    selected_candidates: dict[str, ExpertCandidate]
    total_bytes: int
    total_distortion: float
    budget_bytes: int
    effective_budget_bytes: int
    headroom_bytes: int
    headroom_bpw: float
    achieved_bpw: float


@dataclass(frozen=True)
class SwapPlan:
    """Result returned by :func:`plan_mc_fisher_swap`."""

    new_assignment: dict[str, float]
    promoted: list[str]
    demoted: list[str]
    unchanged: list[str]
    vetoed_by_kl_guard: list[str]
    net_distortion_delta: float
    total_bytes: int
    promote_frac: float


def infer_group_param_count(group: ExpertGroup) -> float:
    """Estimate parameter count for an expert group from its ``(bits, nbytes)`` slope.

    For EXL3 linears with constant ``suh``/``svh`` scale overhead ``s`` and marker bytes,
    ``nbytes(b) = s + numel * b / 8``, so ``(n_hi - n_lo) * 8 / (b_hi - b_lo)`` cancels ``s``
    and recovers ``numel`` exactly.
    """
    by_bits = sorted(group.candidates, key=lambda c: (float(c.bits), c.nbytes))
    lo, hi = by_bits[0], by_bits[-1]
    delta_bits = float(hi.bits) - float(lo.bits)
    if delta_bits > 0.0 and hi.nbytes >= lo.nbytes:
        return (hi.nbytes - lo.nbytes) * 8.0 / delta_bits
    if float(lo.bits) > 0.0:
        return lo.nbytes * 8.0 / float(lo.bits)
    return 0.0


def infer_group_overhead_bytes(group: ExpertGroup) -> float:
    """Estimate constant non-codebyte overhead (e.g. ``suh``/``svh`` scales) for a group."""
    by_bits = sorted(group.candidates, key=lambda c: (float(c.bits), c.nbytes))
    lo = by_bits[0]
    params = infer_group_param_count(group)
    return max(0.0, float(lo.nbytes) - params * float(lo.bits) / 8.0)


def budget_bytes_for_target_bpw(groups: Sequence[ExpertGroup], target_bpw: float) -> int:
    """Convert a nominal target bpw across *groups* into an exact byte budget."""
    if not math.isfinite(target_bpw) or target_bpw < 0.0:
        raise ValueError(f"target_bpw must be finite and non-negative, got {target_bpw!r}")
    total = 0.0
    for group in groups:
        if len(group.candidates) == 1:
            total += float(group.candidates[0].nbytes)
        else:
            params = infer_group_param_count(group)
            overhead = infer_group_overhead_bytes(group)
            total += overhead + params * float(target_bpw) / 8.0
    return int(round(total))


def shrink_expert_hessians(
    hessians: Mapping[str, torch.Tensor],
    token_counts: Mapping[str, float],
    *,
    shrink_k: float = 1024.0,
) -> dict[str, torch.Tensor]:
    """Shrink per-expert Hessian traces/matrices toward the token-weighted layer mean ``H_bar``.

    Computes ``alpha_e = n_e / (n_e + shrink_k)`` and returns
    ``alpha_e * H_e + (1 - alpha_e) * H_bar`` in each input tensor's original dtype.
    Falls back to the unweighted mean when all token counts are zero.
    """
    if not hessians:
        return {}
    if not math.isfinite(shrink_k) or shrink_k < 0.0:
        raise ValueError(f"shrink_k must be finite and non-negative, got {shrink_k!r}")

    ref_shape: torch.Size | None = None
    weighted_sum: torch.Tensor | None = None
    unweighted_sum: torch.Tensor | None = None
    total_tokens = 0.0

    for key, tensor in hessians.items():
        if ref_shape is None:
            ref_shape = tensor.shape
        elif tensor.shape != ref_shape:
            raise ValueError(
                f"Hessian shape mismatch for {key!r}: expected {ref_shape}, got {tensor.shape}"
            )
        t_f64 = tensor.detach().to(dtype=torch.float64)
        n_e = max(float(token_counts.get(key, 0.0)), 0.0)
        if not math.isfinite(n_e):
            raise ValueError(f"Non-finite token_count for {key!r}: {n_e!r}")
        total_tokens += n_e
        weighted_sum = t_f64 * n_e if weighted_sum is None else weighted_sum + t_f64 * n_e
        unweighted_sum = t_f64.clone() if unweighted_sum is None else unweighted_sum + t_f64

    assert weighted_sum is not None and unweighted_sum is not None
    h_bar = weighted_sum / total_tokens if total_tokens > 0.0 else unweighted_sum / len(hessians)

    out: dict[str, torch.Tensor] = {}
    for key, tensor in hessians.items():
        n_e = max(float(token_counts.get(key, 0.0)), 0.0)
        denom = n_e + float(shrink_k)
        alpha = 1.0 if denom == 0.0 else n_e / denom
        t_f64 = tensor.detach().to(dtype=torch.float64)
        h_bar_dev = h_bar.to(device=t_f64.device)
        blended = alpha * t_f64 + (1.0 - alpha) * h_bar_dev
        out[key] = blended.to(dtype=tensor.dtype)
    return out


def shrink_expert_distortions(
    groups: Sequence[ExpertGroup],
    *,
    shrink_k: float = 1024.0,
) -> list[ExpertGroup]:
    """Shrink per-expert distortion vectors toward the token-weighted mean distortion per bitrate.

    Matches the ``H_bar`` shrinkage formula ``alpha * D_e + (1 - alpha) * D_bar`` where
    ``alpha = n_e / (n_e + shrink_k)``. If all experts have zero tokens, ``D_bar`` falls back
    to the unweighted mean across experts offering each bitrate.
    """
    if not groups:
        return []
    if not math.isfinite(shrink_k) or shrink_k < 0.0:
        raise ValueError(f"shrink_k must be finite and non-negative, got {shrink_k!r}")

    weighted_sums: dict[float, float] = {}
    weight_totals: dict[float, float] = {}
    unweighted_sums: dict[float, float] = {}
    counts: dict[float, int] = {}

    for group in groups:
        n_e = float(group.token_count)
        for cand in group.candidates:
            b = float(cand.bits)
            d = float(cand.distortion)
            weighted_sums[b] = weighted_sums.get(b, 0.0) + n_e * d
            weight_totals[b] = weight_totals.get(b, 0.0) + n_e
            unweighted_sums[b] = unweighted_sums.get(b, 0.0) + d
            counts[b] = counts.get(b, 0) + 1

    d_bar: dict[float, float] = {}
    for b, cnt in counts.items():
        wt = weight_totals[b]
        d_bar[b] = weighted_sums[b] / wt if wt > 0.0 else unweighted_sums[b] / cnt

    shrunk_groups: list[ExpertGroup] = []
    for group in groups:
        n_e = float(group.token_count)
        denom = n_e + float(shrink_k)
        alpha = 1.0 if denom == 0.0 else n_e / denom
        new_cands = [
            ExpertCandidate(
                bits=cand.bits,
                nbytes=cand.nbytes,
                distortion=alpha * float(cand.distortion) + (1.0 - alpha) * d_bar[float(cand.bits)],
            )
            for cand in group.candidates
        ]
        # Enforce non-increasing distortion with ascending bitrate so varying bit menus
        # cannot make a higher-bitrate option look worse than a lower-bitrate one.
        ordered_cands = sorted(new_cands, key=lambda c: (float(c.bits), c.nbytes))
        mono_cands: list[ExpertCandidate] = []
        running_min = float("inf")
        for cand in ordered_cands:
            d_val = min(running_min, float(cand.distortion))
            running_min = d_val
            mono_cands.append(
                ExpertCandidate(bits=cand.bits, nbytes=cand.nbytes, distortion=d_val)
            )
        shrunk_groups.append(
            ExpertGroup(key=group.key, candidates=mono_cands, token_count=group.token_count)
        )
    return shrunk_groups


def shrink_fisher_scores(
    fisher_scores: Mapping[str, float],
    token_counts: Mapping[str, float],
    *,
    shrink_k: float = 1024.0,
) -> dict[str, float]:
    """Shrink per-expert Fisher scores toward the token-weighted mean ``F_bar``.

    Computes ``alpha_e = n_e / (n_e + shrink_k)`` and returns
    ``alpha_e * F_e + (1 - alpha_e) * F_bar``. Falls back to the unweighted mean
    when all token counts are zero.
    """
    if not fisher_scores:
        return {}
    if not math.isfinite(shrink_k) or shrink_k < 0.0:
        raise ValueError(f"shrink_k must be finite and non-negative, got {shrink_k!r}")

    weighted_sum = 0.0
    total_tokens = 0.0
    unweighted_sum = 0.0
    for key, raw_f in fisher_scores.items():
        f_val = float(raw_f)
        if not math.isfinite(f_val) or f_val < 0.0:
            raise ValueError(
                f"fisher_scores[{key!r}] must be finite and non-negative, got {f_val!r}"
            )
        n_e = max(float(token_counts.get(key, 0.0)), 0.0)
        if not math.isfinite(n_e):
            raise ValueError(f"Non-finite token_count for {key!r}: {n_e!r}")
        total_tokens += n_e
        weighted_sum += n_e * f_val
        unweighted_sum += f_val

    f_bar = (
        weighted_sum / total_tokens
        if total_tokens > 0.0
        else unweighted_sum / float(len(fisher_scores))
    )

    out: dict[str, float] = {}
    for key, raw_f in fisher_scores.items():
        f_val = float(raw_f)
        n_e = max(float(token_counts.get(key, 0.0)), 0.0)
        denom = n_e + float(shrink_k)
        alpha = 1.0 if denom == 0.0 else n_e / denom
        out[key] = alpha * f_val + (1.0 - alpha) * f_bar
    return out


def _pareto_and_lower_hull(
    candidates: Sequence[ExpertCandidate],
) -> tuple[list[ExpertCandidate], list[int]]:
    """Return strictly Pareto-optimal candidates and indices of the lower convex hull.

    Candidates are sorted by ascending ``nbytes``. For equal ``nbytes``, only the minimum-
    distortion candidate is kept; any candidate with ``distortion >= prev_best`` is strictly
    dominated and dropped. The hull keeps indices whose marginal gain-per-byte
    ``(d_prev - d_next) / (b_next - b_prev)`` is strictly decreasing.
    """
    ordered = sorted(candidates, key=lambda c: (c.nbytes, float(c.distortion), -float(c.bits)))
    pareto: list[ExpertCandidate] = []
    for cand in ordered:
        if not pareto:
            pareto.append(cand)
            continue
        prev = pareto[-1]
        if cand.nbytes == prev.nbytes:
            continue
        if float(cand.distortion) < float(prev.distortion):
            pareto.append(cand)

    hull_idx: list[int] = [0]
    for i in range(1, len(pareto)):
        while len(hull_idx) >= 2:
            a = pareto[hull_idx[-2]]
            b = pareto[hull_idx[-1]]
            c = pareto[i]
            # Pop b if marginal gain(b -> c) >= marginal gain(a -> b) (cross-multiplied).
            lhs = (float(b.distortion) - float(c.distortion)) * (b.nbytes - a.nbytes)
            rhs = (float(a.distortion) - float(b.distortion)) * (c.nbytes - b.nbytes)
            if lhs >= rhs - 0.0:
                hull_idx.pop()
            else:
                break
        hull_idx.append(i)
    return pareto, hull_idx


def _segment_gain(prev: ExpertCandidate, nxt: ExpertCandidate) -> float:
    return (float(prev.distortion) - float(nxt.distortion)) / float(nxt.nbytes - prev.nbytes)


def solve_mckp_convex_hull(
    groups: Sequence[ExpertGroup],
    budget_bytes: int,
    *,
    headroom_bpw: float = 0.05,
    total_params: int | None = None,
    min_bits_by_key: Mapping[str, float] | None = None,
    final_gap_fill: bool = True,
) -> MCKPResult:
    """Solve global ``O(N log N)`` lower-convex-hull MCKP across expert groups.

    Args:
        groups: One :class:`ExpertGroup` per routed expert or projection.
        budget_bytes: Nominal byte budget before optional Stage-1 headroom.
        headroom_bpw: Extra bits-per-weight added to ``budget_bytes`` (defaults to ``0.05``
            for Stage 1 prior to post-Stage-1 MC-Fisher swap). Pass ``0.0`` for strict
            budget matching.
        total_params: Optional exact total parameter count used to convert ``headroom_bpw``
            into bytes. When omitted, parameter counts are inferred from each group's
            ``(bits, nbytes)`` slope.
        min_bits_by_key: Optional per-group minimum allowed bitrate floor.
        final_gap_fill: Run a Pareto final-gap fill pass over leftover byte slack.
    """
    if isinstance(budget_bytes, bool) or budget_bytes < 0:
        raise ValueError(f"budget_bytes must be a non-negative integer, got {budget_bytes!r}")
    if not math.isfinite(headroom_bpw) or headroom_bpw < 0.0:
        raise ValueError(f"headroom_bpw must be finite and non-negative, got {headroom_bpw!r}")
    if not groups:
        return MCKPResult(
            assignment={},
            selected_candidates={},
            total_bytes=0,
            total_distortion=0.0,
            budget_bytes=int(budget_bytes),
            effective_budget_bytes=int(budget_bytes),
            headroom_bytes=0,
            headroom_bpw=float(headroom_bpw),
            achieved_bpw=0.0,
        )

    seen_keys: set[str] = set()
    paretos: list[list[ExpertCandidate]] = []
    hulls: list[list[int]] = []
    group_params: list[float] = []
    min_bits_map = {k: float(v) for k, v in (min_bits_by_key or {}).items()}

    for group in groups:
        if group.key in seen_keys:
            raise ValueError(f"Duplicate ExpertGroup key: {group.key!r}")
        seen_keys.add(group.key)

        cands = group.candidates
        if group.key in min_bits_map:
            floor = min_bits_map[group.key]
            cands = [c for c in cands if float(c.bits) >= floor - _SLOPE_TOL]
            if not cands:
                raise ValueError(
                    f"No candidates satisfy min_bits={floor} for expert {group.key!r}"
                )
        pareto, hull_idx = _pareto_and_lower_hull(cands)
        paretos.append(pareto)
        hulls.append(hull_idx)
        group_params.append(infer_group_param_count(group))

    params_total = (
        float(total_params) if total_params is not None else float(sum(group_params))
    )
    if params_total < 0.0:
        raise ValueError(f"total_params must be non-negative, got {total_params!r}")
    headroom_bytes = int(round(float(headroom_bpw) * params_total / 8.0))
    effective_budget_bytes = int(budget_bytes) + headroom_bytes

    # Start every group at its minimum-byte candidate.
    cur_pareto_idx = [0] * len(groups)
    total_bytes = sum(p[0].nbytes for p in paretos)
    if total_bytes > effective_budget_bytes:
        raise ValueError(
            f"Minimum feasible bytes ({total_bytes}) exceeds effective budget "
            f"({effective_budget_bytes})"
        )

    # Max-heap (negated marginal gain per byte) of hull segments.
    heap: list[tuple[float, int, int]] = []
    for g_idx, hull_idx in enumerate(hulls):
        if len(hull_idx) >= 2:
            p = paretos[g_idx]
            gain = _segment_gain(p[hull_idx[0]], p[hull_idx[1]])
            heapq.heappush(heap, (-gain, g_idx, 0))

    while heap:
        _, g_idx, seg_idx = heapq.heappop(heap)
        hull_idx = hulls[g_idx]
        from_i = hull_idx[seg_idx]
        to_i = hull_idx[seg_idx + 1]
        p = paretos[g_idx]
        delta_bytes = p[to_i].nbytes - p[from_i].nbytes
        if total_bytes + delta_bytes <= effective_budget_bytes:
            cur_pareto_idx[g_idx] = to_i
            total_bytes += delta_bytes
            if seg_idx + 1 < len(hull_idx) - 1:
                next_to_i = hull_idx[seg_idx + 2]
                next_gain = _segment_gain(p[to_i], p[next_to_i])
                heapq.heappush(heap, (-next_gain, g_idx, seg_idx + 1))

    # Final-gap fill: greedily use leftover byte slack on feasible Pareto upgrades
    # (including concave points skipped by the convex hull or segments past an oversized jump).
    if final_gap_fill:
        slack = effective_budget_bytes - total_bytes
        if slack > 0:
            gap_heap: list[tuple[float, float, int, int, int]] = []
            for g_idx, p in enumerate(paretos):
                from_i = cur_pareto_idx[g_idx]
                cur = p[from_i]
                for to_i in range(from_i + 1, len(p)):
                    cand = p[to_i]
                    delta_b = cand.nbytes - cur.nbytes
                    if delta_b > slack:
                        break
                    abs_gain = float(cur.distortion) - float(cand.distortion)
                    if delta_b > 0 and abs_gain > 0.0:
                        heapq.heappush(
                            gap_heap, (-abs_gain / delta_b, -abs_gain, g_idx, from_i, to_i)
                        )

            while gap_heap and slack > 0:
                _, _, g_idx, from_i, to_i = heapq.heappop(gap_heap)
                if cur_pareto_idx[g_idx] != from_i:
                    continue
                p = paretos[g_idx]
                delta_b = p[to_i].nbytes - p[from_i].nbytes
                if delta_b > slack:
                    continue
                cur_pareto_idx[g_idx] = to_i
                total_bytes += delta_b
                slack -= delta_b
                if slack <= 0:
                    break
                cur = p[to_i]
                for next_i in range(to_i + 1, len(p)):
                    cand = p[next_i]
                    next_delta = cand.nbytes - cur.nbytes
                    if next_delta > slack:
                        break
                    abs_gain = float(cur.distortion) - float(cand.distortion)
                    if next_delta > 0 and abs_gain > 0.0:
                        heapq.heappush(
                            gap_heap,
                            (-abs_gain / next_delta, -abs_gain, g_idx, to_i, next_i),
                        )

    assignment: dict[str, float] = {}
    selected: dict[str, ExpertCandidate] = {}
    total_distortion = 0.0
    weighted_bits = 0.0
    denom_params = float(sum(group_params))

    for g_idx, group in enumerate(groups):
        chosen = paretos[g_idx][cur_pareto_idx[g_idx]]
        assignment[group.key] = float(chosen.bits)
        selected[group.key] = chosen
        total_distortion += float(chosen.distortion)
        weighted_bits += float(chosen.bits) * group_params[g_idx]

    achieved_bpw = weighted_bits / denom_params if denom_params > 0.0 else 0.0

    return MCKPResult(
        assignment=assignment,
        selected_candidates=selected,
        total_bytes=total_bytes,
        total_distortion=total_distortion,
        budget_bytes=int(budget_bytes),
        effective_budget_bytes=effective_budget_bytes,
        headroom_bytes=headroom_bytes,
        headroom_bpw=float(headroom_bpw),
        achieved_bpw=achieved_bpw,
    )


def compute_mc_fisher_step(
    student_logits: torch.Tensor,
    teacher_probs: torch.Tensor,
    params: Mapping[str, torch.Tensor],
    *,
    generator: torch.Generator | None = None,
    reduction: str = "mean",
) -> dict[str, torch.Tensor]:
    """Compute one unbiased Monte Carlo Teacher Fisher step from ``y ~ Categorical(P_T)``.

    Samples ``y ~ P_T`` per token, gathers ``log P_S(y | x)``, backpropagates each token
    individually via ``torch.autograd.grad`` without mutating ``.grad``, and accumulates FP32
    squared per-token gradients ``(d log P_S(y_t | x_t) / d W)^2``.

    Per-token accumulation avoids cross-token bias terms when ``P_S != P_T`` (where
    ``E_{y~P_T}[d log P_S(y | x) / d W] != 0``). With ``reduction="mean"`` the sum is divided
    by ``N`` to yield an unbiased estimator of the per-token average Fisher diagonal; with
    ``reduction="sum"`` the raw sum is returned.
    """
    if student_logits.shape != teacher_probs.shape:
        raise ValueError(
            f"Shape mismatch: student_logits={student_logits.shape}, "
            f"teacher_probs={teacher_probs.shape}"
        )
    if student_logits.ndim < 1:
        raise ValueError("student_logits must have at least 1 dimension (..., vocab)")
    if reduction not in ("mean", "sum"):
        raise ValueError(f"reduction must be 'mean' or 'sum', got {reduction!r}")
    if not params:
        return {}

    vocab_size = student_logits.shape[-1]
    logits_2d = student_logits.reshape(-1, vocab_size).float()
    probs_2d = teacher_probs.detach().reshape(-1, vocab_size).to(
        device=logits_2d.device, dtype=torch.float32
    )
    if not torch.isfinite(probs_2d).all() or (probs_2d < 0.0).any():
        raise ValueError("teacher_probs must be finite and non-negative")
    row_sums = probs_2d.sum(dim=-1, keepdim=True)
    if (row_sums <= 0.0).any():
        raise ValueError("Each teacher_probs row must have positive total mass")
    probs_2d = probs_2d / row_sums

    n_tokens = logits_2d.shape[0]
    if n_tokens == 0:
        return {
            name: torch.zeros_like(param, dtype=torch.float32)
            for name, param in params.items()
        }

    sampled_y = torch.multinomial(
        probs_2d, num_samples=1, replacement=True, generator=generator
    )
    log_p_s = F.log_softmax(logits_2d, dim=-1)
    selected_log_p = log_p_s.gather(-1, sampled_y).squeeze(-1)

    names = list(params.keys())
    param_list = [params[name] for name in names]
    accum = [torch.zeros_like(param, dtype=torch.float32) for param in param_list]
    for t in range(n_tokens):
        grads = torch.autograd.grad(
            selected_log_p[t],
            param_list,
            retain_graph=(t < n_tokens - 1),
            allow_unused=True,
        )
        for idx, grad in enumerate(grads):
            if grad is not None:
                accum[idx].add_(grad.detach().to(dtype=torch.float32).pow(2))

    scale = 1.0 / float(n_tokens) if reduction == "mean" else 1.0
    out: dict[str, torch.Tensor] = {}
    for name, acc in zip(names, accum, strict=True):
        out[name] = acc * scale if scale != 1.0 else acc
    return out


def compute_directional_kl_dot(
    grad_kl: torch.Tensor,
    w_old: torch.Tensor,
    w_new: torch.Tensor,
) -> float:
    """Compute 1st-order directional KL derivative ``<G_KL, W_new - W_old>`` in IEEE-754 FP64."""
    if grad_kl.shape != w_old.shape or w_old.shape != w_new.shape:
        raise ValueError(
            f"Shape mismatch: grad_kl={grad_kl.shape}, w_old={w_old.shape}, w_new={w_new.shape}"
        )
    diff = w_new.detach().to(dtype=torch.float64) - w_old.detach().to(dtype=torch.float64)
    dot = float((diff * grad_kl.detach().to(dtype=torch.float64)).sum().item())
    if not math.isfinite(dot):
        raise ValueError(f"Non-finite directional KL dot product: {dot!r}")
    return dot


def _lookup_kl_dot(
    directional_kl_dots: Mapping[tuple[str, float], float] | None,
    key: str,
    bits: float,
) -> float | None:
    if directional_kl_dots is None:
        return None
    val = directional_kl_dots.get((key, float(bits)))
    return None if val is None else float(val)


def _find_candidate(candidates: Sequence[ExpertCandidate], target_bits: float) -> ExpertCandidate:
    target = float(target_bits)
    for cand in candidates:
        if math.isclose(float(cand.bits), target, rel_tol=0.0, abs_tol=1e-9):
            return cand
    raise ValueError(f"Candidate bits={target_bits!r} not found in {[c.bits for c in candidates]}")


def plan_mc_fisher_swap(
    groups: Sequence[ExpertGroup],
    current_bits: Mapping[str, float],
    fisher_scores: Mapping[str, float],
    budget_bytes: int,
    *,
    directional_kl_dots: Mapping[tuple[str, float], float] | None = None,
    promote_hysteresis: float = 2.0,
    max_promote_frac: float = 0.08,
    token_counts: Mapping[str, float] | None = None,
    fisher_shrink_k: float = 1024.0,
) -> SwapPlan:
    """Plan a hysteresis- and KL-guarded post-Stage-1 expert bitrate swap.

    Uses Fisher-weighted distortion ``fisher_scores[key] * candidate.distortion`` (optionally
    shrunk toward the token-weighted mean via ``token_counts`` / ``fisher_shrink_k``):
      1. If Stage-1 assignment exceeds ``budget_bytes``, demote the lowest loss-per-byte
         experts until ``total_bytes <= budget_bytes``. Demotions are never vetoed by
         directional KL because lowering precision naturally increases KL.
      2. Pop candidate promotions in descending marginal gain-per-byte order:
         - Enforce ``max_promote_frac`` cap on newly promoted experts.
         - Enforce directional KL veto on promotions (``p_dot >= 0.0``) and on the net
           swap directional KL (``p_dot + sum(d_dot) >= 0.0``) when promotion and funding
           demotion dots are known. Individual funding demotions are never vetoed solely
           because their standalone ``d_dot >= 0.0``.
         - When additional bytes must be freed, require
           ``promo_gain_per_byte >= promote_hysteresis * demote_loss_per_byte`` for every
           demoted expert funding the swap and strict net distortion improvement.
      3. Guarantee that every ``unchanged`` expert keeps its exact Stage-1 bitrate.
    """
    if isinstance(budget_bytes, bool) or budget_bytes < 0:
        raise ValueError(f"budget_bytes must be a non-negative integer, got {budget_bytes!r}")
    if not math.isfinite(promote_hysteresis) or promote_hysteresis < 1.0:
        raise ValueError(
            f"promote_hysteresis must be finite and >= 1.0, got {promote_hysteresis!r}"
        )
    if not math.isfinite(max_promote_frac) or not (0.0 <= max_promote_frac <= 1.0):
        raise ValueError(
            f"max_promote_frac must be within [0.0, 1.0], got {max_promote_frac!r}"
        )
    if not groups:
        return SwapPlan(
            new_assignment={},
            promoted=[],
            demoted=[],
            unchanged=[],
            vetoed_by_kl_guard=[],
            net_distortion_delta=0.0,
            total_bytes=0,
            promote_frac=0.0,
        )

    n_groups = len(groups)
    max_promote_count = int(math.floor(float(max_promote_frac) * n_groups + _SLOPE_TOL))

    # Normalize directional_kl_dots keys to (str, float) for reliable int/float bits matching.
    kl_dots: dict[tuple[str, float], float] | None = None
    if directional_kl_dots is not None:
        kl_dots = {(k, float(b)): float(v) for (k, b), v in directional_kl_dots.items()}

    orig_cand: dict[str, ExpertCandidate] = {}
    cur_cand: dict[str, ExpertCandidate] = {}
    raw_fisher: dict[str, float] = {}
    group_map: dict[str, ExpertGroup] = {}
    vetoed: set[str] = set()

    for group in groups:
        if group.key in group_map:
            raise ValueError(f"Duplicate ExpertGroup key: {group.key!r}")
        if group.key not in current_bits:
            raise ValueError(f"Missing current_bits entry for expert {group.key!r}")
        if group.key not in fisher_scores:
            raise ValueError(f"Missing fisher_scores entry for expert {group.key!r}")
        f_val = float(fisher_scores[group.key])
        if not math.isfinite(f_val) or f_val < 0.0:
            raise ValueError(
                f"fisher_scores[{group.key!r}] must be finite and non-negative, got {f_val!r}"
            )
        group_map[group.key] = group
        raw_fisher[group.key] = f_val
        c0 = _find_candidate(group.candidates, current_bits[group.key])
        orig_cand[group.key] = c0
        cur_cand[group.key] = c0

    fisher = (
        shrink_fisher_scores(raw_fisher, token_counts, shrink_k=fisher_shrink_k)
        if token_counts is not None
        else raw_fisher
    )

    def eff_dist(key: str, cand: ExpertCandidate) -> float:
        return fisher[key] * float(cand.distortion)

    initial_total_dist = sum(eff_dist(k, c) for k, c in orig_cand.items())
    total_bytes = sum(c.nbytes for c in cur_cand.values())

    # Phase 1: If Stage-1 started over budget (e.g. +0.05 bpw headroom), trim cheapest demotions.
    # Never veto demotions on directional KL because lowering bitrate naturally increases KL.
    while total_bytes > int(budget_bytes):
        best_demote: tuple[float, int, str, ExpertCandidate] | None = None
        for key, group in group_map.items():
            cur = cur_cand[key]
            for cand in group.candidates:
                if cand.nbytes >= cur.nbytes:
                    continue
                freed = cur.nbytes - cand.nbytes
                loss_per_byte = (eff_dist(key, cand) - eff_dist(key, cur)) / float(freed)
                score = (loss_per_byte, -freed, key)
                if best_demote is None or score < best_demote[:3]:
                    best_demote = (loss_per_byte, -freed, key, cand)
        if best_demote is None:
            raise ValueError(
                f"Cannot meet budget_bytes={budget_bytes} (current={total_bytes}) "
                "with feasible demotions"
            )
        _, _, d_key, d_cand = best_demote
        total_bytes -= cur_cand[d_key].nbytes - d_cand.nbytes
        cur_cand[d_key] = d_cand

    # Build promotion max-heap and demotion candidate list from the budget-compliant state.
    demoted_keys: set[str] = {
        k for k in group_map if cur_cand[k].nbytes < orig_cand[k].nbytes
    }
    promoted_keys: set[str] = set()

    promo_heap: list[tuple[float, float, str, ExpertCandidate, ExpertCandidate]] = []

    def push_promotions(key: str) -> None:
        if key in demoted_keys:
            return
        cur = cur_cand[key]
        for cand in group_map[key].candidates:
            if float(cand.bits) <= float(cur.bits) + 1e-9 and cand.nbytes <= cur.nbytes:
                continue
            if cand.nbytes < cur.nbytes:
                continue
            if eff_dist(key, cand) >= eff_dist(key, cur):
                continue
            p_dot = _lookup_kl_dot(kl_dots, key, cand.bits)
            if p_dot is not None and p_dot >= 0.0:
                vetoed.add(key)
                continue
            abs_gain = eff_dist(key, cur) - eff_dist(key, cand)
            delta_b = cand.nbytes - cur.nbytes
            gain_per_byte = math.inf if delta_b == 0 else abs_gain / float(delta_b)
            heapq.heappush(promo_heap, (-gain_per_byte, -abs_gain, key, cur, cand))

    for key in sorted(group_map):
        push_promotions(key)

    while promo_heap:
        neg_gpb, _, p_key, p_from, p_cand = heapq.heappop(promo_heap)
        if cur_cand[p_key] != p_from or p_key in demoted_keys:
            continue
        is_new_promo = p_key not in promoted_keys
        if is_new_promo and len(promoted_keys) >= max_promote_count:
            continue

        p_gain_per_byte = -neg_gpb
        p_delta_bytes = p_cand.nbytes - p_from.nbytes
        p_dist_delta = eff_dist(p_key, p_cand) - eff_dist(p_key, p_from)
        slack = int(budget_bytes) - total_bytes
        needed = p_delta_bytes - slack

        chosen_demotions: list[tuple[str, ExpertCandidate, int, float]] = []
        if needed > 0:
            max_loss_per_byte = p_gain_per_byte / float(promote_hysteresis)
            # Gather eligible demotions sorted by ascending loss-per-byte.
            # Never veto individual funding demotions on standalone d_dot >= 0.0.
            demote_options: list[tuple[float, int, str, ExpertCandidate, int, float]] = []
            for d_key, d_group in group_map.items():
                if d_key == p_key or d_key in promoted_keys:
                    continue
                d_cur = cur_cand[d_key]
                for d_cand in d_group.candidates:
                    if d_cand.nbytes >= d_cur.nbytes:
                        continue
                    freed = d_cur.nbytes - d_cand.nbytes
                    d_dist_delta = eff_dist(d_key, d_cand) - eff_dist(d_key, d_cur)
                    loss_per_byte = max(0.0, d_dist_delta) / float(freed)
                    if loss_per_byte <= max_loss_per_byte + _SLOPE_TOL:
                        demote_options.append(
                            (loss_per_byte, -freed, d_key, d_cand, freed, d_dist_delta)
                        )
            demote_options.sort(key=lambda item: (item[0], item[1], item[2]))

            freed_total = 0
            used_d_keys: set[str] = set()
            for _, _, d_key, d_cand, freed, d_dist_delta in demote_options:
                if d_key in used_d_keys:
                    continue
                used_d_keys.add(d_key)
                chosen_demotions.append((d_key, d_cand, freed, d_dist_delta))
                freed_total += freed
                if freed_total >= needed:
                    break
            if freed_total < needed:
                continue

        p_dot = _lookup_kl_dot(kl_dots, p_key, p_cand.bits)
        if p_dot is not None and chosen_demotions:
            demote_dots = [
                _lookup_kl_dot(kl_dots, d_key, d_cand.bits)
                for d_key, d_cand, _, _ in chosen_demotions
            ]
            if any(d_dot is not None for d_dot in demote_dots):
                net_kl_dot = p_dot + sum(d_dot for d_dot in demote_dots if d_dot is not None)
                if net_kl_dot >= 0.0:
                    vetoed.add(p_key)
                    continue

        net_swap_dist = p_dist_delta + sum(item[3] for item in chosen_demotions)
        if net_swap_dist >= 0.0:
            continue

        # Commit swap.
        cur_cand[p_key] = p_cand
        total_bytes += p_delta_bytes
        if float(p_cand.bits) > float(orig_cand[p_key].bits) + 1e-9:
            promoted_keys.add(p_key)
        for d_key, d_cand, freed, _ in chosen_demotions:
            cur_cand[d_key] = d_cand
            total_bytes -= freed
            if float(d_cand.bits) < float(orig_cand[d_key].bits) - 1e-9:
                demoted_keys.add(d_key)

        push_promotions(p_key)

    new_assignment: dict[str, float] = {}
    promoted: list[str] = []
    demoted: list[str] = []
    unchanged: list[str] = []

    for key in sorted(group_map):
        orig_b = float(orig_cand[key].bits)
        new_b = float(cur_cand[key].bits)
        new_assignment[key] = new_b
        if new_b > orig_b + 1e-9:
            promoted.append(key)
        elif new_b < orig_b - 1e-9:
            demoted.append(key)
        else:
            unchanged.append(key)

    final_total_dist = sum(eff_dist(k, c) for k, c in cur_cand.items())
    return SwapPlan(
        new_assignment=new_assignment,
        promoted=promoted,
        demoted=demoted,
        unchanged=unchanged,
        vetoed_by_kl_guard=sorted(k for k in vetoed if k not in promoted_keys),
        net_distortion_delta=final_total_dist - initial_total_dist,
        total_bytes=total_bytes,
        promote_frac=len(promoted) / float(n_groups),
    )
