"""Tests for per-expert convex-hull MCKP solver, MC-Fisher swap, and NemoChonk recipe CLI."""

from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from exl3_qad.mckp_solver import (
    ExpertCandidate,
    ExpertGroup,
    budget_bytes_for_target_bpw,
    compute_directional_kl_dot,
    compute_mc_fisher_step,
    plan_mc_fisher_swap,
    shrink_expert_distortions,
    shrink_expert_hessians,
    shrink_fisher_scores,
    solve_mckp_convex_hull,
)
from exl3_qad.recipe_builder import validate_recipe_dict

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "solve_nemochonk_mckp_recipe.py"


def _brute_force_mckp(groups: list[ExpertGroup], budget_bytes: int) -> tuple[float, int]:
    best_dist = float("inf")
    best_bytes = -1
    for combo in itertools.product(*(g.candidates for g in groups)):
        b = sum(c.nbytes for c in combo)
        if b <= budget_bytes:
            d = sum(c.distortion for c in combo)
            if d < best_dist - 1e-12 or (abs(d - best_dist) <= 1e-12 and b < best_bytes):
                best_dist = d
                best_bytes = b
    return best_dist, best_bytes


def test_solve_mckp_convex_hull_matches_brute_force() -> None:
    groups = [
        ExpertGroup(
            key="e0",
            candidates=[
                ExpertCandidate(1.0, 100, 10.0),
                ExpertCandidate(1.5, 150, 5.0),
                ExpertCandidate(2.0, 200, 2.5),
                ExpertCandidate(3.0, 300, 0.8),
            ],
        ),
        ExpertGroup(
            key="e1",
            candidates=[
                ExpertCandidate(1.0, 100, 20.0),
                ExpertCandidate(1.5, 150, 9.0),
                ExpertCandidate(2.0, 200, 4.0),
                ExpertCandidate(3.0, 300, 1.0),
            ],
        ),
        ExpertGroup(
            key="e2",
            candidates=[
                ExpertCandidate(1.0, 100, 4.0),
                ExpertCandidate(1.5, 150, 2.2),
                ExpertCandidate(2.0, 200, 1.1),
                ExpertCandidate(3.0, 300, 0.4),
            ],
        ),
        ExpertGroup(
            key="e3",
            candidates=[
                ExpertCandidate(1.0, 100, 12.0),
                ExpertCandidate(1.5, 150, 6.0),
                ExpertCandidate(2.0, 200, 3.0),
                ExpertCandidate(3.0, 300, 1.5),
            ],
        ),
    ]
    # Verify exact equality against brute-force at every true convex-hull breakpoint budget
    # (prefix sums of sorted segment byte deltas: 50,50,50,50,50,50,50,100,50,100,100,100),
    # and strict budget compliance + bounded single-segment integrality gap in between.
    breakpoint_budgets = {400, 450, 500, 550, 600, 650, 700, 750, 850, 900, 1000, 1100, 1200}
    for budget in range(400, 1250, 50):
        res = solve_mckp_convex_hull(groups, budget, headroom_bpw=0.0)
        opt_dist, _ = _brute_force_mckp(groups, budget)
        assert res.total_bytes <= budget
        if budget in breakpoint_budgets:
            assert res.total_distortion == pytest.approx(opt_dist, abs=1e-9)
        else:
            # Non-breakpoint budgets split a 100B hull jump with 50B slack (gap <= 1 segment).
            assert res.total_distortion <= opt_dist + 1.0

    # When all step sizes are uniform (50B), convex-hull greedy is exact for every feasible budget.
    uniform_groups = [
        ExpertGroup(
            key=f"u{i}",
            candidates=[
                ExpertCandidate(1.0, 100, (4.0 + i) * 3.0),
                ExpertCandidate(1.5, 150, (4.0 + i) * 1.4),
                ExpertCandidate(2.0, 200, (4.0 + i) * 0.6),
                ExpertCandidate(2.5, 250, (4.0 + i) * 0.25),
            ],
        )
        for i in range(4)
    ]
    for budget in range(400, 1050, 50):
        res = solve_mckp_convex_hull(uniform_groups, budget, headroom_bpw=0.0)
        opt_dist, _ = _brute_force_mckp(uniform_groups, budget)
        assert res.total_bytes <= budget
        assert res.total_distortion == pytest.approx(opt_dist, abs=1e-9)

    with pytest.raises(ValueError, match="exceeds effective budget"):
        solve_mckp_convex_hull(groups, 399, headroom_bpw=0.0)


def test_solve_mckp_handles_dominated_and_concave_candidates() -> None:
    # Candidate 1.25 (125B, 11.0) is strictly dominated by 1.0 (100B, 10.0).
    # Candidate 1.5 (150B, 9.0) is concave above the hull chord from (100, 10.0) to (200, 2.0):
    #   gain(100->150) = 0.02/B < gain(150->200) = 0.14/B.
    groups = [
        ExpertGroup(
            key="e0",
            candidates=[
                ExpertCandidate(1.0, 100, 10.0),
                ExpertCandidate(1.25, 125, 11.0),
                ExpertCandidate(1.5, 150, 9.0),
                ExpertCandidate(2.0, 200, 2.0),
            ],
        ),
        ExpertGroup(
            key="e1",
            candidates=[
                ExpertCandidate(1.0, 100, 5.0),
                ExpertCandidate(2.0, 200, 1.0),
            ],
        ),
    ]
    # At budget=300, hull skips concave 1.5 and jumps e0 directly to 2.0.
    res_chord = solve_mckp_convex_hull(groups, 300, headroom_bpw=0.0)
    assert res_chord.assignment == {"e0": 2.0, "e1": 1.0}
    assert res_chord.total_bytes == 300
    assert res_chord.total_distortion == pytest.approx(7.0)

    # At budget=260, chord (200B) doesn't fit, so gap-fill picks concave 1.5 (150B) over 1.0.
    res_no_fill = solve_mckp_convex_hull(groups, 260, headroom_bpw=0.0, final_gap_fill=False)
    res_fill = solve_mckp_convex_hull(groups, 260, headroom_bpw=0.0, final_gap_fill=True)
    assert res_no_fill.assignment == {"e0": 1.0, "e1": 1.0}
    assert res_fill.assignment == {"e0": 1.5, "e1": 1.0}
    assert res_fill.total_bytes == 250
    assert res_fill.total_distortion < res_no_fill.total_distortion


def test_solve_mckp_applies_headroom_bpw() -> None:
    # 1024 params per group with 16 bytes fixed scale overhead:
    #   1.0 bpw -> 128 + 16 = 144 B
    #   1.5 bpw -> 192 + 16 = 208 B
    #   2.0 bpw -> 256 + 16 = 272 B
    groups = [
        ExpertGroup(
            key="e0",
            candidates=[
                ExpertCandidate(1.0, 144, 10.0),
                ExpertCandidate(1.5, 208, 4.0),
                ExpertCandidate(2.0, 272, 1.0),
            ],
        ),
        ExpertGroup(
            key="e1",
            candidates=[
                ExpertCandidate(1.0, 144, 9.0),
                ExpertCandidate(1.5, 208, 3.8),
                ExpertCandidate(2.0, 272, 1.2),
            ],
        ),
    ]
    nominal_budget = budget_bytes_for_target_bpw(groups, 1.5)
    assert nominal_budget == 416

    # Explicit total_params=2048 -> +0.25 bpw adds 64 bytes -> 480 B (allows one 2.0 expert).
    res_explicit = solve_mckp_convex_hull(
        groups, nominal_budget, headroom_bpw=0.25, total_params=2048
    )
    assert res_explicit.headroom_bytes == 64
    assert res_explicit.effective_budget_bytes == 480
    assert res_explicit.total_bytes == 480
    assert sorted(res_explicit.assignment.values()) == [1.5, 2.0]

    # Default headroom_bpw=0.05 infers total_params=2048 from (nbytes, bits) slope despite overhead.
    res_default = solve_mckp_convex_hull(groups, nominal_budget)
    assert res_default.headroom_bpw == pytest.approx(0.05)
    assert res_default.headroom_bytes == round(0.05 * 2048 / 8.0)
    assert res_default.effective_budget_bytes == nominal_budget + res_default.headroom_bytes


def test_shrink_expert_distortions_and_hessians() -> None:
    groups = [
        ExpertGroup(
            key="rare_zero",
            token_count=0.0,
            candidates=[
                ExpertCandidate(1.0, 100, 0.01),  # artificially tiny raw distortion
                ExpertCandidate(2.0, 200, 0.005),
            ],
        ),
        ExpertGroup(
            key="hot_a",
            token_count=1_000_000.0,
            candidates=[
                ExpertCandidate(1.0, 100, 10.0),
                ExpertCandidate(2.0, 200, 2.0),
            ],
        ),
        ExpertGroup(
            key="hot_b",
            token_count=1_000_000.0,
            candidates=[
                ExpertCandidate(1.0, 100, 20.0),
                ExpertCandidate(2.0, 200, 4.0),
            ],
        ),
    ]
    shrunk = shrink_expert_distortions(groups, shrink_k=1024.0)
    by_key = {g.key: g for g in shrunk}
    # 0-token rare expert pulls cleanly to exact layer weighted mean (15.0, 3.0).
    assert by_key["rare_zero"].candidates[0].distortion == pytest.approx(15.0)
    assert by_key["rare_zero"].candidates[1].distortion == pytest.approx(3.0)
    # High-token experts stay nearly intact (< 0.1% shift).
    assert by_key["hot_a"].candidates[0].distortion == pytest.approx(10.0, rel=2e-3)
    assert by_key["hot_b"].candidates[0].distortion == pytest.approx(20.0, rel=2e-3)

    # Zero total tokens falls back to unweighted mean without NaN.
    zero_groups = [
        ExpertGroup("a", [ExpertCandidate(1.0, 100, 2.0)], token_count=0.0),
        ExpertGroup("b", [ExpertCandidate(1.0, 100, 6.0)], token_count=0.0),
    ]
    z_shrunk = shrink_expert_distortions(zero_groups, shrink_k=1024.0)
    assert all(g.candidates[0].distortion == pytest.approx(4.0) for g in z_shrunk)

    # Matrix Hessian shrinkage preserves dtype and shape.
    h_dict = {
        "rare": torch.zeros((2, 2), dtype=torch.float32),
        "hot": torch.tensor([[4.0, 0.0], [0.0, 8.0]], dtype=torch.float32),
    }
    h_out = shrink_expert_hessians(h_dict, {"rare": 0.0, "hot": 100_000.0}, shrink_k=1024.0)
    assert h_out["rare"].dtype == torch.float32
    assert torch.allclose(h_out["rare"], h_dict["hot"])
    assert torch.allclose(h_out["hot"], h_dict["hot"], rtol=1e-4)


def _make_pair_groups() -> list[ExpertGroup]:
    def cands() -> list[ExpertCandidate]:
        return [
            ExpertCandidate(1.0, 100, 10.0),
            ExpertCandidate(2.0, 200, 5.0),
        ]

    return [
        ExpertGroup("promo", cands()),
        ExpertGroup("demote", cands()),
        ExpertGroup("stay", cands()),
    ]


def test_shrink_expert_distortions_monotonicity_and_fisher_shrinkage() -> None:
    # Varying bit menus: bit 1.0 only seen on low-distortion expert, bit 2.0 only seen on
    # high-distortion expert. After shrinkage, bit 2.0 raw shrunk value would exceed bit 1.0
    # without cumulative-minimum monotonicity enforcement.
    groups = [
        ExpertGroup(
            key="var_e",
            token_count=0.0,
            candidates=[
                ExpertCandidate(1.0, 100, 1.0),
                ExpertCandidate(1.5, 150, 5.0),
                ExpertCandidate(2.0, 200, 8.0),
            ],
        ),
        ExpertGroup(
            key="lo_only",
            token_count=100_000.0,
            candidates=[ExpertCandidate(1.0, 100, 0.5)],
        ),
        ExpertGroup(
            key="hi_only",
            token_count=100_000.0,
            candidates=[ExpertCandidate(2.0, 200, 20.0)],
        ),
    ]
    shrunk = {g.key: g for g in shrink_expert_distortions(groups, shrink_k=1024.0)}
    var_cands = shrunk["var_e"].candidates
    assert [c.bits for c in var_cands] == [1.0, 1.5, 2.0]
    assert var_cands[0].distortion >= var_cands[1].distortion >= var_cands[2].distortion
    assert var_cands[0].distortion == pytest.approx(0.5)
    assert var_cands[1].distortion == pytest.approx(0.5)
    assert var_cands[2].distortion == pytest.approx(0.5)

    # Fisher shrinkage pulls 0-token unseen expert toward token-weighted mean F_bar.
    raw_fisher = {"unseen": 0.0, "hot_a": 4.0, "hot_b": 12.0}
    counts = {"unseen": 0.0, "hot_a": 100_000.0, "hot_b": 100_000.0}
    shrunk_f = shrink_fisher_scores(raw_fisher, counts, shrink_k=1024.0)
    assert shrunk_f["unseen"] == pytest.approx(8.0)
    assert shrunk_f["hot_a"] == pytest.approx(4.0, rel=2e-2)
    assert shrunk_f["hot_b"] == pytest.approx(12.0, rel=2e-2)

    # plan_mc_fisher_swap shrinks Fisher when token_counts is supplied.
    swap_groups = [
        ExpertGroup("unseen", [ExpertCandidate(1.0, 100, 10.0), ExpertCandidate(2.0, 200, 5.0)]),
        ExpertGroup("hot_low", [ExpertCandidate(1.0, 100, 10.0), ExpertCandidate(2.0, 200, 5.0)]),
        ExpertGroup("hot_mid", [ExpertCandidate(1.0, 100, 10.0), ExpertCandidate(2.0, 200, 5.0)]),
    ]
    # Without shrinkage, unseen has fisher=0.0 so gets demoted first during over-budget trim.
    no_shrink = plan_mc_fisher_swap(
        swap_groups,
        {"unseen": 2.0, "hot_low": 2.0, "hot_mid": 2.0},
        {"unseen": 0.0, "hot_low": 1.0, "hot_mid": 10.0},
        500,
        promote_hysteresis=2.0,
        max_promote_frac=0.0,
    )
    assert no_shrink.demoted == ["unseen"]
    # With shrinkage (k=1024), unseen pulls to ~5.5 so hot_low (~1.05) is demoted instead.
    with_shrink = plan_mc_fisher_swap(
        swap_groups,
        {"unseen": 2.0, "hot_low": 2.0, "hot_mid": 2.0},
        {"unseen": 0.0, "hot_low": 1.0, "hot_mid": 10.0},
        500,
        promote_hysteresis=2.0,
        max_promote_frac=0.0,
        token_counts={"unseen": 0.0, "hot_low": 100_000.0, "hot_mid": 100_000.0},
        fisher_shrink_k=1024.0,
    )
    assert with_shrink.demoted == ["hot_low"]


def test_plan_mc_fisher_swap_hysteresis() -> None:
    groups = _make_pair_groups()
    current = {"promo": 1.0, "demote": 2.0, "stay": 1.0}
    budget = 400

    # 1.5x ratio: rejected at promote_hysteresis=2.0.
    plan_reject = plan_mc_fisher_swap(
        groups,
        current,
        {"promo": 1.5, "demote": 1.0, "stay": 1.0},
        budget,
        promote_hysteresis=2.0,
        max_promote_frac=1.0,
    )
    assert plan_reject.promoted == []
    assert plan_reject.demoted == []
    assert plan_reject.unchanged == ["demote", "promo", "stay"]
    assert plan_reject.new_assignment == current
    assert plan_reject.total_bytes == budget

    # 2.5x ratio: accepted at promote_hysteresis=2.0.
    plan_accept = plan_mc_fisher_swap(
        groups,
        current,
        {"promo": 2.5, "demote": 1.0, "stay": 1.0},
        budget,
        promote_hysteresis=2.0,
        max_promote_frac=1.0,
    )
    assert plan_accept.promoted == ["promo"]
    assert plan_accept.demoted == ["demote"]
    assert plan_accept.unchanged == ["stay"]
    assert plan_accept.new_assignment["stay"] == 1.0
    assert plan_accept.total_bytes == budget
    assert plan_accept.net_distortion_delta == pytest.approx((2.5 * -5.0) + (1.0 * 5.0))


def test_plan_mc_fisher_swap_over_budget_trim_and_oversized_demote_guard() -> None:
    groups = [
        ExpertGroup("p", [ExpertCandidate(1.0, 100, 10.0), ExpertCandidate(2.0, 200, 5.0)]),
        ExpertGroup("big", [ExpertCandidate(1.0, 100, 10.0), ExpertCandidate(2.0, 400, 5.0)]),
    ]
    # p gain = 3.0 * 5 / 100 = 0.15/B; big loss = 1.0 * 5 / 300 = 0.0167/B (ratio 9x!),
    # Wait: p dist delta is -15.0, big dist delta is +5.0 -> net -10.0 (good).
    # Now make big dist delta +20.0 (fisher=4.0, freed=300 -> loss=0.0667/B <= 0.075/B)
    # so ratio passes 2.0x hysteresis (0.15 >= 2 * 0.0667) BUT net dist delta is +5.0 > 0 -> reject!
    plan = plan_mc_fisher_swap(
        groups,
        {"p": 1.0, "big": 2.0},
        {"p": 3.0, "big": 4.0},
        500,
        promote_hysteresis=2.0,
        max_promote_frac=1.0,
    )
    assert plan.promoted == []
    assert plan.demoted == []

    # Over-budget Stage-1 assignment (+100 B above budget) trims lowest loss-per-byte expert
    # even when demotions carry realistic positive directional KL dots (+0.01, +0.05).
    over_groups = [
        ExpertGroup("hot", [ExpertCandidate(1.0, 100, 10.0), ExpertCandidate(2.0, 200, 5.0)]),
        ExpertGroup("cold", [ExpertCandidate(1.0, 100, 10.0), ExpertCandidate(2.0, 200, 5.0)]),
    ]
    trimmed = plan_mc_fisher_swap(
        over_groups,
        {"hot": 2.0, "cold": 2.0},
        {"hot": 10.0, "cold": 0.5},
        300,
        directional_kl_dots={("hot", 1.0): 0.05, ("cold", 1.0): 0.01},
        promote_hysteresis=2.0,
        max_promote_frac=0.08,
    )
    assert trimmed.total_bytes == 300
    assert trimmed.demoted == ["cold"]
    assert trimmed.unchanged == ["hot"]
    assert trimmed.vetoed_by_kl_guard == []


def test_plan_mc_fisher_swap_max_promote_frac() -> None:
    # 25 experts -> max_promote_frac=0.08 allows strictly floor(2.0) == 2 promotions.
    groups: list[ExpertGroup] = []
    current: dict[str, float] = {}
    fisher: dict[str, float] = {}
    for i in range(10):
        key = f"hi_{i}"
        groups.append(
            ExpertGroup(key, [ExpertCandidate(1.0, 100, 10.0), ExpertCandidate(2.0, 200, 5.0)])
        )
        current[key] = 1.0
        fisher[key] = 10.0 + i  # hi_9 and hi_8 are strongest
    for i in range(15):
        key = f"lo_{i}"
        groups.append(
            ExpertGroup(key, [ExpertCandidate(1.0, 100, 10.0), ExpertCandidate(2.0, 200, 5.0)])
        )
        current[key] = 2.0
        fisher[key] = 1.0

    budget = 10 * 100 + 15 * 200
    plan = plan_mc_fisher_swap(
        groups,
        current,
        fisher,
        budget,
        promote_hysteresis=2.0,
        max_promote_frac=0.08,
    )
    assert len(plan.promoted) == 2
    assert plan.promoted == ["hi_8", "hi_9"]
    assert len(plan.demoted) == 2
    assert plan.promote_frac == pytest.approx(0.08)
    assert plan.total_bytes == budget

    plan_zero = plan_mc_fisher_swap(
        groups,
        current,
        fisher,
        budget,
        promote_hysteresis=2.0,
        max_promote_frac=0.0,
    )
    assert plan_zero.promoted == []
    assert plan_zero.demoted == []


def test_plan_mc_fisher_swap_directional_kl_guard() -> None:
    groups = _make_pair_groups()
    current = {"promo": 1.0, "demote": 2.0, "stay": 1.0}
    fisher = {"promo": 5.0, "demote": 1.0, "stay": 1.0}

    # Exact zero dot and positive dot are both vetoed.
    for bad_dot in (0.0, 1e-4):
        plan_vetoed = plan_mc_fisher_swap(
            groups,
            current,
            fisher,
            400,
            directional_kl_dots={("promo", 2.0): bad_dot},
            promote_hysteresis=2.0,
            max_promote_frac=1.0,
        )
        assert plan_vetoed.promoted == []
        assert plan_vetoed.demoted == []
        assert "promo" in plan_vetoed.vetoed_by_kl_guard
        assert plan_vetoed.new_assignment == current

    # Positive standalone demotion dot (+0.005) does NOT veto funding demotion when net
    # swap directional KL is still negative (-0.01 + 0.005 = -0.005 < 0).
    plan_ok = plan_mc_fisher_swap(
        groups,
        current,
        fisher,
        400,
        directional_kl_dots={("promo", 2.0): -0.01, ("demote", 1.0): 0.005},
        promote_hysteresis=2.0,
        max_promote_frac=1.0,
    )
    assert plan_ok.promoted == ["promo"]
    assert plan_ok.demoted == ["demote"]
    assert plan_ok.unchanged == ["stay"]
    assert plan_ok.vetoed_by_kl_guard == []

    # Net swap directional KL >= 0 (-0.01 + 0.05 = +0.04) DOES veto the swap.
    plan_net_veto = plan_mc_fisher_swap(
        groups,
        current,
        fisher,
        400,
        directional_kl_dots={("promo", 2.0): -0.01, ("demote", 1.0): 0.05},
        promote_hysteresis=2.0,
        max_promote_frac=1.0,
    )
    assert plan_net_veto.promoted == []
    assert plan_net_veto.demoted == []
    assert plan_net_veto.vetoed_by_kl_guard == ["promo"]
    assert plan_net_veto.new_assignment == current

    # compute_directional_kl_dot preserves tiny deltas in FP64 that BF16 loses.
    w_old = torch.ones(4, dtype=torch.bfloat16)
    grad_kl = torch.tensor([1.0, -2.0, 0.5, 1.5], dtype=torch.float32)
    w_new = torch.tensor([1.0 + 1e-4, 1.0, 1.0, 1.0], dtype=torch.float64)
    dot = compute_directional_kl_dot(grad_kl, w_old, w_new)
    assert dot == pytest.approx(1e-4, rel=1e-12)
    # Confirm raw BF16 subtraction would collapse this delta to exact zero.
    assert float(((w_new.to(torch.bfloat16) - w_old) * grad_kl.to(torch.bfloat16)).sum()) == 0.0


def test_compute_mc_fisher_step_matches_analytical_fisher() -> None:
    torch.manual_seed(0)
    layer = nn.Linear(4, 3, bias=False)
    x = torch.randn(6, 4)
    logits = layer(x)
    teacher_probs = F.softmax(logits.detach(), dim=-1)

    # Exact analytical per-token average Fisher diagonal:
    # (1/N) sum_{n,y} P_T(y|x_n) * (d log P_S(y|x_n) / dW)^2.
    n_tokens, vocab = teacher_probs.shape
    exact_fisher = torch.zeros_like(layer.weight, dtype=torch.float64)
    for n in range(n_tokens):
        log_p = F.log_softmax(layer(x[n : n + 1]), dim=-1)[0]
        for y in range(vocab):
            grad_w = torch.autograd.grad(log_p[y], layer.weight, retain_graph=True)[0]
            exact_fisher += float(teacher_probs[n, y].item()) * grad_w.detach().double().pow(2)
    exact_fisher /= float(n_tokens)

    gen = torch.Generator(device="cpu").manual_seed(12345)
    acc = torch.zeros_like(layer.weight, dtype=torch.float64)
    n_draws = 1500
    for _ in range(n_draws):
        step = compute_mc_fisher_step(
            layer(x),
            teacher_probs,
            {"w": layer.weight},
            generator=gen,
            reduction="mean",
        )
        assert step["w"].dtype == torch.float32
        assert torch.isfinite(step["w"]).all()
        assert (step["w"] >= 0.0).all()
        acc += step["w"].double()

    mc_est = acc / float(n_draws)
    assert mc_est.sum().item() > 0.0
    assert torch.allclose(mc_est, exact_fisher, rtol=0.12, atol=0.05)

    # Check reduction="sum" equals N * reduction="mean" for identical RNG seed.
    g1 = torch.Generator(device="cpu").manual_seed(77)
    g2 = torch.Generator(device="cpu").manual_seed(77)
    f_mean = compute_mc_fisher_step(
        layer(x), teacher_probs, {"w": layer.weight}, generator=g1, reduction="mean"
    )["w"]
    f_sum = compute_mc_fisher_step(
        layer(x), teacher_probs, {"w": layer.weight}, generator=g2, reduction="sum"
    )["w"]
    assert torch.allclose(f_sum, f_mean * float(n_tokens), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("n_tokens", [1, 8, 64])
def test_compute_mc_fisher_step_unbiased_when_ps_neq_pt(n_tokens: int) -> None:
    # Exact analytical single-token Fisher when P_T = [0.9, 0.1] and P_S = softmax([0.5, 0.0]).
    s_logits_1 = torch.tensor([0.5, 0.0], dtype=torch.float32, requires_grad=True)
    p_t_1 = torch.tensor([0.9, 0.1], dtype=torch.float32)

    p_s_1 = F.softmax(s_logits_1.detach(), dim=-1).double()
    p_t_d = p_t_1.double()
    # d log P_S(y) / d logit = e_y - P_S
    g0 = (torch.tensor([1.0, 0.0], dtype=torch.float64) - p_s_1).pow(2)
    g1 = (torch.tensor([0.0, 1.0], dtype=torch.float64) - p_s_1).pow(2)
    exact_fisher = p_t_d[0] * g0 + p_t_d[1] * g1

    gen = torch.Generator(device="cpu").manual_seed(2026 + n_tokens)
    acc = torch.zeros(2, dtype=torch.float64)
    n_draws = 600 if n_tokens == 1 else (200 if n_tokens == 8 else 64)
    p_t = p_t_1.unsqueeze(0).expand(n_tokens, 2)
    for _ in range(n_draws):
        # Broadcast single parameter vector across all N tokens so any cross-token bias
        # would scale linearly as O(N) instead of staying unbiased.
        logits_n = s_logits_1.unsqueeze(0).expand(n_tokens, 2)
        step = compute_mc_fisher_step(
            logits_n,
            p_t,
            {"s": s_logits_1},
            generator=gen,
            reduction="mean",
        )
        acc += step["s"].double()
    mc_est = acc / float(n_draws)
    assert torch.allclose(mc_est, exact_fisher, rtol=0.15, atol=0.05), (
        n_tokens,
        mc_est.tolist(),
        exact_fisher.tolist(),
    )






def _pack_mxfp4_matrix(
    values: torch.Tensor, scales_e: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack float nibbles matching ``modeling_nemochonk.dequantize_mxfp4`` for unit tests."""
    # values: uint8 nibble codes [E, N, K], scales_e: uint8 UE8M0 exponents [E, N, K // 32]
    lo = values[..., 0::2] & 0x0F
    hi = (values[..., 1::2] & 0x0F) << 4
    packed = (lo | hi).to(torch.uint8)
    return packed, scales_e.to(torch.uint8)


def _load_mckp_script_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("solve_mckp_mod_ext", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod






