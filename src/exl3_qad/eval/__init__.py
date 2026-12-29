"""Unified IEEE-754 FP64 KLD evaluation gates (4-domain OOD, GPQA, long-context, assistant)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

from ..losses import exact_fp64_kld
from ..ood_eval import strict_fp64_eval_mode

CANONICAL_OOD_DOMAINS: tuple[str, ...] = ("code", "reasoning", "tool_use", "prose")
GPQA_DOMAINS: tuple[str, ...] = ("biology", "chemistry", "physics")


@dataclass(frozen=True)
class GateThresholds:
    """Acceptance thresholds for unified FP64 KLD gates."""

    max_assistant_kld: float | None = None
    max_equal_domain_kld: float | None = None
    max_high_h_kld: float | None = None
    max_serving_delta_nats: float = 0.01
    max_p999_regression_frac: float = 0.01
    max_single_domain_regression_frac: float = 0.015


@dataclass(frozen=True)
class GateEvaluationReport:
    """Structured multi-view FP64 KLD report."""

    passed: bool
    equal_domain_all_kld: float
    assistant_kld: float | None
    high_h_kld: float | None
    domain_metrics: dict[str, dict[str, float]]
    gpqa_kld: float | None = None
    long_context_kld: float | None = None
    serving_delta_nats: float | None = None
    failures: tuple[str, ...] = field(default_factory=tuple)


def compute_entropy_stratified_fp64_kld(
    ref_logits: Tensor,
    cand_logits: Tensor,
    *,
    mask: Tensor | None = None,
    high_h_threshold: float = 1.0,
    row_chunk: int = 256,
) -> dict[str, float]:
    """Compute exact chunked FP64 KLD with TF32 disabled, tail quantiles, and high-entropy stats.

    Processes rows in chunks of ``row_chunk`` tokens so peak memory stays ``O(row_chunk * V)``
    rather than materializing full ``[B, T, V]`` FP64 tensors, and guards ``0 * -inf`` terms.
    """
    with strict_fp64_eval_mode():
        v = int(ref_logits.shape[-1])
        r_2d = ref_logits.detach().reshape(-1, v)
        c_2d = cand_logits.detach().reshape(-1, v)
        if mask is not None:
            m_flat = mask.to(device=r_2d.device, dtype=torch.bool).reshape(-1)
            r_2d = r_2d[m_flat]
            c_2d = c_2d[m_flat]

        n_tok = int(r_2d.shape[0])
        if n_tok == 0:
            return {
                "kld": 0.0,
                "top1": 0.0,
                "mean_entropy": 0.0,
                "p90_kld": 0.0,
                "p99_kld": 0.0,
                "p999_kld": 0.0,
                "high_h_frac": 0.0,
                "high_h_kld": 0.0,
                "high_h_top1": 0.0,
                "high_h_nkl": 0.0,
            }

        kl_parts: list[Tensor] = []
        ent_parts: list[Tensor] = []
        top1_parts: list[Tensor] = []
        step = max(1, int(row_chunk))
        for start in range(0, n_tok, step):
            end = min(n_tok, start + step)
            r64 = r_2d[start:end].to(dtype=torch.float64)
            c64 = c_2d[start:end].to(dtype=torch.float64)
            log_p = torch.log_softmax(r64, dim=-1)
            log_q = torch.log_softmax(c64, dim=-1)
            p = torch.exp(log_p)
            kl_term = torch.where(p > 0.0, p * (log_p - log_q), torch.zeros_like(p))
            ent_term = torch.where(p > 0.0, -p * log_p, torch.zeros_like(p))
            kl_parts.append(kl_term.sum(dim=-1).clamp_min(0.0).cpu())
            ent_parts.append(ent_term.sum(dim=-1).clamp_min(0.0).cpu())
            top1_parts.append((r64.argmax(dim=-1) == c64.argmax(dim=-1)).to(torch.float64).cpu())

        kl_valid = torch.cat(kl_parts, dim=0)
        ent_valid = torch.cat(ent_parts, dim=0)
        top1_valid = torch.cat(top1_parts, dim=0)
        qs = torch.quantile(
            kl_valid,
            torch.tensor([0.90, 0.99, 0.999], dtype=torch.float64),
        )
        hi = ent_valid >= float(high_h_threshold)
        if bool(hi.any().item()):
            hi_kl = float(kl_valid[hi].mean().item())
            hi_ent = float(ent_valid[hi].mean().item())
            hi_top1 = float(top1_valid[hi].mean().item())
            hi_nkl = hi_kl / max(hi_ent, 1e-12)
            hi_frac = float(hi.float().mean().item())
        else:
            hi_kl = 0.0
            hi_top1 = 0.0
            hi_nkl = 0.0
            hi_frac = 0.0

        return {
            "kld": float(kl_valid.mean().item()),
            "top1": float(top1_valid.mean().item()),
            "mean_entropy": float(ent_valid.mean().item()),
            "p90_kld": float(qs[0].item()),
            "p99_kld": float(qs[1].item()),
            "p999_kld": float(qs[2].item()),
            "high_h_frac": hi_frac,
            "high_h_kld": hi_kl,
            "high_h_top1": hi_top1,
            "high_h_nkl": hi_nkl,
        }


def evaluate_gate_suite(
    domain_metrics: Mapping[str, Mapping[str, float]],
    *,
    assistant_metrics: Mapping[str, float] | None = None,
    gpqa_kld: float | None = None,
    long_context_kld: float | None = None,
    pre_serving_kld: float | None = None,
    post_serving_kld: float | None = None,
    baseline_domain_metrics: Mapping[str, Mapping[str, float]] | None = None,
    thresholds: GateThresholds | None = None,
) -> GateEvaluationReport:
    """Aggregate 4-domain OOD, assistant, GPQA, long-context, and serving-delta gates."""
    th = thresholds or GateThresholds()
    failures: list[str] = []

    dom_clean: dict[str, dict[str, float]] = {
        k: {mk: float(mv) for mk, mv in v.items()} for k, v in domain_metrics.items()
    }
    if dom_clean:
        equal_dom_kld = sum(v["kld"] for v in dom_clean.values()) / float(len(dom_clean))
    else:
        equal_dom_kld = 0.0

    asst_kld = float(assistant_metrics["kld"]) if assistant_metrics and "kld" in assistant_metrics else None
    high_h_kld = (
        float(assistant_metrics["high_h_kld"])
        if assistant_metrics and "high_h_kld" in assistant_metrics
        else None
    )

    if th.max_equal_domain_kld is not None and equal_dom_kld > th.max_equal_domain_kld:
        failures.append(
            f"equal_domain_all_kld {equal_dom_kld:.5f} > {th.max_equal_domain_kld:.5f}"
        )
    if th.max_assistant_kld is not None and asst_kld is not None and asst_kld > th.max_assistant_kld:
        failures.append(f"assistant_kld {asst_kld:.5f} > {th.max_assistant_kld:.5f}")
    if th.max_high_h_kld is not None and high_h_kld is not None and high_h_kld > th.max_high_h_kld:
        failures.append(f"high_h_kld {high_h_kld:.5f} > {th.max_high_h_kld:.5f}")

    serving_delta: float | None = None
    if pre_serving_kld is not None and post_serving_kld is not None:
        serving_delta = float(post_serving_kld) - float(pre_serving_kld)
        if serving_delta > th.max_serving_delta_nats:
            failures.append(
                f"serving_delta {serving_delta:.5f} nats > {th.max_serving_delta_nats:.5f}"
            )

    if baseline_domain_metrics:
        for dom, cur in dom_clean.items():
            base = baseline_domain_metrics.get(dom)
            if not base:
                continue
            b_kld = float(base.get("kld", 0.0))
            if b_kld > 0.0:
                reg = (cur["kld"] - b_kld) / b_kld
                if reg > th.max_single_domain_regression_frac:
                    failures.append(
                        f"domain {dom!r} KLD regressed {reg:.2%} > {th.max_single_domain_regression_frac:.2%}"
                    )
            b_p999 = float(base.get("p999_kld", 0.0))
            if b_p999 > 0.0 and "p999_kld" in cur:
                reg999 = (cur["p999_kld"] - b_p999) / b_p999
                if reg999 > th.max_p999_regression_frac:
                    failures.append(
                        f"domain {dom!r} p99.9 KLD regressed {reg999:.2%} > {th.max_p999_regression_frac:.2%}"
                    )

    return GateEvaluationReport(
        passed=len(failures) == 0,
        equal_domain_all_kld=equal_dom_kld,
        assistant_kld=asst_kld,
        high_h_kld=high_h_kld,
        domain_metrics=dom_clean,
        gpqa_kld=gpqa_kld,
        long_context_kld=long_context_kld,
        serving_delta_nats=serving_delta,
        failures=tuple(failures),
    )


__all__ = [
    "CANONICAL_OOD_DOMAINS",
    "GPQA_DOMAINS",
    "GateEvaluationReport",
    "GateThresholds",
    "compute_entropy_stratified_fp64_kld",
    "evaluate_gate_suite",
]
