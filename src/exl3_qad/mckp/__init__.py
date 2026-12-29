"""Unified global convex-hull MCKP per-expert bitrate allocator."""

from .solver import (
    DEFAULT_EXPERT_RATES_3TIER,
    DEFAULT_EXPERT_RATES_4TIER,
    ExpertRate,
    MCKPSolveResult,
    compute_expert_sensitivities,
    compute_weight_frobenius_norms,
    detect_uniform_rate_index,
    emit_exl3_recipe_yaml,
    solve_global_mckp,
    validate_rate_table_convexity,
)

__all__ = [
    "DEFAULT_EXPERT_RATES_3TIER",
    "DEFAULT_EXPERT_RATES_4TIER",
    "ExpertRate",
    "MCKPSolveResult",
    "compute_weight_frobenius_norms",
    "detect_uniform_rate_index",
    "emit_exl3_recipe_yaml",
    "solve_global_mckp",
    "validate_rate_table_convexity",
]
