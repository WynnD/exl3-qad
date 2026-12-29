"""Unified QAD subpackage re-exporting core QAD primitives, losses, and FP8 AdamW."""

from ..exl3_linear import EXL3ScaleLinear
from ..exl3_moe import EXL3ShortcutMoE
from ..exl3_ptq_guards import (
    install_exl3_ptq_guards,
    load_dead_neuron_mask_map,
    make_dead_pair_quantize_exl3,
    make_dead_pair_quantize_exl3_batch,
    make_guarded_refit_scales,
    make_guarded_refit_scales_batch,
)
from ..losses import (
    CompositeQADLoss,
    build_token_loss_weights,
    compute_router_margin_kl,
    exact_chunked_sparse_kl,
    exact_fp64_kld,
)
from ..optim_fp8 import Blockwise8BitAdamW
from ..trainer import EXL3QADTrainer, QADConfig
from .config import (
    BF16BackboneQADConfig,
    build_split_param_groups,
    clip_grad_norm_per_family,
    compute_wave_lr_scale,
    normalize_token_weights_per_sequence,
    scale_norm_absorbed_lr,
)

__all__ = [
    "BF16BackboneQADConfig",
    "Blockwise8BitAdamW",
    "CompositeQADLoss",
    "EXL3QADTrainer",
    "EXL3ScaleLinear",
    "EXL3ShortcutMoE",
    "QADConfig",
    "build_split_param_groups",
    "build_token_loss_weights",
    "clip_grad_norm_per_family",
    "compute_router_margin_kl",
    "compute_wave_lr_scale",
    "exact_chunked_sparse_kl",
    "exact_fp64_kld",
    "install_exl3_ptq_guards",
    "load_dead_neuron_mask_map",
    "make_dead_pair_quantize_exl3",
    "make_dead_pair_quantize_exl3_batch",
    "make_guarded_refit_scales",
    "make_guarded_refit_scales_batch",
    "normalize_token_weights_per_sequence",
    "scale_norm_absorbed_lr",
]
