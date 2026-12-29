"""Unified BF16-backbone DDP QAD configuration, parameter grouping, and clipping."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor


@dataclass(frozen=True)
class BF16BackboneQADConfig:
    """Declarative hyperparameters for BF16-backbone EXL3 QAD training.

    Encodes verified numerical guardrails:
      - Separate learning rates for EXL3 ``suh`` (~1e-5) vs ``svh`` (~2.5e-4)
        because ExLlamaV3 ``regularize()`` produces an ~80x scale ratio.
      - Independent per-family gradient clipping (``max_grad_norm = 0.5``) so
        high-norm scale/dense grads never crush decay gates, routers, or norms.
      - Minimum multi-step warmup (``>= 5`` steps) on both Wave-1 and Wave-2
        router unfreezing.
      - Configurable ``prompt_loss_weight`` with optional per-sequence weight
        normalization so prose replay sequences never lose gradient share.
    """

    total_steps: int = 100
    warmup_steps: int = 8
    wave2_start_step: int = 20
    wave2_warmup_steps: int = 6
    global_batch_tokens: int = 131_072
    micro_batch_size: int = 1
    seq_len: int = 4096
    suh_lr: float = 1e-5
    svh_lr: float = 2.5e-4
    dense_bf16_lr: float = 5e-6
    norms_lr: float = 3e-6
    router_lr: float = 2e-6
    decay_lr: float = 1e-6
    weight_decay: float = 0.0
    max_grad_norm_per_family: float = 0.5
    prompt_loss_weight: float = 1.0
    assistant_loss_weight: float = 1.0
    per_seq_normalize_weights: bool = False
    router_kl_weight: float = 0.02
    router_kl_tau: float = 0.25
    router_kl_stride: int = 8
    freeze_sparse_indexer: bool = True
    use_fp8_optimizer: bool = True
    sparse_row_mask_experts: bool = True
    unchanged_expert_grad_scale: float = 1.0
    extra: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.total_steps <= 0:
            raise ValueError(f"total_steps must be > 0, got {self.total_steps}")
        if self.warmup_steps < 1:
            raise ValueError(f"warmup_steps must be >= 1, got {self.warmup_steps}")
        if self.max_grad_norm_per_family <= 0.0:
            raise ValueError("max_grad_norm_per_family must be > 0")
        if self.prompt_loss_weight < 0.0 or self.assistant_loss_weight < 0.0:
            raise ValueError("token loss weights must be non-negative")


def scale_norm_absorbed_lr(base_lr: float, weight: Tensor, *, ref_rms: float = 0.04) -> float:
    """Scale LR proportionally to ``w_rms`` for norm-absorbed projections."""
    w_rms = float(weight.detach().float().pow(2).mean().sqrt().item())
    return min(float(base_lr), (float(base_lr) / float(ref_rms)) * max(w_rms, 1e-6))


def compute_wave_lr_scale(
    step: int,
    *,
    start_step: int,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.1,
) -> float:
    """Per-wave linear warmup + cosine decay schedule (0.0 before ``start_step``)."""
    if step < start_step:
        return 0.0
    local_step = step - start_step
    local_total = max(1, total_steps - start_step)
    eff_warmup = max(1, min(int(warmup_steps), local_total))
    if local_step < eff_warmup:
        return float(local_step + 1) / float(eff_warmup)
    progress = min(1.0, float(local_step - eff_warmup) / float(max(1, local_total - eff_warmup)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * cosine


def build_split_param_groups(
    named_parameters: Iterable[tuple[str, nn.Parameter]],
    cfg: BF16BackboneQADConfig,
    *,
    adapter_classify_fn: Any | None = None,
) -> list[dict[str, Any]]:
    """Partition trainable parameters into calibrated families with split ``suh``/``svh`` LRs."""
    buckets: dict[str, list[nn.Parameter]] = {
        "exl3_suh": [],
        "exl3_svh": [],
        "dense_bf16": [],
        "norms": [],
        "router": [],
        "decay": [],
    }
    for name, p in named_parameters:
        if not p.requires_grad:
            continue
        if cfg.freeze_sparse_indexer and (".indexer." in name or ".mixer.indexer_" in name):
            p.requires_grad = False
            continue
        if name.endswith(".suh") or name.endswith("_suh"):
            buckets["exl3_suh"].append(p)
        elif name.endswith(".svh") or name.endswith("_svh"):
            buckets["exl3_svh"].append(p)
        elif name.endswith(("A_log", "dt_bias", ".A_log", ".dt_bias")):
            buckets["decay"].append(p)
        elif (
            ".mlp.gate." in name
            or name.endswith(".mlp.gate.weight")
            or ".ffn.gate." in name
            or name.endswith(".ffn.gate.weight")
            or ".ffn.router_biases" in name
            or ".shared_expert_gate." in name
            or (adapter_classify_fn is not None and adapter_classify_fn(name) == "wave2_router_indexer")
        ):
            buckets["router"].append(p)
        elif "norm" in name.lower():
            buckets["norms"].append(p)
        else:
            buckets["dense_bf16"].append(p)

    lr_map = {
        "exl3_suh": cfg.suh_lr,
        "exl3_svh": cfg.svh_lr,
        "dense_bf16": cfg.dense_bf16_lr,
        "norms": cfg.norms_lr,
        "router": cfg.router_lr,
        "decay": cfg.decay_lr,
    }
    groups: list[dict[str, Any]] = []
    for family, params in buckets.items():
        if not params:
            continue
        groups.append(
            {
                "name": family,
                "role": family,
                "params": params,
                "lr": lr_map[family],
                "base_lr": lr_map[family],
                "weight_decay": cfg.weight_decay,
                "sparse_row_mask": bool(
                    cfg.sparse_row_mask_experts and family in ("exl3_suh", "exl3_svh")
                ),
            }
        )
    return groups


def clip_grad_norm_per_family(
    param_groups: Sequence[Mapping[str, Any]],
    *,
    max_norm: float = 0.5,
) -> dict[str, float]:
    """Clip each parameter family independently so no family crushes another."""
    norms: dict[str, float] = {}
    for g in param_groups:
        family = str(g.get("name") or g.get("role") or "default")
        params = [p for p in g["params"] if p.grad is not None]
        if not params:
            norms[family] = 0.0
            continue
        total = torch.nn.utils.clip_grad_norm_(params, max_norm=float(max_norm))
        norms[family] = float(total.item() if isinstance(total, Tensor) else total)
    return norms


def normalize_token_weights_per_sequence(weights: Tensor) -> Tensor:
    """Normalize per-token weights per sequence (``w / mean(w)``) preserving 0-weight rows."""
    w = weights.float()
    if w.ndim < 2:
        mean = w.mean().clamp_min(1e-12)
        return torch.where(w.sum() > 0, w / mean, w)
    row_mean = w.mean(dim=-1, keepdim=True)
    return torch.where(row_mean > 0.0, w / row_mean.clamp_min(1e-12), w)
