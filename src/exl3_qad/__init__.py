"""Unified model-agnostic EXL3 PTQ + Quantization-Aware Distillation (QAD) pipeline."""

from . import adapters, data, eval, mckp, ops, pipeline, qad, serving, teacher
from .checkpoint_io import export_exl3_checkpoint
from .exl3_linear import EXL3ScaleLinear
from .exl3_moe import EXL3ShortcutMoE
from .losses import CompositeQADLoss, build_token_loss_weights, exact_chunked_sparse_kl, exact_fp64_kld
from .pipeline import CampaignConfig, plan_campaign, plan_stage
from .teacher_cache import TeacherTopKCache
from .trainer import EXL3QADTrainer, QADConfig

__all__ = [
    "CampaignConfig",
    "CompositeQADLoss",
    "EXL3QADTrainer",
    "EXL3ScaleLinear",
    "EXL3ShortcutMoE",
    "QADConfig",
    "TeacherTopKCache",
    "adapters",
    "build_token_loss_weights",
    "data",
    "eval",
    "exact_chunked_sparse_kl",
    "exact_fp64_kld",
    "export_exl3_checkpoint",
    "mckp",
    "ops",
    "pipeline",
    "plan_campaign",
    "plan_stage",
    "qad",
    "serving",
    "teacher",
]
