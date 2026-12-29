"""Model-agnostic adapter protocol for EXL3 PTQ + QAD pipelines."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import torch
import torch.nn.functional as F
from torch import Tensor


@dataclass(frozen=True)
class ModelArchSummary:
    """Architecture-neutral summary used by teacher cache, MCKP, QAD, and serving."""

    adapter_name: str
    num_hidden_layers: int
    hidden_size: int
    vocab_size: int
    is_moe: bool = False
    num_experts: int = 0
    num_experts_per_tok: int = 0
    stream_multiplier: int = 1
    has_ple: bool = False
    ple_layer_ids: tuple[int, ...] = ()
    has_mtp: bool = False
    output_multiplier: float = 1.0
    final_logit_softcapping: float = 0.0
    eos_token_id: int = 2
    layer_prefix: str = "model.layers."
    embed_key: str = "model.embed_tokens.weight"
    lm_head_key: str = "lm_head.weight"
    fp32_param_suffixes: tuple[str, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class ModelAdapter(Protocol):
    """Thin protocol encapsulating all model-specific behavior across the pipeline."""

    name: str
    aliases: tuple[str, ...]

    def matches_config(self, raw_config: Mapping[str, Any]) -> bool:
        """Return True if *raw_config* (parsed ``config.json``) belongs to this model."""
        ...

    def parse_arch_config(self, raw_config: Mapping[str, Any]) -> Any:
        """Parse *raw_config* into the model's typed architecture dataclass."""
        ...

    def arch_summary(self, arch_cfg: Any) -> ModelArchSummary:
        """Return a normalized ``ModelArchSummary`` for generic pipeline stages."""
        ...

    def resolve_span_token_ids(
        self, tokenizer_dir: str | Path | None = None
    ) -> dict[str, int]:
        """Return special token IDs for assistant/think/eos span masking."""
        ...

    def compute_span_masks(
        self,
        input_ids: Tensor,
        *,
        valid_mask: Tensor | None = None,
        token_ids: Mapping[str, int] | None = None,
    ) -> dict[str, Tensor]:
        """Return ``{'all', 'assistant', 'think', 'answer', 'prompt'}`` boolean masks."""
        ...

    def classify_key(self, key: str) -> str:
        """Classify a checkpoint tensor key into its QAD/PTQ role."""
        ...

    def is_protected_key(self, key: str) -> bool:
        """Return True if *key* must never be mutated or dropped during QAD/export."""
        ...

    def validate_export_invariants(
        self,
        src_keys: Iterable[str],
        dst_keys: Iterable[str],
        updated_keys: Iterable[str],
    ) -> None:
        """Fail closed if protected keys were mutated or omitted."""
        ...

    def dense_requant_suffixes(self) -> tuple[str, ...]:
        """Return module suffixes targeted by Phase-5 post-QAD dense Hessian requant."""
        ...

    def shared_hessian_groups(self) -> tuple[tuple[str, ...], ...]:
        """Return suffix tuples that share identical input activations for Hessian capture."""
        ...

    def mtp_bf16_prefixes(self) -> tuple[str, ...]:
        """Return MTP key prefixes preserved/transplanted in BF16 for serving."""
        ...

    def default_family_lrs(self) -> dict[str, float]:
        """Return default per-parameter-family learning rates for BF16-backbone QAD."""
        ...

    def apply_lm_head_fp32(
        self,
        hidden_states: Tensor,
        lm_head_weight: Tensor,
        *,
        arch_cfg: Any | None = None,
        lm_head_bias: Tensor | None = None,
    ) -> Tensor:
        """Compute exact FP32 logits (with optional output_multiplier / softcap)."""
        ...


def default_apply_lm_head_fp32(
    hidden_states: Tensor,
    lm_head_weight: Tensor,
    *,
    lm_head_bias: Tensor | None = None,
    output_multiplier: float = 1.0,
    final_logit_softcapping: float = 0.0,
) -> Tensor:
    """Shared FP32 lm_head projection with optional output scaling and tanh softcap."""
    with torch.autocast(device_type=hidden_states.device.type, enabled=False):
        h32 = hidden_states.to(dtype=torch.float32)
        w32 = lm_head_weight.to(device=h32.device, dtype=torch.float32)
        b32 = (
            lm_head_bias.to(device=h32.device, dtype=torch.float32)
            if lm_head_bias is not None
            else None
        )
        logits = F.linear(h32, w32, b32)
        if output_multiplier != 1.0:
            logits = logits * float(output_multiplier)
        if final_logit_softcapping > 0.0:
            cap = float(final_logit_softcapping)
            logits = torch.tanh(logits / cap) * cap
    return logits


def load_raw_model_config(model_dir: str | Path) -> dict[str, Any]:
    """Read ``config.json`` from *model_dir* (or load it directly if a JSON path)."""
    p = Path(model_dir)
    cfg_path = p if p.is_file() else (p / "config.json")
    if not cfg_path.is_file():
        raise FileNotFoundError(f"config.json not found at {cfg_path}")
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"expected JSON object in {cfg_path}")
    return data
