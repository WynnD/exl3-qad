"""Qwen3.8-Flash-Next (qwen4_exp) 125B MoE + GDN + QSA + PLE + MTP adapter."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from torch import Tensor

from ..qwen38_schema import (
    Qwen38ArchConfig,
    classify_qwen38_key,
    compute_qwen38_span_masks,
    is_qwen38_protected_key,
    resolve_qwen38_span_token_ids,
    validate_qwen38_invariants,
)
from .base import ModelArchSummary, default_apply_lm_head_fp32

QWEN38_DENSE_REQUANT_SUFFIXES: tuple[str, ...] = (
    ".linear_attn.in_proj_qkv",
    ".linear_attn.in_proj_z",
    ".linear_attn.out_proj",
    ".self_attn.q_proj",
    ".self_attn.k_proj",
    ".self_attn.v_proj",
    ".self_attn.o_proj",
    ".mlp.shared_expert.gate_proj",
    ".mlp.shared_expert.up_proj",
    ".mlp.shared_expert.down_proj",
)

QWEN38_MTP_BF16_PREFIXES: tuple[str, ...] = (
    "mtp.fc_embedding",
    "mtp.fc_hidden",
    "mtp.layers.0.mlp.shared_expert.down_proj",
    "mtp.layers.0.mlp.shared_expert.gate_proj",
    "mtp.layers.0.mlp.shared_expert.up_proj",
    "mtp.layers.0.self_attn.indexer.index_qk_proj",
    "mtp.layers.0.self_attn.k_proj",
    "mtp.layers.0.self_attn.o_proj",
    "mtp.layers.0.self_attn.q_proj",
    "mtp.layers.0.self_attn.v_proj",
)


class Qwen38Adapter:
    """Adapter for Qwen/Qwen3.8-Flash-Next (qwen4_exp)."""

    name: str = "qwen38"
    aliases: tuple[str, ...] = ("qfn", "qwen3.8", "qwen4_exp", "qwen38_flash_next")

    def matches_config(self, raw_config: Mapping[str, Any]) -> bool:
        tc = raw_config.get("text_config", raw_config)
        model_type = str(raw_config.get("model_type", "")).lower()
        tc_type = str(tc.get("model_type", "")).lower()
        archs = [str(a).lower() for a in raw_config.get("architectures", [])]
        if any(
            tok in s
            for s in (model_type, tc_type, *archs)
            for tok in ("qwen4_exp", "qwen38", "qwen3_8", "qwen3.8")
        ):
            return True
        if "hc_count" in tc and "ple_layer_ids" in tc and "indexer_budget" in tc:
            return True
        return False

    def parse_arch_config(self, raw_config: Mapping[str, Any]) -> Qwen38ArchConfig:
        return Qwen38ArchConfig.from_hf_config(raw_config)

    def arch_summary(self, arch_cfg: Qwen38ArchConfig) -> ModelArchSummary:
        return ModelArchSummary(
            adapter_name=self.name,
            num_hidden_layers=arch_cfg.num_hidden_layers,
            hidden_size=arch_cfg.hidden_size,
            vocab_size=arch_cfg.vocab_size,
            is_moe=arch_cfg.num_experts > 0,
            num_experts=arch_cfg.num_experts,
            num_experts_per_tok=arch_cfg.num_experts_per_tok,
            stream_multiplier=arch_cfg.hc_count,
            has_ple=bool(arch_cfg.ple_layer_ids),
            ple_layer_ids=arch_cfg.ple_layer_ids,
            has_mtp=True,
            output_multiplier=1.0,
            final_logit_softcapping=0.0,
            eos_token_id=arch_cfg.eos_token_id,
            layer_prefix="model.language_model.layers.",
            embed_key="model.language_model.embed_tokens.weight",
            lm_head_key="lm_head.weight",
            fp32_param_suffixes=("linear_attn.A_log", "linear_attn.dt_bias"),
            extra={
                "ple_embed_dim": arch_cfg.ple_embed_dim,
                "ngram_size": arch_cfg.ngram_size,
                "heads_per_ngram": arch_cfg.heads_per_ngram,
            },
        )

    def resolve_span_token_ids(
        self, tokenizer_dir: str | Path | None = None
    ) -> dict[str, int]:
        return resolve_qwen38_span_token_ids(tokenizer_dir)

    def compute_span_masks(
        self,
        input_ids: Tensor,
        *,
        valid_mask: Tensor | None = None,
        token_ids: Mapping[str, int] | None = None,
    ) -> dict[str, Tensor]:
        return compute_qwen38_span_masks(
            input_ids, valid_mask=valid_mask, token_ids=token_ids
        )

    def classify_key(self, key: str) -> str:
        return classify_qwen38_key(key)

    def is_protected_key(self, key: str) -> bool:
        return is_qwen38_protected_key(key)

    def validate_export_invariants(
        self,
        src_keys: Iterable[str],
        dst_keys: Iterable[str],
        updated_keys: Iterable[str],
    ) -> None:
        validate_qwen38_invariants(src_keys, dst_keys, updated_keys)

    def dense_requant_suffixes(self) -> tuple[str, ...]:
        return QWEN38_DENSE_REQUANT_SUFFIXES

    def shared_hessian_groups(self) -> tuple[tuple[str, ...], ...]:
        return (
            (".linear_attn.in_proj_qkv", ".linear_attn.in_proj_z"),
            (".self_attn.q_proj", ".self_attn.k_proj", ".self_attn.v_proj"),
            (".mlp.shared_expert.gate_proj", ".mlp.shared_expert.up_proj"),
        )

    def mtp_bf16_prefixes(self) -> tuple[str, ...]:
        return QWEN38_MTP_BF16_PREFIXES

    def default_family_lrs(self) -> dict[str, float]:
        return {
            "expert_suh": 1e-5,
            "expert_svh": 2.5e-4,
            "dense_bf16": 5e-6,
            "norms": 3e-6,
            "router": 1e-5,
        }

    def apply_lm_head_fp32(
        self,
        hidden_states: Tensor,
        lm_head_weight: Tensor,
        *,
        arch_cfg: Any | None = None,
        lm_head_bias: Tensor | None = None,
    ) -> Tensor:
        del arch_cfg
        return default_apply_lm_head_fp32(
            hidden_states,
            lm_head_weight,
            lm_head_bias=lm_head_bias,
            output_multiplier=1.0,
            final_logit_softcapping=0.0,
        )
