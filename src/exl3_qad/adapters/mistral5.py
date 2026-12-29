"""Mistral5 / NemoChonk-Nano-95B-A7B adapter."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from ..nemochonk_schema import (
    DEFAULT_HYBRID_LAYER_PATTERN,
    NemoChonkArchConfig,
    classify_checkpoint_key,
)
from .base import ModelArchSummary, default_apply_lm_head_fp32

MISTRAL5_SPAN_TOKEN_IDS: dict[str, int] = {
    "bos": 1,
    "eos": 2,
    "inst_start": 3,
    "inst_end": 4,
    "think_start": 34,
    "think_end": 35,
    "pad": 0,
}

MISTRAL5_DENSE_REQUANT_SUFFIXES: tuple[str, ...] = (
    ".mixer.q_proj",
    ".mixer.k_proj",
    ".mixer.v_proj",
    ".mixer.o_proj",
    ".mixer.in_proj",
    ".mixer.out_proj",
    ".ffn.w1",
    ".ffn.w2",
    ".ffn.shared_w1",
    ".ffn.shared_w2",
)


class Mistral5Adapter:
    """Adapter for Mistral5 / NemoChonk-Nano-95B-A7B hybrid GDP + Sparse MQA + MoE."""

    name: str = "mistral5"
    aliases: tuple[str, ...] = ("nemochonk", "nemochonk_nano", "mistral5_moe")

    def matches_config(self, raw_config: Mapping[str, Any]) -> bool:
        tc = raw_config.get("text_config", raw_config)
        model_type = str(raw_config.get("model_type", "")).lower()
        tc_type = str(tc.get("model_type", "")).lower()
        archs = [str(a).lower() for a in raw_config.get("architectures", [])]
        if any(
            tok in s
            for s in (model_type, tc_type, *archs)
            for tok in ("nemochonk", "mistral5", "mistral_5", "gdp")
        ):
            return True
        if "hybrid_layer_pattern" in tc and "gdp_n_qk_heads" in tc:
            return True
        if "wide_residual_num_streams" in tc and "moe_expert_latent_dim" in tc:
            return True
        return False

    def parse_arch_config(self, raw_config: Mapping[str, Any]) -> NemoChonkArchConfig:
        tc = raw_config.get("text_config", raw_config)
        return NemoChonkArchConfig(
            hidden_size=int(tc.get("hidden_size", 3072)),
            num_hidden_layers=int(tc.get("num_hidden_layers", 40)),
            hybrid_layer_pattern=str(
                tc.get("hybrid_layer_pattern", DEFAULT_HYBRID_LAYER_PATTERN)
            ),
            num_attention_heads=int(tc.get("num_attention_heads", 16)),
            num_key_value_heads=int(tc.get("num_key_value_heads", 1)),
            head_dim=int(tc.get("head_dim", 256)),
            intermediate_size=int(tc.get("intermediate_size", 12288)),
            vocab_size=int(tc.get("vocab_size", 262144)),
            moe_num_experts=int(tc.get("moe_num_experts", tc.get("num_experts", 512))),
            moe_num_experts_per_tok=int(
                tc.get("moe_num_experts_per_tok", tc.get("num_experts_per_tok", 10))
            ),
            moe_expert_hidden_dim=int(tc.get("moe_expert_hidden_dim", 4096)),
            moe_expert_latent_dim=int(tc.get("moe_expert_latent_dim", 768)),
            moe_routed_scale=float(tc.get("moe_routed_scale", 3.16)),
            gdp_n_qk_heads=int(tc.get("gdp_n_qk_heads", 24)),
            gdp_n_v_heads=int(tc.get("gdp_n_v_heads", 24)),
            gdp_qk_head_dim=int(tc.get("gdp_qk_head_dim", 128)),
            gdp_v_head_dim=int(tc.get("gdp_v_head_dim", 64)),
            gdp_conv_kernel_size=int(tc.get("gdp_conv_kernel_size", 4)),
            gdp_num_householder=int(tc.get("gdp_num_householder", 3)),
            dsa_n_heads=int(tc.get("dsa_n_heads", 4)),
            dsa_head_dim=int(tc.get("dsa_head_dim", 128)),
            dsa_topk=int(tc.get("dsa_topk", 2048)),
            wide_residual_num_streams=int(tc.get("wide_residual_num_streams", 3)),
        )

    def arch_summary(self, arch_cfg: NemoChonkArchConfig) -> ModelArchSummary:
        return ModelArchSummary(
            adapter_name=self.name,
            num_hidden_layers=arch_cfg.num_hidden_layers,
            hidden_size=arch_cfg.hidden_size,
            vocab_size=arch_cfg.vocab_size,
            is_moe=arch_cfg.moe_num_experts > 0,
            num_experts=arch_cfg.moe_num_experts,
            num_experts_per_tok=arch_cfg.moe_num_experts_per_tok,
            stream_multiplier=arch_cfg.wide_residual_num_streams,
            has_ple=False,
            ple_layer_ids=(),
            has_mtp=True,
            output_multiplier=1.0,
            final_logit_softcapping=0.0,
            eos_token_id=2,
            layer_prefix="model.language_model.layers.",
            embed_key="model.language_model.embed_tokens.weight",
            lm_head_key="lm_head.weight",
            fp32_param_suffixes=(".A_log", ".dt_bias"),
            extra={"hybrid_layer_pattern": arch_cfg.hybrid_layer_pattern},
        )

    def resolve_span_token_ids(
        self, tokenizer_dir: str | Path | None = None
    ) -> dict[str, int]:
        out = dict(MISTRAL5_SPAN_TOKEN_IDS)
        if tokenizer_dir is None:
            return out
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(tokenizer_dir), trust_remote_code=False)
        for name, text in (
            ("inst_start", "[INST]"),
            ("inst_end", "[/INST]"),
            ("think_start", "[THINK]"),
            ("think_end", "[/THINK]"),
        ):
            ids = tok.encode(text, add_special_tokens=False)
            if len(ids) == 1:
                out[name] = int(ids[0])
        if tok.eos_token_id is not None:
            out["eos"] = int(tok.eos_token_id)
        if tok.pad_token_id is not None:
            out["pad"] = int(tok.pad_token_id)
        return out

    def compute_span_masks(
        self,
        input_ids: Tensor,
        *,
        valid_mask: Tensor | None = None,
        token_ids: Mapping[str, int] | None = None,
    ) -> dict[str, Tensor]:
        ids = dict(MISTRAL5_SPAN_TOKEN_IDS)
        if token_ids:
            ids.update({k: int(v) for k, v in token_ids.items()})
        inst_end = ids["inst_end"]
        eos_id = ids["eos"]
        think_start = ids["think_start"]
        think_end = ids["think_end"]

        bsz, seq_len = input_ids.shape
        device = input_ids.device
        base_valid = (
            torch.ones((bsz, seq_len), dtype=torch.bool, device=device)
            if valid_mask is None
            else valid_mask.to(device=device, dtype=torch.bool)
        )
        asst = torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)
        think = torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)
        answer = torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)

        rows = input_ids.detach().cpu().tolist()
        for b in range(bsz):
            in_asst = False
            in_think = False
            for i, tok in enumerate(rows[b]):
                if tok == inst_end:
                    in_asst = True
                    in_think = False
                    asst[b, i] = True
                    next_tok = rows[b][i + 1] if i + 1 < seq_len else -1
                    if next_tok == think_start:
                        think[b, i] = True
                    else:
                        answer[b, i] = True
                    continue
                if in_asst:
                    if tok == think_start:
                        in_think = True
                    elif tok == think_end:
                        in_think = False
                    if tok == eos_id:
                        in_asst = False
                        in_think = False
                        continue
                    asst[b, i] = True
                    if in_think:
                        think[b, i] = True
                    else:
                        answer[b, i] = True

        asst = asst & base_valid
        think = think & base_valid
        answer = answer & base_valid
        return {
            "all": base_valid,
            "assistant": asst,
            "think": think,
            "answer": answer,
            "prompt": base_valid & (~asst),
        }

    def classify_key(self, key: str) -> str:
        return classify_checkpoint_key(key)

    def is_protected_key(self, key: str) -> bool:
        return classify_checkpoint_key(key).startswith("preserved_")

    def validate_export_invariants(
        self,
        src_keys: Iterable[str],
        dst_keys: Iterable[str],
        updated_keys: Iterable[str],
    ) -> None:
        src_set = set(src_keys)
        dst_set = set(dst_keys)
        upd_set = set(updated_keys)
        mutated = sorted(k for k in upd_set if self.is_protected_key(k))
        if mutated:
            raise ValueError(f"forbidden mutation of protected Mistral5 keys: {mutated[:5]}")
        missing = sorted(k for k in src_set if self.is_protected_key(k) and k not in dst_set)
        if missing:
            raise ValueError(f"protected Mistral5 keys missing from export: {missing[:5]}")

    def dense_requant_suffixes(self) -> tuple[str, ...]:
        return MISTRAL5_DENSE_REQUANT_SUFFIXES

    def shared_hessian_groups(self) -> tuple[tuple[str, ...], ...]:
        return (
            (".mixer.q_proj", ".mixer.k_proj", ".mixer.v_proj"),
        )

    def mtp_bf16_prefixes(self) -> tuple[str, ...]:
        return ("mtp.",)

    def default_family_lrs(self) -> dict[str, float]:
        return {
            "expert_suh": 1e-5,
            "expert_svh": 2e-4,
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
