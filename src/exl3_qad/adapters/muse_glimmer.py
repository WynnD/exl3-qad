"""Muse Glimmer 1.5 30B dense + attention-highway adapter."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from .base import ModelArchSummary, default_apply_lm_head_fp32

GLIMMER_PRESERVED_PREFIXES: tuple[str, ...] = (
    "model.vision_tower.",
    "model.visual.",
    "model.multi_modal_projector.",
    "mtp.",
)
GLIMMER_FROZEN_SUFFIXES: tuple[str, ...] = (".trellis", ".mul1", ".mcg")
GLIMMER_DENSE_REQUANT_SUFFIXES: tuple[str, ...] = (
    ".self_attn.q_proj",
    ".self_attn.k_proj",
    ".self_attn.v_proj",
    ".self_attn.gate_proj",
    ".self_attn.o_proj",
)
GLIMMER_SPAN_TOKEN_IDS: dict[str, int] = {
    "im_start": 151644,
    "im_end": 151645,
    "eos": 151645,
    "pad": 151643,
    "think_start": 151667,
    "think_end": 151668,
    "assistant": 77091,
    "newline": 198,
}


@dataclass(frozen=True)
class MuseGlimmerArchConfig:
    """Architecture parameters for Muse Glimmer 1.5 30B (dense + sandwich norms + softcap)."""

    hidden_size: int = 5120
    num_hidden_layers: int = 52
    vocab_size: int = 152064
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    intermediate_size: int = 20480
    rms_norm_eps: float = 1e-6
    output_multiplier: float = 1.0
    final_logit_softcapping: float = 30.0
    eos_token_id: int = 151645

    @classmethod
    def from_hf_config(cls, raw: Mapping[str, Any]) -> MuseGlimmerArchConfig:
        tc = raw.get("text_config", raw)
        eos = tc.get("eos_token_id", 151645)
        if isinstance(eos, list):
            eos = int(eos[0])
        return cls(
            hidden_size=int(tc.get("hidden_size", 5120)),
            num_hidden_layers=int(tc.get("num_hidden_layers", 52)),
            vocab_size=int(tc.get("vocab_size", 152064)),
            num_attention_heads=int(tc.get("num_attention_heads", 32)),
            num_key_value_heads=int(tc.get("num_key_value_heads", 8)),
            head_dim=int(tc.get("head_dim", 128)),
            intermediate_size=int(tc.get("intermediate_size", 20480)),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
            output_multiplier=float(tc.get("output_multiplier", 1.0)),
            final_logit_softcapping=float(tc.get("final_logit_softcapping", 30.0)),
            eos_token_id=int(eos),
        )


class MuseGlimmerAdapter:
    """Adapter for Muse Glimmer 1.5 (dense 30B with BF16 attention highway & softcap)."""

    name: str = "muse_glimmer"
    aliases: tuple[str, ...] = ("glimmer", "glimmer15", "muse_glimmer_1_5")

    def matches_config(self, raw_config: Mapping[str, Any]) -> bool:
        tc = raw_config.get("text_config", raw_config)
        model_type = str(raw_config.get("model_type", "")).lower()
        tc_type = str(tc.get("model_type", "")).lower()
        archs = [str(a).lower() for a in raw_config.get("architectures", [])]
        return any(
            "glimmer" in s or "muse_glimmer" in s
            for s in (model_type, tc_type, *archs)
        )

    def parse_arch_config(self, raw_config: Mapping[str, Any]) -> MuseGlimmerArchConfig:
        return MuseGlimmerArchConfig.from_hf_config(raw_config)

    def arch_summary(self, arch_cfg: MuseGlimmerArchConfig) -> ModelArchSummary:
        return ModelArchSummary(
            adapter_name=self.name,
            num_hidden_layers=arch_cfg.num_hidden_layers,
            hidden_size=arch_cfg.hidden_size,
            vocab_size=arch_cfg.vocab_size,
            is_moe=False,
            num_experts=0,
            num_experts_per_tok=0,
            stream_multiplier=1,
            has_ple=False,
            ple_layer_ids=(),
            has_mtp=True,
            output_multiplier=arch_cfg.output_multiplier,
            final_logit_softcapping=arch_cfg.final_logit_softcapping,
            eos_token_id=arch_cfg.eos_token_id,
            layer_prefix="model.language_model.layers.",
            embed_key="model.language_model.embed_tokens.weight",
            lm_head_key="lm_head.weight",
            fp32_param_suffixes=(),
        )

    def resolve_span_token_ids(
        self, tokenizer_dir: str | Path | None = None
    ) -> dict[str, int]:
        out = dict(GLIMMER_SPAN_TOKEN_IDS)
        if tokenizer_dir is None:
            return out
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(tokenizer_dir), trust_remote_code=False)
        for name, text in (
            ("im_start", "<|im_start|>"),
            ("im_end", "<|im_end|>"),
            ("think_start", "<think>"),
            ("think_end", "</think>"),
            ("assistant", "assistant"),
            ("newline", "\n"),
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
        ids = dict(GLIMMER_SPAN_TOKEN_IDS)
        if token_ids:
            ids.update({k: int(v) for k, v in token_ids.items()})
        im_start = ids["im_start"]
        im_end = ids["im_end"]
        asst_tok = ids["assistant"]
        nl_tok = ids["newline"]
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
            row = rows[b]
            in_asst = False
            in_think = False
            i = 0
            while i < seq_len:
                tok = row[i]
                if tok == im_start and i + 1 < seq_len and row[i + 1] == asst_tok:
                    hdr_end = i + 2 if (i + 2 < seq_len and row[i + 2] == nl_tok) else i + 1
                    in_asst = True
                    in_think = False
                    if hdr_end < seq_len:
                        asst[b, hdr_end] = True
                        nxt = row[hdr_end + 1] if hdr_end + 1 < seq_len else -1
                        if nxt == think_start:
                            think[b, hdr_end] = True
                        else:
                            answer[b, hdr_end] = True
                    i = hdr_end + 1
                    continue
                if in_asst:
                    if tok == think_start:
                        in_think = True
                    elif tok == think_end:
                        in_think = False
                    if tok == im_end:
                        in_asst = False
                        in_think = False
                        i += 1
                        continue
                    asst[b, i] = True
                    if in_think:
                        think[b, i] = True
                    else:
                        answer[b, i] = True
                i += 1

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
        if key.startswith(("model.vision_tower.", "model.visual.", "model.multi_modal_projector.")):
            return "preserved_vision"
        if key.startswith("mtp."):
            return "preserved_mtp"
        if ".embed_tokens." in key or key.startswith("embed_tokens.") or key.endswith(
            GLIMMER_FROZEN_SUFFIXES
        ):
            return "preserved_frozen_quant"
        if key.endswith((".suh", ".svh")):
            return "wave1_exl3_scale"
        if ".self_attn." in key:
            return "wave1_dense_bf16"
        return "wave1_carrier"

    def is_protected_key(self, key: str) -> bool:
        return self.classify_key(key).startswith("preserved_")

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
            raise ValueError(f"forbidden mutation of protected Glimmer keys: {mutated[:5]}")
        missing = sorted(k for k in src_set if self.is_protected_key(k) and k not in dst_set)
        if missing:
            raise ValueError(f"protected Glimmer keys missing from export: {missing[:5]}")

    def dense_requant_suffixes(self) -> tuple[str, ...]:
        return GLIMMER_DENSE_REQUANT_SUFFIXES

    def shared_hessian_groups(self) -> tuple[tuple[str, ...], ...]:
        return (
            (
                ".self_attn.q_proj",
                ".self_attn.k_proj",
                ".self_attn.v_proj",
                ".self_attn.gate_proj",
            ),
        )

    def mtp_bf16_prefixes(self) -> tuple[str, ...]:
        return ("mtp.",)

    def default_family_lrs(self) -> dict[str, float]:
        return {
            "mlp_suh": 8e-6,
            "mlp_svh": 2.5e-4,
            "attn_bf16": 5e-6,
            "norms": 3e-6,
        }

    def apply_lm_head_fp32(
        self,
        hidden_states: Tensor,
        lm_head_weight: Tensor,
        *,
        arch_cfg: MuseGlimmerArchConfig | None = None,
        lm_head_bias: Tensor | None = None,
    ) -> Tensor:
        out_mult = arch_cfg.output_multiplier if arch_cfg is not None else 1.0
        softcap = arch_cfg.final_logit_softcapping if arch_cfg is not None else 30.0
        return default_apply_lm_head_fp32(
            hidden_states,
            lm_head_weight,
            lm_head_bias=lm_head_bias,
            output_multiplier=out_mult,
            final_logit_softcapping=softcap,
        )
