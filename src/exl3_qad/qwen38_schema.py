"""Architecture schema, key classification, and assistant span masks for Qwen3.8-Flash-Next."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

QWEN38_PRESERVED_PREFIXES: tuple[str, ...] = (
    "model.visual.",
    "mtp.",
)

QWEN38_FROZEN_SUFFIXES: tuple[str, ...] = (
    ".trellis",
    ".mul1",
    ".mcg",
)

QWEN38_FROZEN_EMBED_KEYS: tuple[str, ...] = (
    "model.language_model.embed_tokens.weight",
    "model.language_model.embed_tokens.trellis",
    "model.language_model.embed_tokens.signs",
)

# Canonical Qwen3.8-Flash-Next tokenizer IDs (verified from Qwen/Qwen3.8-Flash-Next)
QWEN38_SPAN_TOKEN_IDS: dict[str, int] = {
    "im_start": 248045,
    "im_end": 248046,
    "eos": 248044,
    "pad": 248044,
    "think_start": 248068,
    "think_end": 248069,
    "assistant": 74455,
    "newline": 198,
}


@dataclass(frozen=True)
class Qwen38ArchConfig:
    """Exact architectural parameters for Qwen/Qwen3.8-Flash-Next (qwen4_exp)."""

    hidden_size: int = 2560
    num_hidden_layers: int = 48
    vocab_size: int = 248320
    num_attention_heads: int = 24
    num_key_value_heads: int = 2
    head_dim: int = 256
    partial_rotary_factor: float = 0.25
    rope_theta: float = 10_000_000.0
    mrope_section: tuple[int, int, int] = (11, 11, 10)
    rms_norm_eps: float = 1e-6
    hc_count: int = 4
    hc_lowrank: int = 320
    full_attention_interval: int = 4
    linear_num_key_heads: int = 16
    linear_key_head_dim: int = 128
    linear_num_value_heads: int = 48
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    output_gate_type: str = "sigmoid"
    indexer_n_heads: int = 4
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 128
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4
    num_experts: int = 512
    num_experts_per_tok: int = 10
    moe_intermediate_size: int = 640
    shared_expert_intermediate_size: int = 640
    norm_topk_prob: bool = True
    ple_layer_ids: tuple[int, ...] = (2,)
    ple_embed_dim: int = 2560
    ple_conv_kernel_size: int = 4
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 20_000_000
    make_ngram_vocab_size_divisible_by: int = 128
    eos_token_id: int = 248044
    layer_types: tuple[str, ...] = tuple(
        "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(48)
    )

    @classmethod
    def from_hf_config(cls, raw: Mapping[str, Any]) -> Qwen38ArchConfig:
        tc = raw.get("text_config", raw)
        eos = tc.get("eos_token_id", 248044)
        if isinstance(eos, list):
            eos = int(eos[0])
        rope_p = tc.get("rope_parameters", {}) or {}
        mrope = tuple(int(x) for x in rope_p.get("mrope_section", [11, 11, 10]))
        lt = tuple(
            str(x)
            for x in tc.get(
                "layer_types",
                [
                    "full_attention" if (i + 1) % 4 == 0 else "linear_attention"
                    for i in range(int(tc.get("num_hidden_layers", 48)))
                ],
            )
        )
        return cls(
            hidden_size=int(tc.get("hidden_size", 2560)),
            num_hidden_layers=int(tc.get("num_hidden_layers", 48)),
            vocab_size=int(tc.get("vocab_size", 248320)),
            num_attention_heads=int(tc.get("num_attention_heads", 24)),
            num_key_value_heads=int(tc.get("num_key_value_heads", 2)),
            head_dim=int(tc.get("head_dim", 256)),
            partial_rotary_factor=float(
                rope_p.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25))
            ),
            rope_theta=float(rope_p.get("rope_theta", tc.get("rope_theta", 10_000_000.0))),
            mrope_section=(mrope[0], mrope[1], mrope[2]),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
            hc_count=int(tc.get("hc_count", 4)),
            hc_lowrank=int(tc.get("hc_lowrank", 320)),
            full_attention_interval=int(tc.get("full_attention_interval", 4)),
            linear_num_key_heads=int(tc.get("linear_num_key_heads", 16)),
            linear_key_head_dim=int(tc.get("linear_key_head_dim", 128)),
            linear_num_value_heads=int(tc.get("linear_num_value_heads", 48)),
            linear_value_head_dim=int(tc.get("linear_value_head_dim", 128)),
            linear_conv_kernel_dim=int(tc.get("linear_conv_kernel_dim", 4)),
            output_gate_type=str(tc.get("output_gate_type", "sigmoid")),
            indexer_n_heads=int(tc.get("indexer_n_heads", 4)),
            indexer_kv_heads=int(tc.get("indexer_kv_heads", 1)),
            indexer_head_dim=int(tc.get("indexer_head_dim", 128)),
            indexer_budget=int(tc.get("indexer_budget", 2048)),
            indexer_compress_ratio=int(tc.get("indexer_compress_ratio", 4)),
            num_experts=int(tc.get("num_experts", 512)),
            num_experts_per_tok=int(tc.get("num_experts_per_tok", 10)),
            moe_intermediate_size=int(tc.get("moe_intermediate_size", 640)),
            shared_expert_intermediate_size=int(tc.get("shared_expert_intermediate_size", 640)),
            norm_topk_prob=bool(tc.get("norm_topk_prob", True)),
            ple_layer_ids=tuple(int(x) for x in tc.get("ple_layer_ids", [2])),
            ple_embed_dim=int(tc.get("ple_embed_dim", 2560)),
            ple_conv_kernel_size=int(tc.get("ple_conv_kernel_size", 4)),
            ngram_size=int(tc.get("ngram_size", 3)),
            heads_per_ngram=int(tc.get("heads_per_ngram", 8)),
            ngram_vocab_size_base=int(tc.get("ngram_vocab_size_base", 20_000_000)),
            make_ngram_vocab_size_divisible_by=int(
                tc.get("make_ngram_vocab_size_divisible_by", 128)
            ),
            eos_token_id=int(eos),
            layer_types=lt,
        )


def classify_qwen38_key(key: str) -> str:
    """Classify any Qwen3.8-Flash-Next EXL3 checkpoint key into its QAD role."""
    if key.startswith("model.visual."):
        return "preserved_vision"
    if key.startswith("mtp."):
        return "preserved_mtp"
    if ".ple.ple_embedding." in key:
        return "preserved_ple_table"
    if key in QWEN38_FROZEN_EMBED_KEYS or key.endswith(QWEN38_FROZEN_SUFFIXES):
        return "preserved_frozen_quant"
    if ".mlp.gate." in key or key.endswith(".mlp.gate.weight") or ".mlp.shared_expert_gate." in key:
        return "wave2_router_indexer"
    if ".self_attn.indexer." in key:
        return "wave2_router_indexer"
    if key.endswith((".suh", ".svh")):
        return "wave1_exl3_scale"
    return "wave1_carrier"


def is_qwen38_protected_key(key: str) -> bool:
    return classify_qwen38_key(key).startswith("preserved_")


def validate_qwen38_invariants(
    src_keys: Iterable[str],
    dst_keys: Iterable[str],
    updated_keys: Iterable[str],
) -> None:
    """Fail closed if any vision, MTP, PLE table, embed, or trellis key is mutated/dropped."""
    src_set = set(src_keys)
    dst_set = set(dst_keys)
    upd_set = set(updated_keys)

    mutated = sorted(k for k in upd_set if is_qwen38_protected_key(k))
    if mutated:
        raise ValueError(f"forbidden mutation of protected Qwen3.8 keys: {mutated[:5]}")

    missing = sorted(k for k in src_set if is_qwen38_protected_key(k) and k not in dst_set)
    if missing:
        raise ValueError(f"protected Qwen3.8 keys missing from export: {missing[:5]}")


def resolve_qwen38_span_token_ids(tokenizer_dir: str | Path | None = None) -> dict[str, int]:
    """Resolve Qwen3.8 special token IDs from tokenizer or return verified defaults."""
    if tokenizer_dir is None:
        return dict(QWEN38_SPAN_TOKEN_IDS)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir), trust_remote_code=False)
    out = dict(QWEN38_SPAN_TOKEN_IDS)
    for name, text in (
        ("im_start", "<|im_start|>"),
        ("im_end", "<|im_end|>"),
        ("eos", "<|endoftext|>"),
        ("think_start", "<think>"),
        ("think_end", "</think>"),
        ("assistant", "assistant"),
        ("newline", "\n"),
    ):
        ids = tok.encode(text, add_special_tokens=False)
        if len(ids) == 1:
            out[name] = int(ids[0])
    out["pad"] = int(tok.pad_token_id) if tok.pad_token_id is not None else out["eos"]
    return out


def compute_qwen38_span_masks(
    input_ids: Tensor,
    valid_mask: Tensor | None = None,
    token_ids: Mapping[str, int] | None = None,
) -> dict[str, Tensor]:
    """Compute next-token span masks for Qwen3.8 ChatML conversations."""
    ids = dict(QWEN38_SPAN_TOKEN_IDS)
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
    if valid_mask is None:
        base_valid = torch.ones((bsz, seq_len), dtype=torch.bool, device=device)
    else:
        base_valid = valid_mask.to(device=device, dtype=torch.bool)

    asst_mask = torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)
    think_mask = torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)
    answer_mask = torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)

    cpu_ids = input_ids.detach().cpu().tolist()
    for b in range(bsz):
        row = cpu_ids[b]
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
                    asst_mask[b, hdr_end] = True
                    next_tok = row[hdr_end + 1] if hdr_end + 1 < seq_len else -1
                    if next_tok == think_start:
                        think_mask[b, hdr_end] = True
                    else:
                        answer_mask[b, hdr_end] = True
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
                asst_mask[b, i] = True
                if in_think:
                    think_mask[b, i] = True
                else:
                    answer_mask[b, i] = True
            i += 1

    asst_mask = asst_mask & base_valid
    think_mask = think_mask & base_valid
    answer_mask = answer_mask & base_valid
    prompt_mask = base_valid & (~asst_mask)
    return {
        "all": base_valid,
        "assistant": asst_mask,
        "think": think_mask,
        "answer": answer_mask,
        "prompt": prompt_mask,
    }
