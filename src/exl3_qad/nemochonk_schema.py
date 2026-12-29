"""Exact tensor-name and architecture schema for NemoChonk-Nano-95B-A7B-Preview.

The constants and helpers in this module are intentionally dependency-light so
the adapter can be used by offline checkpoint inspection, the 2-Wave QAD
trainer, and export validation without loading model weights.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_HYBRID_LAYER_PATTERN = (
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
)

ROLE_NAMES = (
    "preserved_vision",
    "preserved_mtp",
    "preserved_frozen_quant",
    "wave1_exl3_scale",
    "wave1_carrier",
    "wave2_router_indexer",
)

PRESERVED_VISION_PREFIXES = (
    "model.vision_tower.",
    "model.multi_modal_projector.",
)
PRESERVED_MTP_PREFIX = "mtp."
PRESERVED_FROZEN_SUFFIXES = (".trellis", ".mul1", ".mcg")


@dataclass
class NemoChonkArchConfig:
    """Architecture hyperparameters for NemoChonk-Nano-95B-A7B-Preview."""

    hidden_size: int = 3072
    num_hidden_layers: int = 40
    hybrid_layer_pattern: str = DEFAULT_HYBRID_LAYER_PATTERN
    num_attention_heads: int = 16
    num_key_value_heads: int = 1
    head_dim: int = 256
    intermediate_size: int = 12288
    vocab_size: int = 262144
    moe_num_experts: int = 512
    moe_num_experts_per_tok: int = 10
    moe_expert_hidden_dim: int = 4096
    moe_expert_latent_dim: int = 768
    moe_routed_scale: float = 3.16
    gdp_n_qk_heads: int = 24
    gdp_n_v_heads: int = 24
    gdp_qk_head_dim: int = 128
    gdp_v_head_dim: int = 64
    gdp_conv_kernel_size: int = 4
    gdp_num_householder: int = 3
    dsa_n_heads: int = 4
    dsa_head_dim: int = 128
    dsa_topk: int = 2048
    wide_residual_num_streams: int = 3


def parse_hybrid_layer_pattern(pattern: str) -> list[dict[str, Any]]:
    """Parse a NemoChonk hybrid layer pattern into per-layer specs.

    Mixer tokens are ``M`` (GDP) and ``*`` (sparse MQA).  An optional FFN token
    immediately following a mixer token is ``-`` (dense) or ``E`` (MoE); a
    missing FFN token means the layer is mixer-only.
    """

    if not isinstance(pattern, str):
        raise TypeError("pattern must be a string")
    pattern = pattern.strip()
    if not pattern:
        return []

    layers: list[dict[str, Any]] = []
    i = 0
    n = len(pattern)
    while i < n:
        mixer_char = pattern[i]
        if mixer_char not in ("M", "*"):
            raise ValueError(
                f"unexpected {mixer_char!r} at position {i}; expected 'M' or '*'"
            )
        mixer = "gdp" if mixer_char == "M" else "sparse_mqa"
        i += 1

        ffn: str | None = None
        if i < n and pattern[i] in ("-", "E"):
            ffn = "dense" if pattern[i] == "-" else "moe"
            i += 1

        layers.append({"index": len(layers), "mixer": mixer, "ffn": ffn})

    return layers


def _is_embed_tokens_key(key: str) -> bool:
    return ".embed_tokens." in key or key.startswith("embed_tokens.")


def classify_checkpoint_key(key: str) -> str:
    """Classify one safetensors key into its QAD update/preservation role."""

    if not isinstance(key, str):
        raise TypeError("key must be a string")

    # Vision and MTP are preserved regardless of their tensor suffixes.
    if key.startswith(PRESERVED_VISION_PREFIXES):
        return "preserved_vision"
    if key.startswith(PRESERVED_MTP_PREFIX):
        return "preserved_mtp"

    # Discrete trellis codes, multiplier markers, and quantized embeddings are
    # never updated.
    if key.endswith(PRESERVED_FROZEN_SUFFIXES):
        return "preserved_frozen_quant"
    if _is_embed_tokens_key(key) and key.endswith((".signs", ".trellis", ".weight")):
        return "preserved_frozen_quant"
    if key.endswith(".signs"):
        return "preserved_frozen_quant"

    # Routers and DSA indexers are the only Wave-2 trainable parameters.
    if key.endswith((".ffn.gate.weight", ".ffn.router_biases")):
        return "wave2_router_indexer"
    if ".mixer.indexer_" in key:
        return "wave2_router_indexer"

    # Continuous EXL3 per-channel scale vectors in the text trunk / lm_head.
    if key.endswith((".suh", ".svh")):
        return "wave1_exl3_scale"

    carrier_markers = (
        ".attention_connection.",
        ".ffn_connection.",
        ".shortcut_moe_reader.",
        ".wide_residual_readout.",
        ".mixer.A_log",
        ".mixer.dt_bias",
        ".mixer.conv1d.",
        ".mixer.q_conv1d",
        ".mixer.k_conv1d",
        ".mixer.v_conv1d",
        ".mixer.beta_proj.",
        ".mixer.decay_proj.",
        ".mixer.o_norm",
    )
    if any(marker in key for marker in carrier_markers):
        return "wave1_carrier"

    # BF16/FP32 norms, dense/attn/shared/latent/lm_head weights, and biases.
    if key.endswith((".weight", ".bias")):
        return "wave1_carrier"

    # Unknown text-trunk tensors are conservatively treated as carriers; all
    # preserved/frozen families are matched explicitly above.
    return "wave1_carrier"


def _is_dense_attn_projection_key(key: str) -> bool:
    if key.startswith(PRESERVED_VISION_PREFIXES) or key.startswith(PRESERVED_MTP_PREFIX):
        return False
    if ".mixer.indexer_" in key:
        return False
    markers = (
        ".mixer.q_proj.",
        ".mixer.k_proj.",
        ".mixer.v_proj.",
        ".mixer.o_proj.",
        ".ffn.shared_w1.",
        ".ffn.shared_w2.",
        ".ffn.w1.",
        ".ffn.w2.",
    )
    return any(marker in key for marker in markers)


def inspect_checkpoint_index(index_path: Path) -> dict[str, Any]:
    """Summarize a safetensors index JSON (``model.safetensors.index.json``)."""

    path = Path(index_path)
    if path.is_dir():
        path = path / "model.safetensors.index.json"
    with path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)

    weight_map = payload.get("weight_map") if isinstance(payload, dict) else None
    if weight_map is None and isinstance(payload, dict):
        if all(isinstance(v, str) for v in payload.values()):
            weight_map = payload
        else:
            raise ValueError(f"{path} does not contain a weight_map")
    if not isinstance(weight_map, dict):
        raise TypeError(f"{path} weight_map must be a mapping")

    keys = list(weight_map.keys())
    role_counter: Counter[str] = Counter()
    role_counter.update(classify_checkpoint_key(key) for key in keys)
    role_counts = {role: int(role_counter.get(role, 0)) for role in ROLE_NAMES}

    has_fused_conv1d = any(".mixer.conv1d." in key for key in keys)
    has_split_conv1d = any(
        marker in key
        for key in keys
        for marker in (
            ".mixer.q_conv1d",
            ".mixer.k_conv1d",
            ".mixer.v_conv1d",
        )
    )
    if has_fused_conv1d and has_split_conv1d:
        conv1d_format = "mixed"
    elif has_fused_conv1d:
        conv1d_format = "fused"
    elif has_split_conv1d:
        conv1d_format = "split"
    else:
        conv1d_format = "none"

    has_o_norm_weight = any(key.endswith(".mixer.o_norm.weight") for key in keys)
    has_bare_o_norm = any(key.endswith(".mixer.o_norm") for key in keys)
    if has_o_norm_weight and has_bare_o_norm:
        o_norm_format = "mixed"
    elif has_o_norm_weight:
        o_norm_format = "weight"
    elif has_bare_o_norm:
        o_norm_format = "bare"
    else:
        o_norm_format = "none"

    embed_quantized = any(
        key.endswith((".embed_tokens.trellis", ".embed_tokens.signs")) for key in keys
    )
    embed_bf16 = any(key.endswith(".embed_tokens.weight") for key in keys)
    if embed_quantized and embed_bf16:
        embed_format = "mixed"
    elif embed_quantized:
        embed_format = "quantized"
    elif embed_bf16:
        embed_format = "bf16"
    else:
        embed_format = "none"

    exl3_projection_keys = [
        key
        for key in keys
        if _is_dense_attn_projection_key(key) and key.endswith((".suh", ".svh"))
    ]
    bf16_projection_keys = [
        key
        for key in keys
        if _is_dense_attn_projection_key(key) and key.endswith(".weight")
    ]
    exl3_count = len(exl3_projection_keys)
    bf16_count = len(bf16_projection_keys)
    if exl3_count and bf16_count:
        dense_attn_format = "mixed"
    elif exl3_count:
        dense_attn_format = "exl3"
    elif bf16_count:
        dense_attn_format = "bf16"
    else:
        dense_attn_format = "unknown"

    return {
        "index_path": str(path),
        "total_keys": len(keys),
        "total_tensors": len(keys),
        "role_counts": role_counts,
        "counts": dict(role_counts),
        "roles": dict(role_counts),
        "fused_conv1d": has_fused_conv1d,
        "has_fused_conv1d": has_fused_conv1d,
        "split_conv1d": has_split_conv1d,
        "has_split_conv1d": has_split_conv1d,
        "conv1d_format": conv1d_format,
        "o_norm_weight": has_o_norm_weight,
        "has_o_norm_weight": has_o_norm_weight,
        "o_norm_bare": has_bare_o_norm,
        "has_bare_o_norm": has_bare_o_norm,
        "o_norm_format": o_norm_format,
        "embed_tokens_quantized": embed_quantized,
        "has_quantized_embed_tokens": embed_quantized,
        "embed_tokens_trellis": embed_quantized,
        "embed_tokens_bf16": embed_bf16,
        "has_bf16_embed_tokens": embed_bf16,
        "embed_tokens_weight": embed_bf16,
        "embed_tokens_format": embed_format,
        "dense_attn_exl3": exl3_count > 0,
        "dense_attn_bf16": bf16_count > 0,
        "dense_attn_format": dense_attn_format,
        "dense_attn_quantization": dense_attn_format,
        "backbone_format": dense_attn_format,
        "exl3_scale_key_count": exl3_count,
        "bf16_dense_attn_key_count": bf16_count,
    }
