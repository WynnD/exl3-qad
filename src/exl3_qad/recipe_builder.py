"""Stage-2 asymmetric EXL3 recipe generator and byte-budget calculator.

Target model: ``NemoChonk-Nano-95B-A7B-Preview`` (Mistral 5 Nano / NemoChonk) deployed on
a 24 GiB RTX 3090 (Ampere ``sm_86``).  The generator emits an ExLlamaV3 per-tensor
recipe YAML for the budgeted text-trunk linears and a matching ``convert.py`` command line.

The routed-expert recipe is asymmetric: ``w1`` (up-projection) and ``w2`` (down-projection) may
carry different ``mul1`` bitrates.  NVIDIA's October 2026 GLM-5.3 analysis found the down
projection carries roughly 40% of the 2-bit MoE quantization error, so the presets spend more bits
on ``w2`` than on ``w1``.

Legal recipe bitrates for the ``mul1`` codebook are ``{1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 8, 16}``;
``16`` means unquantized BF16.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

MODEL_NAME = "NemoChonk-Nano-95B-A7B-Preview"
HYBRID_LAYER_PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"

#: Legal ExLlamaV3 recipe bitrates for the mul1 codebook (16 = unquantized BF16).
LEGAL_MUL1_RATES: tuple[int | float, ...] = (1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 8, 16)
LEGAL_MUL1_RATE_SET: frozenset[int | float] = frozenset(LEGAL_MUL1_RATES)
HALF_RATES: tuple[float, ...] = (1.5, 2.5, 3.5)

VRAM_TOTAL_GIB = 24.0
DEFAULT_GPU_TARGET_GIB = 22.0
GIB = float(1024 ** 3)
MIB = float(1024 ** 2)

DEFAULT_PRESET = "gpu_24gb_vram_bf16_backbone"


def normalize_rate(rate: float) -> int | float:
    """Validate a recipe bitrate and return a canonical int/float representation."""
    if isinstance(rate, bool) or not isinstance(rate, (int, float)):
        raise TypeError(f"invalid mul1 bitrate type: {rate!r}")
    value = float(rate)
    if value not in LEGAL_MUL1_RATE_SET:
        raise ValueError(
            f"illegal mul1 bitrate {rate!r}; expected one of {LEGAL_MUL1_RATES}"
        )
    if value.is_integer():
        return int(value)
    return float(value)


@dataclass(frozen=True)
class ModelGeometry:
    """Exact parameter geometry for NemoChonk-Nano-95B-A7B-Preview."""

    model_name: str = MODEL_NAME
    hybrid_layer_pattern: str = HYBRID_LAYER_PATTERN
    hidden_size: int = 3072
    vocab_size: int = 262144
    dense_intermediate_size: int = 12288
    moe_intermediate_size: int = 4096
    moe_num_experts: int = 512
    moe_num_experts_per_tok: int = 10
    moe_latent_dim: int = 768
    moe_num_shared_experts: int = 1
    gdp_num_qk_heads: int = 24
    gdp_num_v_heads: int = 24
    gdp_qk_head_dim: int = 128
    gdp_v_head_dim: int = 64
    gdp_num_householder: int = 3
    gdp_conv_kernel_size: int = 4
    mqa_num_q_heads: int = 16
    mqa_head_dim: int = 256
    mqa_num_kv_heads: int = 1
    dsa_num_heads: int = 4
    dsa_head_dim: int = 128
    mtp_num_layers: int = 1
    mtp_depth: int = 3
    vision_num_layers: int = 30
    vision_hidden_size: int = 2048
    vision_intermediate_size: int = 6144
    vision_num_heads: int = 16
    vision_head_dim: int = 128
    vision_patch_size: int = 14
    vision_spatial_merge: int = 2
    vision_num_channels: int = 3

    @property
    def gdp_q_dim(self) -> int:
        return self.gdp_num_qk_heads * self.gdp_qk_head_dim

    @property
    def gdp_k_dim(self) -> int:
        return self.gdp_q_dim * self.gdp_num_householder

    @property
    def gdp_v_dim(self) -> int:
        return self.gdp_num_v_heads * self.gdp_v_head_dim

    @property
    def gdp_v_householder_dim(self) -> int:
        return self.gdp_v_dim * self.gdp_num_householder

    @property
    def mqa_q_dim(self) -> int:
        return self.mqa_num_q_heads * self.mqa_head_dim

    @property
    def mqa_kv_dim(self) -> int:
        return self.mqa_num_kv_heads * self.mqa_head_dim


NEMOCHONK_NANO_95B = ModelGeometry()


@dataclass(frozen=True)
class PresetSpec:
    name: str
    description: str
    routed_w1_bits: int | float
    routed_w2_bits: int | float
    # None means auto-fit from the fallback ladder to the GPU target.
    backbone_bits: int | float | None = None
    backbone_fallback_bits: tuple[int | float, ...] = (
        16,
        8,
        6,
        5,
        4,
        3.5,
        3,
        2.5,
        2,
        1.5,
        1,
    )
    embed_bits: int = 4
    head_bits: int | float = 4
    mtp_bits: int | float = 2
    vision_bits: int | float = 6
    target_gpu_gib: float | None = DEFAULT_GPU_TARGET_GIB
    vision_cpu_resident: bool = True
    moe_cpu_split: bool = False
    embed_disk_streamed: bool = False
    sparse_kv_sysmem: bool = False
    notes: str = ""


PRESETS: dict[str, PresetSpec] = {
    "gpu_24gb_vram_bf16_backbone": PresetSpec(
        name="gpu_24gb_vram_bf16_backbone",
        description=(
            "Single RTX 3090 24 GiB (sm_86) preset: asymmetric routed experts "
            "(w1=1.5, w2=2.0 bpw), MTP head at 2 bpw, 4-bit embed/head, 6-bit "
            "CPU-resident vision tower. The budget solver starts at BF16 backbone "
            "and steps down until GPU-resident weights + MTP fit under 22.0 GiB "
            "(leaving >=2 GiB for KV/recurrent state)."
        ),
        routed_w1_bits=1.5,
        routed_w2_bits=2.0,
        backbone_bits=None,
        embed_bits=4,
        head_bits=4,
        mtp_bits=2,
        vision_bits=6,
        target_gpu_gib=DEFAULT_GPU_TARGET_GIB,
        vision_cpu_resident=True,
        moe_cpu_split=False,
        notes=(
            "BF16 (and even 6/8-bit quantized) attention/dense/shared/latent linears "
            "exceed 22.0 GiB with the expert budget fixed, so the auto-fit ladder lands "
            "on 4-bit backbone linears. Norms, routers, indexers and convs stay BF16/FP32."
        ),
    ),
    "gpu_24gb_hybrid_split": PresetSpec(
        name="gpu_24gb_hybrid_split",
        description=(
            "Higher-fidelity CPU-expert-split preset for 60 GiB RAM: "
            "asymmetric routed experts (w1=2.0, w2=2.5 bpw), 6-bit quantized backbone, "
            "4-bit embed/head, 2-bit MTP, 6-bit CPU-resident vision tower. "
            "GPU+RAM text trunk + MTP is ~27.9 GiB, intended for ExLlamaV3 "
            "moe_cpu_split into host RAM (GPU VRAM alone exceeds 24 GiB)."
        ),
        routed_w1_bits=2.0,
        routed_w2_bits=2.5,
        backbone_bits=6,
        embed_bits=4,
        head_bits=4,
        mtp_bits=2,
        vision_bits=6,
        target_gpu_gib=None,
        vision_cpu_resident=True,
        moe_cpu_split=True,
        notes=(
            "Requires EXL3_MOE_CPU_SPLIT (or moe_cpu_split in the serving config) "
            "to move a slice of experts to 60 GiB host RAM."
        ),
    ),
    "gpu_24gb_vram_1m_ctx": PresetSpec(
        name="gpu_24gb_vram_1m_ctx",
        description=(
            "Recommended 1M-context single RTX 3090 24 GiB (sm_86) preset: 100% of "
            "text-trunk + MTP weights in GPU VRAM (EXL3_MOE_CPU_SPLIT=0), asymmetric "
            "routed experts (w1=1.5, w2=2.0 bpw), auto-fit backbone, 4-bit embed/head "
            "with the embedding disk-streamed (EXL3_EMBED_STREAM=1), 2-bit MTP, and "
            "6-bit CPU-resident vision tower (EXL3_VISION_PINNED=1). GPU-resident "
            "weights + MTP fit under 21.5 GiB, leaving >=2.5 GiB of the 24 GiB card "
            "for ~1.0 GiB 1M-ctx DSA indexer planes, ~13 MiB GDP state, and scratch. "
            "Requires EXL3_SPARSE_KV_SYSMEM=1 for max_num_tokens=1048576."
        ),
        routed_w1_bits=1.5,
        routed_w2_bits=2.0,
        backbone_bits=None,
        embed_bits=4,
        head_bits=4,
        mtp_bits=2,
        vision_bits=6,
        target_gpu_gib=21.5,
        vision_cpu_resident=True,
        moe_cpu_split=False,
        embed_disk_streamed=True,
        sparse_kv_sysmem=True,
        notes=(
            "GPU-resident weights + MTP land at ~21.48 GiB: the 4-bit embedding is "
            "streamed from host RAM/disk instead of occupying VRAM, and the vision "
            "tower stays in pinned host RAM. The 2.5+ GiB VRAM headroom covers the "
            "1M-context DSA indexer planes (~1.0 GiB), GDP recurrent state (~13 MiB), "
            "and CUDA/activation scratch."
        ),
    ),
}


@dataclass(frozen=True)
class LayerSpec:
    block_idx: int
    mixer: str  # "gdp" | "sparse_mqa"
    ffn: str  # "none" | "dense" | "moe"


def parse_hybrid_layer_pattern(pattern: str = HYBRID_LAYER_PATTERN) -> list[LayerSpec]:
    """Parse the NemoChonk hybrid layer pattern into decoder block specs.

    ``M`` = Gated DeltaProduct mixer, ``*`` = NoPE Sparse MQA + DSA indexer mixer.
    ``-`` = dense clamped-ReLU^2 FFN attached to the preceding mixer, ``E`` = latent
    shortcut MoE FFN attached to the preceding mixer.
    """
    blocks: list[dict[str, Any]] = []
    for sublayer_idx, ch in enumerate(pattern):
        if ch in ("M", "*"):
            blocks.append(
                {
                    "block_idx": len(blocks),
                    "mixer": "gdp" if ch == "M" else "sparse_mqa",
                    "ffn": "none",
                    "ffn_sublayer_idx": None,
                }
            )
        elif ch in ("-", "E"):
            if not blocks:
                raise ValueError(f"FFN {ch!r} at sublayer {sublayer_idx} has no preceding mixer")
            if blocks[-1]["ffn"] != "none":
                raise ValueError(
                    f"Back-to-back FFNs at sublayer {sublayer_idx} in pattern {pattern!r}"
                )
            blocks[-1]["ffn"] = "dense" if ch == "-" else "moe"
            blocks[-1]["ffn_sublayer_idx"] = sublayer_idx
        else:
            raise ValueError(f"Unknown character {ch!r} in hybrid_layer_pattern {pattern!r}")
    return [
        LayerSpec(block_idx=b["block_idx"], mixer=b["mixer"], ffn=b["ffn"]) for b in blocks
    ]


@dataclass(frozen=True)
class TensorEntry:
    key: str
    in_features: int
    out_features: int
    bits: int | float
    group: str
    layer_idx: int | None = None
    expert_idx: int | None = None

    @property
    def numel(self) -> int:
        return self.in_features * self.out_features


def _recipe_linear_dims(
    mixer: str, ffn: str, geom: ModelGeometry
) -> tuple[list[tuple[str, int, int]], list[tuple[str, int, int]]]:
    """Return (mixer linears, ffn linears) as (subkey, in_features, out_features)."""
    hid = geom.hidden_size
    if mixer == "gdp":
        mixer_linears = [
            ("mixer.q_proj", hid, geom.gdp_q_dim),
            ("mixer.k_proj", hid, geom.gdp_k_dim),
            ("mixer.v_proj", hid, geom.gdp_v_householder_dim),
            ("mixer.o_gate_proj", hid, geom.gdp_v_dim),
            ("mixer.o_proj", geom.gdp_v_dim, hid),
        ]
    elif mixer == "sparse_mqa":
        mixer_linears = [
            ("mixer.q_proj", hid, geom.mqa_q_dim),
            ("mixer.k_proj", hid, geom.mqa_kv_dim),
            ("mixer.v_proj", hid, geom.mqa_kv_dim),
            ("mixer.o_proj", geom.mqa_q_dim, hid),
        ]
    else:
        raise ValueError(f"unknown mixer type {mixer!r}")

    if ffn == "dense":
        ffn_linears = [
            ("ffn.w1", hid, geom.dense_intermediate_size),
            ("ffn.w2", geom.dense_intermediate_size, hid),
        ]
    elif ffn == "moe":
        ffn_linears = [
            ("ffn.shared_w1", hid, geom.moe_intermediate_size),
            ("ffn.shared_w2", geom.moe_intermediate_size, hid),
            ("ffn.routed_expert_down_proj", hid, geom.moe_latent_dim),
            ("ffn.routed_expert_up_proj", geom.moe_latent_dim, hid),
        ]
    elif ffn == "none":
        ffn_linears = []
    else:
        raise ValueError(f"unknown ffn type {ffn!r}")
    return mixer_linears, ffn_linears


def _layer_prefix(layer_idx: int) -> str:
    return f"model.language_model.layers.{layer_idx}"


def iter_text_trunk_entries(
    spec: PresetSpec,
    layer_specs: Sequence[LayerSpec],
    backbone_bits: float,
    geom: ModelGeometry = NEMOCHONK_NANO_95B,
) -> list[TensorEntry]:
    """Enumerate every budgeted (recipe-covered) text-trunk linear tensor."""
    entries: list[TensorEntry] = []
    backbone_bits = normalize_rate(backbone_bits)
    w1_bits = normalize_rate(spec.routed_w1_bits)
    w2_bits = normalize_rate(spec.routed_w2_bits)

    for layer in layer_specs:
        prefix = _layer_prefix(layer.block_idx)
        mixer_linears, ffn_linears = _recipe_linear_dims(layer.mixer, layer.ffn, geom)
        for subkey, in_f, out_f in mixer_linears:
            entries.append(
                TensorEntry(
                    key=f"{prefix}.{subkey}",
                    in_features=in_f,
                    out_features=out_f,
                    bits=backbone_bits,
                    group="attention",
                    layer_idx=layer.block_idx,
                )
            )
        for subkey, in_f, out_f in ffn_linears:
            if subkey.startswith("ffn.shared"):
                group = "shared_experts"
            elif subkey.startswith("ffn.routed_expert"):
                group = "latent_proj"
            else:
                group = "dense_ffn"
            entries.append(
                TensorEntry(
                    key=f"{prefix}.{subkey}",
                    in_features=in_f,
                    out_features=out_f,
                    bits=backbone_bits,
                    group=group,
                    layer_idx=layer.block_idx,
                )
            )
        if layer.ffn == "moe":
            in_f = geom.moe_latent_dim
            out_f = geom.moe_intermediate_size
            for expert_idx in range(geom.moe_num_experts):
                entries.append(
                    TensorEntry(
                        key=f"{prefix}.ffn.experts.{expert_idx}.w1",
                        in_features=in_f,
                        out_features=out_f,
                        bits=w1_bits,
                        group="routed_experts_w1",
                        layer_idx=layer.block_idx,
                        expert_idx=expert_idx,
                    )
                )
                entries.append(
                    TensorEntry(
                        key=f"{prefix}.ffn.experts.{expert_idx}.w2",
                        in_features=out_f,
                        out_features=in_f,
                        bits=w2_bits,
                        group="routed_experts_w2",
                        layer_idx=layer.block_idx,
                        expert_idx=expert_idx,
                    )
                )
    return entries


def _quantized_linear_parts(in_f: int, out_f: int, bits: float) -> tuple[int, int]:
    """Return (trellis/payload bytes, suh+svh scale bytes) for one Linear tensor.

    EXL3 stores one int16 trellis tile per 16x16 weight block.  A tile at bitrate ``K`` has
    ``16 * K`` int16 words (``trellis_words``), so payload bytes = ``ceil(in/16) *
    ceil(out/16) * 16 * K * 2``; all NemoChonk dimensions are multiples of 16, reducing this to
    ``numel * K / 8``.  A 4-byte ``mul1`` codebook marker is included in payload bytes.
    Half-integer rates (1.5/2.5/3.5) still give an integer word count.
    """
    bits = normalize_rate(bits)
    if bits >= 16:
        return in_f * out_f * 2, 0
    tiles_x = math.ceil(in_f / 16)
    tiles_y = math.ceil(out_f / 16)
    words_per_tile = round(16 * float(bits))
    payload = tiles_x * tiles_y * words_per_tile * 2 + 4
    scales = (in_f + out_f) * 2  # suh FP16 [in] + svh FP16 [out]
    return payload, scales


def _embedding_bytes(rows: int, dim: int, bits: float) -> int:
    """Exact ExLlamaV3 ``quantize_embedding`` storage size (or BF16 when bits == 16)."""
    bits = normalize_rate(bits)
    if bits >= 16:
        return rows * dim * 2
    if not float(bits).is_integer() or not 1 <= int(bits) <= 8:
        raise ValueError(f"embed_bits must be an integer 1-8 or 16, got {bits!r}")
    k = int(bits)
    group_dim = 256
    groups = math.ceil(dim / group_dim)
    words_per_group = 1 + group_dim * k // 16  # 1 fp16 row scale + 256*K bits
    trellis_bytes = rows * groups * words_per_group * 2
    signs_bytes = groups * group_dim * 2
    return trellis_bytes + signs_bytes


def _text_trunk_nonquant_bytes(
    layer_specs: Sequence[LayerSpec], geom: ModelGeometry
) -> tuple[int, int]:
    """Return (BF16 bytes, FP32 bytes) for non-quantizable text-trunk parameters."""
    hid = geom.hidden_size
    bf16_params = 0
    fp32_params = 0

    # Wide residual connection logits: 3 scalar logits per read/write/retention site,
    # stored as BF16; 40 attention sites + 32 FFN sites + 1 readout.
    bf16_params += len(layer_specs) * 9
    bf16_params += sum(9 for layer in layer_specs if layer.ffn != "none")
    bf16_params += 3

    bf16_params += hid  # model.language_model.norm.weight

    for layer in layer_specs:
        bf16_params += hid  # attention_norm.weight
        if layer.mixer == "gdp":
            gdp_k = geom.gdp_num_qk_heads * geom.gdp_qk_head_dim
            gdp_q = gdp_k
            gdp_v = geom.gdp_v_householder_dim
            # beta_proj (B * 3 heads) and decay_proj (B heads), BF16 (qmap = None)
            bf16_params += hid * (geom.gdp_num_v_heads * geom.gdp_num_householder)
            bf16_params += hid * geom.gdp_num_v_heads
            # fused/split conv1d weights: q, k, v projections x kernel size
            bf16_params += (gdp_q + gdp_k + gdp_v) * geom.gdp_conv_kernel_size
            bf16_params += gdp_v  # o_norm.weight
            bf16_params += geom.gdp_num_v_heads * 2  # A_log + dt_bias
        elif layer.mixer == "sparse_mqa":
            # DSA lightning indexer: wq_b, wk, weights_proj, q_input_norm, k_norm
            idx_dim = geom.dsa_num_heads * geom.dsa_head_dim
            bf16_params += hid * idx_dim  # wq_b
            bf16_params += hid * geom.dsa_head_dim  # wk
            bf16_params += hid * geom.dsa_num_heads  # weights_proj
            bf16_params += hid * 2  # q_input_norm weight+bias
            bf16_params += geom.dsa_head_dim * 2  # k_norm weight+bias
        else:
            raise ValueError(f"unknown mixer type {layer.mixer!r}")

        if layer.ffn == "dense":
            bf16_params += hid  # ffn_norm.weight
        elif layer.ffn == "moe":
            bf16_params += hid  # ffn_norm.weight
            bf16_params += 3  # shortcut_moe_reader.read_logit
            bf16_params += hid  # shortcut_moe_pre_norm.weight
            bf16_params += geom.moe_num_experts * hid  # ffn.gate.weight (BF16)
            bf16_params += geom.moe_latent_dim  # routed_expert_norm.weight
            fp32_params += geom.moe_num_experts  # ffn.router_biases (FP32)
        elif layer.ffn != "none":
            raise ValueError(f"unknown ffn type {layer.ffn!r}")

    return bf16_params * 2, fp32_params * 4


def _mtp_budget_bytes(
    spec: PresetSpec,
    geom: ModelGeometry,
) -> tuple[int, dict[str, int]]:
    """Return (total MTP bytes, component bytes) for the 1-layer MTP MoE head + fc."""
    hid = geom.hidden_size
    mtp_bits = normalize_rate(spec.mtp_bits)
    components: dict[str, int] = {}

    # Quantized MTP linears (qbits_key = "mtp_bits" in ExLlamaV3 NemoChonkMTPModel).
    fc_payload, fc_scales = _quantized_linear_parts(hid * 2, hid, mtp_bits)
    components["mtp_fc"] = fc_payload + fc_scales

    mqa_linears = [
        (hid, geom.mqa_q_dim),
        (hid, geom.mqa_kv_dim),
        (hid, geom.mqa_kv_dim),
        (geom.mqa_q_dim, hid),
    ]
    mtp_mqa = 0
    for in_f, out_f in mqa_linears:
        p, s = _quantized_linear_parts(in_f, out_f, mtp_bits)
        mtp_mqa += p + s
    components["mtp_attention"] = mtp_mqa

    shared = 0
    for in_f, out_f in (
        (hid, geom.moe_intermediate_size),
        (geom.moe_intermediate_size, hid),
    ):
        p, s = _quantized_linear_parts(in_f, out_f, mtp_bits)
        shared += p + s
    components["mtp_shared_expert"] = shared

    latent = 0
    for in_f, out_f in ((hid, geom.moe_latent_dim), (geom.moe_latent_dim, hid)):
        p, s = _quantized_linear_parts(in_f, out_f, mtp_bits)
        latent += p + s
    components["mtp_latent_proj"] = latent

    w1_p, w1_s = _quantized_linear_parts(
        geom.moe_latent_dim, geom.moe_intermediate_size, mtp_bits
    )
    w2_p, w2_s = _quantized_linear_parts(
        geom.moe_intermediate_size, geom.moe_latent_dim, mtp_bits
    )
    components["mtp_routed_experts"] = (
        geom.mtp_num_layers * geom.moe_num_experts * (w1_p + w1_s + w2_p + w2_s)
    )

    # Non-quantizable MTP parameters: norms, router gate + bias, DSA indexer.
    idx_dim = geom.dsa_num_heads * geom.dsa_head_dim
    idx_params = (
        hid * idx_dim
        + hid * geom.dsa_head_dim
        + hid * geom.dsa_num_heads
        + hid * 2
        + geom.dsa_head_dim * 2
    )
    norm_params = (
        5 * hid  # pre_fc_norm_hidden, pre_fc_norm_embedding, norm, attn_norm, ffn_norm
        + hid  # shortcut_moe_pre_norm
        + geom.moe_latent_dim  # routed_expert_norm
    )
    bf16 = (norm_params + idx_params + geom.moe_num_experts * hid) * 2
    fp32 = geom.moe_num_experts * 4  # router_biases
    components["mtp_nonquant"] = bf16 + fp32

    return sum(components.values()), components


def _vision_budget_bytes(spec: PresetSpec, geom: ModelGeometry) -> tuple[int, int]:
    """Return (vision tower bytes, multimodal projector bytes), both CPU-resident."""
    vb = normalize_rate(spec.vision_bits)
    vh = geom.vision_hidden_size

    conv_bytes = vh * geom.vision_num_channels * geom.vision_patch_size ** 2 * 2
    ln_pre_bytes = vh * 2
    vision_layers = 0
    for _ in range(geom.vision_num_layers):
        layer_lin = 0
        for in_f, out_f in (
            (vh, vh),
            (vh, vh),
            (vh, vh),
            (vh, vh),
            (vh, geom.vision_intermediate_size),
            (vh, geom.vision_intermediate_size),
            (geom.vision_intermediate_size, vh),
        ):
            p, s = _quantized_linear_parts(in_f, out_f, vb)
            layer_lin += p + s
        layer_norm = vh * 2 * 2  # attention_norm + ffn_norm, BF16
        vision_layers += layer_lin + layer_norm
    vision_tower = conv_bytes + ln_pre_bytes + vision_layers

    merged_dim = vh * geom.vision_spatial_merge ** 2
    norm_bytes = vh * 2
    patch_merger_bytes = merged_dim * vh * 2  # Linear with qmap=None -> BF16
    w_in_p, w_in_s = _quantized_linear_parts(vh, geom.hidden_size, vb)
    w_out_p, w_out_s = _quantized_linear_parts(geom.hidden_size, geom.hidden_size, vb)
    projector = norm_bytes + patch_merger_bytes + w_in_p + w_in_s + w_out_p + w_out_s
    return vision_tower, projector


@dataclass
class BudgetRow:
    name: str
    bytes: int
    detail: str = ""
    kind: str = "detail"  # detail | subtotal | total | caution

    @property
    def gib(self) -> float:
        return self.bytes / GIB


@dataclass
class BudgetBreakdown:
    preset: str
    rows: list[BudgetRow]
    gpu_text_trunk_bytes: int
    gpu_mtp_bytes: int
    gpu_total_bytes: int
    cpu_vision_bytes: int
    cpu_projector_bytes: int
    cpu_total_bytes: int
    disk_total_bytes: int
    gpu_total_gib: float
    gpu_text_trunk_gib: float
    gpu_mtp_gib: float
    cpu_total_gib: float
    cpu_vision_gib: float
    cpu_projector_gib: float
    disk_total_gib: float
    vram_total_gib: float
    headroom_gib: float
    target_gpu_gib: float | None
    fits_target: bool
    fits_24gb: bool
    routed_experts: int
    routed_expert_projections: int
    routed_expert_avg_bpw: float
    backbone_bits: int | float
    embed_bits: int
    head_bits: int | float
    mtp_bits: int | float
    vision_bits: int | float
    vision_cpu_resident: bool
    moe_cpu_split: bool
    sparse_kv_sysmem: bool
    details: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "preset": self.preset,
            "rows": [
                {"name": r.name, "bytes": r.bytes, "gib": round(r.gib, 6), "detail": r.detail}
                for r in self.rows
            ],
            "gpu_text_trunk_bytes": self.gpu_text_trunk_bytes,
            "gpu_mtp_bytes": self.gpu_mtp_bytes,
            "gpu_total_bytes": self.gpu_total_bytes,
            "gpu_text_trunk_gib": round(self.gpu_text_trunk_gib, 6),
            "gpu_mtp_gib": round(self.gpu_mtp_gib, 6),
            "gpu_total_gib": round(self.gpu_total_gib, 6),
            "gpu_vram_gib": round(self.gpu_total_gib, 6),
            "cpu_vision_bytes": self.cpu_vision_bytes,
            "cpu_projector_bytes": self.cpu_projector_bytes,
            "cpu_total_bytes": self.cpu_total_bytes,
            "cpu_vision_gib": round(self.cpu_vision_gib, 6),
            "cpu_projector_gib": round(self.cpu_projector_gib, 6),
            "cpu_total_gib": round(self.cpu_total_gib, 6),
            "cpu_ram_gib": round(self.cpu_total_gib, 6),
            "disk_total_bytes": self.disk_total_bytes,
            "disk_total_gib": round(self.disk_total_gib, 6),
            "disk_gib": round(self.disk_total_gib, 6),
            "vram_total_gib": self.vram_total_gib,
            "headroom_gib": round(self.headroom_gib, 6),
            "remaining_headroom_gib": round(self.headroom_gib, 6),
            "target_gpu_gib": self.target_gpu_gib,
            "fits_target": self.fits_target,
            "fits_24gb": self.fits_24gb,
            "routed_experts": self.routed_experts,
            "routed_expert_projections": self.routed_expert_projections,
            "routed_expert_avg_bpw": round(self.routed_expert_avg_bpw, 6),
            "backbone_bits": self.backbone_bits,
            "embed_bits": self.embed_bits,
            "head_bits": self.head_bits,
            "mtp_bits": self.mtp_bits,
            "vision_bits": self.vision_bits,
            "vision_cpu_resident": self.vision_cpu_resident,
            "moe_cpu_split": self.moe_cpu_split,
            "sparse_kv_sysmem": self.sparse_kv_sysmem,
            "details": self.details,
        }

    def format_table(self) -> str:
        """Render a clean, aligned byte-budget table."""
        name_w = max([len("Component")] + [len(r.name) for r in self.rows])
        detail_w = max([len("Detail")] + [len(r.detail) for r in self.rows])
        lines = [
            f"{'Component':<{name_w}}  {'Detail':<{detail_w}}  {'GiB':>10}  {'MiB':>12}",
            f"{'-' * name_w}  {'-' * detail_w}  {'-' * 10:>10}  {'-' * 12:>12}",
        ]
        for row in self.rows:
            lines.append(
                f"{row.name:<{name_w}}  {row.detail:<{detail_w}}  "
                f"{row.gib:>10.3f}  {row.bytes / MIB:>12,.1f}"
            )
        lines.append("")
        lines.append(
            f"GPU-resident weights: {self.gpu_total_gib:.3f} GiB "
            f"(VRAM 24.0 GiB, headroom {self.headroom_gib:+.3f} GiB)"
        )
        if self.target_gpu_gib is not None:
            status = "OK" if self.fits_target else "OVER"
            lines.append(
                f"Target GPU budget: <= {self.target_gpu_gib:.1f} GiB -> {status} "
                f"(headroom {self.target_gpu_gib - self.gpu_total_gib:+.3f} GiB)"
            )
        lines.append(
            f"CPU-resident vision/projector: {self.cpu_total_gib:.3f} GiB; "
            f"total disk weights: {self.disk_total_gib:.3f} GiB"
        )
        return "\n".join(lines)


def compute_budget(
    spec: PresetSpec,
    backbone_bits: float,
    geom: ModelGeometry = NEMOCHONK_NANO_95B,
    target_gpu_gib: float | None = None,
) -> BudgetBreakdown:
    """Compute exact byte budget for a preset at a fixed backbone bitrate."""
    layer_specs = parse_hybrid_layer_pattern(geom.hybrid_layer_pattern)
    backbone_bits = normalize_rate(backbone_bits)
    target_gpu_gib = spec.target_gpu_gib if target_gpu_gib is None else float(target_gpu_gib)
    hid = geom.hidden_size

    n_gdp = sum(1 for layer in layer_specs if layer.mixer == "gdp")
    n_mqa = sum(1 for layer in layer_specs if layer.mixer == "sparse_mqa")
    n_dense = sum(1 for layer in layer_specs if layer.ffn == "dense")
    n_moe = sum(1 for layer in layer_specs if layer.ffn == "moe")
    if n_moe != 28:
        raise ValueError(f"expected 28 MoE layers, got {n_moe}")

    def linear_group_bytes(
        dims: Sequence[tuple[int, int]], bits: float, count: int
    ) -> tuple[int, int]:
        payload = 0
        scales = 0
        for in_f, out_f in dims:
            p, s = _quantized_linear_parts(in_f, out_f, bits)
            payload += p * count
            scales += s * count
        return payload, scales

    gdp_dims = [
        (hid, geom.gdp_q_dim),
        (hid, geom.gdp_k_dim),
        (hid, geom.gdp_v_householder_dim),
        (hid, geom.gdp_v_dim),
        (geom.gdp_v_dim, hid),
    ]
    mqa_dims = [
        (hid, geom.mqa_q_dim),
        (hid, geom.mqa_kv_dim),
        (hid, geom.mqa_kv_dim),
        (geom.mqa_q_dim, hid),
    ]
    dense_dims = [
        (hid, geom.dense_intermediate_size),
        (geom.dense_intermediate_size, hid),
    ]
    shared_dims = [
        (hid, geom.moe_intermediate_size),
        (geom.moe_intermediate_size, hid),
    ]
    latent_dims = [(hid, geom.moe_latent_dim), (geom.moe_latent_dim, hid)]

    attn_gdp_payload, attn_gdp_scales = linear_group_bytes(gdp_dims, backbone_bits, n_gdp)
    attn_mqa_payload, attn_mqa_scales = linear_group_bytes(mqa_dims, backbone_bits, n_mqa)
    dense_payload, dense_scales = linear_group_bytes(dense_dims, backbone_bits, n_dense)
    shared_payload, shared_scales = linear_group_bytes(shared_dims, backbone_bits, n_moe)
    latent_payload, latent_scales = linear_group_bytes(latent_dims, backbone_bits, n_moe)

    w1_bits = normalize_rate(spec.routed_w1_bits)
    w2_bits = normalize_rate(spec.routed_w2_bits)
    expert_w1_p, expert_w1_s = _quantized_linear_parts(
        geom.moe_latent_dim, geom.moe_intermediate_size, w1_bits
    )
    expert_w2_p, expert_w2_s = _quantized_linear_parts(
        geom.moe_intermediate_size, geom.moe_latent_dim, w2_bits
    )
    n_routed = n_moe * geom.moe_num_experts
    experts_w1_payload = expert_w1_p * n_routed
    experts_w2_payload = expert_w2_p * n_routed
    experts_scales = (expert_w1_s + expert_w2_s) * n_routed

    # lm_head: Linear in=hidden, out=vocab (suh [hidden], svh [vocab]).
    head_payload, head_scales = _quantized_linear_parts(
        hid, geom.vocab_size, spec.head_bits
    )
    embed_bytes = _embedding_bytes(geom.vocab_size, hid, spec.embed_bits)
    embed_gpu_bytes = 0 if spec.embed_disk_streamed else embed_bytes

    trunk_bf16_bytes, trunk_fp32_bytes = _text_trunk_nonquant_bytes(layer_specs, geom)
    trunk_other_bytes = trunk_bf16_bytes + trunk_fp32_bytes

    # Scale overhead row covers every quantized text-trunk linear (backbone + experts + head).
    # Embedding carries its own per-row fp16 scales inside embed_bytes.
    scale_overhead = (
        attn_gdp_scales
        + attn_mqa_scales
        + dense_scales
        + shared_scales
        + latent_scales
        + experts_scales
        + head_scales
    )

    gpu_text_trunk_bytes = (
        experts_w1_payload
        + experts_w2_payload
        + attn_gdp_payload
        + attn_mqa_payload
        + dense_payload
        + shared_payload
        + latent_payload
        + trunk_other_bytes
        + scale_overhead
        + head_payload
        + embed_gpu_bytes
    )

    gpu_mtp_bytes, mtp_components = _mtp_budget_bytes(spec, geom)
    gpu_total_bytes = gpu_text_trunk_bytes + gpu_mtp_bytes

    vision_bytes, projector_bytes = _vision_budget_bytes(spec, geom)
    if spec.vision_cpu_resident:
        cpu_vision_bytes = vision_bytes
        cpu_projector_bytes = projector_bytes
    else:
        cpu_vision_bytes = 0
        cpu_projector_bytes = 0
    cpu_total_bytes = cpu_vision_bytes + cpu_projector_bytes
    disk_total_bytes = (
        gpu_total_bytes
        + cpu_total_bytes
        + (embed_bytes - embed_gpu_bytes)  # streamed embedding still occupies disk
    )

    rows = [
        BudgetRow(
            "Routed experts w1",
            experts_w1_payload,
            f"{n_routed:,} x {geom.moe_latent_dim}->{geom.moe_intermediate_size}, {w1_bits} bpw",
        ),
        BudgetRow(
            "Routed experts w2",
            experts_w2_payload,
            f"{n_routed:,} x {geom.moe_intermediate_size}->{geom.moe_latent_dim}, {w2_bits} bpw",
        ),
        BudgetRow(
            "Attention mixers",
            attn_gdp_payload + attn_mqa_payload,
            f"{n_gdp} GDP + {n_mqa} Sparse MQA, {backbone_bits} bpw",
        ),
        BudgetRow(
            "Dense FFN",
            dense_payload,
            f"{n_dense} x {hid}x{geom.dense_intermediate_size}, {backbone_bits} bpw",
        ),
        BudgetRow(
            "Shared experts",
            shared_payload,
            f"{n_moe} x {hid}x{geom.moe_intermediate_size}, {backbone_bits} bpw",
        ),
        BudgetRow(
            "Latent projections",
            latent_payload,
            f"{n_moe} x {hid}<->{geom.moe_latent_dim}, {backbone_bits} bpw",
        ),
        BudgetRow(
            "Norms/routers/indexers/convs",
            trunk_other_bytes,
            "BF16/FP32, non-quantizable",
        ),
        BudgetRow(
            "suh/svh FP16 overhead",
            scale_overhead,
            "trunk quantized linears incl. routed experts",
        ),
        BudgetRow(
            "lm_head",
            head_payload,
            f"{hid}->{geom.vocab_size}, {normalize_rate(spec.head_bits)} bpw",
        ),
        BudgetRow(
            "embed_tokens",
            embed_gpu_bytes,
            f"{geom.vocab_size}x{hid}, {spec.embed_bits} bpw"
            + (" (disk-streamed)" if spec.embed_disk_streamed else ""),
        ),
        BudgetRow(
            "GPU-resident text trunk",
            gpu_text_trunk_bytes,
            "subtotal",
            kind="subtotal",
        ),
        BudgetRow(
            "GPU-resident MTP head",
            gpu_mtp_bytes,
            f"1 MoE layer + fc, {normalize_rate(spec.mtp_bits)} bpw + BF16 nonquant",
            kind="subtotal",
        ),
        BudgetRow(
            "TOTAL GPU VRAM weights",
            gpu_total_bytes,
            "text trunk + MTP",
            kind="total",
        ),
        BudgetRow(
            "CPU vision tower",
            cpu_vision_bytes,
            f"Pixtral 30L {geom.vision_hidden_size}h, {normalize_rate(spec.vision_bits)} bpw"
            + (" (CPU RAM)" if spec.vision_cpu_resident else ""),
            kind="total" if cpu_vision_bytes else "detail",
        ),
        BudgetRow(
            "CPU multimodal projector",
            cpu_projector_bytes,
            f"patch merger + w_in/w_out, {normalize_rate(spec.vision_bits)} bpw"
            + (" (CPU RAM)" if spec.vision_cpu_resident else ""),
            kind="total" if cpu_projector_bytes else "detail",
        ),
        BudgetRow(
            "TOTAL CPU RAM vision weights",
            cpu_total_bytes,
            "excluded from GPU VRAM budget",
            kind="total",
        ),
        BudgetRow(
            "TOTAL disk weights",
            disk_total_bytes,
            "GPU-resident + CPU-resident",
            kind="total",
        ),
        BudgetRow(
            "VRAM headroom (24 GiB)",
            int(VRAM_TOTAL_GIB * GIB - gpu_total_bytes),
            f"{VRAM_TOTAL_GIB:.1f} GiB - GPU weights",
            kind="caution",
        ),
    ]

    gpu_total_gib = gpu_total_bytes / GIB
    headroom_gib = VRAM_TOTAL_GIB - gpu_total_gib
    fits_target = True if target_gpu_gib is None else (gpu_total_gib <= target_gpu_gib + 1e-9)
    fits_24gb = gpu_total_gib <= VRAM_TOTAL_GIB + 1e-9

    return BudgetBreakdown(
        preset=spec.name,
        rows=rows,
        gpu_text_trunk_bytes=gpu_text_trunk_bytes,
        gpu_mtp_bytes=gpu_mtp_bytes,
        gpu_total_bytes=gpu_total_bytes,
        cpu_vision_bytes=cpu_vision_bytes,
        cpu_projector_bytes=cpu_projector_bytes,
        cpu_total_bytes=cpu_total_bytes,
        disk_total_bytes=disk_total_bytes,
        gpu_total_gib=gpu_total_gib,
        gpu_text_trunk_gib=gpu_text_trunk_bytes / GIB,
        gpu_mtp_gib=gpu_mtp_bytes / GIB,
        cpu_total_gib=cpu_total_bytes / GIB,
        cpu_vision_gib=cpu_vision_bytes / GIB,
        cpu_projector_gib=cpu_projector_bytes / GIB,
        disk_total_gib=disk_total_bytes / GIB,
        vram_total_gib=VRAM_TOTAL_GIB,
        headroom_gib=headroom_gib,
        target_gpu_gib=target_gpu_gib,
        fits_target=fits_target,
        fits_24gb=fits_24gb,
        routed_experts=n_routed,
        routed_expert_projections=n_routed * 2,
        routed_expert_avg_bpw=(float(w1_bits) + float(w2_bits)) / 2.0,
        backbone_bits=backbone_bits,
        embed_bits=spec.embed_bits,
        head_bits=normalize_rate(spec.head_bits),
        mtp_bits=normalize_rate(spec.mtp_bits),
        vision_bits=normalize_rate(spec.vision_bits),
        vision_cpu_resident=spec.vision_cpu_resident,
        moe_cpu_split=spec.moe_cpu_split,
        sparse_kv_sysmem=spec.sparse_kv_sysmem,
        details={
            "experts_w1_payload_bytes": experts_w1_payload,
            "experts_w2_payload_bytes": experts_w2_payload,
            "experts_scale_bytes": experts_scales,
            "attention_gdp_payload_bytes": attn_gdp_payload,
            "attention_mqa_payload_bytes": attn_mqa_payload,
            "dense_payload_bytes": dense_payload,
            "shared_payload_bytes": shared_payload,
            "latent_payload_bytes": latent_payload,
            "trunk_nonquant_bf16_bytes": trunk_bf16_bytes,
            "trunk_nonquant_fp32_bytes": trunk_fp32_bytes,
            "head_payload_bytes": head_payload,
            "embed_gpu_bytes": embed_gpu_bytes,
            "embed_disk_bytes": embed_bytes,
            "mtp_components": mtp_components,
            "vision_tower_bytes": vision_bytes,
            "projector_bytes": projector_bytes,
        },
    )


def estimate_1m_context_ram_and_vram(
    max_num_tokens: int = 1_048_576,
    geom: ModelGeometry = NEMOCHONK_NANO_95B,
    sparse_kv_sysmem: bool = True,
) -> dict[str, float]:
    """Estimate the ExLlamaV3 v1.7.5 ``Cache`` footprint at 1M+ context.

    The cache allocation comprises three pieces:

    * **Sparse MQA/DSA K/V pool**: 8 Sparse MQA layers plus 1 MTP layer, each with
      ``n_kv_heads=1``, ``head_dim=256``, and FP16 K+V.  That is
      ``9 * max_num_tokens * 1 * 256 * 2 (K+V) * 2 bytes = 9 GiB`` at 1M tokens.
      With ``sparse_kv_sysmem=True`` (``EXL3_SPARSE_KV_SYSMEM=1``) ExLlamaV3
      offloads this pool to pinned host RAM, so it is counted in
      ``sysmem_kv_gib`` instead of VRAM.
    * **Compact DSA indexer planes**: one FP8 key plane per Sparse MQA layer,
      ``max_num_tokens * dsa_head_dim(128) * 1 byte = 128 MiB`` each
      (``8 layers -> 1.0 GiB`` total).  The 4-head x 128-dim indexer query is
      computed per step and is not cached per token.
    * **GDP recurrent state**: 32 GDP layers x ``num_v_heads(24) *
      qk_head_dim(128) * v_head_dim(64)`` FP16 state elements = 12 MiB total.

    The indexer planes and GDP state always stay in VRAM.  ``vram_kv_and_state_gib``
    is the VRAM cache footprint; ``sysmem_kv_gib`` is the pinned host-RAM pool.
    """
    if max_num_tokens <= 0:
        raise ValueError(f"max_num_tokens must be positive, got {max_num_tokens!r}")

    layers = parse_hybrid_layer_pattern(geom.hybrid_layer_pattern)
    n_mqa = sum(1 for layer in layers if layer.mixer == "sparse_mqa")
    n_gdp = sum(1 for layer in layers if layer.mixer == "gdp")

    # Sparse MQA K/V: FP16 K and V, one KV head per Sparse MQA layer plus MTP.
    sparse_kv_layers = n_mqa + geom.mtp_num_layers
    sparse_kv_pool_bytes = (
        sparse_kv_layers
        * max_num_tokens
        * geom.mqa_num_kv_heads
        * geom.mqa_head_dim
        * 2  # K and V
        * 2  # FP16
    )

    # Compact FP8 DSA indexer key plane per Sparse MQA layer.
    indexer_plane_bytes = n_mqa * max_num_tokens * geom.dsa_head_dim * 1

    # GDP recurrent state matrix per GDP layer, FP16.
    gdp_state_bytes = (
        n_gdp
        * geom.gdp_num_v_heads
        * geom.gdp_qk_head_dim
        * geom.gdp_v_head_dim
        * 2
    )

    if sparse_kv_sysmem:
        sysmem_bytes = sparse_kv_pool_bytes
        vram_bytes = indexer_plane_bytes + gdp_state_bytes
    else:
        sysmem_bytes = 0
        vram_bytes = sparse_kv_pool_bytes + indexer_plane_bytes + gdp_state_bytes

    return {
        "vram_kv_and_state_gib": vram_bytes / GIB,
        "sysmem_kv_gib": sysmem_bytes / GIB,
    }


def choose_backbone_bits(
    spec: PresetSpec,
    geom: ModelGeometry = NEMOCHONK_NANO_95B,
    target_gpu_gib: float | None = None,
) -> int | float:
    """Pick the highest legal backbone bitrate that fits the preset's GPU target."""
    if spec.backbone_bits is not None:
        return normalize_rate(spec.backbone_bits)
    target = spec.target_gpu_gib if target_gpu_gib is None else float(target_gpu_gib)
    if target is None:
        return normalize_rate(spec.backbone_fallback_bits[0])
    for candidate in spec.backbone_fallback_bits:
        rate = normalize_rate(candidate)
        # compute_budget uses spec.target_gpu_gib unless overridden; pass explicit target.
        budget = compute_budget(spec, rate, geom=geom, target_gpu_gib=target)
        if budget.gpu_total_gib <= target + 1e-9:
            return rate
    raise ValueError(
        f"no legal backbone bitrate in {spec.backbone_fallback_bits!r} fits "
        f"under {target:.1f} GiB GPU weight budget"
    )


def make_convert_command(
    recipe_path: str | Path,
    spec: PresetSpec,
    preset: str,
    *,
    input_dir: str = "/path/to/models/Mistral5-95B-A7B",
    work_dir: str | None = None,
    output_dir: str | None = None,
    devices: str = "0,1",
) -> str:
    """Build the exact ExLlamaV3 ``convert.py`` command line for a recipe."""
    recipe_str = str(recipe_path)
    if work_dir is None:
        work_dir = f"./exl3_work_{preset}"
    if output_dir is None:
        output_dir = f"./exl3_out_{preset}"
    parts = [
        "python",
        "convert.py",
        "-i",
        input_dir,
        "-w",
        work_dir,
        "-o",
        output_dir,
        "-rcp",
        recipe_str,
        "--devices",
        devices,
        "--codebook",
        "mul1",
        "-mae",
        "0.01",
        "-eb",
        str(spec.embed_bits),
        "-hb",
        str(normalize_rate(spec.head_bits)),
        "-mb",
        str(normalize_rate(spec.mtp_bits)),
        "-vb",
        str(normalize_rate(spec.vision_bits)),
    ]
    return " ".join(parts)


@dataclass
class RecipeResult:
    preset: str
    spec: PresetSpec
    recipe: dict[str, Any]
    yaml_text: str
    tensors: dict[str, int | float]
    budget: BudgetBreakdown
    convert_command: str
    routed_expert_projections: int
    selected_backbone_bits: int | float
    achieved_bpw: float
    recipe_path: Path | None = None

    def write_recipe(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.yaml_text, encoding="utf-8")
        self.recipe_path = path
        return path

    def summary(self) -> str:
        requested = (
            normalize_rate(self.spec.backbone_bits)
            if self.spec.backbone_bits is not None
            else 16
        )
        lines = [
            f"Preset: {self.preset}",
            (
                f"Selected backbone bitrate: {self.selected_backbone_bits} "
                f"(requested {requested})"
            ),
            (
                f"Routed expert bitrates: w1={normalize_rate(self.spec.routed_w1_bits)}, "
                f"w2={normalize_rate(self.spec.routed_w2_bits)} "
                f"(avg {self.budget.routed_expert_avg_bpw:.2f} bpw)"
            ),
            (
                f"Routed experts: {self.budget.routed_experts:,} "
                f"({self.routed_expert_projections:,} expert projections)"
            ),
            (
                f"Recipe tensors: {len(self.tensors):,} "
                f"(achieved text-trunk bpw {self.achieved_bpw:.4f})"
            ),
            "",
            self.budget.format_table(),
            "",
            "convert.py command:",
            self.convert_command,
        ]
        return "\n".join(lines)


def build_recipe(
    preset: str = DEFAULT_PRESET,
    *,
    geom: ModelGeometry = NEMOCHONK_NANO_95B,
    target_gpu_gib: float | None = None,
    backbone_bits: float | None = None,
    embed_bits: int | None = None,
    head_bits: float | None = None,
    mtp_bits: float | None = None,
    vision_bits: float | None = None,
    input_dir: str = "/path/to/models/Mistral5-95B-A7B",
    work_dir: str | None = None,
    output_dir: str | None = None,
    devices: str = "0,1",
    recipe_path_for_command: str | Path | None = None,
) -> RecipeResult:
    """Build the asymmetric ExLlamaV3 recipe, budget breakdown, and convert command."""
    if preset not in PRESETS:
        raise KeyError(f"unknown preset {preset!r}; available: {sorted(PRESETS)}")
    spec = PRESETS[preset]
    if any(v is not None for v in (embed_bits, head_bits, mtp_bits, vision_bits)):
        spec = PresetSpec(
            **{
                **spec.__dict__,
                "embed_bits": spec.embed_bits if embed_bits is None else int(embed_bits),
                "head_bits": spec.head_bits if head_bits is None else head_bits,
                "mtp_bits": spec.mtp_bits if mtp_bits is None else mtp_bits,
                "vision_bits": spec.vision_bits if vision_bits is None else vision_bits,
            }
        )
    if target_gpu_gib is not None:
        spec = PresetSpec(**{**spec.__dict__, "target_gpu_gib": float(target_gpu_gib)})

    if backbone_bits is not None:
        chosen_backbone = normalize_rate(backbone_bits)
    else:
        chosen_backbone = choose_backbone_bits(
            spec, geom=geom, target_gpu_gib=spec.target_gpu_gib
        )

    budget = compute_budget(
        spec, chosen_backbone, geom=geom, target_gpu_gib=spec.target_gpu_gib
    )
    entries = iter_text_trunk_entries(
        spec,
        parse_hybrid_layer_pattern(geom.hybrid_layer_pattern),
        chosen_backbone,
        geom,
    )

    tensors: dict[str, int | float] = {}
    total_numel = 0
    total_bits = 0.0
    for entry in entries:
        rate = normalize_rate(entry.bits)
        tensors[entry.key] = rate
        if float(rate) <= 8:
            total_numel += entry.numel
            total_bits += entry.numel * float(rate)
    achieved_bpw = total_bits / total_numel if total_numel else 0.0
    routed_expert_projections = sum(
        1 for entry in entries if entry.group in ("routed_experts_w1", "routed_experts_w2")
    )
    if routed_expert_projections != budget.routed_expert_projections:
        raise AssertionError("recipe expert projection count disagrees with budget")

    recipe: dict[str, Any] = {
        "model": geom.model_name,
        "preset": spec.name,
        "description": spec.description,
        "target_bpw": round(achieved_bpw, 6),
        "achieved_bpw": round(achieved_bpw, 6),
        "head_bits": normalize_rate(spec.head_bits),
        "embed_bits": spec.embed_bits,
        "mtp_bits": normalize_rate(spec.mtp_bits),
        "vision_bits": normalize_rate(spec.vision_bits),
        "vision_cpu_resident": spec.vision_cpu_resident,
        "moe_cpu_split": spec.moe_cpu_split,
        "embed_disk_streamed": spec.embed_disk_streamed,
        "sparse_kv_sysmem": spec.sparse_kv_sysmem,
        "routed_expert_w1_bits": normalize_rate(spec.routed_w1_bits),
        "routed_expert_w2_bits": normalize_rate(spec.routed_w2_bits),
        "routed_expert_avg_bpw": round(budget.routed_expert_avg_bpw, 6),
        "routed_expert_projections": routed_expert_projections,
        "backbone_bits": chosen_backbone,
        "requested_backbone_bits": (
            normalize_rate(spec.backbone_bits)
            if spec.backbone_bits is not None
            else 16
        ),
        "gpu_vram_gib": round(budget.gpu_total_gib, 6),
        "cpu_ram_gib": round(budget.cpu_total_gib, 6),
        "disk_gib": round(budget.disk_total_gib, 6),
        "vram_headroom_gib": round(budget.headroom_gib, 6),
        "notes": spec.notes,
        "tensors": tensors,
    }

    header = (
        "# ExLlamaV3 per-tensor recipe -- generated by exl3_qad.recipe_builder\n"
        f"# model: {geom.model_name}\n"
        f"# preset: {spec.name}\n"
        f"# GPU weight footprint: {budget.gpu_total_gib:.3f} GiB "
        f"(CPU vision: {budget.cpu_total_gib:.3f} GiB, disk: {budget.disk_total_gib:.3f} GiB)\n"
        "# mul1 legal rates: 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 8, 16 (16 = unquantized BF16)\n"
        "# MTP/head/embed/vision bitrates are passed to convert.py via -mb/-hb/-eb/-vb.\n"
    )
    yaml_body = yaml.safe_dump(
        recipe,
        sort_keys=False,
        default_flow_style=False,
        allow_unicode=True,
        width=1000,
    )
    yaml_text = header + yaml_body

    command_recipe_path = (
        Path(recipe_path_for_command)
        if recipe_path_for_command is not None
        else Path(f"{preset}_recipe.yaml")
    )
    convert_command = make_convert_command(
        command_recipe_path,
        spec,
        preset,
        input_dir=input_dir,
        work_dir=work_dir,
        output_dir=output_dir,
        devices=devices,
    )

    return RecipeResult(
        preset=preset,
        spec=spec,
        recipe=recipe,
        yaml_text=yaml_text,
        tensors=tensors,
        budget=budget,
        convert_command=convert_command,
        routed_expert_projections=routed_expert_projections,
        selected_backbone_bits=chosen_backbone,
        achieved_bpw=achieved_bpw,
    )


def validate_recipe_dict(recipe: Mapping[str, Any]) -> None:
    """Validate the ExLlamaV3-readable subset of a generated recipe dict."""
    tensors = recipe.get("tensors")
    if not isinstance(tensors, Mapping) or not tensors:
        raise ValueError("recipe must contain a non-empty 'tensors' mapping")
    for key, rate in tensors.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"invalid tensor key {key!r}")
        normalize_rate(rate)
    if recipe.get("target_bpw") is None and recipe.get("achieved_bpw") is None:
        raise ValueError("recipe must contain target_bpw or achieved_bpw")


def iter_recipe_paths(base_dir: str | Path = ".") -> Iterable[Path]:
    """Yield generated recipe paths under *base_dir* (helper for tooling/tests)."""
    return sorted(Path(base_dir).glob("*_recipe.yaml"))
