"""Tests for NemoChonk schema and adapter helpers."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest
import torch

from exl3_qad.nemochonk_adapter import (
    KeyMapper,
    build_parameter_role_map,
    validate_vision_and_mtp_invariants,
)
from exl3_qad.nemochonk_schema import (
    NemoChonkArchConfig,
    classify_checkpoint_key,
    inspect_checkpoint_index,
    parse_hybrid_layer_pattern,
)


def test_arch_config_defaults() -> None:
    cfg = NemoChonkArchConfig()
    assert cfg.hidden_size == 3072
    assert cfg.num_hidden_layers == 40
    assert cfg.vocab_size == 262144
    assert cfg.moe_num_experts == 512
    assert cfg.moe_num_experts_per_tok == 10
    assert cfg.moe_expert_hidden_dim == 4096
    assert cfg.moe_expert_latent_dim == 768
    assert cfg.moe_routed_scale == 3.16
    assert cfg.wide_residual_num_streams == 3


def test_parse_hybrid_layer_pattern_exact_95b() -> None:
    cfg = NemoChonkArchConfig()
    layers = parse_hybrid_layer_pattern(cfg.hybrid_layer_pattern)
    assert len(layers) == 40
    mixer_counts = Counter(layer["mixer"] for layer in layers)
    ffn_counts = Counter(layer["ffn"] for layer in layers)
    assert mixer_counts == {"gdp": 32, "sparse_mqa": 8}
    assert ffn_counts == {"moe": 28, "dense": 4, None: 8}
    assert layers[0] == {"index": 0, "mixer": "gdp", "ffn": "dense"}
    assert layers[2] == {"index": 2, "mixer": "gdp", "ffn": None}
    assert layers[3] == {"index": 3, "mixer": "sparse_mqa", "ffn": "moe"}
    assert layers[39] == {"index": 39, "mixer": "gdp", "ffn": "dense"}

    with pytest.raises(ValueError):
        parse_hybrid_layer_pattern("M?")
    with pytest.raises(ValueError):
        parse_hybrid_layer_pattern("-M")


def test_classify_checkpoint_key_categories() -> None:
    expected = {
        "model.vision_tower.layers.0.attention.q_proj.trellis": "preserved_vision",
        "model.multi_modal_projector.w_in.suh": "preserved_vision",
        "mtp.layers.0.ffn.experts.0.w1.suh": "preserved_mtp",
        "model.language_model.layers.0.mixer.q_proj.trellis": "preserved_frozen_quant",
        "model.language_model.layers.0.mixer.q_proj.mul1": "preserved_frozen_quant",
        "model.language_model.layers.0.mixer.q_proj.mcg": "preserved_frozen_quant",
        "model.language_model.embed_tokens.signs": "preserved_frozen_quant",
        "model.language_model.embed_tokens.trellis": "preserved_frozen_quant",
        "model.language_model.layers.0.mixer.q_proj.suh": "wave1_exl3_scale",
        "lm_head.svh": "wave1_exl3_scale",
        "model.language_model.layers.0.ffn.gate.weight": "wave2_router_indexer",
        "model.language_model.layers.0.ffn.router_biases": "wave2_router_indexer",
        "model.language_model.layers.0.mixer.indexer_q_proj.weight": "wave2_router_indexer",
        "model.language_model.layers.0.mixer.indexer_proj.suh": "wave2_router_indexer",
        "model.language_model.norm.weight": "wave1_carrier",
        "model.language_model.layers.0.mixer.o_norm.weight": "wave1_carrier",
        "model.language_model.layers.0.mixer.o_norm": "wave1_carrier",
        "model.language_model.layers.0.wide_residual_readout.weight": "wave1_carrier",
        "model.language_model.layers.0.shortcut_moe_reader.weight": "wave1_carrier",
        "model.language_model.layers.0.attention_connection.weight": "wave1_carrier",
        "model.language_model.layers.0.ffn_connection.weight": "wave1_carrier",
        "model.language_model.layers.0.mixer.A_log": "wave1_carrier",
        "model.language_model.layers.0.mixer.dt_bias": "wave1_carrier",
        "model.language_model.layers.0.mixer.conv1d.weight": "wave1_carrier",
        "model.language_model.layers.0.mixer.q_conv1d.weight": "wave1_carrier",
        "model.language_model.layers.0.mixer.k_conv1d.weight": "wave1_carrier",
        "model.language_model.layers.0.mixer.v_conv1d.weight": "wave1_carrier",
        "model.language_model.layers.0.mixer.beta_proj.weight": "wave1_carrier",
        "model.language_model.layers.0.mixer.decay_proj.weight": "wave1_carrier",
        "model.language_model.layers.0.ffn.shared_w1.weight": "wave1_carrier",
        "model.language_model.layers.0.ffn.experts.0.w1.weight": "wave1_carrier",
        "lm_head.weight": "wave1_carrier",
    }
    for key, role in expected.items():
        assert classify_checkpoint_key(key) == role, key


def _sc_2_12bpw_keys() -> set[str]:
    prefix = "model.language_model.layers.0"
    keys: set[str] = set()
    for base in (
        f"{prefix}.mixer.q_proj",
        f"{prefix}.mixer.k_proj",
        f"{prefix}.mixer.v_proj",
        f"{prefix}.mixer.o_proj",
        f"{prefix}.ffn.experts.0.w1",
        f"{prefix}.ffn.experts.0.w2",
        f"{prefix}.ffn.shared_w1",
        f"{prefix}.ffn.shared_w2",
    ):
        keys.update(f"{base}.{suffix}" for suffix in ("trellis", "suh", "svh", "mul1"))
    keys.update(
        {
            "model.vision_tower.layers.0.attention.q_proj.trellis",
            "model.vision_tower.layers.0.attention.q_proj.suh",
            "model.vision_tower.layers.0.attention.q_proj.svh",
            "model.vision_tower.layers.0.attention.q_proj.mul1",
            "model.multi_modal_projector.w_in.trellis",
            "model.multi_modal_projector.w_in.suh",
            "model.multi_modal_projector.w_in.svh",
            "model.multi_modal_projector.w_in.mul1",
            "mtp.layers.0.ffn.experts.0.w1.trellis",
            "mtp.layers.0.ffn.experts.0.w1.suh",
            "model.language_model.embed_tokens.signs",
            "model.language_model.embed_tokens.trellis",
            f"{prefix}.mixer.conv1d.weight",
            f"{prefix}.mixer.o_norm.weight",
            f"{prefix}.mixer.A_log",
            f"{prefix}.mixer.dt_bias",
            f"{prefix}.mixer.beta_proj.weight",
            f"{prefix}.mixer.decay_proj.weight",
            f"{prefix}.mixer.indexer_q_proj.weight",
            f"{prefix}.mixer.indexer_q_proj.suh",
            f"{prefix}.ffn.gate.weight",
            f"{prefix}.ffn.router_biases",
            f"{prefix}.attention_connection.weight",
            f"{prefix}.ffn_connection.weight",
            f"{prefix}.shortcut_moe_reader.weight",
            f"{prefix}.wide_residual_readout.weight",
            "model.language_model.norm.weight",
            "lm_head.trellis",
            "lm_head.suh",
            "lm_head.svh",
            "lm_head.mul1",
        }
    )
    return keys


def _stage2_bf16_keys() -> set[str]:
    prefix = "model.language_model.layers.0"
    return {
        "model.vision_tower.layers.0.attention.q_proj.weight",
        "model.multi_modal_projector.w_in.weight",
        "mtp.layers.0.ffn.experts.0.w1.weight",
        "model.language_model.embed_tokens.weight",
        f"{prefix}.mixer.q_conv1d.weight",
        f"{prefix}.mixer.k_conv1d.weight",
        f"{prefix}.mixer.v_conv1d.weight",
        f"{prefix}.mixer.o_norm",
        f"{prefix}.mixer.q_proj.weight",
        f"{prefix}.mixer.k_proj.weight",
        f"{prefix}.mixer.v_proj.weight",
        f"{prefix}.mixer.o_proj.weight",
        f"{prefix}.mixer.A_log",
        f"{prefix}.mixer.dt_bias",
        f"{prefix}.mixer.beta_proj.weight",
        f"{prefix}.mixer.decay_proj.weight",
        f"{prefix}.ffn.gate.weight",
        f"{prefix}.ffn.router_biases",
        f"{prefix}.ffn.shared_w1.weight",
        f"{prefix}.ffn.shared_w2.weight",
        f"{prefix}.ffn.experts.0.w1.weight",
        f"{prefix}.attention_connection.weight",
        f"{prefix}.ffn_connection.weight",
        f"{prefix}.shortcut_moe_reader.weight",
        f"{prefix}.wide_residual_readout.weight",
        "model.language_model.norm.weight",
        "lm_head.weight",
    }


def _write_index(path: Path, keys: set[str]) -> None:
    weight_map = {key: "model-00001.safetensors" for key in sorted(keys)}
    path.write_text(json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8")


def test_inspect_checkpoint_index_sc_and_stage2(tmp_path: Path) -> None:
    sc_keys = _sc_2_12bpw_keys()
    sc_path = tmp_path / "sc_index.json"
    _write_index(sc_path, sc_keys)
    sc_summary = inspect_checkpoint_index(sc_path)

    expected_roles = Counter(classify_checkpoint_key(key) for key in sc_keys)
    for role, count in expected_roles.items():
        assert sc_summary["role_counts"][role] == count
    assert sc_summary["total_keys"] == len(sc_keys)
    assert sc_summary["fused_conv1d"] is True
    assert sc_summary["split_conv1d"] is False
    assert sc_summary["conv1d_format"] == "fused"
    assert sc_summary["o_norm_weight"] is True
    assert sc_summary["o_norm_bare"] is False
    assert sc_summary["embed_tokens_quantized"] is True
    assert sc_summary["embed_tokens_bf16"] is False
    assert sc_summary["dense_attn_exl3"] is True
    assert sc_summary["dense_attn_bf16"] is False
    assert sc_summary["dense_attn_format"] == "exl3"

    stage2_keys = _stage2_bf16_keys() | {
        "model.language_model.layers.0.ffn.experts.0.w1.suh",
        "model.language_model.layers.0.ffn.experts.0.w1.svh",
        "model.language_model.layers.0.ffn.experts.0.w1.trellis",
    }
    stage2_path = tmp_path / "stage2_index.json"
    _write_index(stage2_path, stage2_keys)
    stage2_summary = inspect_checkpoint_index(stage2_path)
    assert stage2_summary["fused_conv1d"] is False
    assert stage2_summary["split_conv1d"] is True
    assert stage2_summary["conv1d_format"] == "split"
    assert stage2_summary["o_norm_weight"] is False
    assert stage2_summary["o_norm_bare"] is True
    assert stage2_summary["o_norm_format"] == "bare"
    assert stage2_summary["embed_tokens_quantized"] is False
    assert stage2_summary["embed_tokens_bf16"] is True
    assert stage2_summary["embed_tokens_format"] == "bf16"
    assert stage2_summary["dense_attn_exl3"] is False
    assert stage2_summary["dense_attn_bf16"] is True
    assert stage2_summary["dense_attn_format"] == "bf16"


def test_key_mapper_round_trips() -> None:
    mapper = KeyMapper()
    layer = "model.language_model.layers.3"
    fused = f"{layer}.mixer.conv1d.weight"
    split = mapper.exl3_to_hf(fused)
    assert split == [
        f"{layer}.mixer.q_conv1d.weight",
        f"{layer}.mixer.k_conv1d.weight",
        f"{layer}.mixer.v_conv1d.weight",
    ]
    for split_key in split:
        assert mapper.hf_to_exl3(split_key) == fused
    for bare_key in (
        f"{layer}.mixer.q_conv1d",
        f"{layer}.mixer.k_conv1d",
        f"{layer}.mixer.v_conv1d",
    ):
        assert mapper.hf_to_exl3(bare_key) == fused

    expert_key = f"{layer}.ffn.experts.7.w1.suh"
    stacked = mapper.exl3_to_hf(expert_key)
    assert stacked == f"{layer}.ffn.experts.w1.suh"
    assert mapper.hf_to_exl3(stacked, expert_index=7) == expert_key
    assert mapper.expert_index(expert_key) == 7

    o_norm = f"{layer}.mixer.o_norm.weight"
    assert mapper.exl3_to_hf(o_norm) == f"{layer}.mixer.o_norm"
    assert mapper.hf_to_exl3(f"{layer}.mixer.o_norm") == o_norm


def test_build_parameter_role_map_never_leaks_frozen() -> None:
    params = [
        ("model.language_model.layers.0.mixer.q_proj.suh", torch.zeros(4)),
        ("model.language_model.layers.0.mixer.q_proj.svh", torch.zeros(4)),
        ("model.language_model.layers.0.mixer.o_norm.weight", torch.zeros(4)),
        ("model.language_model.layers.0.ffn.gate.weight", torch.zeros(4)),
        ("model.language_model.layers.0.mixer.q_proj.trellis", torch.zeros(4)),
        ("model.vision_tower.layers.0.attention.q_proj.suh", torch.zeros(4)),
        ("mtp.layers.0.ffn.experts.0.w1.trellis", torch.zeros(4)),
        ("model.language_model.embed_tokens.signs", torch.zeros(4)),
    ]
    role_map = build_parameter_role_map(params)
    assert role_map["suh_svh"] == [
        "model.language_model.layers.0.mixer.q_proj.suh",
        "model.language_model.layers.0.mixer.q_proj.svh",
    ]
    assert "model.language_model.layers.0.mixer.o_norm.weight" in role_map["carriers"]
    assert role_map["routers_indexers"] == [
        "model.language_model.layers.0.ffn.gate.weight"
    ]
    assert set(role_map["frozen"]) == {
        "model.language_model.layers.0.mixer.q_proj.trellis",
        "model.vision_tower.layers.0.attention.q_proj.suh",
        "mtp.layers.0.ffn.experts.0.w1.trellis",
        "model.language_model.embed_tokens.signs",
    }


def test_validate_vision_and_mtp_invariants() -> None:
    src = _sc_2_12bpw_keys()
    updated = {
        "model.language_model.layers.0.mixer.q_proj.suh",
        "model.language_model.layers.0.ffn.gate.weight",
        "model.language_model.layers.0.mixer.o_norm.weight",
    }
    validate_vision_and_mtp_invariants(src, src, updated)

    with pytest.raises(ValueError, match="protected key"):
        validate_vision_and_mtp_invariants(
            src, src, {"model.vision_tower.layers.0.attention.q_proj.suh"}
        )
    with pytest.raises(ValueError, match="protected key"):
        validate_vision_and_mtp_invariants(
            src, src, {"model.multi_modal_projector.w_in.suh"}
        )
    with pytest.raises(ValueError, match="protected key"):
        validate_vision_and_mtp_invariants(src, src, {"mtp.layers.0.ffn.experts.0.w1.suh"})
    with pytest.raises(ValueError, match="protected key"):
        validate_vision_and_mtp_invariants(
            src, src, {"model.language_model.layers.0.mixer.q_proj.trellis"}
        )
    with pytest.raises(ValueError, match="protected key"):
        validate_vision_and_mtp_invariants(
            src, src, {"model.language_model.layers.0.mixer.q_proj.mul1"}
        )

    dropped_vision = src - {"model.vision_tower.layers.0.attention.q_proj.suh"}
    with pytest.raises(ValueError, match="dropped"):
        validate_vision_and_mtp_invariants(src, dropped_vision, updated)
    dropped_mtp = src - {"mtp.layers.0.ffn.experts.0.w1.suh"}
    with pytest.raises(ValueError, match="dropped"):
        validate_vision_and_mtp_invariants(src, dropped_mtp, updated)
    dropped_trellis = src - {
        "model.language_model.layers.0.mixer.q_proj.trellis"
    }
    with pytest.raises(ValueError, match="dropped"):
        validate_vision_and_mtp_invariants(src, dropped_trellis, updated)
