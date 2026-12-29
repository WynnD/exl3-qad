"""Tests for the Stage-2 asymmetric EXL3 recipe builder and budget accounting."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from exl3_qad.recipe_builder import (
    LEGAL_MUL1_RATES,
    MODEL_NAME,
    NEMOCHONK_NANO_95B,
    PRESETS,
    build_recipe,
    estimate_1m_context_ram_and_vram,
    parse_hybrid_layer_pattern,
    validate_recipe_dict,
)

ROOT = Path(__file__).resolve().parents[1]

LEGAL_RATES = set(LEGAL_MUL1_RATES)


def test_parse_nemochonk_hybrid_layer_pattern() -> None:
    layers = parse_hybrid_layer_pattern()
    assert len(layers) == 40
    assert sum(1 for layer in layers if layer.mixer == "gdp") == 32
    assert sum(1 for layer in layers if layer.mixer == "sparse_mqa") == 8
    assert sum(1 for layer in layers if layer.ffn == "dense") == 4
    assert sum(1 for layer in layers if layer.ffn == "moe") == 28
    assert sum(1 for layer in layers if layer.ffn == "none") == 8
    assert NEMOCHONK_NANO_95B.hidden_size == 3072
    assert NEMOCHONK_NANO_95B.vocab_size == 262144
    with pytest.raises(ValueError):
        parse_hybrid_layer_pattern("-M")
    with pytest.raises(ValueError):
        parse_hybrid_layer_pattern("M--")
    with pytest.raises(ValueError):
        parse_hybrid_layer_pattern("MX")


def test_gpu24gb_vram_preset_recipe_and_budget() -> None:
    result = build_recipe("gpu_24gb_vram_bf16_backbone")
    assert result.preset == "gpu_24gb_vram_bf16_backbone"
    assert result.recipe["model"] == MODEL_NAME

    # Every recipe key is an exact NemoChonk text-trunk linear key with a legal mul1 rate.
    tensors = result.tensors
    assert len(tensors) == 28984
    assert all(key.startswith("model.language_model.layers.") for key in tensors)
    assert all(rate in LEGAL_RATES for rate in tensors.values())
    assert all(float(rate) >= 1.0 for rate in tensors.values())

    # The YAML round-trips and is a valid ExLlamaV3 recipe.
    parsed = yaml.safe_load(result.yaml_text)
    assert isinstance(parsed, dict)
    assert parsed["tensors"] == tensors
    assert parsed["target_bpw"] > 0
    assert parsed["achieved_bpw"] == parsed["target_bpw"]
    validate_recipe_dict(parsed)

    # Exact routed-expert count: 28 MoE layers x 512 experts x 2 projections.
    w1_keys = [key for key in tensors if ".experts." in key and key.endswith(".w1")]
    w2_keys = [key for key in tensors if ".experts." in key and key.endswith(".w2")]
    assert len(w1_keys) == 28 * 512
    assert len(w2_keys) == 28 * 512
    assert len(w1_keys) + len(w2_keys) == 28 * 512 * 2 == 28672
    assert result.routed_expert_projections == 28672
    assert result.budget.routed_experts == 14336
    assert result.budget.routed_expert_projections == 28672

    # Asymmetric experts: every w2 has a bitrate >= its paired w1 (w1=1.5, w2=2.0).
    for w1_key in w1_keys:
        w2_key = w1_key[:-3] + ".w2"
        assert w2_key in tensors
        assert tensors[w2_key] >= tensors[w1_key]
    assert all(tensors[key] == 1.5 for key in w1_keys)
    assert all(tensors[key] == 2 for key in w2_keys)

    # GPU-resident weight budget fits under 22.0 GiB with >= 2 GiB headroom on a 24 GiB card.
    assert result.budget.gpu_total_gib <= 22.0 + 1e-9
    assert result.budget.gpu_total_gib <= 22.5
    assert result.budget.fits_target is True
    assert result.budget.fits_24gb is True
    assert result.budget.headroom_gib >= 2.0
    assert result.budget.gpu_text_trunk_bytes + result.budget.gpu_mtp_bytes == (
        result.budget.gpu_total_bytes
    )

    # Vision is CPU-resident, excluded from GPU VRAM, and tracked in CPU RAM and disk totals.
    assert parsed["vision_cpu_resident"] is True
    assert result.budget.vision_cpu_resident is True
    assert not any(key.startswith("model.vision_tower.") for key in tensors)
    assert not any(key.startswith("model.multi_modal_projector.") for key in tensors)
    assert result.budget.cpu_vision_gib > 1.0
    assert result.budget.cpu_projector_gib > 0.0
    assert result.budget.cpu_total_gib == pytest.approx(
        result.budget.cpu_vision_gib + result.budget.cpu_projector_gib
    )
    assert result.budget.disk_total_gib >= (
        result.budget.gpu_total_gib + result.budget.cpu_total_gib - 1e-6
    )

    # MTP is included in the budget and in the convert.py command line (not the recipe tensors,
    # because ExLlamaV3 applies --mtp_bits to the MTP component separately).
    assert parsed["mtp_bits"] == 2
    assert result.budget.gpu_mtp_gib > 0.5
    assert not any(key.startswith("mtp.") for key in tensors)

    # Exact convert.py command line flags requested by the spec.
    command = result.convert_command
    assert "convert.py" in command
    assert "--devices 0,1" in command
    assert "--codebook mul1" in command
    assert "-mae 0.01" in command
    assert "-rcp" in command
    assert "-eb 4" in command
    assert "-hb 4" in command
    assert "-mb 2" in command
    assert "-vb 6" in command

    # The formatted table breaks down the requested sections.
    table = result.budget.format_table()
    for required in (
        "Routed experts w1",
        "Routed experts w2",
        "suh/svh FP16 overhead",
        "lm_head",
        "embed_tokens",
        "GPU-resident MTP head",
        "CPU vision tower",
        "CPU multimodal projector",
        "TOTAL disk weights",
        "VRAM headroom (24 GiB)",
    ):
        assert required in table

    # Backbone had to step down from BF16 to fit the 22.0 GiB weight budget.
    assert result.selected_backbone_bits in LEGAL_RATES
    assert result.selected_backbone_bits < 16
    assert result.budget.backbone_bits == result.selected_backbone_bits

    # Summary includes the human-readable table and command.
    summary = result.summary()
    assert "convert.py command:" in summary
    assert "--devices 0,1" in summary

    # Sanity check the two preset definitions are present and well-formed.
    assert set(PRESETS) == {
        "gpu_24gb_vram_bf16_backbone",
        "gpu_24gb_hybrid_split",
        "gpu_24gb_vram_1m_ctx",
    }


def test_gpu24gb_hybrid_split_preset() -> None:
    result = build_recipe("gpu_24gb_hybrid_split")
    tensors = result.tensors
    w1_keys = [key for key in tensors if ".experts." in key and key.endswith(".w1")]
    w2_keys = [key for key in tensors if ".experts." in key and key.endswith(".w2")]
    assert len(w1_keys) == 14336
    assert len(w2_keys) == 14336
    for w1_key in w1_keys:
        w2_key = w1_key[:-3] + ".w2"
        assert tensors[w2_key] >= tensors[w1_key]
    assert all(tensors[key] == 2 for key in w1_keys)
    assert all(tensors[key] == 2.5 for key in w2_keys)
    assert result.budget.routed_expert_avg_bpw == pytest.approx(2.25)
    assert all(rate in LEGAL_RATES for rate in tensors.values())
    assert result.budget.moe_cpu_split is True
    assert result.recipe["moe_cpu_split"] is True
    # Higher-fidelity split preset is ~26-28 GiB GPU+RAM (text trunk + MTP), above 24 GiB VRAM.
    assert 26.0 <= result.budget.gpu_total_gib <= 28.0
    assert result.budget.gpu_total_gib > 24.0
    assert result.budget.cpu_total_gib > 1.0


def test_gpu24gb_1m_ctx_preset_recipe_and_budget() -> None:
    result = build_recipe("gpu_24gb_vram_1m_ctx")
    budget = result.budget

    # 100% of text-trunk + MTP weights in VRAM; vision pinned in host RAM, no CPU MoE split.
    assert result.preset == "gpu_24gb_vram_1m_ctx"
    assert result.spec.embed_disk_streamed is True
    assert result.spec.sparse_kv_sysmem is True
    assert result.spec.vision_cpu_resident is True
    assert result.spec.moe_cpu_split is False
    assert budget.vision_cpu_resident is True
    assert budget.moe_cpu_split is False
    assert budget.sparse_kv_sysmem is True
    assert budget.as_dict()["sparse_kv_sysmem"] is True

    # GPU-resident weights + MTP fit under 21.5 GiB, leaving >= 2.5 GiB headroom on 24 GiB.
    assert budget.target_gpu_gib == pytest.approx(21.5)
    assert budget.gpu_total_gib <= 21.5 + 1e-9
    assert budget.headroom_gib >= 2.5
    assert budget.fits_target is True
    assert budget.fits_24gb is True
    assert result.selected_backbone_bits in LEGAL_RATES

    # Streamed embedding occupies disk but zero GPU VRAM.
    assert budget.details["embed_gpu_bytes"] == 0
    assert budget.details["embed_disk_bytes"] > 0
    assert budget.disk_total_bytes == (
        budget.gpu_total_bytes
        + budget.cpu_total_bytes
        + budget.details["embed_disk_bytes"]
    )

    # Generated YAML validates and carries the flagged serving mode.
    parsed = yaml.safe_load(result.yaml_text)
    assert isinstance(parsed, dict)
    validate_recipe_dict(parsed)
    assert parsed["embed_disk_streamed"] is True
    assert parsed["sparse_kv_sysmem"] is True
    assert "embed_disk_streamed: true" in result.yaml_text
    assert "sparse_kv_sysmem: true" in result.yaml_text

    # 1M-context cache estimate: ~1 GiB VRAM (indexer planes + GDP state), ~9 GiB host RAM.
    estimate = estimate_1m_context_ram_and_vram(1_048_576, sparse_kv_sysmem=True)
    assert set(estimate) == {"vram_kv_and_state_gib", "sysmem_kv_gib"}
    assert 0.0 < estimate["vram_kv_and_state_gib"] < 2.0
    assert 0.0 < estimate["sysmem_kv_gib"] < 46.0
    assert estimate["vram_kv_and_state_gib"] + estimate["sysmem_kv_gib"] < 24.0




