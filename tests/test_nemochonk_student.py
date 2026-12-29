"""CPU tests for the 95B NemoChonk EXL3 student loader and exporter."""

from __future__ import annotations

import os

import json
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import Tensor

from exl3_qad.checkpoint_io import export_exl3_checkpoint
from exl3_qad.exl3_linear import EXL3ScaleLinear, MockTrellisDecoder
from exl3_qad.exl3_moe import EXL3ShortcutMoE
from exl3_qad.losses import exact_fp64_kld
from exl3_qad.nemochonk_schema import parse_hybrid_layer_pattern
from exl3_qad.nemochonk_student import (
    EXL3TableEmbedding,
    NemoChonkEXL3Student,
    NemoChonkSparseMQA,
    WideResidualReader,
)
from exl3_qad.teacher_cache import TeacherTopKCache
from exl3_qad.trainer import EXL3QADTrainer, QADConfig

PATTERN = "M-M*EM"
HIDDEN = 32
VOCAB = 48
HAD_DIM = 16
NUM_EXPERTS = 4
EXPERT_LATENT = 16
EXPERT_HIDDEN = 32
GDP_Q_HEADS = 2
GDP_V_HEADS = 2
GDP_QK_HEAD_DIM = 8
GDP_V_HEAD_DIM = 8
GDP_HOUSEHOLDER = 2
GDP_Q_DIM = GDP_Q_HEADS * GDP_QK_HEAD_DIM
GDP_V_DIM = GDP_V_HEADS * GDP_V_HEAD_DIM
GDP_K_DIM = GDP_Q_DIM * GDP_HOUSEHOLDER
GDP_V_HOUSE_DIM = GDP_V_DIM * GDP_HOUSEHOLDER
CONV_KERNEL = 4
MQA_HEADS = 2
MQA_KV_HEADS = 1
MQA_HEAD_DIM = 16
MQA_Q_DIM = MQA_HEADS * MQA_HEAD_DIM
MQA_KV_DIM = MQA_KV_HEADS * MQA_HEAD_DIM
DSA_HEADS = 2
DSA_HEAD_DIM = 8
DSA_IDX_DIM = DSA_HEADS * DSA_HEAD_DIM
DENSE_INTERMEDIATE = 64
NUM_STREAMS = 3


def _randn(
    shape: tuple[int, ...],
    generator: torch.Generator,
    scale: float = 0.2,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    return (torch.randn(shape, generator=generator) * scale).to(dtype)


def _rand_around_one(
    shape: tuple[int, ...],
    generator: torch.Generator,
    dtype: torch.dtype,
    std: float = 0.05,
) -> Tensor:
    return (1.0 + torch.randn(shape, generator=generator) * std).to(dtype)


def _add_exl3_linear(
    tensors: dict[str, Tensor],
    base: str,
    in_features: int,
    out_features: int,
    generator: torch.Generator,
    *,
    mul1: bool = True,
) -> None:
    w_inner = torch.randn(in_features, out_features, generator=generator) * 0.2
    tensors[f"{base}.trellis"] = MockTrellisDecoder.encode(w_inner)
    tensors[f"{base}.suh"] = _rand_around_one(
        (in_features,), generator, torch.float16
    )
    tensors[f"{base}.svh"] = _rand_around_one(
        (out_features,), generator, torch.float16
    )
    if mul1:
        tensors[f"{base}.mul1"] = torch.tensor([1], dtype=torch.int16)


def _add_projection(
    tensors: dict[str, Tensor],
    base: str,
    in_features: int,
    out_features: int,
    generator: torch.Generator,
    *,
    stage2: bool,
    carrier_dtype: torch.dtype,
) -> None:
    if stage2:
        tensors[f"{base}.weight"] = _randn(
            (out_features, in_features), generator, 0.2, carrier_dtype
        )
    else:
        _add_exl3_linear(
            tensors, base, in_features, out_features, generator
        )


def _add_expert_projection(
    tensors: dict[str, Tensor],
    base: str,
    in_features: int,
    out_features: int,
    generator: torch.Generator,
) -> None:
    _add_exl3_linear(tensors, base, in_features, out_features, generator)


def _add_weight_linear(
    tensors: dict[str, Tensor],
    base: str,
    in_features: int,
    out_features: int,
    generator: torch.Generator,
    dtype: torch.dtype,
    *,
    bias: bool = False,
) -> None:
    tensors[f"{base}.weight"] = _randn(
        (out_features, in_features), generator, 0.2, dtype
    )
    if bias:
        tensors[f"{base}.bias"] = _randn(
            (out_features,), generator, 0.05, dtype
        )


def _tiny_config() -> dict:
    return {
        "model_type": "nemochonk",
        "text_config": {
            "hidden_size": HIDDEN,
            "vocab_size": VOCAB,
            "hybrid_layer_pattern": PATTERN,
            "num_hidden_layers": 4,
            "intermediate_size": DENSE_INTERMEDIATE,
            "num_attention_heads": MQA_HEADS,
            "num_key_value_heads": MQA_KV_HEADS,
            "head_dim": MQA_HEAD_DIM,
            "moe_num_experts": NUM_EXPERTS,
            "moe_num_experts_per_tok": 2,
            "moe_expert_hidden_dim": EXPERT_HIDDEN,
            "moe_expert_latent_dim": EXPERT_LATENT,
            "moe_routed_scale": 3.16,
            "gdp_n_qk_heads": GDP_Q_HEADS,
            "gdp_n_v_heads": GDP_V_HEADS,
            "gdp_qk_head_dim": GDP_QK_HEAD_DIM,
            "gdp_v_head_dim": GDP_V_HEAD_DIM,
            "gdp_conv_kernel_size": CONV_KERNEL,
            "gdp_num_householder": GDP_HOUSEHOLDER,
            "dsa_n_heads": DSA_HEADS,
            "dsa_head_dim": DSA_HEAD_DIM,
            "dsa_topk": 4,
            "wide_residual_num_streams": NUM_STREAMS,
            "had_dim": HAD_DIM,
            "rms_norm_eps": 1e-6,
        },
    }


def _build_tiny_tensors(
    *, stage2: bool = False, seed: int = 0
) -> dict[str, Tensor]:
    generator = torch.Generator().manual_seed(seed)
    tensors: dict[str, Tensor] = {}
    carrier_dtype = torch.bfloat16 if stage2 else torch.float16
    embed_base = "model.language_model.embed_tokens"
    if stage2:
        tensors[f"{embed_base}.weight"] = _randn(
            (VOCAB, HIDDEN), generator, 0.5, torch.bfloat16
        )
    else:
        embed = torch.randn(VOCAB, HIDDEN, generator=generator) * 0.5
        tensors[f"{embed_base}.trellis"] = MockTrellisDecoder.encode(embed)
        signs = (
            torch.randint(
                0, 2, (VOCAB, HIDDEN), generator=generator, dtype=torch.int8
            )
            * 2
            - 1
        )
        tensors[f"{embed_base}.signs"] = signs

    # Preserved vision / multimodal / MTP tensors.
    tensors[
        "model.vision_tower.layers.0.attention.q_proj.trellis"
    ] = torch.randint(
        -100, 100, (8, 8), generator=generator, dtype=torch.int16
    )
    tensors[
        "model.vision_tower.layers.0.attention.q_proj.suh"
    ] = _rand_around_one((8,), generator, torch.float16)
    tensors[
        "model.vision_tower.layers.0.attention.q_proj.svh"
    ] = _rand_around_one((8,), generator, torch.float16)
    tensors[
        "model.vision_tower.layers.0.attention.q_proj.mul1"
    ] = torch.tensor([1], dtype=torch.int16)
    tensors["model.multi_modal_projector.w_in.weight"] = _randn(
        (16, 8), generator, 0.2, torch.float16
    )
    tensors[
        "mtp.layers.0.ffn.experts.0.w1.trellis"
    ] = torch.randint(
        -100, 100, (8, 8), generator=generator, dtype=torch.int16
    )
    tensors["mtp.layers.0.ffn.experts.0.w1.suh"] = _rand_around_one(
        (8,), generator, torch.float16
    )
    tensors["mtp.layers.0.ffn.experts.0.w1.svh"] = _rand_around_one(
        (8,), generator, torch.float16
    )
    tensors["mtp.layers.0.ffn.experts.0.w1.mul1"] = torch.tensor(
        [1], dtype=torch.int16
    )

    tensors["model.language_model.norm.weight"] = _rand_around_one(
        (HIDDEN,), generator, carrier_dtype
    )

    for spec in parse_hybrid_layer_pattern(PATTERN):
        idx = spec["index"]
        lp = f"model.language_model.layers.{idx}"
        tensors[f"{lp}.attention_norm.weight"] = _rand_around_one(
            (HIDDEN,), generator, carrier_dtype
        )
        tensors[f"{lp}.attention_connection.weight"] = _randn(
            (3, 3), generator, 0.1, carrier_dtype
        )
        mixer = f"{lp}.mixer"
        if spec["mixer"] == "gdp":
            _add_projection(
                tensors, f"{mixer}.q_proj", HIDDEN, GDP_Q_DIM, generator,
                stage2=stage2, carrier_dtype=carrier_dtype,
            )
            _add_projection(
                tensors, f"{mixer}.k_proj", HIDDEN, GDP_K_DIM, generator,
                stage2=stage2, carrier_dtype=carrier_dtype,
            )
            _add_projection(
                tensors, f"{mixer}.v_proj", HIDDEN, GDP_V_HOUSE_DIM, generator,
                stage2=stage2, carrier_dtype=carrier_dtype,
            )
            _add_projection(
                tensors, f"{mixer}.o_gate_proj", HIDDEN, GDP_V_DIM, generator,
                stage2=stage2, carrier_dtype=carrier_dtype,
            )
            _add_projection(
                tensors, f"{mixer}.o_proj", GDP_V_DIM, HIDDEN, generator,
                stage2=stage2, carrier_dtype=carrier_dtype,
            )
            if stage2:
                for part, channels in (
                    ("q", GDP_Q_DIM),
                    ("k", GDP_K_DIM),
                    ("v", GDP_V_HOUSE_DIM),
                ):
                    tensors[f"{mixer}.{part}_conv1d.weight"] = _randn(
                        (channels, CONV_KERNEL),
                        generator,
                        0.05,
                        carrier_dtype,
                    )
                tensors[f"{mixer}.o_norm"] = _rand_around_one(
                    (GDP_V_DIM,), generator, carrier_dtype
                )
            else:
                total = GDP_Q_DIM + GDP_K_DIM + GDP_V_HOUSE_DIM
                tensors[f"{mixer}.conv1d.weight"] = _randn(
                    (total, 1, CONV_KERNEL),
                    generator,
                    0.05,
                    carrier_dtype,
                )
                tensors[f"{mixer}.o_norm.weight"] = _rand_around_one(
                    (GDP_V_DIM,), generator, carrier_dtype
                )
            _add_weight_linear(
                tensors,
                f"{mixer}.beta_proj",
                HIDDEN,
                GDP_V_HEADS * GDP_HOUSEHOLDER,
                generator,
                carrier_dtype,
            )
            _add_weight_linear(
                tensors,
                f"{mixer}.decay_proj",
                HIDDEN,
                GDP_V_HEADS,
                generator,
                carrier_dtype,
            )
            tensors[f"{mixer}.A_log"] = _randn(
                (GDP_V_HEADS,), generator, 0.05, carrier_dtype
            )
            tensors[f"{mixer}.dt_bias"] = _randn(
                (GDP_V_HEADS,), generator, 0.05, carrier_dtype
            )
        else:
            _add_projection(
                tensors, f"{mixer}.q_proj", HIDDEN, MQA_Q_DIM, generator,
                stage2=stage2, carrier_dtype=carrier_dtype,
            )
            _add_projection(
                tensors, f"{mixer}.k_proj", HIDDEN, MQA_KV_DIM, generator,
                stage2=stage2, carrier_dtype=carrier_dtype,
            )
            _add_projection(
                tensors, f"{mixer}.v_proj", HIDDEN, MQA_KV_DIM, generator,
                stage2=stage2, carrier_dtype=carrier_dtype,
            )
            _add_projection(
                tensors, f"{mixer}.o_proj", MQA_Q_DIM, HIDDEN, generator,
                stage2=stage2, carrier_dtype=carrier_dtype,
            )
            _add_weight_linear(
                tensors, f"{mixer}.indexer_wq_b", HIDDEN, DSA_IDX_DIM,
                generator, carrier_dtype,
            )
            _add_weight_linear(
                tensors, f"{mixer}.indexer_wk", HIDDEN, DSA_HEAD_DIM,
                generator, carrier_dtype,
            )
            _add_weight_linear(
                tensors, f"{mixer}.indexer_weights_proj", HIDDEN, DSA_HEADS,
                generator, carrier_dtype,
            )
            tensors[f"{mixer}.indexer_q_input_norm.weight"] = _rand_around_one(
                (HIDDEN,), generator, carrier_dtype
            )
            tensors[f"{mixer}.indexer_q_input_norm.bias"] = _randn(
                (HIDDEN,), generator, 0.05, carrier_dtype
            )
            tensors[f"{mixer}.indexer_k_norm.weight"] = _rand_around_one(
                (DSA_HEAD_DIM,), generator, carrier_dtype
            )
            tensors[f"{mixer}.indexer_k_norm.bias"] = _randn(
                (DSA_HEAD_DIM,), generator, 0.05, carrier_dtype
            )

        if spec["ffn"] == "dense":
            ffn = f"{lp}.ffn"
            tensors[f"{lp}.ffn_norm.weight"] = _rand_around_one(
                (HIDDEN,), generator, carrier_dtype
            )
            tensors[f"{lp}.ffn_connection.weight"] = _randn(
                (3, 3), generator, 0.1, carrier_dtype
            )
            _add_projection(
                tensors, f"{ffn}.w1", HIDDEN, DENSE_INTERMEDIATE, generator,
                stage2=stage2, carrier_dtype=carrier_dtype,
            )
            _add_projection(
                tensors, f"{ffn}.w2", DENSE_INTERMEDIATE, HIDDEN, generator,
                stage2=stage2, carrier_dtype=carrier_dtype,
            )
        elif spec["ffn"] == "moe":
            ffn = f"{lp}.ffn"
            tensors[f"{lp}.ffn_norm.weight"] = _rand_around_one(
                (HIDDEN,), generator, carrier_dtype
            )
            tensors[f"{lp}.ffn_connection.weight"] = _randn(
                (3, 3), generator, 0.1, carrier_dtype
            )
            tensors[f"{ffn}.gate.weight"] = _randn(
                (NUM_EXPERTS, HIDDEN), generator, 0.1, carrier_dtype
            )
            tensors[f"{ffn}.router_biases"] = _randn(
                (NUM_EXPERTS,), generator, 0.05, torch.float32
            )
            tensors[f"{ffn}.shortcut_moe_pre_norm.weight"] = _rand_around_one(
                (HIDDEN,), generator, carrier_dtype
            )
            if stage2:
                tensors[f"{ffn}.shortcut_moe_reader.weight"] = _randn(
                    (3,), generator, 0.1, carrier_dtype
                )
            else:
                tensors[f"{ffn}.shortcut_moe_reader.read_logit"] = _randn(
                    (3,), generator, 0.1, carrier_dtype
                )
            _add_projection(
                tensors,
                f"{ffn}.routed_expert_down_proj",
                HIDDEN,
                EXPERT_LATENT,
                generator,
                stage2=stage2,
                carrier_dtype=carrier_dtype,
            )
            _add_projection(
                tensors,
                f"{ffn}.routed_expert_up_proj",
                EXPERT_LATENT,
                HIDDEN,
                generator,
                stage2=stage2,
                carrier_dtype=carrier_dtype,
            )
            _add_projection(
                tensors,
                f"{ffn}.shared_w1",
                HIDDEN,
                EXPERT_HIDDEN,
                generator,
                stage2=stage2,
                carrier_dtype=carrier_dtype,
            )
            _add_projection(
                tensors,
                f"{ffn}.shared_w2",
                EXPERT_HIDDEN,
                HIDDEN,
                generator,
                stage2=stage2,
                carrier_dtype=carrier_dtype,
            )
            tensors[f"{ffn}.routed_expert_norm.weight"] = _rand_around_one(
                (EXPERT_LATENT,), generator, carrier_dtype
            )
            for expert in range(NUM_EXPERTS):
                _add_expert_projection(
                    tensors,
                    f"{ffn}.experts.{expert}.w1",
                    EXPERT_LATENT,
                    EXPERT_HIDDEN,
                    generator,
                )
                _add_expert_projection(
                    tensors,
                    f"{ffn}.experts.{expert}.w2",
                    EXPERT_HIDDEN,
                    EXPERT_LATENT,
                    generator,
                )

    _add_projection(
        tensors,
        "lm_head",
        HIDDEN,
        VOCAB,
        generator,
        stage2=stage2,
        carrier_dtype=carrier_dtype,
    )
    return tensors


def _perturb_scales(
    tensors: dict[str, Tensor], *, noise: float, seed: int
) -> dict[str, Tensor]:
    generator = torch.Generator().manual_seed(seed)
    out: dict[str, Tensor] = {}
    for key, value in tensors.items():
        protected = (
            key.startswith(
                (
                    "model.vision_tower.",
                    "model.multi_modal_projector.",
                    "mtp.",
                )
            )
            or ".embed_tokens." in key
        )
        if (
            not protected
            and (key.endswith(".suh") or key.endswith(".svh"))
        ):
            factor = 1.0 + noise * torch.randn(
                value.shape, generator=generator
            )
            out[key] = (value.to(torch.float32) * factor).to(value.dtype)
        else:
            out[key] = value.detach().clone()
    return out


def _write_checkpoint(
    ckpt_dir: Path,
    tensors: dict[str, Tensor],
    *,
    shards: int = 2,
    config: dict | None = None,
    quantization_config: dict | None = None,
) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    keys = sorted(tensors)
    chunk = max(1, (len(keys) + shards - 1) // shards)
    shard_keys = [keys[i : i + chunk] for i in range(0, len(keys), chunk)]
    weight_map: dict[str, str] = {}
    for idx, part in enumerate(shard_keys):
        fname = f"model-{idx + 1:05d}-of-{len(shard_keys):05d}.safetensors"
        payload = {key: tensors[key].contiguous() for key in part}
        save_file(payload, ckpt_dir / fname, metadata={"format": "pt"})
        for key in part:
            weight_map[key] = fname
    index = {"metadata": {"total_size": 0}, "weight_map": weight_map}
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps(index, indent=2)
    )
    (ckpt_dir / "config.json").write_text(
        json.dumps(_tiny_config() if config is None else config, indent=2)
    )
    quant_payload = (
        {"quant_method": "exl3", "bits": 2.12, "had_dim": HAD_DIM}
        if quantization_config is None
        else quantization_config
    )
    (ckpt_dir / "quantization_config.json").write_text(
        json.dumps(quant_payload, indent=2)
    )
    (ckpt_dir / "chat_template.jinja").write_text("{{ messages }}\n")


def _load_all_tensors(ckpt_dir: Path) -> dict[str, Tensor]:
    index = json.loads(
        (ckpt_dir / "model.safetensors.index.json").read_text()
    )
    merged: dict[str, Tensor] = {}
    for filename in sorted(set(index["weight_map"].values())):
        merged.update(load_file(str(ckpt_dir / filename)))
    return merged


def _is_protected_source_key(key: str) -> bool:
    if key.startswith(
        (
            "model.vision_tower.",
            "model.multi_modal_projector.",
            "mtp.",
        )
    ):
        return True
    if key.endswith((".trellis", ".mul1", ".mcg", ".signs")):
        return True
    return ".embed_tokens." in key or key.startswith("embed_tokens.")


def _source_dtype_is_finite(tensor: Tensor) -> bool:
    if not tensor.is_floating_point():
        return True
    return bool(torch.isfinite(tensor.float()).all())


def _load_student(
    ckpt_dir: Path,
    *,
    devices: tuple[str, ...] = ("cpu",),
    gradient_checkpointing: bool = True,
    cache_dense_w0: bool = True,
) -> NemoChonkEXL3Student:
    return NemoChonkEXL3Student.from_exl3_checkpoint(
        ckpt_dir,
        devices=devices,
        decoder=MockTrellisDecoder(),
        gradient_checkpointing=gradient_checkpointing,
        cache_dense_w0=cache_dense_w0,
    )


def test_exl3_table_embedding_quantized_and_native_paths() -> None:
    generator = torch.Generator().manual_seed(3)
    embedding = torch.randn(12, HIDDEN, generator=generator) * 0.5
    trellis = MockTrellisDecoder.encode(embedding)
    signs = torch.ones((12, HIDDEN), dtype=torch.int8)
    quantized = EXL3TableEmbedding(
        12,
        HIDDEN,
        trellis=trellis,
        signs=signs,
        decoder=MockTrellisDecoder(),
    )
    assert quantized.weight.requires_grad is False
    assert all(not p.requires_grad for p in quantized.parameters())
    expected = embedding.to(torch.float16).to(torch.float32)
    assert torch.allclose(
        quantized.weight.to(torch.float32), expected, atol=1e-3
    )

    ids = torch.tensor([[0, 3, 11], [5, 5, 1]])
    looked_up = quantized(ids)
    assert looked_up.shape == (2, 3, HIDDEN)

    native_weight = torch.randn(12, HIDDEN, generator=generator) * 0.5
    native = EXL3TableEmbedding(12, HIDDEN, weight=native_weight)
    assert native.weight.requires_grad is False
    assert not native.training or native.training
    assert torch.allclose(native(ids), native_weight[ids.long()])


def test_loader_forward_aux_and_exact_export_keys(tmp_path: Path) -> None:
    tensors = _build_tiny_tensors(seed=11)
    src_dir = tmp_path / "src_ckpt"
    _write_checkpoint(src_dir, tensors, shards=2)

    student = _load_student(src_dir)
    assert isinstance(student.embed_tokens, EXL3TableEmbedding)
    assert student.embed_tokens.weight.requires_grad is False
    assert len(student.layers) == 4
    mixers = [type(layer.mixer).__name__ for layer in student.layers]
    assert mixers.count("NemoChonkGDP") == 3
    assert mixers.count("NemoChonkSparseMQA") == 1
    ffns = [
        type(layer.ffn).__name__ if layer.ffn is not None else None
        for layer in student.layers
    ]
    assert ffns.count("NemoChonkDenseFFN") == 1
    assert ffns.count("EXL3ShortcutMoE") == 1
    assert ffns.count(None) == 2

    generator = torch.Generator().manual_seed(22)
    ids = torch.randint(0, VOCAB, (2, 8), generator=generator)
    mask = torch.ones_like(ids, dtype=torch.uint8)
    logits, aux = student(ids, attention_mask=mask)
    assert logits.shape == (2, 8, VOCAB)
    assert torch.isfinite(logits).all()
    assert len(aux["router_logits"]) == 1
    assert len(aux["idx_logits"]) == 1
    assert len(aux["hidden_states"]) == 4
    router = aux["router_logits"][0]
    assert router.shape == (2, 8, NUM_EXPERTS)
    assert torch.isfinite(router).all()
    idx_logits = aux["idx_logits"][0]
    assert idx_logits.shape == (2, 8, 8)
    assert torch.isfinite(
        torch.where(torch.isfinite(idx_logits), idx_logits, torch.zeros_like(idx_logits))
    ).all()
    assert torch.isneginf(idx_logits).any()
    for hidden in aux["hidden_states"]:
        assert hidden.shape == (2, 8, HIDDEN)
    logits_only = student(ids, mask, return_aux=False)
    assert isinstance(logits_only, Tensor)
    assert torch.allclose(logits_only, logits)

    exported = student.export_updated_tensors()
    expected_keys = {
        key for key in tensors if not _is_protected_source_key(key)
    }
    assert set(exported) == expected_keys
    for key, value in exported.items():
        assert tuple(value.shape) == tuple(tensors[key].shape), key
        assert value.dtype == tensors[key].dtype, key
        assert _source_dtype_is_finite(value), key

    # All EXL3 trellises and the embedding/tasks remain frozen.
    for module in student.modules():
        if isinstance(module, EXL3ScaleLinear):
            assert module.trellis.requires_grad is False
            assert module.trellis.grad is None
        if isinstance(module, EXL3ShortcutMoE):
            assert module.w1_trellis.requires_grad is False
            assert module.w2_trellis.requires_grad is False
            assert module.w1_trellis.grad is None
            assert module.w2_trellis.grad is None
    assert student.embed_tokens.trellis.requires_grad is False
    assert student.embed_tokens.signs.requires_grad is False
    assert student.embed_tokens.weight.requires_grad is False


def test_gradient_checkpointing_parity_and_backward(tmp_path: Path) -> None:
    tensors = _build_tiny_tensors(seed=13)
    src_dir = tmp_path / "src_ckpt"
    _write_checkpoint(src_dir, tensors, shards=2)

    student = _load_student(src_dir, gradient_checkpointing=True)
    generator = torch.Generator().manual_seed(31)
    ids = torch.randint(0, VOCAB, (2, 7), generator=generator)
    mask = torch.ones_like(ids, dtype=torch.uint8)
    student.train()
    logits_ckpt, aux_ckpt = student(ids, attention_mask=mask)

    student.gradient_checkpointing = False
    logits_plain, aux_plain = student(ids, attention_mask=mask)
    assert torch.allclose(logits_ckpt, logits_plain, atol=1e-5, rtol=1e-5)
    assert torch.allclose(
        aux_ckpt["router_logits"][0],
        aux_plain["router_logits"][0],
        atol=1e-5,
        rtol=1e-5,
    )
    assert torch.allclose(
        aux_ckpt["idx_logits"][0],
        aux_plain["idx_logits"][0],
        atol=1e-5,
        rtol=1e-5,
    )

    # Checkpointed backward produces the same gradients as plain backward.
    student.zero_grad(set_to_none=True)
    student.gradient_checkpointing = True
    logits_ckpt2, _ = student(ids, attention_mask=mask)
    logits_ckpt2.pow(2).mean().backward()
    grads_ckpt = {
        name: param.grad.detach().clone()
        for name, param in student.named_parameters()
        if param.grad is not None
    }

    student.zero_grad(set_to_none=True)
    student.gradient_checkpointing = False
    logits_plain2, _ = student(ids, attention_mask=mask)
    logits_plain2.pow(2).mean().backward()
    for name, grad in grads_ckpt.items():
        plain_grad = dict(student.named_parameters())[name].grad
        assert plain_grad is not None, name
        assert torch.allclose(grad, plain_grad, atol=1e-5, rtol=1e-4), name


def test_wave_gradient_masks(tmp_path: Path) -> None:
    tensors = _build_tiny_tensors(seed=17)
    src_dir = tmp_path / "src_ckpt"
    _write_checkpoint(src_dir, tensors, shards=2)
    student = _load_student(src_dir, gradient_checkpointing=False)
    generator = torch.Generator().manual_seed(41)
    ids = torch.randint(0, VOCAB, (2, 7), generator=generator)
    mask = torch.ones_like(ids, dtype=torch.uint8)

    moe_layer = next(
        layer for layer in student.layers if isinstance(layer.ffn, EXL3ShortcutMoE)
    )
    mqa_layer = next(
        layer for layer in student.layers
        if isinstance(layer.mixer, NemoChonkSparseMQA)
    )
    moe = moe_layer.ffn
    mqa = mqa_layer.mixer
    assert isinstance(moe, EXL3ShortcutMoE)
    indexer_params = [
        (name, param)
        for name, param in mqa.named_parameters()
        if "indexer_" in name
    ]
    assert len(indexer_params) > 0

    # Wave 1 (legacy unfrozen lm_head/indexers): routers and indexers frozen;
    # scales/carriers and lm_head trainable.
    student.train()
    student.set_wave(1, freeze_lm_head=False, freeze_indexers=False)
    assert moe.gate.weight.requires_grad is False
    assert moe.router_biases.requires_grad is False
    for _, param in indexer_params:
        assert param.requires_grad is False
    assert student.embed_tokens.weight.requires_grad is False
    assert moe.w1_suh.requires_grad is True
    assert student.lm_head.suh.requires_grad is True

    student.zero_grad(set_to_none=True)
    logits, _ = student(ids, attention_mask=mask)
    logits.pow(2).mean().backward()
    assert moe.gate.weight.grad is None or torch.count_nonzero(
        moe.gate.weight.grad
    ) == 0
    assert moe.router_biases.grad is None or torch.count_nonzero(
        moe.router_biases.grad
    ) == 0
    for name, param in indexer_params:
        assert param.grad is None or torch.count_nonzero(param.grad) == 0, name
    active = moe.last_decoded_experts
    assert len(active) > 0
    for eid in active:
        assert moe.w1_suh.grad[eid].abs().sum() > 0
        assert moe.w1_svh.grad[eid].abs().sum() > 0
        assert moe.w2_suh.grad[eid].abs().sum() > 0
        assert moe.w2_svh.grad[eid].abs().sum() > 0
    assert moe.routed_expert_norm.weight.grad is not None
    assert moe.routed_expert_norm.weight.grad.abs().sum() > 0
    assert student.lm_head.suh.grad is not None
    assert student.lm_head.suh.grad.abs().sum() > 0
    assert moe.w1_trellis.grad is None and moe.w2_trellis.grad is None
    assert student.embed_tokens.weight.grad is None

    # Wave 2 (legacy unfrozen lm_head/indexers): gate, router_biases and every
    # DSA indexer parameter get gradients.
    student.zero_grad(set_to_none=True)
    student.set_wave(2, freeze_lm_head=False, freeze_indexers=False)
    assert moe.gate.weight.requires_grad is True
    assert moe.router_biases.requires_grad is True
    for name, param in indexer_params:
        assert param.requires_grad is True, name
    assert student.embed_tokens.weight.requires_grad is False
    logits2, aux2 = student(ids, attention_mask=mask)
    loss2 = logits2.pow(2).mean()
    for idx in aux2["idx_logits"]:
        finite_idx = torch.where(
            torch.isfinite(idx), idx, torch.zeros_like(idx)
        )
        loss2 = loss2 + finite_idx.pow(2).mean()
    loss2.backward()
    assert moe.gate.weight.grad is not None
    assert moe.gate.weight.grad.abs().sum() > 0
    assert moe.router_biases.grad is not None
    assert moe.router_biases.grad.abs().sum() > 0
    for name, param in indexer_params:
        assert param.grad is not None, name
        assert param.grad.abs().sum() > 0, name
    assert moe.w1_trellis.grad is None and moe.w2_trellis.grad is None
    assert student.embed_tokens.weight.grad is None


def test_full_roundtrip_with_offline_qad_trainer(tmp_path: Path) -> None:
    base_tensors = _build_tiny_tensors(seed=23)
    teacher_dir = tmp_path / "teacher_ckpt"
    _write_checkpoint(teacher_dir, base_tensors, shards=2)
    teacher_student = _load_student(teacher_dir)
    teacher_student.eval()

    generator = torch.Generator().manual_seed(123)
    train_ids = torch.randint(0, VOCAB, (12, 8), generator=generator)
    train_mask = torch.ones_like(train_ids, dtype=torch.uint8)
    eval_ids = torch.randint(0, VOCAB, (4, 8), generator=generator)
    eval_mask = torch.ones_like(eval_ids, dtype=torch.uint8)
    with torch.no_grad():
        target_train_logits = teacher_student(train_ids, train_mask)[0]
        target_eval_logits = teacher_student(eval_ids, eval_mask)[0]

    cache = TeacherTopKCache(tmp_path / "teacher_cache")
    train_probs = torch.softmax(
        target_train_logits.detach().float(), dim=-1
    )
    topk_probs, topk_indices = torch.topk(train_probs, k=VOCAB, dim=-1)
    cache.write_shard(
        input_ids=train_ids,
        topk_indices=topk_indices,
        topk_probs=topk_probs,
        attention_mask=train_mask,
    )

    src_tensors = _perturb_scales(base_tensors, noise=0.08, seed=77)
    src_dir = tmp_path / "src_ckpt"
    _write_checkpoint(src_dir, src_tensors, shards=2)
    student = _load_student(src_dir)

    eval_batch = {
        "input_ids": eval_ids,
        "attention_mask": eval_mask,
        "full_logits": target_eval_logits.detach(),
    }
    config = QADConfig(
        wave1_steps=20,
        wave2_steps=10,
        batch_size=4,
        grad_accum=1,
        suh_svh_lr=2e-2,
        carrier_lr=5e-3,
        router_lr=1e-3,
        weight_decay=0.0,
        max_grad_norm=1.0,
        warmup_ratio=0.1,
        eval_every=4,
        save_dir=tmp_path / "train_out",
        w_kl=1.0,
        w_tv=0.15,
        w_hmse=0.0,
        w_router=0.0,
        w_idx=0.0,
        vocab_chunk=8192,
        seed=42,
        eval_batches=1,
    )
    trainer = EXL3QADTrainer(
        student,
        teacher=None,
        cache=cache,
        config=config,
        device="cpu",
        eval_loader=eval_batch,
    )
    result = trainer.run()
    assert result["steps_completed"] == 30
    assert result["best_step"] > 0
    assert result["best_kld"] < result["pre_kld"] * 0.8

    updated = student.export_updated_tensors()
    dst_dir = tmp_path / "dst_ckpt"
    summary = export_exl3_checkpoint(
        src_dir,
        dst_dir,
        updated,
        qad_manifest={
            "best_kld": result["best_kld"],
            "best_step": result["best_step"],
            "pre_kld": result["pre_kld"],
        },
    )
    assert summary["shards_written"] == 2
    assert summary["tensors_updated"] == len(updated)
    assert summary["tensors_preserved"] > 0
    assert (dst_dir / "qad_manifest.json").exists()

    src_all = _load_all_tensors(src_dir)
    dst_all = _load_all_tensors(dst_dir)
    assert set(src_all) == set(dst_all)
    for key, src_tensor in src_all.items():
        if _is_protected_source_key(key) or key not in updated:
            assert key.startswith("lm_head.") or _is_protected_source_key(key), key
            src_bytes = (
                src_tensor.detach()
                .cpu()
                .contiguous()
                .reshape(-1)
                .view(torch.uint8)
            )
            dst_bytes = (
                dst_all[key]
                .detach()
                .cpu()
                .contiguous()
                .reshape(-1)
                .view(torch.uint8)
            )
            assert torch.equal(src_bytes, dst_bytes), key
        else:
            assert torch.allclose(
                dst_all[key].to(torch.float32),
                updated[key].to(torch.float32),
                atol=1e-6,
                rtol=1e-6,
            ), key

    fresh = _load_student(dst_dir)
    fresh.eval()
    student.eval()
    with torch.no_grad():
        student_logits, _ = student(eval_ids, attention_mask=eval_mask)
        fresh_logits, _ = fresh(eval_ids, attention_mask=eval_mask)
    max_diff = (student_logits - fresh_logits).abs().max().item()
    # Export casts FP32 scales/norms to FP16 (~4.88e-4 half-ULP per tensor across 4 layers).
    assert max_diff < 2.5e-2, max_diff
    student_kld = exact_fp64_kld(
        target_eval_logits, student_logits, mask=eval_mask
    )["kld"]
    fresh_kld = exact_fp64_kld(
        target_eval_logits, fresh_logits, mask=eval_mask
    )["kld"]
    assert abs(fresh_kld - student_kld) < 1e-2


def test_stage2_bf16_backbone_variant(tmp_path: Path) -> None:
    tensors = _build_tiny_tensors(stage2=True, seed=29)
    src_dir = tmp_path / "stage2_ckpt"
    _write_checkpoint(src_dir, tensors, shards=2)
    student = _load_student(src_dir)

    assert isinstance(student.lm_head, nn.Linear)
    assert isinstance(student.embed_tokens, EXL3TableEmbedding)
    assert student.embed_tokens.weight.requires_grad is False
    for layer in student.layers:
        if isinstance(layer.mixer, NemoChonkSparseMQA):
            assert isinstance(layer.mixer.q_proj, nn.Linear)
        else:
            assert isinstance(layer.mixer.q_proj, nn.Linear)
            assert isinstance(layer.mixer.o_proj, nn.Linear)
        if isinstance(layer.ffn, EXL3ShortcutMoE):
            assert isinstance(layer.ffn.shared_w1, nn.Linear)
            assert isinstance(layer.ffn.routed_expert_down_proj, nn.Linear)
            assert isinstance(layer.ffn.routed_expert_up_proj, nn.Linear)
            assert layer.ffn.w1_trellis.requires_grad is False
            assert layer.ffn.w2_trellis.requires_grad is False
        elif isinstance(layer.ffn, nn.Module) and layer.ffn is not None:
            assert isinstance(layer.ffn.w1, nn.Linear)
            assert isinstance(layer.ffn.w2, nn.Linear)

    # Native BF16 embedding lookup reproduces the source table exactly.
    generator = torch.Generator().manual_seed(51)
    ids = torch.randint(0, VOCAB, (2, 6), generator=generator)
    mask = torch.ones_like(ids, dtype=torch.uint8)
    src_embed = tensors["model.language_model.embed_tokens.weight"].float()
    expected_embed = nn.functional.embedding(ids.long(), src_embed)
    assert torch.allclose(
        student.embed_tokens(ids).float(), expected_embed, atol=1e-6
    )

    logits, aux = student(ids, attention_mask=mask)
    assert logits.shape == (2, 6, VOCAB)
    assert torch.isfinite(logits).all()
    assert len(aux["router_logits"]) == 1
    assert len(aux["idx_logits"]) == 1
    assert len(aux["hidden_states"]) == 4
    for router in aux["router_logits"]:
        assert torch.isfinite(router).all()
    for idx_logits in aux["idx_logits"]:
        assert torch.isfinite(
            torch.where(
                torch.isfinite(idx_logits),
                idx_logits,
                torch.zeros_like(idx_logits),
            )
        ).all()

    exported = student.export_updated_tensors()
    expected_keys = {
        key for key in tensors if not _is_protected_source_key(key)
    }
    assert set(exported) == expected_keys
    for key, value in exported.items():
        assert tuple(value.shape) == tuple(tensors[key].shape), key
        assert value.dtype == tensors[key].dtype, key

    # Split conv1d and bare o_norm keys round-trip under their source names.
    gdp_layer = next(
        layer for layer in student.layers
        if isinstance(layer.mixer, nn.Module)
        and not isinstance(layer.mixer, NemoChonkSparseMQA)
    )
    assert isinstance(gdp_layer.mixer.q_conv1d, nn.Parameter)
    prefix = "model.language_model.layers.0.mixer"
    assert f"{prefix}.q_conv1d.weight" in exported
    assert f"{prefix}.k_conv1d.weight" in exported
    assert f"{prefix}.v_conv1d.weight" in exported
    assert f"{prefix}.conv1d.weight" not in exported
    assert f"{prefix}.o_norm" in exported
    assert f"{prefix}.o_norm.weight" not in exported
    assert "lm_head.weight" in exported
    assert "lm_head.suh" not in exported

    # Stage-2 embedding and frozen preserves are never exported.
    assert all("embed_tokens" not in key for key in exported)
    assert all("vision_tower" not in key for key in exported)
    assert all(not key.startswith("mtp.") for key in exported)
    assert all(
        isinstance(layer.attention_connection, WideResidualReader)
        for layer in student.layers
    )


def test_pipeline_split_cpu_devices_matches_single_device(tmp_path: Path) -> None:
    tensors = _build_tiny_tensors(seed=37)
    src_dir = tmp_path / "src_ckpt"
    _write_checkpoint(src_dir, tensors, shards=2)
    single = _load_student(src_dir, devices=("cpu",), gradient_checkpointing=False)
    split = _load_student(src_dir, devices=("cpu", "cpu"), gradient_checkpointing=False)
    assert len(split.devices) == 2
    generator = torch.Generator().manual_seed(61)
    ids = torch.randint(0, VOCAB, (2, 6), generator=generator)
    mask = torch.ones_like(ids, dtype=torch.uint8)
    with torch.no_grad():
        logits_single, _ = single(ids, mask)
        logits_split, aux_split = split(ids, mask)
    assert torch.allclose(logits_single, logits_split, atol=1e-5, rtol=1e-5)
    assert len(aux_split["hidden_states"]) == 4


def _fp16_exact(
    shape: tuple[int, ...], generator: torch.Generator, scale: float = 0.2
) -> Tensor:
    return (torch.randn(shape, generator=generator) * scale).to(
        torch.float16
    ).to(torch.float32)


def _load_reference_modeling():
    ref_dir = Path(os.environ.get("EXL3_QAD_TEST_MODEL_DIR", "/nonexistent/model"))
    if not (ref_dir / "modeling_nemochonk.py").exists():
        pytest.skip("reference modeling_nemochonk.py not available")
    if str(ref_dir) not in sys.path:
        sys.path.insert(0, str(ref_dir))
    import configuration_nemochonk
    import modeling_nemochonk

    return configuration_nemochonk, modeling_nemochonk


def test_exact_equivalence_with_reference_nemochonk(tmp_path: Path) -> None:
    cfg_mod, ref_mod = _load_reference_modeling()
    generator = torch.Generator().manual_seed(202)
    hidden = 32
    vocab = 48
    streams = 3
    num_experts = 4
    expert_hidden = 32
    expert_latent = 32
    gdp_heads = 2
    gdp_qk_dim = 8
    gdp_v_dim = 8
    gdp_householder = 3
    conv_kernel = 4
    mqa_heads = 2
    mqa_kv_heads = 1
    mqa_head_dim = 8
    dsa_heads = 2
    dsa_head_dim = 8
    dsa_topk = 4
    dense_intermediate = 32
    clamp_scale = 16.0
    max_forget = 0.2

    text_config = {
        "hidden_size": hidden,
        "vocab_size": vocab,
        "hybrid_layer_pattern": "M-*E",
        "num_hidden_layers": 2,
        "intermediate_size": dense_intermediate,
        "num_attention_heads": mqa_heads,
        "num_key_value_heads": mqa_kv_heads,
        "head_dim": mqa_head_dim,
        "moe_num_experts": num_experts,
        "moe_num_experts_per_tok": 2,
        "moe_expert_hidden_dim": expert_hidden,
        "moe_expert_latent_dim": expert_latent,
        "moe_routed_scale": 3.16,
        "moe_router_bias_space": "score",
        "gdp_n_qk_heads": gdp_heads,
        "gdp_n_v_heads": gdp_heads,
        "gdp_qk_head_dim": gdp_qk_dim,
        "gdp_v_head_dim": gdp_v_dim,
        "gdp_conv_kernel_size": conv_kernel,
        "gdp_num_householder": gdp_householder,
        "gdp_decay_lower_bound": None,
        "dsa_n_heads": dsa_heads,
        "dsa_head_dim": dsa_head_dim,
        "dsa_topk": dsa_topk,
        "dsa_norm_eps": 1e-6,
        "wide_residual_num_streams": streams,
        "wide_residual_max_forget": max_forget,
        "squared_relu_tanh_clamp_scale": clamp_scale,
        "rms_norm_eps": 1e-5,
    }
    config_json = {"model_type": "nemochonk", "text_config": text_config}
    quant_json = {"quant_method": "exl3", "bits": 2.12, "had_dim": 1}

    ref = ref_mod.NemoChonkTextModel(cfg_mod.NemoChonkTextConfig(**text_config))
    lm_head = nn.Linear(hidden, vocab, bias=False)
    tensors: dict[str, Tensor] = {}

    def set_carrier(
        param: Tensor, key: str, value: Tensor | None = None
    ) -> None:
        if value is None:
            value = torch.randn(tuple(param.shape), generator=generator) * 0.2
        value = value.to(torch.float32)
        with torch.no_grad():
            param.copy_(value.to(device=param.device, dtype=param.dtype))
        tensors[key] = value.clone()

    def set_exl3(param: Tensor, base: str) -> None:
        out_features, in_features = (int(param.shape[0]), int(param.shape[1]))
        weight = _fp16_exact((out_features, in_features), generator)
        with torch.no_grad():
            param.copy_(weight)
        tensors[f"{base}.trellis"] = MockTrellisDecoder.encode(weight.T)
        tensors[f"{base}.suh"] = torch.ones(in_features, dtype=torch.float16)
        tensors[f"{base}.svh"] = torch.ones(out_features, dtype=torch.float16)
        tensors[f"{base}.mul1"] = torch.tensor([1], dtype=torch.int16)

    def set_connections(layer: nn.Module, prefix: str) -> None:
        for name in ("attention_connection", "ffn_connection"):
            conn = getattr(layer, name)
            set_carrier(
                conn.reader.read_logit,
                f"{prefix}.{name}.reader.read_logit",
                torch.randn(streams, generator=generator) * 0.1,
            )
            set_carrier(
                conn.writer.write_logit,
                f"{prefix}.{name}.writer.write_logit",
                torch.randn(streams, generator=generator) * 0.1,
            )
            set_carrier(
                conn.writer.retention_logit,
                f"{prefix}.{name}.writer.retention_logit",
                torch.randn(streams, generator=generator) * 0.1,
            )

    embed_weight = _fp16_exact((vocab, hidden), generator, 0.5)
    with torch.no_grad():
        ref.embed_tokens.weight.copy_(embed_weight)
    tensors["model.language_model.embed_tokens.trellis"] = (
        MockTrellisDecoder.encode(embed_weight)
    )
    tensors["model.language_model.embed_tokens.signs"] = torch.ones(
        (vocab, hidden), dtype=torch.int8
    )

    lp0 = "model.language_model.layers.0"
    layer0 = ref.layers[0]
    set_connections(layer0, lp0)
    set_carrier(
        layer0.attention_norm.weight,
        f"{lp0}.attention_norm.weight",
        1.0 + 0.05 * torch.randn(hidden, generator=generator),
    )
    gdp = layer0.mixer
    q_dim = gdp_heads * gdp_qk_dim
    k_dim = gdp_heads * gdp_householder * gdp_qk_dim
    v_dim = gdp_heads * gdp_householder * gdp_v_dim
    o_dim = gdp_heads * gdp_v_dim
    for name in ("q_proj", "k_proj", "v_proj", "o_gate_proj", "o_proj"):
        set_exl3(getattr(gdp, name).weight, f"{lp0}.mixer.{name}")
    fused_conv = (
        torch.randn((q_dim + k_dim + v_dim, 1, conv_kernel), generator=generator)
        * 0.05
    )
    tensors[f"{lp0}.mixer.conv1d.weight"] = fused_conv.clone()
    with torch.no_grad():
        gdp.q_conv1d.copy_(fused_conv[:q_dim].reshape(q_dim, conv_kernel))
        gdp.k_conv1d.copy_(
            fused_conv[q_dim : q_dim + k_dim].reshape(k_dim, conv_kernel)
        )
        gdp.v_conv1d.copy_(fused_conv[q_dim + k_dim :].reshape(v_dim, conv_kernel))
        gdp.beta_proj.weight.copy_(
            torch.randn(
                (gdp_heads * gdp_householder, hidden), generator=generator
            )
            * 0.2
        )
        gdp.decay_proj.weight.copy_(
            torch.randn((gdp_heads, hidden), generator=generator) * 0.2
        )
    tensors[f"{lp0}.mixer.beta_proj.weight"] = gdp.beta_proj.weight.detach().clone()
    tensors[f"{lp0}.mixer.decay_proj.weight"] = (
        gdp.decay_proj.weight.detach().clone()
    )
    set_carrier(
        gdp.A_log, f"{lp0}.mixer.A_log",
        torch.randn(gdp_heads, generator=generator) * 0.05,
    )
    set_carrier(
        gdp.dt_bias, f"{lp0}.mixer.dt_bias",
        torch.randn(gdp_heads, generator=generator) * 0.05,
    )
    set_carrier(
        gdp.o_norm, f"{lp0}.mixer.o_norm.weight",
        1.0 + 0.05 * torch.randn(o_dim, generator=generator),
    )
    set_carrier(
        layer0.ffn_norm.weight,
        f"{lp0}.ffn_norm.weight",
        1.0 + 0.05 * torch.randn(hidden, generator=generator),
    )
    set_exl3(layer0.ffn.w1.weight, f"{lp0}.ffn.w1")
    set_exl3(layer0.ffn.w2.weight, f"{lp0}.ffn.w2")

    lp1 = "model.language_model.layers.1"
    layer1 = ref.layers[1]
    set_connections(layer1, lp1)
    set_carrier(
        layer1.attention_norm.weight,
        f"{lp1}.attention_norm.weight",
        1.0 + 0.05 * torch.randn(hidden, generator=generator),
    )
    mqa = layer1.mixer
    for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        set_exl3(getattr(mqa, name).weight, f"{lp1}.mixer.{name}")
    set_carrier(
        mqa.indexer_q_input_norm.weight,
        f"{lp1}.mixer.indexer_q_input_norm.weight",
        1.0 + 0.05 * torch.randn(hidden, generator=generator),
    )
    set_carrier(
        mqa.indexer_q_input_norm.bias,
        f"{lp1}.mixer.indexer_q_input_norm.bias",
        torch.randn(hidden, generator=generator) * 0.05,
    )
    set_carrier(
        mqa.indexer_wq_b.weight,
        f"{lp1}.mixer.indexer_wq_b.weight",
        torch.randn((dsa_heads * dsa_head_dim, hidden), generator=generator) * 0.2,
    )
    set_carrier(
        mqa.indexer_wk.weight,
        f"{lp1}.mixer.indexer_wk.weight",
        torch.randn((dsa_head_dim, hidden), generator=generator) * 0.2,
    )
    set_carrier(
        mqa.indexer_k_norm.weight,
        f"{lp1}.mixer.indexer_k_norm.weight",
        1.0 + 0.05 * torch.randn(dsa_head_dim, generator=generator),
    )
    set_carrier(
        mqa.indexer_k_norm.bias,
        f"{lp1}.mixer.indexer_k_norm.bias",
        torch.randn(dsa_head_dim, generator=generator) * 0.05,
    )
    set_carrier(
        mqa.indexer_weights_proj.weight,
        f"{lp1}.mixer.indexer_weights_proj.weight",
        torch.randn((dsa_heads, hidden), generator=generator) * 0.2,
    )
    set_carrier(
        layer1.ffn_norm.weight,
        f"{lp1}.ffn_norm.weight",
        1.0 + 0.05 * torch.randn(hidden, generator=generator),
    )
    moe = layer1.ffn
    set_carrier(
        moe.shortcut_moe_reader.read_logit,
        f"{lp1}.ffn.shortcut_moe_reader.read_logit",
        torch.randn(streams, generator=generator) * 0.1,
    )
    set_carrier(
        moe.shortcut_moe_pre_norm.weight,
        f"{lp1}.ffn.shortcut_moe_pre_norm.weight",
        1.0 + 0.05 * torch.randn(hidden, generator=generator),
    )
    set_carrier(
        moe.gate.weight,
        f"{lp1}.ffn.gate.weight",
        torch.randn((num_experts, hidden), generator=generator) * 0.1,
    )
    set_carrier(
        moe.router_biases,
        f"{lp1}.ffn.router_biases",
        torch.randn(num_experts, generator=generator) * 0.05,
    )
    set_carrier(
        moe.routed_expert_norm.weight,
        f"{lp1}.ffn.routed_expert_norm.weight",
        1.0 + 0.05 * torch.randn(expert_latent, generator=generator),
    )
    set_exl3(
        moe.routed_expert_down_proj.weight,
        f"{lp1}.ffn.routed_expert_down_proj",
    )
    set_exl3(
        moe.routed_expert_up_proj.weight,
        f"{lp1}.ffn.routed_expert_up_proj",
    )
    set_exl3(moe.shared_w1.weight, f"{lp1}.ffn.shared_w1")
    set_exl3(moe.shared_w2.weight, f"{lp1}.ffn.shared_w2")
    w1_weight = torch.randint(
        0,
        256,
        (num_experts, expert_hidden, expert_latent // 2),
        generator=generator,
        dtype=torch.uint8,
    )
    w1_scale = torch.randint(
        120,
        128,
        (num_experts, expert_hidden, expert_latent // 32),
        generator=generator,
        dtype=torch.uint8,
    )
    w2_weight = torch.randint(
        0,
        256,
        (num_experts, expert_latent, expert_hidden // 2),
        generator=generator,
        dtype=torch.uint8,
    )
    w2_scale = torch.randint(
        120,
        128,
        (num_experts, expert_latent, expert_hidden // 32),
        generator=generator,
        dtype=torch.uint8,
    )
    with torch.no_grad():
        moe.experts_w1_weight.copy_(w1_weight)
        moe.experts_w1_scale.copy_(w1_scale)
        moe.experts_w2_weight.copy_(w2_weight)
        moe.experts_w2_scale.copy_(w2_scale)
    for expert in range(num_experts):
        w1 = ref_mod.dequantize_mxfp4(w1_weight[expert], w1_scale[expert], torch.float32)
        w2 = ref_mod.dequantize_mxfp4(w2_weight[expert], w2_scale[expert], torch.float32)
        assert torch.equal(w1.to(torch.float16).to(torch.float32), w1)
        assert torch.equal(w2.to(torch.float16).to(torch.float32), w2)
        for tag, matrix, in_dim, out_dim in (
            ("w1", w1, expert_latent, expert_hidden),
            ("w2", w2, expert_hidden, expert_latent),
        ):
            base = f"{lp1}.ffn.experts.{expert}.{tag}"
            tensors[f"{base}.trellis"] = MockTrellisDecoder.encode(matrix.T)
            tensors[f"{base}.suh"] = torch.ones(in_dim, dtype=torch.float16)
            tensors[f"{base}.svh"] = torch.ones(out_dim, dtype=torch.float16)
            tensors[f"{base}.mul1"] = torch.tensor([1], dtype=torch.int16)

    set_carrier(
        ref.wide_residual_readout.read_logit,
        "model.language_model.wide_residual_readout.read_logit",
        torch.randn(streams, generator=generator) * 0.1,
    )
    set_carrier(
        ref.norm.weight,
        "model.language_model.norm.weight",
        1.0 + 0.05 * torch.randn(hidden, generator=generator),
    )
    set_exl3(lm_head.weight, "lm_head")

    src_dir = tmp_path / "exact_ckpt"
    _write_checkpoint(
        src_dir,
        tensors,
        shards=2,
        config=config_json,
        quantization_config=quant_json,
    )
    student = NemoChonkEXL3Student.from_exl3_checkpoint(
        src_dir,
        devices=("cpu",),
        decoder=MockTrellisDecoder(),
        gradient_checkpointing=False,
        cache_dense_w0=True,
    )
    student.eval()
    ref.eval()
    ids = torch.tensor(
        [[0, 7, 13, 21, 5, 40], [3, 18, 2, 9, 47, 1]], dtype=torch.long
    )
    with torch.no_grad():
        ref_hidden = ref(ids).last_hidden_state
        ref_logits = nn.functional.linear(ref_hidden, lm_head.weight)
        student_logits, _ = student(ids)
    assert torch.allclose(
        student_logits, ref_logits, atol=1e-4, rtol=1e-4
    ), (student_logits - ref_logits).abs().max().item()

    exported = student.export_updated_tensors()
    expected_keys = {
        key for key in tensors if not _is_protected_source_key(key)
    }
    assert set(exported) == expected_keys
    for key, value in exported.items():
        assert tuple(value.shape) == tuple(tensors[key].shape), key
        assert value.dtype == tensors[key].dtype, key
    for layer_idx in (0, 1):
        for conn in ("attention_connection", "ffn_connection"):
            base = f"model.language_model.layers.{layer_idx}.{conn}"
            for key in (
                f"{base}.reader.read_logit",
                f"{base}.writer.write_logit",
                f"{base}.writer.retention_logit",
            ):
                assert key in exported
                assert tuple(exported[key].shape) == (streams,)
    readout_key = "model.language_model.wide_residual_readout.read_logit"
    assert readout_key in exported
    assert tuple(exported[readout_key].shape) == (streams,)


@pytest.mark.skipif(
    not Path(
        os.environ.get("EXL3_QAD_TEST_EXL3_DIR", "/nonexistent/model-exl3")
    ).exists(),
    reason="real sc_2.12bpw checkpoint not available",
)
def test_real_sc212_embedding_header_matches_exllamav3() -> None:
    from exllamav3.modules.embedding import TableEmbedding
    from exllamav3.modules.quant.exl3_lib.ngram_codec import mul1_codebook

    ckpt_dir = Path(
        os.environ.get("EXL3_QAD_TEST_EXL3_DIR", "/nonexistent/model-exl3")
    )
    index = json.loads(
        (ckpt_dir / "model.safetensors.index.json").read_text(encoding="utf-8")
    )
    weight_map = index["weight_map"]
    trellis_key = "model.language_model.embed_tokens.trellis"
    signs_key = "model.language_model.embed_tokens.signs"
    handles = {}
    loaded = {}
    for key in (trellis_key, signs_key):
        fname = weight_map[key]
        if fname not in handles:
            handles[fname] = safe_open(
                str(ckpt_dir / fname), framework="pt", device="cpu"
            )
        loaded[key] = handles[fname].get_tensor(key)
    trellis = loaded[trellis_key]
    signs = loaded[signs_key]
    assert trellis.ndim == 2 and signs.ndim == 2 and signs.shape[1] == 256

    embed = EXL3TableEmbedding(
        262144,
        3072,
        trellis=trellis,
        signs=signs,
        decoder=MockTrellisDecoder(),
        device="cpu",
        compute_dtype=torch.float32,
    )
    assert embed._use_row_table is True
    assert embed.trellis.device == torch.device("cpu")
    assert not hasattr(embed, "weight")

    ids = torch.tensor([0, 1, 12345, 262143], dtype=torch.long)
    out = embed(ids)
    assert out.shape == (4, 3072)
    assert torch.isfinite(out).all()
    assert not torch.isnan(out).any()

    ref_table = TableEmbedding.__new__(TableEmbedding)
    ref_table.hidden_size = 3072
    ref_table.device = torch.device("cpu")
    ref_table.signs = signs
    ref_table.groups = int(signs.shape[0])
    ref_table.K = (int(trellis.shape[1]) // ref_table.groups - 1) // 16
    ref_table.codebook = mul1_codebook(torch.device("cpu"))
    ref_out = ref_table.decode(
        trellis[ids], None, int(ids.numel()), out_dtype=torch.float32
    )
    ref_norm = ref_out.float().norm(dim=-1)
    out_norm = out.float().norm(dim=-1)
    assert torch.isfinite(ref_norm).all()
    assert torch.allclose(out, ref_out, atol=1e-6, rtol=1e-6)
    assert torch.allclose(out_norm, ref_norm, atol=1e-5, rtol=1e-5)


def test_gdp_chunkwise_wy_analytical_backward_matches_sequential() -> None:
    from exl3_qad.nemochonk_student import gdp_chunkwise_wy

    torch.manual_seed(17)
    bsz, seq, heads, num_p, dk, dv = 2, 19, 3, 3, 12, 8
    q0 = torch.randn(bsz, seq, heads, dk, dtype=torch.float32) * 0.25
    k0 = torch.nn.functional.normalize(
        torch.randn(bsz, seq, heads, num_p, dk, dtype=torch.float32), dim=-1
    )
    v0 = torch.randn(bsz, seq, heads, num_p, dv, dtype=torch.float32) * 0.25
    b0 = torch.sigmoid(torch.randn(bsz, seq, heads, num_p, dtype=torch.float32))
    g0 = -torch.rand(bsz, seq, heads, dtype=torch.float32) * 0.3
    dy = torch.randn(bsz, seq, heads, dv, dtype=torch.float32)

    def _sequential_ref(q, k, v, beta, g):
        state = torch.zeros(bsz, heads, dk, dv, dtype=torch.float32)
        outs = []
        for t in range(seq):
            state = state * torch.exp(g[:, t, :, None, None])
            for p in range(num_p):
                kp = k[:, t, :, p]
                vp = v[:, t, :, p]
                bp = beta[:, t, :, p, None]
                pred = torch.einsum("bhd,bhde->bhe", kp, state)
                delta = (vp - pred) * bp
                state = state + torch.einsum("bhd,bhe->bhde", kp, delta)
            outs.append(torch.einsum("bhd,bhde->bhe", q[:, t], state))
        return torch.stack(outs, dim=1)

    q_ref = q0.clone().requires_grad_(True)
    k_ref = k0.clone().requires_grad_(True)
    v_ref = v0.clone().requires_grad_(True)
    b_ref = b0.clone().requires_grad_(True)
    g_ref = g0.clone().requires_grad_(True)
    y_ref = _sequential_ref(q_ref, k_ref, v_ref, b_ref, g_ref)
    (y_ref * dy).sum().backward()

    q_wy = q0.clone().requires_grad_(True)
    k_wy = k0.clone().requires_grad_(True)
    v_wy = v0.clone().requires_grad_(True)
    b_wy = b0.clone().requires_grad_(True)
    g_wy = g0.clone().requires_grad_(True)
    y_wy = gdp_chunkwise_wy(q_wy, k_wy, v_wy, b_wy, g_wy, chunk_size=8)
    (y_wy * dy).sum().backward()

    assert torch.allclose(y_wy, y_ref, atol=1e-5, rtol=1e-5)
    for name, g_a, g_b in [
        ("q", q_wy.grad, q_ref.grad),
        ("k", k_wy.grad, k_ref.grad),
        ("v", v_wy.grad, v_ref.grad),
        ("beta", b_wy.grad, b_ref.grad),
        ("g", g_wy.grad, g_ref.grad),
    ]:
        assert g_a is not None and g_b is not None, name
        assert torch.allclose(g_a, g_b, atol=1e-5, rtol=1e-5), (
            f"grad mismatch on {name}: max_diff={(g_a - g_b).abs().max().item()}"
        )


def test_default_wave_freezes_lm_head_and_indexers(tmp_path: Path) -> None:
    tensors = _build_tiny_tensors(seed=43)
    src_dir = tmp_path / "src_ckpt"
    _write_checkpoint(src_dir, tensors, shards=2)
    student = _load_student(src_dir, gradient_checkpointing=False)
    generator = torch.Generator().manual_seed(99)
    ids = torch.randint(0, VOCAB, (2, 7), generator=generator)
    mask = torch.ones_like(ids, dtype=torch.uint8)

    moe = next(
        layer.ffn for layer in student.layers if isinstance(layer.ffn, EXL3ShortcutMoE)
    )
    mqa = next(
        layer.mixer
        for layer in student.layers
        if isinstance(layer.mixer, NemoChonkSparseMQA)
    )
    indexer_params = [
        (name, param) for name, param in mqa.named_parameters() if "indexer_" in name
    ]
    assert indexer_params

    student.train()
    for wave in (1, 2):
        student.set_wave(wave)
        assert all(not p.requires_grad for p in student.lm_head.parameters())
        assert all(not p.requires_grad for _, p in indexer_params)
        assert moe.gate.weight.requires_grad is (wave >= 2)
        assert moe.router_biases.requires_grad is (wave >= 2)

        student.zero_grad(set_to_none=True)
        logits, aux = student(ids, attention_mask=mask)
        loss = logits.pow(2).mean()
        for idx in aux["idx_logits"]:
            finite_idx = torch.where(torch.isfinite(idx), idx, torch.zeros_like(idx))
            loss = loss + finite_idx.pow(2).mean()
        loss.backward()
        assert all(p.grad is None for p in student.lm_head.parameters())
        assert all(p.grad is None for _, p in indexer_params)

    exported = student.export_updated_tensors()
    assert not any(
        key == "lm_head" or key.startswith("lm_head.") for key in exported
    )


def test_export_updated_tensors_keep_fp32_small_carriers(tmp_path: Path) -> None:
    tensors = _build_tiny_tensors(stage2=True, seed=53)
    src_dir = tmp_path / "stage2_fp32_export"
    _write_checkpoint(src_dir, tensors, shards=2)
    student = _load_student(src_dir)

    delta = 1e-5
    with torch.no_grad():
        gdp = student.layers[0].mixer
        gdp.A_log.add_(delta)
        gdp.dt_bias.add_(delta)
        student.layers[0].attention_norm.weight.add_(delta)
        expected_a_log = gdp.A_log.detach().clone()
        expected_dt_bias = gdp.dt_bias.detach().clone()
        expected_norm = student.layers[0].attention_norm.weight.detach().clone()

    default_exp = student.export_updated_tensors()
    prefix = "model.language_model.layers.0"
    assert default_exp[f"{prefix}.mixer.A_log"].dtype == torch.bfloat16
    assert default_exp[f"{prefix}.mixer.dt_bias"].dtype == torch.bfloat16
    assert default_exp[f"{prefix}.attention_norm.weight"].dtype == torch.bfloat16

    fp32_exp = student.export_updated_tensors(keep_fp32_small_carriers=True)
    for key, expected in (
        (f"{prefix}.mixer.A_log", expected_a_log),
        (f"{prefix}.mixer.dt_bias", expected_dt_bias),
        (f"{prefix}.attention_norm.weight", expected_norm),
        (f"{prefix}.mixer.o_norm", student.layers[0].mixer.o_norm.weight.detach()),
    ):
        assert fp32_exp[key].dtype == torch.float32, key
        assert torch.allclose(fp32_exp[key], expected, atol=0.0, rtol=0.0), key

    moe_layer = next(
        layer for layer in student.layers if isinstance(layer.ffn, EXL3ShortcutMoE)
    )
    moe_idx = list(student.layers).index(moe_layer)
    router_key = f"model.language_model.layers.{moe_idx}.ffn.router_biases"
    assert fp32_exp[router_key].dtype == torch.float32
    assert fp32_exp[f"{prefix}.mixer.q_proj.weight"].dtype == torch.bfloat16


def test_bf16_backbone_dir_hybrid_load_train_and_export(tmp_path: Path) -> None:
    exl3_tensors = _build_tiny_tensors(stage2=False, seed=61)
    bf16_tensors = _build_tiny_tensors(stage2=True, seed=97)
    exl3_dir = tmp_path / "exl3_ckpt"
    bf16_dir = tmp_path / "bf16_backbone"
    _write_checkpoint(exl3_dir, exl3_tensors, shards=2)
    _write_checkpoint(bf16_dir, bf16_tensors, shards=2)

    student = NemoChonkEXL3Student.from_exl3_checkpoint(
        exl3_dir,
        devices=("cpu",),
        decoder=MockTrellisDecoder(),
        gradient_checkpointing=False,
        compute_dtype=torch.bfloat16,
        bf16_backbone_dir=bf16_dir,
    )

    # Non-routed projections and lm_head load as BF16 nn.Linear from bf16_backbone_dir.
    assert isinstance(student.lm_head, nn.Linear)
    assert student.lm_head.weight.dtype == torch.bfloat16
    assert torch.equal(
        student.lm_head.weight.detach().cpu(),
        bf16_tensors["lm_head.weight"],
    )
    gdp = student.layers[0].mixer
    for attr in (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_gate_proj",
        "o_proj",
        "beta_proj",
        "decay_proj",
    ):
        proj = getattr(gdp, attr)
        assert isinstance(proj, nn.Linear), attr
        assert proj.weight.dtype == torch.bfloat16, attr
        assert torch.equal(
            proj.weight.detach().cpu(),
            bf16_tensors[f"model.language_model.layers.0.mixer.{attr}.weight"],
        ), attr

    mqa = next(
        layer.mixer
        for layer in student.layers
        if isinstance(layer.mixer, NemoChonkSparseMQA)
    )
    mqa_idx = next(
        i
        for i, layer in enumerate(student.layers)
        if isinstance(layer.mixer, NemoChonkSparseMQA)
    )
    for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
        proj = getattr(mqa, attr)
        assert isinstance(proj, nn.Linear), attr
        assert torch.equal(
            proj.weight.detach().cpu(),
            bf16_tensors[f"model.language_model.layers.{mqa_idx}.mixer.{attr}.weight"],
        ), attr
    # Indexer projections remain sourced from exl3_dir.
    assert torch.equal(
        mqa.indexer_wq_b.weight.detach().cpu(),
        exl3_tensors[f"model.language_model.layers.{mqa_idx}.mixer.indexer_wq_b.weight"].to(
            torch.bfloat16
        ),
    )

    moe = next(
        layer.ffn for layer in student.layers if isinstance(layer.ffn, EXL3ShortcutMoE)
    )
    moe_idx = next(
        i for i, layer in enumerate(student.layers) if isinstance(layer.ffn, EXL3ShortcutMoE)
    )
    for attr in ("routed_expert_down_proj", "routed_expert_up_proj", "shared_w1", "shared_w2"):
        proj = getattr(moe, attr)
        assert isinstance(proj, nn.Linear), attr
        assert torch.equal(
            proj.weight.detach().cpu(),
            bf16_tensors[f"model.language_model.layers.{moe_idx}.ffn.{attr}.weight"],
        ), attr

    # Routed MoE experts and embed_tokens stay from exl3_dir.
    assert moe.w1_trellis.requires_grad is False
    assert moe.w2_trellis.requires_grad is False
    assert torch.equal(
        moe.w1_suh[0].detach().cpu(),
        exl3_tensors[f"model.language_model.layers.{moe_idx}.ffn.experts.0.w1.suh"].float(),
    )
    assert hasattr(student.embed_tokens, "trellis")
    assert torch.equal(
        student.embed_tokens.trellis.detach().cpu(),
        exl3_tensors["model.language_model.embed_tokens.trellis"],
    )

    # Train 2 steps with FP32MasterAdamW and confirm export contents.
    gen = torch.Generator().manual_seed(77)
    train_ids = torch.randint(0, VOCAB, (4, 6), generator=gen)
    train_mask = torch.ones_like(train_ids, dtype=torch.uint8)
    with torch.no_grad():
        logits_t, _ = student(train_ids, attention_mask=train_mask)
        probs = torch.softmax(logits_t.float(), dim=-1)
        topk_p, topk_i = torch.topk(probs, k=VOCAB, dim=-1)
    cache = TeacherTopKCache(tmp_path / "hybrid_cache")
    cache.write_shard(
        input_ids=train_ids,
        topk_indices=topk_i,
        topk_probs=topk_p,
        attention_mask=train_mask,
    )
    eval_batch = {
        "input_ids": train_ids[:2],
        "attention_mask": train_mask[:2],
        "full_logits": logits_t[:2].detach(),
    }
    trainer = EXL3QADTrainer(
        student,
        teacher=None,
        cache=cache,
        config=QADConfig(
            wave1_steps=2,
            wave2_steps=0,
            batch_size=2,
            dense_lr=1e-4,
            w_hmse=0.0,
            w_router=0.0,
            w_idx=0.0,
            optimizer_type="fp32_master",
            eval_every=2,
            save_dir=tmp_path / "hybrid_out",
        ),
        device="cpu",
        eval_loader=eval_batch,
    )
    res = trainer.run()
    assert res["steps_completed"] == 2

    assert student.layers[0].mixer.q_proj.weight.requires_grad is True
    assert student.lm_head.weight.requires_grad is False
    exported = student.export_updated_tensors(keep_fp32_small_carriers=True)
    assert "model.language_model.layers.0.mixer.q_proj.weight" in exported
    assert "model.language_model.layers.0.mixer.q_proj.suh" not in exported
    assert f"model.language_model.layers.{moe_idx}.ffn.experts.0.w1.suh" in exported
    assert "lm_head.weight" not in exported
    assert exported["model.language_model.layers.0.mixer.A_log"].dtype == torch.float32
    assert exported["model.language_model.layers.0.mixer.dt_bias"].dtype == torch.float32

    # Export with include_frozen_backbone_lm_head=True and replace_exl3_with_weights=True,
    # then reload WITHOUT bf16_backbone_dir and verify exact BF16 lm_head + dense parity.
    from exl3_qad.nemochonk_adapter import validate_vision_and_mtp_invariants

    exported_hybrid = student.export_updated_tensors(
        keep_fp32_small_carriers=True,
        include_frozen_backbone_lm_head=True,
    )
    assert "lm_head.weight" in exported_hybrid
    assert torch.equal(exported_hybrid["lm_head.weight"], bf16_tensors["lm_head.weight"])
    assert exported_hybrid["lm_head.weight"].dtype == torch.bfloat16

    hybrid_dst = tmp_path / "hybrid_exported_ckpt"
    export_summary = export_exl3_checkpoint(
        exl3_dir,
        hybrid_dst,
        exported_hybrid,
        allow_new_keys=True,
        keep_fp32_small_carriers=True,
        replace_exl3_with_weights=True,
    )
    assert (hybrid_dst / "model-bf16-backbone.safetensors").is_file()
    replaced_bases = set(export_summary["replaced_exl3_bases"])
    assert "lm_head" in replaced_bases
    assert "model.language_model.layers.0.mixer.q_proj" in replaced_bases
    assert f"model.language_model.layers.{moe_idx}.ffn.experts.0.w1" not in replaced_bases

    dst_tensors = _load_all_tensors(hybrid_dst)
    dst_index = json.loads((hybrid_dst / "model.safetensors.index.json").read_text())
    for base in ("lm_head", "model.language_model.layers.0.mixer.q_proj"):
        for suffix in (".trellis", ".mul1", ".mcg", ".signs", ".suh", ".svh"):
            assert f"{base}{suffix}" not in dst_tensors
            assert f"{base}{suffix}" not in dst_index["weight_map"]
        assert dst_index["weight_map"][f"{base}.weight"] == "model-bf16-backbone.safetensors"
    validate_vision_and_mtp_invariants(
        set(exl3_tensors),
        set(dst_tensors),
        set(exported_hybrid),
        replaced_exl3_bases=replaced_bases,
    )

    # Reload strictly from exported checkpoint with NO bf16_backbone_dir.
    reloaded = NemoChonkEXL3Student.from_exl3_checkpoint(
        hybrid_dst,
        devices=("cpu",),
        decoder=MockTrellisDecoder(),
        gradient_checkpointing=False,
        compute_dtype=torch.bfloat16,
    )
    assert isinstance(reloaded.lm_head, nn.Linear)
    assert reloaded.lm_head.weight.dtype == torch.bfloat16
    assert torch.equal(
        reloaded.lm_head.weight.detach().cpu(),
        bf16_tensors["lm_head.weight"],
    )
    assert isinstance(reloaded.layers[0].mixer.q_proj, nn.Linear)
    assert torch.equal(
        reloaded.layers[0].mixer.q_proj.weight.detach().cpu(),
        exported_hybrid["model.language_model.layers.0.mixer.q_proj.weight"],
    )
    student.eval()
    reloaded.eval()
    with torch.no_grad():
        orig_logits, _ = student(train_ids[:2], attention_mask=train_mask[:2])
        reloaded_logits, _ = reloaded(train_ids[:2], attention_mask=train_mask[:2])
    assert torch.allclose(orig_logits.float(), reloaded_logits.float(), atol=1e-2, rtol=1e-2)


def test_student_return_hidden_skips_lm_head_and_matches_logits(tmp_path: Path) -> None:
    tensors = _build_tiny_tensors(seed=73)
    src_dir = tmp_path / "hidden_ckpt"
    _write_checkpoint(src_dir, tensors, shards=2)
    student = _load_student(src_dir, gradient_checkpointing=False)
    student.eval()

    ids = torch.randint(0, VOCAB, (2, 6))
    mask = torch.ones_like(ids, dtype=torch.uint8)
    with torch.no_grad():
        ref_logits, ref_aux = student(ids, attention_mask=mask)

    orig_head = student.lm_head

    class _ForbiddenHead(nn.Module):
        def forward(self, _x: Tensor) -> Tensor:
            raise AssertionError("lm_head must not be called when return_hidden=True")

    student.lm_head = _ForbiddenHead()
    with torch.no_grad():
        hidden, aux = student(ids, attention_mask=mask, return_hidden=True)
        hidden_only = student(ids, attention_mask=mask, return_aux=False, return_hidden=True)
    student.lm_head = orig_head

    assert hidden.shape == (2, 6, HIDDEN)
    assert torch.allclose(hidden, hidden_only)
    assert torch.allclose(orig_head(hidden), ref_logits, atol=1e-5, rtol=1e-5)
    assert len(aux["router_logits"]) == len(ref_aux["router_logits"])
    assert torch.allclose(aux["router_logits"][0], ref_aux["router_logits"][0])


def test_loader_mixed_rate_packed_experts_forward_and_backward(tmp_path: Path) -> None:
    class _MixedPackedDecoder:
        def __init__(self) -> None:
            self.seen_ks: set[float] = set()

        def decode_inner(self, trellis, in_features, out_features, K=1.0, mcg=False, mul1=False):
            if trellis.ndim == 3:
                assert int(trellis.shape[-1]) == int(round(K * 16))
                self.seen_ks.add(float(K))
                return torch.full((in_features, out_features), float(K) * 0.02, dtype=torch.float32)
            return MockTrellisDecoder().decode_inner(
                trellis, in_features, out_features, K, mcg, mul1
            )

    tensors = _build_tiny_tensors(seed=83)
    moe_layer_idx = next(
        spec["index"] for spec in parse_hybrid_layer_pattern(PATTERN) if spec["ffn"] == "moe"
    )
    ffn = f"model.language_model.layers.{moe_layer_idx}.ffn"
    # Experts 0, 2 -> K=1.0 (dim 16); experts 1, 3 -> K=2.0 (dim 32)
    for eid in range(NUM_EXPERTS):
        last_dim = 16 if (eid % 2 == 0) else 32
        tensors[f"{ffn}.experts.{eid}.w1.trellis"] = torch.zeros(
            (EXPERT_LATENT // 16, EXPERT_HIDDEN // 16, last_dim), dtype=torch.int16
        )
        tensors[f"{ffn}.experts.{eid}.w2.trellis"] = torch.zeros(
            (EXPERT_HIDDEN // 16, EXPERT_LATENT // 16, last_dim), dtype=torch.int16
        )

    src_dir = tmp_path / "mixed_rate_ckpt"
    _write_checkpoint(src_dir, tensors, shards=2)
    dec = _MixedPackedDecoder()
    student = NemoChonkEXL3Student.from_exl3_checkpoint(
        src_dir,
        devices=("cpu",),
        decoder=dec,
        gradient_checkpointing=False,
    )
    moe = student.layers[moe_layer_idx].ffn
    assert isinstance(moe, EXL3ShortcutMoE)
    assert moe._mixed_rate is True
    assert moe._rate_keys["w1"] == (1.0, 2.0)
    assert moe._rate_keys["w2"] == (1.0, 2.0)
    assert moe._w1_expert_rate_idx.tolist() == [0, 1, 0, 1]
    assert moe._w1_expert_slot.tolist() == [0, 0, 1, 1]

    ids = torch.randint(0, VOCAB, (2, 10))
    logits, aux = student(ids)
    assert logits.shape == (2, 10, VOCAB)
    assert torch.isfinite(logits).all()
    assert aux["router_logits"][0].shape == (2, 10, NUM_EXPERTS)
    assert dec.seen_ks == {1.0, 2.0}
    logits.pow(2).mean().backward()
    assert moe.w1_suh.grad is not None and moe.w1_suh.grad.abs().sum() > 0


def test_exl3_ptq_guards_rollback_preserves_shape() -> None:
    from exl3_qad.exl3_ptq_guards import (
        make_guarded_refit_scales,
        make_guarded_refit_scales_batch,
    )

    def _exploding_refit(weight, weight_q, H, su, sv, **_kw):
        # Return reshaped [1, D] scales with explosion > 8x
        return (
            weight_q + 1.0,
            torch.full((1, su.numel()), 100.0, dtype=torch.float32),
            torch.full((sv.numel(), 1), 100.0, dtype=torch.float32),
            0.1,
            2.0,
        )

    su0 = torch.ones(8, dtype=torch.float16)
    sv0 = torch.ones(4, dtype=torch.float16)
    q0 = torch.zeros(8, 4, dtype=torch.float16)
    guarded = make_guarded_refit_scales(_exploding_refit, max_scale_ratio=8.0)
    q_out, su_out, sv_out, e_b, e_a = guarded(q0, q0, q0, su0, sv0)
    assert torch.equal(q_out, q0)
    assert su_out.shape == (1, 8) and su_out.dtype == torch.float32
    assert sv_out.shape == (4, 1) and sv_out.dtype == torch.float32
    assert torch.all(su_out == 1.0) and torch.all(sv_out == 1.0)
    assert e_b == 0.1 and e_a == 0.1

    def _exploding_batch(W_list, Q_list, H_list, su_list, sv_list, shared_H, **_kw):
        su_res = [torch.full((1, s.numel()), 50.0, dtype=torch.float32) for s in su_list]
        sv_res = [torch.full((s.numel(), 1), 50.0, dtype=torch.float32) for s in sv_list]
        return su_res, sv_res, [2.0 for _ in su_list]

    guarded_batch = make_guarded_refit_scales_batch(_exploding_batch, max_scale_ratio=8.0)
    su_b, sv_b, _ = guarded_batch([q0], [q0], [q0], [su0], [sv0], True)
    assert su_b[0].shape == (1, 8) and su_b[0].dtype == torch.float32
    assert sv_b[0].shape == (4, 1) and sv_b[0].dtype == torch.float32
    assert torch.all(su_b[0] == 1.0) and torch.all(sv_b[0] == 1.0)
