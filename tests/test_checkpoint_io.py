import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from exl3_qad.checkpoint_io import (
    PRESERVED_PREFIXES,
    export_exl3_checkpoint,
    fuse_conv1d,
    split_fused_conv1d,
)


def _raw_bytes(tensor: torch.Tensor) -> bytes:
    return tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def _build_source_checkpoint(tmp_path: Path):
    torch.manual_seed(0)
    src = tmp_path / "src_ckpt"
    src.mkdir()

    shard0 = {
        "model.layers.0.attn.q_proj.trellis": torch.randint(
            -100, 100, (8, 8), dtype=torch.int16
        ),
        "model.layers.0.attn.q_proj.mul1": torch.randint(
            -100, 100, (8, 8), dtype=torch.int16
        ),
        "model.layers.0.attn.q_proj.suh": torch.randn(8).to(torch.float16),
        "model.layers.0.attn.q_proj.svh": torch.randn(8).to(torch.float16),
        "model.layers.0.mixer.conv1d.weight": torch.randn(24, 1, 4),
        "model.layers.0.mixer.gate.weight": torch.randn(4, 8).to(torch.float16),
        "model.layers.0.mixer.router_biases": torch.randn(4).to(torch.float16),
    }
    shard1 = {
        "embed_tokens.signs": torch.randint(0, 2, (16, 8), dtype=torch.int8),
        "embed_tokens.trellis": torch.randint(-100, 100, (16, 8), dtype=torch.int16),
        "model.vision_tower.layers.0.attention.q_proj.trellis": torch.randint(
            -100, 100, (8, 8), dtype=torch.int16
        ),
        "model.vision_tower.layers.0.attention.q_proj.suh": torch.randn(8).to(
            torch.float16
        ),
        "model.vision_tower.layers.0.attention.q_proj.svh": torch.randn(8).to(
            torch.float16
        ),
        "model.vision_tower.layers.0.attention.q_proj.mul1": torch.randint(
            -100, 100, (8, 8), dtype=torch.int16
        ),
        "model.multi_modal_projector.w_in.trellis": torch.randint(
            -100, 100, (8, 8), dtype=torch.int16
        ),
        "model.multi_modal_projector.w_in.suh": torch.randn(8).to(torch.float16),
        "model.multi_modal_projector.w_in.svh": torch.randn(8).to(torch.float16),
        "model.multi_modal_projector.w_in.mul1": torch.randint(
            -100, 100, (8, 8), dtype=torch.int16
        ),
        "mtp.layers.0.ffn.experts.0.w1.trellis": torch.randint(
            -100, 100, (8, 8), dtype=torch.int16
        ),
        "mtp.layers.0.ffn.experts.0.w1.suh": torch.randn(8).to(torch.float16),
        "mtp.layers.0.ffn.experts.0.w1.svh": torch.randn(8).to(torch.float16),
        "mtp.layers.0.ffn.experts.0.w1.mul1": torch.randint(
            -100, 100, (8, 8), dtype=torch.int16
        ),
    }

    save_file(shard0, src / "model-00001-of-00002.safetensors", metadata={"format": "pt"})
    save_file(shard1, src / "model-00002-of-00002.safetensors", metadata={"format": "pt"})
    weight_map = {k: "model-00001-of-00002.safetensors" for k in shard0}
    weight_map.update({k: "model-00002-of-00002.safetensors" for k in shard1})
    index = {"metadata": {"total_size": 0}, "weight_map": weight_map}
    (src / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    for name, content in {
        "config.json": '{"model_type": "synthetic"}\n',
        "generation_config.json": '{"do_sample": false}\n',
        "chat_template.jinja": "{{ messages }}\n",
        "modeling_custom.py": "# custom modeling\n",
        "LICENSE": "MIT License\n",
        "README.md": "# Synthetic checkpoint\n",
        "tokenizer_vocab.txt": "a\nb\nc\n",
    }.items():
        (src / name).write_text(content)
    return src, shard0, shard1


def test_export_updates_trainables_and_preserves_frozen_bytes(tmp_path):
    src, shard0, shard1 = _build_source_checkpoint(tmp_path)
    all_source = {**shard0, **shard1}

    new_suh = torch.linspace(-1.5, 1.5, 8, dtype=torch.float32)
    new_svh = torch.linspace(0.5, 2.0, 8, dtype=torch.float32)
    new_gate = torch.randn(4, 8, dtype=torch.float32)
    new_router = torch.tensor([0.0, 0.25, 0.5, 0.75], dtype=torch.float32)
    updated = {
        "model.layers.0.attn.q_proj.suh": new_suh,
        "model.layers.0.attn.q_proj.svh": new_svh,
        "model.layers.0.mixer.gate.weight": new_gate,
        "model.layers.0.mixer.router_biases": new_router,
    }
    manifest = {"best_kld": 0.123, "wave": 2}
    dst = tmp_path / "dst_ckpt"
    summary = export_exl3_checkpoint(src, dst, updated, qad_manifest=manifest)

    assert summary["shards_written"] == 2
    assert summary["tensors_updated"] == len(updated)
    assert summary["tensors_preserved"] == len(all_source) - len(updated)

    dst_shard0 = load_file(str(dst / "model-00001-of-00002.safetensors"))
    dst_shard1 = load_file(str(dst / "model-00002-of-00002.safetensors"))
    all_dst = {**dst_shard0, **dst_shard1}

    assert all_dst["model.layers.0.attn.q_proj.suh"].dtype == torch.float16
    assert torch.equal(
        all_dst["model.layers.0.attn.q_proj.suh"], new_suh.to(torch.float16)
    )
    assert all_dst["model.layers.0.attn.q_proj.svh"].dtype == torch.float16
    assert torch.equal(
        all_dst["model.layers.0.attn.q_proj.svh"], new_svh.to(torch.float16)
    )
    assert all_dst["model.layers.0.mixer.gate.weight"].dtype == torch.float16
    assert torch.equal(
        all_dst["model.layers.0.mixer.gate.weight"], new_gate.to(torch.float16)
    )
    assert all_dst["model.layers.0.mixer.router_biases"].dtype == torch.float16
    assert torch.equal(
        all_dst["model.layers.0.mixer.router_biases"], new_router.to(torch.float16)
    )

    for key, src_tensor in all_source.items():
        if key in updated:
            continue
        assert _raw_bytes(all_dst[key]) == _raw_bytes(src_tensor), key

    preserved_keys = [
        "embed_tokens.signs",
        "embed_tokens.trellis",
        "model.vision_tower.layers.0.attention.q_proj.trellis",
        "model.multi_modal_projector.w_in.trellis",
        "mtp.layers.0.ffn.experts.0.w1.trellis",
        "model.layers.0.attn.q_proj.trellis",
        "model.layers.0.attn.q_proj.mul1",
    ]
    for key in preserved_keys:
        assert _raw_bytes(all_dst[key]) == _raw_bytes(all_source[key])
        assert not key.endswith(".suh") and not key.endswith(".svh")
    assert any(k.startswith(PRESERVED_PREFIXES) for k in all_source)

    for name in (
        "model.safetensors.index.json",
        "config.json",
        "generation_config.json",
        "chat_template.jinja",
        "modeling_custom.py",
        "LICENSE",
        "README.md",
        "tokenizer_vocab.txt",
    ):
        assert (dst / name).read_bytes() == (src / name).read_bytes(), name
    assert json.loads((dst / "qad_manifest.json").read_text()) == manifest


def test_export_rejects_protected_shape_and_unknown_updates(tmp_path):
    src, shard0, _ = _build_source_checkpoint(tmp_path)

    with pytest.raises(ValueError):
        export_exl3_checkpoint(
            src,
            tmp_path / "bad_trellis",
            {
                "model.layers.0.attn.q_proj.trellis": shard0[
                    "model.layers.0.attn.q_proj.trellis"
                ]
            },
        )
    with pytest.raises(ValueError):
        export_exl3_checkpoint(
            src,
            tmp_path / "bad_vision",
            {
                "model.vision_tower.layers.0.attention.q_proj.suh": torch.zeros(
                    8, dtype=torch.float16
                )
            },
        )
    with pytest.raises(ValueError):
        export_exl3_checkpoint(
            src,
            tmp_path / "bad_shape",
            {"model.layers.0.attn.q_proj.suh": torch.zeros(7, dtype=torch.float16)},
        )
    with pytest.raises(ValueError):
        export_exl3_checkpoint(
            src,
            tmp_path / "bad_unknown",
            {"does.not.exist": torch.zeros(1)},
        )


def test_export_allows_new_key_only_when_requested(tmp_path):
    src, _, _ = _build_source_checkpoint(tmp_path)
    updated = {"new.extra.suh": torch.ones(4, dtype=torch.float16)}
    with pytest.raises(ValueError):
        export_exl3_checkpoint(src, tmp_path / "no_new", updated)
    dst = tmp_path / "allow_new"
    summary = export_exl3_checkpoint(src, dst, updated, allow_new_keys=True)
    assert summary["tensors_updated"] == 1
    assert summary["shards_written"] == 3
    merged = {}
    for shard in sorted(dst.glob("*.safetensors")):
        merged.update(load_file(str(shard)))
    assert "new.extra.suh" in merged
    assert torch.equal(merged["new.extra.suh"], torch.ones(4, dtype=torch.float16))
    dst_index = json.loads((dst / "model.safetensors.index.json").read_text())
    assert dst_index["weight_map"]["new.extra.suh"] == "model-bf16-backbone.safetensors"
    expected_total = sum(t.numel() * t.element_size() for t in merged.values())
    assert dst_index["metadata"]["total_size"] == expected_total


def test_split_and_fuse_conv1d_roundtrip():
    torch.manual_seed(6)
    w = torch.randn(24, 1, 4)
    q, k, v = split_fused_conv1d(w, 8, 8, 8)
    assert q.shape == (8, 1, 4)
    assert k.shape == (8, 1, 4)
    assert v.shape == (8, 1, 4)
    assert torch.equal(fuse_conv1d(q, k, v), w)

    w2d = torch.randn(24, 4)
    q2, k2, v2 = split_fused_conv1d(w2d, 8, 8, 8)
    assert torch.equal(fuse_conv1d(q2, k2, v2), w2d)

    with pytest.raises(ValueError):
        split_fused_conv1d(w, 8, 8, 7)
    with pytest.raises(ValueError):
        fuse_conv1d(torch.randn(8, 1, 4), torch.randn(8, 1, 3), torch.randn(8, 1, 4))


def test_is_protected_key_covers_nested_embed_tokens_and_signs():
    from exl3_qad.checkpoint_io import is_protected_key

    assert is_protected_key("model.language_model.embed_tokens.signs")
    assert is_protected_key("model.language_model.embed_tokens.trellis")
    assert is_protected_key("model.language_model.embed_tokens.weight")
    assert not is_protected_key("model.language_model.layers.0.mixer.q_proj.suh")


def test_export_keep_fp32_small_carriers_preserves_fp32(tmp_path):
    src = tmp_path / "src_fp32_carriers"
    src.mkdir()
    shard = {
        "model.layers.0.mixer.A_log": torch.full((4,), -2.0, dtype=torch.bfloat16),
        "model.layers.0.mixer.dt_bias": torch.full((4,), 0.5, dtype=torch.bfloat16),
        "model.layers.0.attention_norm.weight": torch.ones(8, dtype=torch.bfloat16),
        "model.layers.0.attention_connection.reader.read_logit": torch.zeros(
            3, dtype=torch.bfloat16
        ),
        "model.layers.0.attention_connection.writer.write_logit": torch.zeros(
            3, dtype=torch.bfloat16
        ),
        "model.layers.0.attention_connection.writer.retention_logit": torch.zeros(
            3, dtype=torch.bfloat16
        ),
        "model.layers.0.ffn.router_biases": torch.zeros(4, dtype=torch.bfloat16),
        "model.layers.0.mixer.q_proj.weight": torch.full((8, 8), 0.25, dtype=torch.bfloat16),
        "model.layers.0.mixer.k_proj.suh": torch.ones(8, dtype=torch.float16),
    }
    save_file(shard, src / "model-00001-of-00001.safetensors", metadata={"format": "pt"})
    (src / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 0},
                "weight_map": {k: "model-00001-of-00001.safetensors" for k in shard},
            }
        )
    )

    delta = 1e-5
    updated = {
        "model.layers.0.mixer.A_log": torch.full((4,), -2.0 + delta, dtype=torch.float32),
        "model.layers.0.mixer.dt_bias": torch.full((4,), 0.5 + delta, dtype=torch.float32),
        "model.layers.0.attention_norm.weight": torch.full(
            (8,), 1.0 + delta, dtype=torch.float32
        ),
        "model.layers.0.attention_connection.reader.read_logit": torch.full(
            (3,), delta, dtype=torch.float32
        ),
        "model.layers.0.attention_connection.writer.write_logit": torch.full(
            (3,), delta, dtype=torch.float32
        ),
        "model.layers.0.attention_connection.writer.retention_logit": torch.full(
            (3,), delta, dtype=torch.float32
        ),
        "model.layers.0.ffn.router_biases": torch.full((4,), delta, dtype=torch.float32),
        "model.layers.0.mixer.q_proj.weight": torch.full(
            (8, 8), 0.25 + delta, dtype=torch.float32
        ),
        "model.layers.0.mixer.k_proj.suh": torch.full((8,), 1.0, dtype=torch.float32),
    }

    dst_default = tmp_path / "dst_default"
    export_exl3_checkpoint(src, dst_default, updated)
    loaded_default = load_file(str(dst_default / "model-00001-of-00001.safetensors"))
    assert loaded_default["model.layers.0.mixer.A_log"].dtype == torch.bfloat16
    assert torch.equal(
        loaded_default["model.layers.0.mixer.A_log"],
        torch.full((4,), -2.0, dtype=torch.bfloat16),
    )

    dst_fp32 = tmp_path / "dst_fp32"
    export_exl3_checkpoint(src, dst_fp32, updated, keep_fp32_small_carriers=True)
    loaded_fp32 = load_file(str(dst_fp32 / "model-00001-of-00001.safetensors"))
    for key in (
        "model.layers.0.mixer.A_log",
        "model.layers.0.mixer.dt_bias",
        "model.layers.0.attention_norm.weight",
        "model.layers.0.attention_connection.reader.read_logit",
        "model.layers.0.attention_connection.writer.write_logit",
        "model.layers.0.attention_connection.writer.retention_logit",
        "model.layers.0.ffn.router_biases",
    ):
        assert loaded_fp32[key].dtype == torch.float32, key
        assert torch.equal(loaded_fp32[key], updated[key]), key

    assert loaded_fp32["model.layers.0.mixer.q_proj.weight"].dtype == torch.bfloat16
    assert loaded_fp32["model.layers.0.mixer.k_proj.suh"].dtype == torch.float16


def test_export_replace_exl3_with_weights_and_invariants(tmp_path):
    from exl3_qad.nemochonk_adapter import validate_vision_and_mtp_invariants

    src, shard0, shard1 = _build_source_checkpoint(tmp_path)
    # Add lm_head EXL3 keys and a routed MoE expert EXL3 linear to shard0.
    shard0_ext = dict(shard0)
    shard0_ext.update(
        {
            "lm_head.trellis": torch.randint(-100, 100, (8, 12), dtype=torch.int16),
            "lm_head.mul1": torch.tensor([1], dtype=torch.int16),
            "lm_head.suh": torch.randn(8).to(torch.float16),
            "lm_head.svh": torch.randn(12).to(torch.float16),
            "model.layers.0.ffn.experts.0.w1.trellis": torch.randint(
                -100, 100, (8, 8), dtype=torch.int16
            ),
            "model.layers.0.ffn.experts.0.w1.mul1": torch.tensor([1], dtype=torch.int16),
            "model.layers.0.ffn.experts.0.w1.suh": torch.randn(8).to(torch.float16),
            "model.layers.0.ffn.experts.0.w1.svh": torch.randn(8).to(torch.float16),
        }
    )
    save_file(shard0_ext, src / "model-00001-of-00002.safetensors", metadata={"format": "pt"})
    weight_map = {k: "model-00001-of-00002.safetensors" for k in shard0_ext}
    weight_map.update({k: "model-00002-of-00002.safetensors" for k in shard1})
    (src / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}, indent=2)
    )
    all_src = {**shard0_ext, **shard1}

    new_q = torch.randn(8, 8, dtype=torch.bfloat16)
    new_lm_head = torch.randn(12, 8, dtype=torch.bfloat16)
    updated = {
        "model.layers.0.attn.q_proj.weight": new_q,
        # Even if a stale .suh sneaks into updated_tensors, replacement omits it.
        "model.layers.0.attn.q_proj.suh": torch.zeros(8, dtype=torch.float16),
        "lm_head.weight": new_lm_head,
    }
    dst = tmp_path / "dst_hybrid"
    summary = export_exl3_checkpoint(
        src,
        dst,
        updated,
        allow_new_keys=True,
        replace_exl3_with_weights=True,
    )
    assert summary["shards_written"] == 3
    assert summary["replaced_exl3_bases"] == ["lm_head", "model.layers.0.attn.q_proj"]
    backbone_path = dst / "model-bf16-backbone.safetensors"
    assert backbone_path.is_file()
    backbone = load_file(str(backbone_path))
    assert set(backbone) == {"model.layers.0.attn.q_proj.weight", "lm_head.weight"}
    assert torch.equal(backbone["model.layers.0.attn.q_proj.weight"], new_q)
    assert torch.equal(backbone["lm_head.weight"], new_lm_head)

    dst_index = json.loads((dst / "model.safetensors.index.json").read_text())
    merged = {}
    for shard in sorted(dst.glob("*.safetensors")):
        merged.update(load_file(str(shard)))
    for base in ("model.layers.0.attn.q_proj", "lm_head"):
        for suffix in (".trellis", ".mul1", ".mcg", ".signs", ".suh", ".svh"):
            assert f"{base}{suffix}" not in merged
            assert f"{base}{suffix}" not in dst_index["weight_map"]
        assert dst_index["weight_map"][f"{base}.weight"] == "model-bf16-backbone.safetensors"
    expected_total = sum(t.numel() * t.element_size() for t in merged.values())
    assert dst_index["metadata"]["total_size"] == expected_total

    # Protected vision, MTP, embed_tokens, and routed-expert tensors are preserved byte-for-bit.
    for key in (
        "embed_tokens.signs",
        "embed_tokens.trellis",
        "model.vision_tower.layers.0.attention.q_proj.trellis",
        "model.multi_modal_projector.w_in.trellis",
        "mtp.layers.0.ffn.experts.0.w1.trellis",
        "model.layers.0.ffn.experts.0.w1.trellis",
        "model.layers.0.ffn.experts.0.w1.mul1",
        "model.layers.0.ffn.experts.0.w1.suh",
        "model.layers.0.ffn.experts.0.w1.svh",
    ):
        assert _raw_bytes(merged[key]) == _raw_bytes(all_src[key]), key

    validate_vision_and_mtp_invariants(
        set(all_src),
        set(merged),
        set(updated),
        replaced_exl3_bases=set(summary["replaced_exl3_bases"]),
    )
    # Without replaced_exl3_bases, dropped trellis keys must fail validation.
    with pytest.raises(ValueError, match="dropped"):
        validate_vision_and_mtp_invariants(set(all_src), set(merged), set(updated))
    # Attempting to claim a routed expert, vision, MTP, or embed base raises ValueError.
    for bad_base in (
        "model.layers.0.ffn.experts.0.w1",
        "model.vision_tower.layers.0.attention.q_proj",
        "model.multi_modal_projector.w_in",
        "mtp.layers.0.ffn.experts.0.w1",
        "embed_tokens",
    ):
        with pytest.raises(ValueError, match="protected"):
            validate_vision_and_mtp_invariants(
                set(all_src),
                set(merged),
                set(),
                replaced_exl3_bases={bad_base},
            )
    # Replacing a routed expert .weight via export_exl3_checkpoint raises ValueError.
    with pytest.raises(ValueError, match="Refusing to replace protected EXL3 base"):
        export_exl3_checkpoint(
            src,
            tmp_path / "bad_expert_replace",
            {"model.layers.0.ffn.experts.0.w1.weight": torch.zeros(8, 8)},
            allow_new_keys=True,
            replace_exl3_with_weights=True,
        )
    # Replacing vision/MTP/embed .weight is also refused.
    for bad_key in (
        "model.vision_tower.layers.0.attention.q_proj.weight",
        "mtp.layers.0.ffn.experts.0.w1.weight",
        "embed_tokens.weight",
    ):
        with pytest.raises(ValueError, match="protected"):
            export_exl3_checkpoint(
                src,
                tmp_path / "bad_prot_replace",
                {bad_key: torch.zeros(8, 8)},
                allow_new_keys=True,
                replace_exl3_with_weights=True,
            )

    # Single-shard checkpoint without index file keeps new keys in shard 0.
    single_src = tmp_path / "single_src"
    single_src.mkdir()
    save_file(
        {
            "model.layers.0.attn.q_proj.trellis": torch.randint(-10, 10, (4, 4), dtype=torch.int16),
            "model.layers.0.attn.q_proj.suh": torch.ones(4, dtype=torch.float16),
        },
        single_src / "model.safetensors",
    )
    single_dst = tmp_path / "single_dst"
    s_summary = export_exl3_checkpoint(
        single_src,
        single_dst,
        {"model.layers.0.attn.q_proj.weight": torch.ones(4, 4, dtype=torch.bfloat16)},
        allow_new_keys=True,
        replace_exl3_with_weights=True,
    )
    assert s_summary["shards_written"] == 1
    assert list(p.name for p in single_dst.glob("*.safetensors")) == ["model.safetensors"]
    single_loaded = load_file(str(single_dst / "model.safetensors"))
    assert set(single_loaded) == {"model.layers.0.attn.q_proj.weight"}
