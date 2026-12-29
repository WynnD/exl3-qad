"""Unit tests for dead-pair PTQ zeroing, scale locking, and MXFP4 dead-mask helpers."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from exl3_qad.exl3_ptq_guards import (
    _MaskedWeightSource,
    install_exl3_ptq_guards,
    load_dead_neuron_mask_map,
    make_dead_pair_quantize_exl3,
    make_dead_pair_quantize_exl3_batch,
    parse_expert_linear_key,
)

ROOT = Path(__file__).resolve().parents[1]
MASK_SCRIPT = ROOT / "scripts" / "build_dead_neuron_mask.py"


def _load_mask_script_module():
    spec = importlib.util.spec_from_file_location("build_dead_neuron_mask_mod", MASK_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeLinearFP16Packed:
    """Minimal LinearFP16Packed-like source exposing dequant_weight(device) & shape."""

    def __init__(self, weight: torch.Tensor, tag: str = "packed-tag") -> None:
        self._weight = weight
        self.custom_tag = tag
        self.dequant_calls: list[torch.device] = []

    @property
    def shape(self) -> torch.Size:
        return self._weight.shape

    def dequant_weight(self, device: Any) -> torch.Tensor:
        dev = torch.device(device)
        self.dequant_calls.append(dev)
        return self._weight.to(device=dev, copy=True)


def test_parse_expert_linear_key() -> None:
    assert parse_expert_linear_key(
        "model.language_model.layers.3.ffn.experts.42.w1"
    ) == (3, 42, "w1")
    assert parse_expert_linear_key(
        "model.language_model.layers.37.ffn.experts.511.w2"
    ) == (37, 511, "w2")
    assert parse_expert_linear_key(
        "model.layers.12.mlp.experts.7.w1"
    ) == (12, 7, "w1")
    assert parse_expert_linear_key("layers.5.mlp.experts.0.w2") == (5, 0, "w2")
    # Non-routed and MTP keys must never match.
    assert parse_expert_linear_key("mtp.layers.3.ffn.experts.0.w1") is None
    assert parse_expert_linear_key("model.mtp.layers.3.ffn.experts.0.w1") is None
    assert parse_expert_linear_key("model.language_model.layers.3.ffn.shared_w1") is None
    assert parse_expert_linear_key("lm_head") is None
    assert parse_expert_linear_key(None) is None


def test_masked_weight_source_packed_and_plain_tensor() -> None:
    torch.manual_seed(11)
    in_dim, out_dim = 16, 32
    dead = torch.zeros(out_dim, dtype=torch.bool)
    dead[[0, 5, 17, 31]] = True

    # 1. LinearFP16Packed-like source
    raw_packed = torch.randn(in_dim, out_dim, dtype=torch.float16)
    raw_packed_orig = raw_packed.clone()
    packed_src = _FakeLinearFP16Packed(raw_packed, tag="expert-w1")
    proxy_packed = _MaskedWeightSource(packed_src, dead)

    assert proxy_packed.shape == torch.Size((in_dim, out_dim))
    assert proxy_packed.dtype == torch.half
    assert proxy_packed.numel() == in_dim * out_dim
    assert proxy_packed.custom_tag == "expert-w1"

    mat_packed = proxy_packed.dequant_weight("cpu")
    assert len(packed_src.dequant_calls) == 1
    assert torch.all(mat_packed[:, dead] == 0.0)
    assert torch.equal(mat_packed[:, ~dead], raw_packed_orig[:, ~dead])
    assert torch.equal(raw_packed, raw_packed_orig)  # source unmodified

    # 2. Plain torch.Tensor source
    raw_tensor = torch.randn(in_dim, out_dim, dtype=torch.float32)
    raw_tensor_orig = raw_tensor.clone()
    proxy_tensor = _MaskedWeightSource(raw_tensor, dead)

    assert proxy_tensor.shape == torch.Size((in_dim, out_dim))
    assert proxy_tensor.dtype == torch.float32
    assert proxy_tensor.numel() == in_dim * out_dim
    assert proxy_tensor.ndim == 2  # delegated via __getattr__

    mat_tensor = proxy_tensor.dequant_weight("cpu")
    assert torch.all(mat_tensor[:, dead] == 0.0)
    assert torch.equal(mat_tensor[:, ~dead], raw_tensor_orig[:, ~dead])
    assert torch.equal(raw_tensor, raw_tensor_orig)  # source unmodified

    # Shape mismatch must fail closed.
    with pytest.raises(ValueError, match="does not match"):
        _MaskedWeightSource(raw_tensor.T, dead)


def test_dead_pair_guards_batch_and_single_pre_zero_and_post_lock(
    capsys: pytest.CaptureFixture[str],
) -> None:
    torch.manual_seed(23)
    in_dim, hidden_dim = 16, 32
    dead_e0 = torch.zeros(hidden_dim, dtype=torch.bool)
    dead_e0[[1, 4, 15, 29]] = True
    mask_map = {(3, 0): dead_e0}

    # Fake quantize_exl3_batch mimicking _WeightStager -> origs[t].clone() -> regularize()
    # and deliberately returning nonzero svh/suh (like ExLlamaV3's in_channel_scales=0.1 fallback).
    observed_batch: list[dict[str, Any]] = []

    def _fake_batch(weights, H_datas, quant_args_list, progress_str=None, verbose=False):
        results = []
        for w, qa in zip(weights, quant_args_list):
            mat = w.dequant_weight("cpu").float() if hasattr(w, "dequant_weight") else w.float()
            orig_clone = mat.clone()
            observed_batch.append(
                {
                    "key": qa["key"],
                    "orig": orig_clone,
                    "apply_out_scales": qa.get("apply_out_scales"),
                }
            )
            k, n = mat.shape
            out_tensors = {
                "suh": torch.full((k,), 0.08, dtype=torch.float16),
                "svh": torch.full((n,), 0.75, dtype=torch.float16),
                "trellis": torch.zeros((k // 16, n // 16, 16), dtype=torch.int16),
            }
            results.append((0.05, out_tensors))
        return results

    guarded_batch = make_dead_pair_quantize_exl3_batch(
        _fake_batch, mask_map=mask_map, disable_w1_out_scales_on_dead=True
    )

    w1_e0_packed = _FakeLinearFP16Packed(torch.randn(in_dim, hidden_dim, dtype=torch.float16))
    w1_e1_plain = torch.randn(in_dim, hidden_dim, dtype=torch.float16)  # no dead neurons
    w2_e0_packed = _FakeLinearFP16Packed(torch.randn(hidden_dim, in_dim, dtype=torch.float16))
    w2_e0_packed._weight[dead_e0, :] = 0.0

    qas_w1 = [
        {"key": "model.language_model.layers.3.ffn.experts.0.w1", "apply_out_scales": None},
        {"key": "model.language_model.layers.3.ffn.experts.1.w1", "apply_out_scales": None},
    ]
    res_w1 = guarded_batch([w1_e0_packed, w1_e1_plain], [{}, {}], qas_w1)

    # w1 expert 0: dead cols zeroed pre-orig/pre-regularize, apply_out_scales=False, svh[dead]=0.0.
    assert torch.all(observed_batch[0]["orig"][:, dead_e0] == 0.0)
    assert not torch.all(observed_batch[0]["orig"][:, ~dead_e0] == 0.0)
    assert observed_batch[0]["apply_out_scales"] is False
    svh_e0 = res_w1[0][1]["svh"]
    assert torch.all(svh_e0[dead_e0] == 0.0)
    assert torch.allclose(svh_e0[~dead_e0], torch.full_like(svh_e0[~dead_e0], 0.75), atol=1e-3)

    # w1 expert 1 (no dead mask): untouched.
    assert observed_batch[1]["apply_out_scales"] is None
    assert torch.allclose(
        res_w1[1][1]["svh"], torch.full_like(res_w1[1][1]["svh"], 0.75), atol=1e-3
    )

    # w2 expert 0: suh[dead] locked to exact 0.0 (overriding 0.08 fallback), live channels untouched.
    qas_w2 = [
        {"key": "model.language_model.layers.3.ffn.experts.0.w2", "apply_out_scales": None},
    ]
    res_w2 = guarded_batch([w2_e0_packed], [{}], qas_w2)
    suh_e0 = res_w2[0][1]["suh"]
    assert torch.all(suh_e0[dead_e0] == 0.0)
    assert torch.allclose(suh_e0[~dead_e0], torch.full_like(suh_e0[~dead_e0], 0.08), atol=1e-3)

    out_log = capsys.readouterr().out
    assert "w1_zeroed+svh_locked=1" in out_log
    assert "w2_suh_locked=1" in out_log

    # Test single-tensor quantize_exl3 guard too (and disable_w1_out_scales_on_dead=False option).
    seen_single: list[dict[str, Any]] = []

    def _fake_single(
        weight, H_data, quant_args, return_weight_q=False, progress_str=None,
        verbose=False, swap_to_device=None, save_reg=None,
    ):
        seen_single.append({"weight": weight.clone(), "apply_out_scales": quant_args.get("apply_out_scales")})
        k, n = weight.shape
        out_tensors = {
            "suh": torch.full((k,), 0.12, dtype=torch.float16),
            "svh": torch.full((n,), 0.65, dtype=torch.float16),
            "trellis": torch.zeros((k // 16, n // 16, 16), dtype=torch.int16),
        }
        wq = torch.full((k, n), 0.5, dtype=torch.float32) if return_weight_q else None
        return wq, 0.04, out_tensors

    guarded_single = make_dead_pair_quantize_exl3(
        _fake_single, mask_map=mask_map, disable_w1_out_scales_on_dead=True
    )
    w1_raw = torch.randn(in_dim, hidden_dim, dtype=torch.float32)
    w1_raw_copy = w1_raw.clone()
    qa_s1 = {"key": "model.language_model.layers.3.ffn.experts.0.w1", "apply_out_scales": True}
    wq_1, _err, out_1 = guarded_single(w1_raw, {}, qa_s1, return_weight_q=True)
    assert torch.equal(w1_raw, w1_raw_copy)  # original input not mutated
    assert torch.all(seen_single[0]["weight"][:, dead_e0] == 0.0)
    assert seen_single[0]["apply_out_scales"] is False
    assert torch.all(out_1["svh"][dead_e0] == 0.0)
    assert torch.allclose(
        out_1["svh"][~dead_e0], torch.full_like(out_1["svh"][~dead_e0], 0.65), atol=1e-3
    )
    assert wq_1 is not None and torch.all(wq_1[:, dead_e0] == 0.0)

    qa_s2 = {"key": "model.language_model.layers.3.ffn.experts.0.w2", "apply_out_scales": True}
    w2_raw = torch.randn(hidden_dim, in_dim, dtype=torch.float32)
    wq_2, _err, out_2 = guarded_single(w2_raw, {}, qa_s2, return_weight_q=True)
    assert torch.all(out_2["suh"][dead_e0] == 0.0)
    assert torch.allclose(
        out_2["suh"][~dead_e0], torch.full_like(out_2["suh"][~dead_e0], 0.12), atol=1e-3
    )
    assert wq_2 is not None and torch.all(wq_2[dead_e0, :] == 0.0)

    # When disable_w1_out_scales_on_dead=False, apply_out_scales is left unchanged.
    guarded_single_keep = make_dead_pair_quantize_exl3(
        _fake_single, mask_map=mask_map, disable_w1_out_scales_on_dead=False
    )
    qa_keep = {"key": "model.language_model.layers.3.ffn.experts.0.w1", "apply_out_scales": True}
    guarded_single_keep(w1_raw, {}, qa_keep)
    assert seen_single[-1]["apply_out_scales"] is True


def test_real_geometry_dead_pair_zeroing_preserves_exact_output() -> None:
    """Real NemoChonk expert geometry (768, 4096) / (4096, 768): zeroing w1[:, dead]
    produces exact 0.0 output difference for y = W2 @ clamped_relu2(W1 @ x)."""
    torch.manual_seed(1234)
    in_dim, hidden_dim, batch_tokens = 768, 4096, 8
    clamp_scale = 16.0

    # ExLlamaV3 orientation: W1 is [768, 4096], W2 is [4096, 768].
    w1_orig = torch.randn(in_dim, hidden_dim, dtype=torch.float32) * 0.05
    w2_orig = torch.randn(hidden_dim, in_dim, dtype=torch.float32) * 0.05

    # ~18% dead neurons (matching L03 rate): w2 rows are exact 0.0 while w1 cols are nonzero.
    dead = torch.zeros(hidden_dim, dtype=torch.bool)
    dead[torch.randperm(hidden_dim)[:740]] = True
    w2_orig[dead, :] = 0.0

    proxy = _MaskedWeightSource(w1_orig, dead)
    w1_zeroed = proxy.dequant_weight("cpu")
    assert w1_zeroed.shape == (768, 4096)
    assert torch.all(w1_zeroed[:, dead] == 0.0)
    assert torch.any(w1_orig[:, dead] != 0.0)

    def _clamped_relu2(z: torch.Tensor) -> torch.Tensor:
        c = clamp_scale * torch.tanh(z / clamp_scale)
        return F.relu(c).pow(2)

    x = torch.randn(batch_tokens, in_dim, dtype=torch.float32)
    y_orig = _clamped_relu2(x @ w1_orig) @ w2_orig
    y_zeroed = _clamped_relu2(x @ w1_zeroed) @ w2_orig

    max_abs_diff = float((y_orig - y_zeroed).abs().max().item())
    assert max_abs_diff == 0.0


def test_load_dead_neuron_mask_map_and_install_guards(tmp_path: Path) -> None:
    mask = torch.zeros((2, 4, 32), dtype=torch.bool)
    mask[0, 1, [0, 3, 7]] = True
    mask[1, 3, [31]] = True
    moe_layers = torch.tensor([3, 37], dtype=torch.int32)
    mask_path = tmp_path / "dead_mask.safetensors"
    save_file({"dead_mask": mask, "moe_layers": moe_layers}, str(mask_path))

    mask_map, total_dead = load_dead_neuron_mask_map(mask_path)
    # Sparse dict only stores experts with dead.any() == True.
    assert set(mask_map.keys()) == {(3, 1), (37, 3)}
    assert total_dead == 4
    assert torch.equal(mask_map[(3, 1)], mask[0, 1])
    assert torch.equal(mask_map[(37, 3)], mask[1, 3])

    # Verify install_exl3_ptq_guards installs both refit and dead-pair guards cleanly.
    import exllamav3.modules.linear as lmod
    import exllamav3.modules.quant.exl3_lib as exl3_lib_pkg
    import exllamav3.modules.quant.exl3_lib.quantize as qmod

    install_exl3_ptq_guards(
        max_scale_ratio=8.0,
        dead_neuron_mask_path=mask_path,
        disable_w1_out_scales_on_dead=True,
    )
    assert getattr(qmod, "_exl3_qad_refit_guarded", False) is True
    assert getattr(qmod, "_exl3_qad_dead_pair_guarded", False) is True
    assert lmod.quantize_exl3 is qmod.quantize_exl3
    assert lmod.quantize_exl3_batch is qmod.quantize_exl3_batch
    assert exl3_lib_pkg.quantize_exl3 is qmod.quantize_exl3
    assert exl3_lib_pkg.quantize_exl3_batch is qmod.quantize_exl3_batch

    # Clear active state after test so other tests are unaffected.
    install_exl3_ptq_guards(max_scale_ratio=8.0, dead_neuron_mask_path=None)


