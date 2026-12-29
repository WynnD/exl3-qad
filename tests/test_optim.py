"""Tests for optimizer state_dict dtype preservation and EXL3ScaleLinear FP32 precision."""

from __future__ import annotations

import pytest
import torch

from exl3_qad.exl3_linear import EXL3ScaleLinear, MockTrellisDecoder
from exl3_qad.optim import Blockwise8BitAdamW, FP32MasterAdamW


@pytest.mark.parametrize("param_dtype", [torch.bfloat16, torch.float32])
def test_fp32_master_adamw_load_state_dict_preserves_dtypes_and_step(
    param_dtype: torch.dtype,
) -> None:
    torch.manual_seed(0)
    # Small LR so BF16 params would stall without FP32 master weights.
    p_orig = torch.nn.Parameter(torch.ones(64, dtype=param_dtype))
    opt_orig = FP32MasterAdamW([p_orig], lr=1e-4, weight_decay=0.01)

    for step_idx in range(3):
        p_orig.grad = torch.randn(64, dtype=param_dtype) * (1.0 + 0.1 * step_idx)
        opt_orig.step()

    saved_state = opt_orig.state_dict()
    saved_param = p_orig.detach().clone()

    # Load into a fresh optimizer bound to a cloned parameter.
    p_loaded = torch.nn.Parameter(saved_param.clone())
    opt_loaded = FP32MasterAdamW([p_loaded], lr=1e-4, weight_decay=0.01)
    opt_loaded.load_state_dict(saved_state)

    st_loaded = opt_loaded.state[p_loaded]
    assert st_loaded["step"] == 3
    assert isinstance(st_loaded["step"], int)
    for key in ("master", "exp_avg", "exp_avg_sq"):
        assert st_loaded[key].dtype == torch.float32
        assert st_loaded[key].device == p_loaded.device
        assert torch.equal(st_loaded[key], opt_orig.state[p_orig][key])

    # Verify next step matches bit-for-bit on both BF16 and FP32 params.
    next_grad = torch.randn(64, dtype=param_dtype)
    p_orig.grad = next_grad.clone()
    p_loaded.grad = next_grad.clone()
    opt_orig.step()
    opt_loaded.step()

    assert p_loaded.dtype == param_dtype
    assert torch.equal(p_loaded, p_orig)
    for key in ("master", "exp_avg", "exp_avg_sq"):
        assert opt_loaded.state[p_loaded][key].dtype == torch.float32
        assert torch.equal(opt_loaded.state[p_loaded][key], opt_orig.state[p_orig][key])


@pytest.mark.parametrize("param_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("use_fp8", [False, True])
def test_blockwise_8bit_adamw_load_state_dict_preserves_dtypes_and_step(
    param_dtype: torch.dtype,
    use_fp8: bool,
) -> None:
    torch.manual_seed(1)
    p_orig = torch.nn.Parameter(torch.randn(512, dtype=param_dtype))
    opt_orig = Blockwise8BitAdamW(
        [p_orig], lr=1e-4, weight_decay=0.01, block_size=128, use_fp8=use_fp8
    )

    for step_idx in range(3):
        p_orig.grad = torch.randn(512, dtype=param_dtype) * (1.0 + 0.1 * step_idx)
        opt_orig.step()

    expected_q_dtype = opt_orig.state[p_orig]["exp_avg"].dtype
    assert expected_q_dtype in (torch.float8_e5m2, torch.int8)
    if not use_fp8:
        assert expected_q_dtype == torch.int8

    saved_state = opt_orig.state_dict()
    saved_param = p_orig.detach().clone()

    p_loaded = torch.nn.Parameter(saved_param.clone())
    opt_loaded = Blockwise8BitAdamW(
        [p_loaded], lr=1e-4, weight_decay=0.01, block_size=128, use_fp8=use_fp8
    )
    opt_loaded.load_state_dict(saved_state)

    st_orig = opt_orig.state[p_orig]
    st_loaded = opt_loaded.state[p_loaded]
    assert st_loaded["step"] == 3
    assert isinstance(st_loaded["step"], int)
    for key in ("master", "exp_avg_scale", "exp_avg_sq_scale"):
        assert st_loaded[key].dtype == torch.float32
        assert st_loaded[key].device == p_loaded.device
        assert torch.equal(st_loaded[key], st_orig[key])
    for key in ("exp_avg", "exp_avg_sq"):
        assert st_loaded[key].dtype == expected_q_dtype
        assert st_loaded[key].device == p_loaded.device
        assert torch.equal(st_loaded[key].view(torch.uint8), st_orig[key].view(torch.uint8))

    next_grad = torch.randn(512, dtype=param_dtype)
    p_orig.grad = next_grad.clone()
    p_loaded.grad = next_grad.clone()
    opt_orig.step()
    opt_loaded.step()

    assert p_loaded.dtype == param_dtype
    assert torch.equal(p_loaded, p_orig)
    assert opt_loaded.state[p_loaded]["master"].dtype == torch.float32
    assert opt_loaded.state[p_loaded]["exp_avg"].dtype == expected_q_dtype
    assert opt_loaded.state[p_loaded]["exp_avg_sq"].dtype == expected_q_dtype
    assert opt_loaded.state[p_loaded]["exp_avg_scale"].dtype == torch.float32
    assert opt_loaded.state[p_loaded]["exp_avg_sq_scale"].dtype == torch.float32
    assert torch.equal(
        opt_loaded.state[p_loaded]["master"], opt_orig.state[p_orig]["master"]
    )


def test_exl3_scale_linear_bf16_accumulates_suh_svh_grads_in_fp32() -> None:
    torch.manual_seed(7)
    decoder = MockTrellisDecoder()
    w_inner = torch.randn(32, 16, dtype=torch.float32) * 0.2
    trellis = decoder.encode(w_inner)
    layer = EXL3ScaleLinear(
        32,
        16,
        trellis,
        decoder=decoder,
        had_k=16,
        had_n=16,
        bias=True,
        cache_w0=True,
        compute_dtype=torch.bfloat16,
    )
    with torch.no_grad():
        layer.suh.copy_(1.0 + 0.1 * torch.randn(32))
        layer.svh.copy_(1.0 + 0.1 * torch.randn(16))
        layer.bias.copy_(torch.randn(16))

    # Mix one large row with many small rows so BF16 reduction drops small contributions
    # whereas FP32 accumulation keeps every element accurately.
    x = torch.randn(512, 32, dtype=torch.bfloat16) * 0.1
    x[0] = 64.0
    grad_out = torch.randn(512, 16, dtype=torch.bfloat16) * 0.1
    grad_out[0] = 64.0

    y = layer(x)
    assert y.dtype == torch.bfloat16
    y.backward(grad_out)

    assert layer.suh.grad is not None and layer.suh.grad.dtype == torch.float32
    assert layer.svh.grad is not None and layer.svh.grad.dtype == torch.float32
    assert layer.bias.grad is not None and layer.bias.grad.dtype == torch.float32

    # Reference manual FP32 accumulation using the exact same BF16 forward tensors.
    w0_bf16 = layer._get_w0(torch.bfloat16, x.device)
    suh_bf16 = layer.suh.detach().to(torch.bfloat16)
    svh_bf16 = layer.svh.detach().to(torch.bfloat16)
    x_scaled = x * suh_bf16
    z = x_scaled @ w0_bf16
    ref_grad_svh = (grad_out.float() * z.float()).sum(dim=0)
    g_z = grad_out * svh_bf16
    g_x_scaled = g_z @ w0_bf16.t()
    ref_grad_suh = (g_x_scaled.float() * x.float()).sum(dim=0)
    ref_grad_bias = grad_out.float().sum(dim=0)

    assert torch.allclose(layer.svh.grad, ref_grad_svh, atol=1e-6, rtol=1e-6)
    assert torch.allclose(layer.suh.grad, ref_grad_suh, atol=1e-6, rtol=1e-6)
    assert torch.allclose(layer.bias.grad, ref_grad_bias, atol=1e-6, rtol=1e-6)

    # Confirm BF16-truncated accumulation actually differs meaningfully (> 1e-3).
    bf16_truncated_svh = (grad_out * z).sum(dim=0).float()
    assert (ref_grad_svh - bf16_truncated_svh).abs().max().item() > 1e-2


def test_exl3_scale_linear_fp32_w0_bypasses_bf16_cache() -> None:
    torch.manual_seed(11)
    decoder = MockTrellisDecoder()
    w_inner = torch.randn(32, 16, dtype=torch.float32) * 0.314159
    trellis = decoder.encode(w_inner)

    cached = EXL3ScaleLinear(
        32,
        16,
        trellis,
        decoder=decoder,
        had_k=16,
        had_n=16,
        cache_w0=True,
        compute_dtype=torch.bfloat16,
    )
    uncached = EXL3ScaleLinear(
        32,
        16,
        trellis,
        decoder=decoder,
        had_k=16,
        had_n=16,
        cache_w0=False,
        compute_dtype=None,
    )
    with torch.no_grad():
        suh = 1.0 + 0.1 * torch.randn(32)
        svh = 1.0 + 0.1 * torch.randn(16)
        cached.suh.copy_(suh)
        cached.svh.copy_(svh)
        uncached.suh.copy_(suh)
        uncached.svh.copy_(svh)

    # Prime BF16 training cache first.
    _ = cached(torch.randn(2, 32, dtype=torch.bfloat16))
    assert cached._w0_cache is not None
    assert cached._w0_cache.dtype == torch.bfloat16
    bf16_cache_ref = cached._w0_cache.clone()

    # Exact FP32 w0 and effective_weight must match uncached FP32 with 0.0 error.
    w0_fp32 = cached._get_w0(torch.float32, torch.device("cpu"))
    w0_ref = uncached._get_w0(torch.float32, torch.device("cpu"))
    assert w0_fp32.dtype == torch.float32
    assert torch.equal(w0_fp32, w0_ref)
    assert (w0_fp32 - w0_ref).abs().max().item() == 0.0

    eff_fp32 = cached.effective_weight(torch.float32)
    eff_ref = uncached.effective_weight(torch.float32)
    assert torch.equal(eff_fp32, eff_ref)
    assert (eff_fp32 - eff_ref).abs().max().item() == 0.0

    # BF16 cache must remain intact and not overwritten by the FP32 request.
    assert cached._w0_cache.dtype == torch.bfloat16
    assert torch.equal(cached._w0_cache, bf16_cache_ref)
    assert not torch.equal(w0_fp32, bf16_cache_ref.to(torch.float32))


def test_blockwise_8bit_adamw_sqrt_v_outlier_resilience() -> None:
    """With grad=[100.0, 1e-4] in one block, sqrt(v) in FP8 E5M2 keeps 1e-4 from underflowing."""
    if not hasattr(torch, "float8_e5m2"):
        pytest.skip("float8_e5m2 unavailable")
    g = torch.full((256,), 1e-4, dtype=torch.float32)
    g[0] = 100.0

    p_fp8 = torch.nn.Parameter(torch.zeros(256, dtype=torch.float32))
    p_ref = torch.nn.Parameter(torch.zeros(256, dtype=torch.float32))
    opt_fp8 = Blockwise8BitAdamW(
        [p_fp8], lr=1e-3, betas=(0.9, 0.999), eps=1e-12, block_size=256, use_fp8=True
    )
    opt_ref = FP32MasterAdamW(
        [p_ref], lr=1e-3, betas=(0.9, 0.999), eps=1e-12
    )

    for _ in range(5):
        p_fp8.grad = g.clone()
        p_ref.grad = g.clone()
        opt_fp8.step()
        opt_ref.step()

    st = opt_fp8.state[p_fp8]
    assert st["exp_avg_sq"].dtype == torch.float8_e5m2
    assert st["v_is_sqrt"] is True
    # Small coordinate's stored sqrt(v) must stay strictly non-zero (raw v would underflow to 0).
    sv_small = (
        st["exp_avg_sq"][0, 1].float() * st["exp_avg_sq_scale"][0, 0]
    ).item()
    assert sv_small > 0.0
    # Update magnitude on the 1e-4 coordinate must closely match exact FP32 AdamW.
    assert torch.allclose(p_fp8[1:], p_ref[1:], atol=1e-4, rtol=0.15)


@pytest.mark.parametrize("opt_cls", [Blockwise8BitAdamW, FP32MasterAdamW])
@pytest.mark.parametrize("param_dtype", [torch.float32, torch.bfloat16])
def test_sparse_row_mask_idle_rows_lr_scale_and_roundtrip(
    opt_cls: type[torch.optim.Optimizer],
    param_dtype: torch.dtype,
) -> None:
    w = torch.nn.Parameter(torch.ones((8, 16), dtype=param_dtype))
    opt = opt_cls(
        [{"params": [w], "lr": 1e-2, "sparse_row_mask": True}],
        betas=(0.9, 0.95),
    )

    # All-zero gradient is skipped completely (no state initialized).
    w.grad = torch.zeros_like(w)
    opt.step()
    assert len(opt.state[w]) == 0
    assert torch.equal(w.detach(), torch.ones((8, 16), dtype=param_dtype))

    # Step 1: only row 0 active.
    w.grad = torch.zeros_like(w)
    w.grad[0] = 1.0
    opt.step()
    w_after_step1 = w.detach().clone()
    assert torch.all(w_after_step1[0].float() < 1.0)
    assert torch.equal(w_after_step1[1:], torch.ones((7, 16), dtype=param_dtype))

    # Steps 2..15: row 0 idle (grad == 0), row 1 active.
    for _ in range(14):
        w.grad = torch.zeros_like(w)
        w.grad[1] = 1.0
        opt.step()
    assert torch.equal(w.detach()[0], w_after_step1[0])
    assert torch.equal(w.detach()[2:], torch.ones((6, 16), dtype=param_dtype))
    assert opt.state[w]["step_row"].dtype == torch.int32
    assert opt.state[w]["step_row"][0].item() == 1
    assert opt.state[w]["step_row"][1].item() == 14
    assert opt.state[w]["exp_avg"].dtype == torch.float32
    assert opt.state[w]["exp_avg_sq"].dtype == torch.float32

    # Per-row LR scale applies cleanly to active rows.
    row_scale = torch.ones(8, dtype=torch.float32)
    row_scale[2] = 0.5
    w._adamw_row_lr_scale = row_scale
    w.grad = torch.zeros_like(w)
    w.grad[2] = 1.0
    w.grad[3] = 1.0
    opt.step()
    delta_2 = (1.0 - w.detach()[2].float()).mean().item()
    delta_3 = (1.0 - w.detach()[3].float()).mean().item()
    assert abs(delta_2 - 0.5 * delta_3) < (2e-2 if param_dtype == torch.bfloat16 else 1e-5)

    # load_state_dict round-trip preserves int32 step_row and float32 moments/master.
    saved = opt.state_dict()
    w_loaded = torch.nn.Parameter(w.detach().clone())
    w_loaded._adamw_row_lr_scale = row_scale
    opt_loaded = opt_cls(
        [{"params": [w_loaded], "lr": 1e-2, "sparse_row_mask": True}],
        betas=(0.9, 0.95),
    )
    opt_loaded.load_state_dict(saved)
    st_orig = opt.state[w]
    st_load = opt_loaded.state[w_loaded]
    assert st_load["step_row"].dtype == torch.int32
    assert torch.equal(st_load["step_row"], st_orig["step_row"])
    for key in ("exp_avg", "exp_avg_sq"):
        assert st_load[key].dtype == torch.float32
        assert torch.equal(st_load[key], st_orig[key])
    if param_dtype == torch.bfloat16:
        assert st_load["master"].dtype == torch.float32
        assert torch.equal(st_load["master"], st_orig["master"])

    next_grad = torch.zeros_like(w)
    next_grad[0] = -0.5
    next_grad[4] = 0.75
    w.grad = next_grad.clone()
    w_loaded.grad = next_grad.clone()
    opt.step()
    opt_loaded.step()
    assert torch.equal(w_loaded.detach(), w.detach())
    assert torch.equal(opt_loaded.state[w_loaded]["step_row"], opt.state[w]["step_row"])
