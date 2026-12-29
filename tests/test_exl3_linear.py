import pytest
import torch

from exl3_qad.exl3_linear import (
    EXL3ScaleLinear,
    ExLlamaV3TrellisDecoder,
    MockTrellisDecoder,
    TrellisDecoder,
    _EXL3ScaleMatmulFn,
)
from exl3_qad.hadamard import preapply_had_l, preapply_had_r, reconstruct_w0


def test_mock_decoder_roundtrip_exact():
    decoder = MockTrellisDecoder()
    w_inner = torch.randn(32, 16, dtype=torch.float32)
    trellis = decoder.encode(w_inner)
    assert trellis.dtype == torch.int16
    assert trellis.shape == (32, 16)
    decoded = decoder.decode_inner(trellis, 32, 16, 1.0, False, False)
    assert decoded.dtype == torch.float16
    assert torch.equal(decoded, w_inner.to(torch.float16))
    assert isinstance(decoder, TrellisDecoder)


def test_effective_weight_matches_manual_hadamard_scaling():
    torch.manual_seed(0)
    decoder = MockTrellisDecoder()
    w_inner = torch.randn(32, 16, dtype=torch.float32) * 0.1
    trellis = decoder.encode(w_inner)
    layer = EXL3ScaleLinear(
        32,
        16,
        trellis,
        decoder=decoder,
        had_k=16,
        had_n=16,
        bias=True,
    )
    with torch.no_grad():
        layer.suh.copy_(1.0 + 0.1 * torch.randn(32))
        layer.svh.copy_(1.0 + 0.1 * torch.randn(16))
        layer.bias.copy_(torch.randn(16))

    w_dec = decoder.decode_inner(trellis, 32, 16, 1.0, False, False).float()
    w0 = preapply_had_r(preapply_had_l(w_dec, 16), 16)
    manual = (
        layer.suh.detach().unsqueeze(1)
        * w0
        * layer.svh.detach().unsqueeze(0)
    )

    eff_fp32 = layer.effective_weight()
    assert eff_fp32.shape == (32, 16)
    assert torch.allclose(eff_fp32, manual, atol=1e-5, rtol=1e-5)

    eff_fp16 = layer.effective_weight(dtype=torch.float16)
    assert eff_fp16.dtype == torch.float16
    assert torch.allclose(eff_fp16.float(), manual, atol=1e-3, rtol=1e-3)

    manual_direct = reconstruct_w0(w_dec, had_k=16, had_n=16)
    assert torch.allclose(manual_direct, w0, atol=1e-6)


def test_matmul_autograd_gradcheck_float64():
    torch.manual_seed(42)
    w0 = torch.randn(4, 5, dtype=torch.float64)
    x = torch.randn(2, 3, 4, dtype=torch.float64, requires_grad=True)
    suh = (1.0 + 0.1 * torch.randn(4, dtype=torch.float64)).requires_grad_()
    svh = (1.0 + 0.1 * torch.randn(5, dtype=torch.float64)).requires_grad_()
    bias = torch.randn(5, dtype=torch.float64, requires_grad=True)

    def fn(x_in, suh_in, svh_in, bias_in):
        return _EXL3ScaleMatmulFn.apply(x_in, w0, suh_in, svh_in, bias_in)

    assert torch.autograd.gradcheck(
        fn,
        (x, suh, svh, bias),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )


def test_forward_shape_and_gradients_with_frozen_trellis():
    torch.manual_seed(3)
    decoder = MockTrellisDecoder()
    trellis = decoder.encode(torch.randn(32, 16) * 0.1)
    layer = EXL3ScaleLinear(
        32,
        16,
        trellis,
        decoder=decoder,
        had_k=16,
        had_n=16,
        bias=True,
    )
    assert layer.trellis.dtype == torch.int16
    assert layer.trellis.requires_grad is False
    assert layer.suh.dtype == torch.float32
    assert layer.svh.dtype == torch.float32

    x = torch.randn(2, 4, 32, requires_grad=True)
    out = layer(x)
    assert out.shape == (2, 4, 16)
    assert torch.isfinite(out).all()
    out.pow(2).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert layer.suh.grad is not None and layer.suh.grad.abs().sum() > 0
    assert layer.svh.grad is not None and layer.svh.grad.abs().sum() > 0
    assert layer.bias.grad is not None and layer.bias.grad.abs().sum() > 0
    assert layer.trellis.grad is None

    exported = layer.export_tensors("model.layers.0.attn.q_proj")
    assert exported["model.layers.0.attn.q_proj.suh"].dtype == torch.float16
    assert exported["model.layers.0.attn.q_proj.svh"].dtype == torch.float16
    assert "model.layers.0.attn.q_proj.bias" in exported


def test_exllamav3_decoder_has_clear_import_error(monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "exllamav3", None)
    monkeypatch.setitem(__import__("sys").modules, "exllamav3.ext", None)
    monkeypatch.setitem(__import__("sys").modules, "exllamav3_ext", None)
    decoder = ExLlamaV3TrellisDecoder()
    with pytest.raises(ImportError, match="exllamav3"):
        decoder.decode_inner(torch.zeros(2, 2, dtype=torch.int16), 2, 2, 1.0, False, False)


def test_packed_3d_exl3_trellis_shape_and_inferred_k():
    class _Packed3DDecoder:
        def decode_inner(self, trellis, in_features, out_features, K, mcg, mul1):
            assert trellis.ndim == 3
            assert K == pytest.approx(2.5)
            return torch.full((in_features, out_features), 0.05, dtype=torch.float16)

    # Real EXL3 packed trellis: (in//16, out//16, int(16 * 2.5)) = (2, 1, 40)
    packed = torch.zeros(2, 1, 40, dtype=torch.int16)
    layer = EXL3ScaleLinear(
        32,
        16,
        packed,
        decoder=_Packed3DDecoder(),
        had_k=16,
        had_n=16,
        mul1=True,
    )
    assert layer.K == pytest.approx(2.5)
    out = layer(torch.randn(2, 32))
    assert out.shape == (2, 16) and torch.isfinite(out).all()
