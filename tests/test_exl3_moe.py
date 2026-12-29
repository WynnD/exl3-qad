import torch

from exl3_qad.exl3_linear import MockTrellisDecoder
from exl3_qad.exl3_moe import EXL3ShortcutMoE


class _CountingDecoder(MockTrellisDecoder):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def decode_inner(self, trellis, in_features, out_features, K, mcg, mul1):
        self.calls += 1
        return super().decode_inner(trellis, in_features, out_features, K, mcg, mul1)


def _make_moe(seed=0, decoder=None, num_experts=4, top_k=2):
    torch.manual_seed(seed)
    return EXL3ShortcutMoE(
        hidden_size=16,
        expert_latent_dim=16,
        expert_hidden_dim=16,
        num_experts=num_experts,
        top_k=top_k,
        had_k=16,
        had_n=16,
        decoder=decoder if decoder is not None else MockTrellisDecoder(),
    )


def test_forward_shapes_and_lazy_active_expert_decoding():
    moe = _make_moe(seed=1, num_experts=4, top_k=2)
    x = torch.randn(2, 5, 16)
    out, aux = moe(x, x)
    assert out.shape == (2, 5, 16)
    assert aux["router_logits"].shape == (2, 5, 4)
    assert torch.isfinite(out).all()
    assert moe.last_decoded_expert_count <= 2 * 5 * 2
    assert moe.last_decoded_expert_count <= 4

    counting = _CountingDecoder()
    lazy_moe = EXL3ShortcutMoE(
        hidden_size=16,
        expert_latent_dim=16,
        expert_hidden_dim=16,
        num_experts=8,
        top_k=1,
        had_k=16,
        had_n=16,
        decoder=counting,
        use_exl3_nonrouted=False,
    )
    out_lazy, _ = lazy_moe(torch.randn(1, 1, 16), torch.randn(1, 1, 16))
    assert out_lazy.shape == (1, 1, 16)
    assert lazy_moe.last_decoded_expert_count == 1
    # Exactly one active expert should be decoded: w1 + w2 = 2 decoder calls.
    assert counting.calls == 2


def test_wave1_and_wave2_gradient_masks():
    moe = _make_moe(seed=2, num_experts=4, top_k=2)
    x = torch.randn(2, 4, 16)

    moe.set_wave(1)
    assert moe.gate.weight.requires_grad is False
    assert moe.router_biases.requires_grad is False
    assert moe.w1_suh.requires_grad is True
    assert moe.w2_svh.requires_grad is True
    out, _ = moe(x, x)
    out.pow(2).sum().backward()

    active = moe.last_decoded_experts
    assert len(active) > 0
    for eid in active:
        assert moe.w1_suh.grad[eid].abs().sum() > 0
        assert moe.w1_svh.grad[eid].abs().sum() > 0
        assert moe.w2_suh.grad[eid].abs().sum() > 0
        assert moe.w2_svh.grad[eid].abs().sum() > 0
    assert moe.gate.weight.grad is None or torch.count_nonzero(moe.gate.weight.grad) == 0
    assert (
        moe.router_biases.grad is None
        or torch.count_nonzero(moe.router_biases.grad) == 0
    )
    assert moe.w1_trellis.grad is None and moe.w2_trellis.grad is None
    assert moe.w1_trellis.requires_grad is False
    assert moe.w2_trellis.requires_grad is False

    moe.zero_grad(set_to_none=True)
    moe.set_wave(2)
    assert moe.gate.weight.requires_grad is True
    assert moe.router_biases.requires_grad is True
    out2, _ = moe(x, x)
    out2.pow(2).sum().backward()
    assert moe.gate.weight.grad is not None
    assert moe.gate.weight.grad.abs().sum() > 0
    assert moe.router_biases.grad is not None
    assert moe.router_biases.grad.abs().sum() > 0
    assert moe.w1_trellis.grad is None and moe.w2_trellis.grad is None
    assert moe.w1_trellis.requires_grad is False
    assert moe.w2_trellis.requires_grad is False


def test_export_tensors_keys_and_dtypes():
    moe = _make_moe(seed=3)
    prefix = "model.layers.0.mlp"
    exported = moe.export_tensors(prefix)
    for e in range(moe.num_experts):
        for name in ("w1.suh", "w1.svh", "w2.suh", "w2.svh"):
            key = f"{prefix}.experts.{e}.{name}"
            assert key in exported
            assert exported[key].dtype == torch.float16
    assert f"{prefix}.gate.weight" in exported
    assert f"{prefix}.router_biases" in exported
    assert f"{prefix}.routed_expert_norm.weight" in exported
    assert f"{prefix}.routed_expert_down_proj.suh" in exported
    assert f"{prefix}.routed_expert_up_proj.svh" in exported
    assert f"{prefix}.shared_w1.suh" in exported
    assert f"{prefix}.shared_w2.svh" in exported


def test_mixed_rate_per_expert_moe_cpu_fallback_backward_and_ptrs():
    class _RateCheckingDecoder:
        def __init__(self) -> None:
            self.seen_ks: list[float] = []

        def decode_inner(self, trellis, in_features, out_features, K=1.0, mcg=False, mul1=False):
            assert int(trellis.shape[-1]) == int(round(K * 16))
            self.seen_ks.append(float(K))
            return torch.full((in_features, out_features), float(K) * 0.05, dtype=torch.float32)

    dec = _RateCheckingDecoder()
    # 4 experts, packed tiles (1, 1): experts 0, 2 at K=1.0 (dim 16); experts 1, 3 at K=2.0 (dim 32)
    buckets = {
        1.0: torch.zeros((2, 1, 1, 16), dtype=torch.int16),
        2.0: torch.ones((2, 1, 1, 32), dtype=torch.int16),
    }
    rates = torch.tensor([0, 1, 0, 1], dtype=torch.int8)
    slots = torch.tensor([0, 0, 1, 1], dtype=torch.int32)
    moe = EXL3ShortcutMoE(
        hidden_size=16,
        expert_latent_dim=16,
        expert_hidden_dim=16,
        num_experts=4,
        top_k=4,  # route all 4 experts so both K=1.0 and K=2.0 are exercised
        had_k=16,
        had_n=16,
        decoder=dec,
        use_exl3_nonrouted=False,
        w1_trellis=buckets,
        w2_trellis=buckets,
        w1_expert_rates=rates,
        w2_expert_rates=rates,
        w1_expert_slots=slots,
        w2_expert_slots=slots,
    )
    assert moe._mixed_rate is True
    assert moe._rate_keys["w1"] == (1.0, 2.0)
    assert moe._rate_keys["w2"] == (1.0, 2.0)
    assert moe.w1_trellis.numel() == 0
    assert moe.w2_trellis.numel() == 0
    assert moe._can_use_grouped_mm(torch.randn(2, 16, dtype=torch.bfloat16)) is False

    # Verify pointer table maps each expert to the exact bucket base + slot stride.
    ptrs_w1 = moe._trellis_ptr_table("w1")
    b0 = moe._w1_bucket_0
    b1 = moe._w1_bucket_1
    assert ptrs_w1[0].item() == b0.data_ptr()
    assert ptrs_w1[2].item() == b0.data_ptr() + b0.stride(0) * b0.element_size()
    assert ptrs_w1[1].item() == b1.data_ptr()
    assert ptrs_w1[3].item() == b1.data_ptr() + b1.stride(0) * b1.element_size()

    x = torch.randn(2, 3, 16)
    out, aux = moe(x, x)
    assert out.shape == x.shape
    assert aux["router_logits"].shape == (2, 3, 4)
    assert torch.isfinite(out).all()
    assert set(dec.seen_ks) == {1.0, 2.0}

    out.pow(2).sum().backward()
    for eid in range(4):
        assert moe.w1_suh.grad[eid].abs().sum() > 0
        assert moe.w1_svh.grad[eid].abs().sum() > 0
        assert moe.w2_suh.grad[eid].abs().sum() > 0
        assert moe.w2_svh.grad[eid].abs().sum() > 0

    exported = moe.export_tensors("model.layers.0.ffn")
    assert "model.layers.0.ffn.experts.3.w1.suh" in exported
