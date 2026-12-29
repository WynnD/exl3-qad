"""Tests for dead-pair gradient & weight masking in EXL3QADTrainer."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

from exl3_qad.exl3_linear import MockTrellisDecoder
from exl3_qad.exl3_moe import EXL3ShortcutMoE
from exl3_qad.teacher_cache import TeacherTopKCache
from exl3_qad.trainer import EXL3QADTrainer, QADConfig


def _build_tiny_cache_and_eval(
    tmp_path: Path, vocab: int = 32, seq_len: int = 8
) -> tuple[TeacherTopKCache, dict[str, torch.Tensor]]:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(123)
    n_samples = 4
    topk = vocab  # exact full-vocab teacher distribution so eval KLD improves monotonically
    input_ids = torch.randint(0, vocab, (n_samples, seq_len), generator=gen, dtype=torch.int32)
    attn_mask = torch.ones((n_samples, seq_len), dtype=torch.uint8)
    raw = torch.randn((n_samples, seq_len, vocab), generator=gen, dtype=torch.float32) * 2.0
    probs = torch.softmax(raw, dim=-1)
    topk_probs, topk_idx = torch.topk(probs, k=topk, dim=-1)
    tail_mass = (1.0 - topk_probs.sum(dim=-1)).clamp_min(0.0)
    shard_name = "shard_00000.safetensors"
    save_file(
        {
            "input_ids": input_ids,
            "attention_mask": attn_mask,
            "topk_indices": topk_idx.to(torch.int32),
            "topk_probs": topk_probs.to(torch.float16),
            "tail_mass": tail_mass.to(torch.float16),
        },
        str(cache_dir / shard_name),
    )
    import json

    manifest = {
        "version": 1,
        "split": "train",
        "vocab_size": vocab,
        "seq_len": seq_len,
        "topk": topk,
        "num_samples": n_samples,
        "shards": [{"file": shard_name, "samples": n_samples}],
    }
    (cache_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    eval_batch = {
        "input_ids": input_ids[:2].long(),
        "attention_mask": torch.ones((2, seq_len), dtype=torch.bool),
        "ref_logits": raw[:2].clone(),
    }
    return TeacherTopKCache(cache_dir), eval_batch


class _LayerWrapper(nn.Module):
    def __init__(self, ffn: nn.Module) -> None:
        super().__init__()
        self.ffn = ffn


class _MoEStudentModel(nn.Module):
    """Minimal multi-layer student using real EXL3ShortcutMoE (uniform or mixed-rate)."""

    def __init__(
        self,
        *,
        vocab: int = 32,
        hidden: int = 16,
        latent: int = 16,
        expert_hidden: int = 16,
        num_experts: int = 4,
        mixed_rate: bool = False,
    ) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.embed.weight.requires_grad_(False)

        decoder = MockTrellisDecoder()

        def _make_moe(seed: int) -> EXL3ShortcutMoE:
            g = torch.Generator().manual_seed(seed)
            if not mixed_rate:
                w1_t = decoder.encode(
                    torch.randn((num_experts, latent, expert_hidden), generator=g) * 0.25
                )
                w2_t = decoder.encode(
                    torch.randn((num_experts, expert_hidden, latent), generator=g) * 0.25
                )
                return EXL3ShortcutMoE(
                    hidden_size=hidden,
                    expert_latent_dim=latent,
                    expert_hidden_dim=expert_hidden,
                    num_experts=num_experts,
                    top_k=num_experts,  # activate all experts so every live channel gets grads
                    had_k=4,
                    had_n=4,
                    decoder=decoder,
                    use_exl3_nonrouted=False,
                    w1_trellis=w1_t,
                    w2_trellis=w2_t,
                )
            # Mixed-rate bucketed trellises (rate 0 -> experts 0,2; rate 1 -> experts 1,3).
            w1_buckets = {
                1.5: decoder.encode(torch.randn((2, latent, expert_hidden), generator=g) * 0.25),
                2.0: decoder.encode(torch.randn((2, latent, expert_hidden), generator=g) * 0.25),
            }
            w2_buckets = {
                1.5: decoder.encode(torch.randn((2, expert_hidden, latent), generator=g) * 0.25),
                2.0: decoder.encode(torch.randn((2, expert_hidden, latent), generator=g) * 0.25),
            }
            rates = torch.tensor([0, 1, 0, 1], dtype=torch.int8)
            slots = torch.tensor([0, 0, 1, 1], dtype=torch.int32)
            return EXL3ShortcutMoE(
                hidden_size=hidden,
                expert_latent_dim=latent,
                expert_hidden_dim=expert_hidden,
                num_experts=num_experts,
                top_k=num_experts,
                had_k=4,
                had_n=4,
                decoder=decoder,
                use_exl3_nonrouted=False,
                w1_trellis=w1_buckets,
                w2_trellis=w2_buckets,
                w1_expert_rates=rates,
                w2_expert_rates=rates,
                w1_expert_slots=slots,
                w2_expert_slots=slots,
            )

        # Layer 0 = dense (not in moe_layers); Layers 1 & 2 = EXL3ShortcutMoE.
        self.layers = nn.ModuleList(
            [
                _LayerWrapper(nn.Linear(hidden, hidden, bias=False)),
                _LayerWrapper(_make_moe(101)),
                _LayerWrapper(_make_moe(202)),
            ]
        )
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask=None, return_aux=False):
        del attention_mask, return_aux
        x = self.embed(input_ids.long())
        x = x + self.layers[0].ffn(x)
        for layer in (self.layers[1], self.layers[2]):
            delta, _ = layer.ffn(x, x)
            x = x + delta
        return self.lm_head(x)


class _BucketedScaleMoE(nn.Module):
    """MoE module whose w1_svh / w2_suh parameters are themselves sharded per rate bucket."""

    def __init__(self, hidden: int = 16, expert_hidden: int = 16) -> None:
        super().__init__()
        self.register_buffer(
            "_w1_expert_rate_idx", torch.tensor([0, 1, 0, 1], dtype=torch.int8)
        )
        self.register_buffer(
            "_w1_expert_slot", torch.tensor([0, 0, 1, 1], dtype=torch.int32)
        )
        self.register_buffer(
            "_w2_expert_rate_idx", torch.tensor([0, 1, 0, 1], dtype=torch.int8)
        )
        self.register_buffer(
            "_w2_expert_slot", torch.tensor([0, 0, 1, 1], dtype=torch.int32)
        )
        self.w1_svh_bucket_0 = nn.Parameter(torch.ones(2, expert_hidden))
        self.w1_svh_bucket_1 = nn.Parameter(torch.ones(2, expert_hidden))
        self.w2_suh_bucket_0 = nn.Parameter(torch.ones(2, expert_hidden))
        self.w2_suh_bucket_1 = nn.Parameter(torch.ones(2, expert_hidden))
        self.proj_in = nn.Linear(hidden, expert_hidden, bias=False)
        self.proj_out = nn.Linear(expert_hidden, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj_in(x)
        s1 = self.w1_svh_bucket_0.mean(dim=0) + self.w1_svh_bucket_1.mean(dim=0)
        s2 = self.w2_suh_bucket_0.mean(dim=0) + self.w2_suh_bucket_1.mean(dim=0)
        return self.proj_out(torch.relu(h * s1) * s2)


class _BucketedScaleStudent(nn.Module):
    def __init__(self, vocab: int = 32, hidden: int = 16, expert_hidden: int = 16) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.embed.weight.requires_grad_(False)
        self.layers = nn.ModuleList(
            [
                _LayerWrapper(nn.Linear(hidden, hidden, bias=False)),
                _LayerWrapper(_BucketedScaleMoE(hidden, expert_hidden)),
            ]
        )
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask=None, return_aux=False):
        del attention_mask, return_aux
        x = self.embed(input_ids.long())
        x = x + self.layers[0].ffn(x)
        x = x + self.layers[1].ffn(x)
        return self.lm_head(x)


def _write_dead_mask(
    path: Path,
    moe_layers: list[int],
    num_experts: int,
    expert_hidden: int,
) -> torch.Tensor:
    mask = torch.zeros((len(moe_layers), num_experts, expert_hidden), dtype=torch.bool)
    for l_idx in range(len(moe_layers)):
        for e_idx in range(num_experts):
            # Mark a distinct subset of channels dead per (layer, expert).
            start = (l_idx * 2 + e_idx) % (expert_hidden - 4)
            mask[l_idx, e_idx, start : start + 4] = True
    save_file(
        {
            "dead_mask": mask,
            "moe_layers": torch.tensor(moe_layers, dtype=torch.int32),
        },
        str(path),
    )
    return mask


@pytest.mark.parametrize("mixed_rate", [False, True])
@pytest.mark.parametrize("optimizer_type", ["fp32_master", "blockwise_8bit", "adamw"])
def test_dead_pair_mask_uniform_and_mixed_rate_moe(
    tmp_path: Path,
    mixed_rate: bool,
    optimizer_type: str,
) -> None:
    torch.manual_seed(7)
    vocab, hidden, expert_hidden, num_experts = 32, 16, 16, 4
    student = _MoEStudentModel(
        vocab=vocab,
        hidden=hidden,
        latent=hidden,
        expert_hidden=expert_hidden,
        num_experts=num_experts,
        mixed_rate=mixed_rate,
    )
    # Seed non-zero initial values on w1_svh / w2_suh so startup zeroing is genuinely tested.
    with torch.no_grad():
        for l_idx in (1, 2):
            student.layers[l_idx].ffn.w1_svh.fill_(1.25)
            student.layers[l_idx].ffn.w2_suh.fill_(0.85)

    mask_path = tmp_path / "dead_mask.safetensors"
    dead_mask = _write_dead_mask(mask_path, [1, 2], num_experts, expert_hidden)

    cache, eval_batch = _build_tiny_cache_and_eval(tmp_path, vocab=vocab)
    cfg = QADConfig(
        wave1_steps=3,
        wave2_steps=2,
        batch_size=2,
        grad_accum=1,
        suh_svh_lr=5e-2,
        dense_lr=1e-2,
        carrier_lr=1e-2,
        router_lr=1e-2,
        eval_every=5,
        save_dir=tmp_path / f"run_{mixed_rate}_{optimizer_type}",
        w_kl=1.0,
        w_tv=0.0,
        w_hmse=0.0,
        w_router=0.0,
        w_idx=0.0,
        chunk_tokens=0,
        optimizer_type=optimizer_type,
        dead_neuron_mask_path=mask_path,
        seed=42,
    )
    trainer = EXL3QADTrainer(
        student=student,
        teacher=None,
        cache=cache,
        config=cfg,
        device="cpu",
        eval_loader=eval_batch,
    )

    # Intercept gradients right after _zero_dead_pair_grads to verify exact 0.0 on dead slices.
    observed_zero_grad_calls = 0
    orig_zero_fn = trainer._zero_dead_pair_grads

    def _checked_zero_grads() -> None:
        nonlocal observed_zero_grad_calls
        orig_zero_fn()
        observed_zero_grad_calls += 1
        for m_i, l_idx in enumerate((1, 2)):
            dm = dead_mask[m_i]
            moe = student.layers[l_idx].ffn
            for p in (moe.w1_svh, moe.w2_suh):
                assert p.grad is not None
                assert torch.equal(p.grad[dm], torch.zeros_like(p.grad[dm]))

    trainer._zero_dead_pair_grads = _checked_zero_grads  # type: ignore[method-assign]

    # Verify post-step weight zeroing runs at startup and after every optimizer.step().
    observed_enforce_calls = 0
    orig_enforce_fn = trainer._enforce_dead_pair_zero_weights

    def _checked_enforce() -> None:
        nonlocal observed_enforce_calls
        orig_enforce_fn()
        observed_enforce_calls += 1
        for m_i, l_idx in enumerate((1, 2)):
            dm = dead_mask[m_i]
            moe = student.layers[l_idx].ffn
            for p in (moe.w1_svh, moe.w2_suh):
                assert torch.equal(p.data[dm], torch.zeros_like(p.data[dm]))

    trainer._enforce_dead_pair_zero_weights = _checked_enforce  # type: ignore[method-assign]

    # Snapshot live channels before run (after startup zeroing would have applied).
    init_live: dict[tuple[int, str], torch.Tensor] = {}
    for m_i, l_idx in enumerate((1, 2)):
        live = ~dead_mask[m_i]
        init_live[(l_idx, "w1_svh")] = student.layers[l_idx].ffn.w1_svh.detach()[live].clone()
        init_live[(l_idx, "w2_suh")] = student.layers[l_idx].ffn.w2_suh.detach()[live].clone()

    result = trainer.run()
    assert result["steps_completed"] == 5
    assert result["best_step"] > 0
    assert observed_zero_grad_calls == 5
    assert observed_enforce_calls >= 6
    assert "dead_pair_mask" in result
    assert result["dead_pair_mask"]["matched_layers"] == 2
    assert result["dead_pair_mask"]["matched_params"] == 4
    assert result["dead_pair_mask"]["locked_dead_channels"] == int(dead_mask.sum().item())

    # Verify dead channels are EXACT 0.0 and live channels updated normally.
    for m_i, l_idx in enumerate((1, 2)):
        dm = dead_mask[m_i]
        live = ~dm
        moe = student.layers[l_idx].ffn
        assert moe._mixed_rate is mixed_rate
        for attr in ("w1_svh", "w2_suh"):
            param = getattr(moe, attr)
            assert torch.equal(param.data[dm], torch.zeros_like(param.data[dm]))
            assert not torch.allclose(param.data[live], init_live[(l_idx, attr)]), (
                f"Expected live channels of layer {l_idx} {attr} to update during QAD"
            )


def test_dead_pair_mask_per_bucket_scale_layout(tmp_path: Path) -> None:
    """Verify mixed-rate modules with per-bucket scale parameters mask the right slots."""
    torch.manual_seed(17)
    vocab, hidden, expert_hidden, num_experts = 32, 16, 16, 4
    student = _BucketedScaleStudent(vocab=vocab, hidden=hidden, expert_hidden=expert_hidden)
    mask_path = tmp_path / "dead_mask_bucketed.safetensors"
    dead_mask = _write_dead_mask(mask_path, [1], num_experts, expert_hidden)

    cache, eval_batch = _build_tiny_cache_and_eval(tmp_path, vocab=vocab)
    cfg = QADConfig(
        wave1_steps=4,
        wave2_steps=0,
        batch_size=2,
        grad_accum=1,
        suh_svh_lr=5e-2,
        dense_lr=1e-2,
        carrier_lr=1e-2,
        eval_every=4,
        save_dir=tmp_path / "run_bucketed",
        w_kl=1.0,
        w_tv=0.0,
        w_hmse=0.0,
        w_router=0.0,
        w_idx=0.0,
        chunk_tokens=0,
        dead_neuron_mask_path=mask_path,
        seed=99,
    )
    trainer = EXL3QADTrainer(
        student=student,
        teacher=None,
        cache=cache,
        config=cfg,
        device="cpu",
        eval_loader=eval_batch,
    )
    moe = student.layers[1].ffn
    # Experts 0, 2 -> bucket 0 slots 0, 1; Experts 1, 3 -> bucket 1 slots 0, 1.
    expected_b0 = torch.stack([dead_mask[0, 0], dead_mask[0, 2]], dim=0)
    expected_b1 = torch.stack([dead_mask[0, 1], dead_mask[0, 3]], dim=0)

    init_b0_live = moe.w1_svh_bucket_0.detach()[~expected_b0].clone()
    init_b1_live = moe.w2_suh_bucket_1.detach()[~expected_b1].clone()

    result = trainer.run()
    assert result["steps_completed"] == 4
    assert result["best_step"] > 0
    assert result["dead_pair_mask"]["matched_params"] == 4

    assert torch.equal(moe.w1_svh_bucket_0.data[expected_b0], torch.zeros_like(moe.w1_svh_bucket_0.data[expected_b0]))
    assert torch.equal(moe.w1_svh_bucket_1.data[expected_b1], torch.zeros_like(moe.w1_svh_bucket_1.data[expected_b1]))
    assert torch.equal(moe.w2_suh_bucket_0.data[expected_b0], torch.zeros_like(moe.w2_suh_bucket_0.data[expected_b0]))
    assert torch.equal(moe.w2_suh_bucket_1.data[expected_b1], torch.zeros_like(moe.w2_suh_bucket_1.data[expected_b1]))

    assert not torch.allclose(moe.w1_svh_bucket_0.data[~expected_b0], init_b0_live)
    assert not torch.allclose(moe.w2_suh_bucket_1.data[~expected_b1], init_b1_live)


def test_dead_pair_mask_zero_grad_before_clipping(tmp_path: Path) -> None:
    """Verify dead channels contribute 0 to reported grad norm."""
    torch.manual_seed(3)
    vocab, hidden, expert_hidden, num_experts = 32, 16, 16, 4
    student = _MoEStudentModel(
        vocab=vocab,
        hidden=hidden,
        latent=hidden,
        expert_hidden=expert_hidden,
        num_experts=num_experts,
        mixed_rate=False,
    )
    # Mark ALL channels dead on both layers -> w1_svh and w2_suh grads must become exact 0.
    mask_path = tmp_path / "all_dead.safetensors"
    save_file(
        {
            "dead_mask": torch.ones((2, num_experts, expert_hidden), dtype=torch.bool),
            "moe_layers": torch.tensor([1, 2], dtype=torch.int32),
        },
        str(mask_path),
    )
    cache, eval_batch = _build_tiny_cache_and_eval(tmp_path, vocab=vocab)
    cfg = QADConfig(
        wave1_steps=1,
        wave2_steps=0,
        batch_size=2,
        grad_accum=1,
        eval_every=1,
        save_dir=tmp_path / "run_all_dead",
        w_kl=1.0,
        w_tv=0.0,
        w_hmse=0.0,
        w_router=0.0,
        w_idx=0.0,
        chunk_tokens=0,
        dead_neuron_mask_path=mask_path,
    )
    trainer = EXL3QADTrainer(
        student=student,
        teacher=None,
        cache=cache,
        config=cfg,
        device="cpu",
        eval_loader=eval_batch,
    )
    # Inject synthetic huge gradients on w1_svh/w2_suh and confirm _zero_dead_pair_grads zeroes them.
    for l_idx in (1, 2):
        student.layers[l_idx].ffn.w1_svh.grad = torch.full_like(
            student.layers[l_idx].ffn.w1_svh, 1e6
        )
        student.layers[l_idx].ffn.w2_suh.grad = torch.full_like(
            student.layers[l_idx].ffn.w2_suh, -1e6
        )
    trainer._zero_dead_pair_grads()
    for l_idx in (1, 2):
        assert float(student.layers[l_idx].ffn.w1_svh.grad.abs().max().item()) == 0.0
        assert float(student.layers[l_idx].ffn.w2_suh.grad.abs().max().item()) == 0.0

    # Also verify full run keeps every single w1_svh/w2_suh entry at exact 0.0.
    trainer.run()
    for l_idx in (1, 2):
        assert float(student.layers[l_idx].ffn.w1_svh.data.abs().max().item()) == 0.0
        assert float(student.layers[l_idx].ffn.w2_suh.data.abs().max().item()) == 0.0
