"""Small synthetic NemoChonk-like model used by tests and the CLI smoke command."""

from __future__ import annotations

import copy
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .exl3_linear import EXL3ScaleLinear, MockTrellisDecoder
from .exl3_moe import EXL3ShortcutMoE, RMSNorm
from .teacher_cache import TeacherTopKCache
from .trainer import QADConfig


def _init_trellis(
    decoder: MockTrellisDecoder,
    in_features: int,
    out_features: int,
    scale: float,
) -> Tensor:
    w = torch.randn(in_features, out_features, dtype=torch.float32) * scale
    encode = getattr(decoder, "encode", None)
    if encode is not None:
        return encode(w)
    return torch.zeros(in_features, out_features, dtype=torch.int16)


class _SyntheticBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        expert_latent_dim: int,
        expert_hidden_dim: int,
        num_experts: int,
        top_k: int,
        had_dim: int,
        decoder: MockTrellisDecoder,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(hidden_size)
        self.attn = EXL3ScaleLinear(
            hidden_size,
            hidden_size,
            _init_trellis(decoder, hidden_size, hidden_size, 0.25),
            decoder=decoder,
            had_k=had_dim,
            had_n=had_dim,
            bias=False,
            mul1=True,
        )
        self.norm2 = RMSNorm(hidden_size)
        self.moe = EXL3ShortcutMoE(
            hidden_size,
            expert_latent_dim,
            expert_hidden_dim,
            num_experts,
            top_k,
            had_k=had_dim,
            had_n=had_dim,
            decoder=decoder,
            use_exl3_nonrouted=True,
            init_scale=0.25,
        )

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.norm1(x))
        x_norm = self.norm2(x)
        moe_out, _ = self.moe(x_norm, x_norm)
        return x + moe_out


class SyntheticNemoChonk(nn.Module):
    """Tiny 2-layer NemoChonk-shaped model with EXL3ScaleLinear and MoE layers."""

    def __init__(
        self,
        vocab_size: int = 32,
        hidden_size: int = 16,
        expert_latent_dim: int = 16,
        expert_hidden_dim: int = 16,
        num_experts: int = 4,
        top_k: int = 2,
        num_layers: int = 2,
        had_dim: int = 16,
        seed: int | None = 0,
        decoder: MockTrellisDecoder | None = None,
    ) -> None:
        super().__init__()
        if seed is not None:
            torch.manual_seed(seed)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.expert_latent_dim = expert_latent_dim
        self.expert_hidden_dim = expert_hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.num_layers = num_layers
        self.had_dim = had_dim
        self.decoder = decoder if decoder is not None else MockTrellisDecoder()

        self.register_buffer(
            "embed_tokens", torch.randn(vocab_size, hidden_size, dtype=torch.float32) * 0.5
        )
        self.blocks = nn.ModuleList(
            [
                _SyntheticBlock(
                    hidden_size,
                    expert_latent_dim,
                    expert_hidden_dim,
                    num_experts,
                    top_k,
                    had_dim,
                    self.decoder,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm_f = RMSNorm(hidden_size)
        self.lm_head = EXL3ScaleLinear(
            hidden_size,
            vocab_size,
            _init_trellis(self.decoder, hidden_size, vocab_size, 0.3),
            decoder=self.decoder,
            had_k=had_dim,
            had_n=had_dim,
            bias=False,
            mul1=True,
        )

    def forward(self, input_ids: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        del attention_mask
        x = F.embedding(
            input_ids.long().to(self.embed_tokens.device),
            self.embed_tokens.to(device=input_ids.device),
        )
        for block in self.blocks:
            x = block(x)
        x = self.norm_f(x)
        return self.lm_head(x)

    # ------------------------------------------------------------------
    # Tensor export/load helpers for checkpoint round-trip tests
    # ------------------------------------------------------------------
    def _iter_exl3_linears(self):
        yield "lm_head", self.lm_head
        for i, block in enumerate(self.blocks):
            yield f"blocks.{i}.attn", block.attn
            moe = block.moe
            for name in (
                "routed_expert_down_proj",
                "routed_expert_up_proj",
                "shared_w1",
                "shared_w2",
            ):
                mod = getattr(moe, name)
                if isinstance(mod, EXL3ScaleLinear):
                    yield f"blocks.{i}.moe.{name}", mod

    def _iter_norms(self):
        yield "norm_f", self.norm_f
        for i, block in enumerate(self.blocks):
            yield f"blocks.{i}.norm1", block.norm1
            yield f"blocks.{i}.norm2", block.norm2

    def immutable_tensors(self) -> dict[str, Tensor]:
        out: dict[str, Tensor] = {
            "embed_tokens": self.embed_tokens.detach().cpu().clone()
        }
        marker = torch.tensor([1], dtype=torch.int16)
        for prefix, mod in self._iter_exl3_linears():
            out[f"{prefix}.trellis"] = mod.trellis.detach().cpu().clone()
            out[f"{prefix}.mul1"] = marker.clone()
        for i, block in enumerate(self.blocks):
            moe = block.moe
            moe_prefix = f"blocks.{i}.moe"
            for e in range(moe.num_experts):
                out[f"{moe_prefix}.experts.{e}.w1.trellis"] = (
                    moe.w1_trellis[e].detach().cpu().clone()
                )
                out[f"{moe_prefix}.experts.{e}.w1.mul1"] = marker.clone()
                out[f"{moe_prefix}.experts.{e}.w2.trellis"] = (
                    moe.w2_trellis[e].detach().cpu().clone()
                )
                out[f"{moe_prefix}.experts.{e}.w2.mul1"] = marker.clone()
        return out

    def updated_tensors(self) -> dict[str, Tensor]:
        out: dict[str, Tensor] = {}
        for prefix, mod in self._iter_exl3_linears():
            out[f"{prefix}.suh"] = mod.suh.detach().cpu().clone()
            out[f"{prefix}.svh"] = mod.svh.detach().cpu().clone()
            if mod.bias is not None:
                out[f"{prefix}.bias"] = mod.bias.detach().cpu().clone()
        for prefix, norm in self._iter_norms():
            out[f"{prefix}.weight"] = norm.weight.detach().cpu().clone()
        for i, block in enumerate(self.blocks):
            moe_prefix = f"blocks.{i}.moe"
            moe = block.moe
            out[f"{moe_prefix}.gate.weight"] = moe.gate.weight.detach().cpu().clone()
            out[f"{moe_prefix}.router_biases"] = moe.router_biases.detach().cpu().clone()
            out[f"{moe_prefix}.routed_expert_norm.weight"] = (
                moe.routed_expert_norm.weight.detach().cpu().clone()
            )
            for e in range(moe.num_experts):
                out[f"{moe_prefix}.experts.{e}.w1.suh"] = (
                    moe.w1_suh[e].detach().cpu().clone()
                )
                out[f"{moe_prefix}.experts.{e}.w1.svh"] = (
                    moe.w1_svh[e].detach().cpu().clone()
                )
                out[f"{moe_prefix}.experts.{e}.w2.suh"] = (
                    moe.w2_suh[e].detach().cpu().clone()
                )
                out[f"{moe_prefix}.experts.{e}.w2.svh"] = (
                    moe.w2_svh[e].detach().cpu().clone()
                )
            for name in (
                "routed_expert_down_proj",
                "routed_expert_up_proj",
                "shared_w1",
                "shared_w2",
            ):
                mod = getattr(moe, name)
                sub_prefix = f"{moe_prefix}.{name}"
                if isinstance(mod, EXL3ScaleLinear):
                    out[f"{sub_prefix}.suh"] = mod.suh.detach().cpu().clone()
                    out[f"{sub_prefix}.svh"] = mod.svh.detach().cpu().clone()
                    if mod.bias is not None:
                        out[f"{sub_prefix}.bias"] = mod.bias.detach().cpu().clone()
                elif isinstance(mod, nn.Linear):
                    out[f"{sub_prefix}.weight"] = mod.weight.detach().cpu().clone()
                    if mod.bias is not None:
                        out[f"{sub_prefix}.bias"] = mod.bias.detach().cpu().clone()
        return out

    def full_tensors(self) -> dict[str, Tensor]:
        out = self.immutable_tensors()
        out.update(self.updated_tensors())
        return out

    def load_tensors(self, tensors: dict[str, Tensor]) -> None:
        def copy_to(dst: Tensor, value: Tensor) -> None:
            with torch.no_grad():
                dst.copy_(value.to(device=dst.device, dtype=dst.dtype))

        if "embed_tokens" in tensors:
            copy_to(self.embed_tokens, tensors["embed_tokens"])

        for prefix, mod in self._iter_exl3_linears():
            if f"{prefix}.trellis" in tensors:
                copy_to(mod.trellis, tensors[f"{prefix}.trellis"])
            if f"{prefix}.suh" in tensors:
                copy_to(mod.suh, tensors[f"{prefix}.suh"])
            if f"{prefix}.svh" in tensors:
                copy_to(mod.svh, tensors[f"{prefix}.svh"])
            if mod.bias is not None and f"{prefix}.bias" in tensors:
                copy_to(mod.bias, tensors[f"{prefix}.bias"])

        for prefix, norm in self._iter_norms():
            if f"{prefix}.weight" in tensors:
                copy_to(norm.weight, tensors[f"{prefix}.weight"])

        for i, block in enumerate(self.blocks):
            moe_prefix = f"blocks.{i}.moe"
            moe = block.moe
            if f"{moe_prefix}.gate.weight" in tensors:
                copy_to(moe.gate.weight, tensors[f"{moe_prefix}.gate.weight"])
            if f"{moe_prefix}.router_biases" in tensors:
                copy_to(moe.router_biases, tensors[f"{moe_prefix}.router_biases"])
            if f"{moe_prefix}.routed_expert_norm.weight" in tensors:
                copy_to(
                    moe.routed_expert_norm.weight,
                    tensors[f"{moe_prefix}.routed_expert_norm.weight"],
                )
            for name in (
                "routed_expert_down_proj",
                "routed_expert_up_proj",
                "shared_w1",
                "shared_w2",
            ):
                mod = getattr(moe, name)
                sub_prefix = f"{moe_prefix}.{name}"
                if isinstance(mod, EXL3ScaleLinear):
                    if f"{sub_prefix}.trellis" in tensors:
                        copy_to(mod.trellis, tensors[f"{sub_prefix}.trellis"])
                    if f"{sub_prefix}.suh" in tensors:
                        copy_to(mod.suh, tensors[f"{sub_prefix}.suh"])
                    if f"{sub_prefix}.svh" in tensors:
                        copy_to(mod.svh, tensors[f"{sub_prefix}.svh"])
                    if mod.bias is not None and f"{sub_prefix}.bias" in tensors:
                        copy_to(mod.bias, tensors[f"{sub_prefix}.bias"])
                elif isinstance(mod, nn.Linear):
                    if f"{sub_prefix}.weight" in tensors:
                        copy_to(mod.weight, tensors[f"{sub_prefix}.weight"])
                    if mod.bias is not None and f"{sub_prefix}.bias" in tensors:
                        copy_to(mod.bias, tensors[f"{sub_prefix}.bias"])
            for e in range(moe.num_experts):
                if f"{moe_prefix}.experts.{e}.w1.trellis" in tensors:
                    copy_to(
                        moe.w1_trellis[e],
                        tensors[f"{moe_prefix}.experts.{e}.w1.trellis"],
                    )
                if f"{moe_prefix}.experts.{e}.w2.trellis" in tensors:
                    copy_to(
                        moe.w2_trellis[e],
                        tensors[f"{moe_prefix}.experts.{e}.w2.trellis"],
                    )
                if f"{moe_prefix}.experts.{e}.w1.suh" in tensors:
                    copy_to(
                        moe.w1_suh[e],
                        tensors[f"{moe_prefix}.experts.{e}.w1.suh"],
                    )
                if f"{moe_prefix}.experts.{e}.w1.svh" in tensors:
                    copy_to(
                        moe.w1_svh[e],
                        tensors[f"{moe_prefix}.experts.{e}.w1.svh"],
                    )
                if f"{moe_prefix}.experts.{e}.w2.suh" in tensors:
                    copy_to(
                        moe.w2_suh[e],
                        tensors[f"{moe_prefix}.experts.{e}.w2.suh"],
                    )
                if f"{moe_prefix}.experts.{e}.w2.svh" in tensors:
                    copy_to(
                        moe.w2_svh[e],
                        tensors[f"{moe_prefix}.experts.{e}.w2.svh"],
                    )


def build_synthetic_pair(
    *,
    vocab_size: int = 32,
    hidden_size: int = 16,
    expert_latent_dim: int = 16,
    expert_hidden_dim: int = 16,
    num_experts: int = 4,
    top_k: int = 2,
    num_layers: int = 2,
    had_dim: int = 16,
    seed: int = 7,
    noise: float = 0.1,
) -> tuple[SyntheticNemoChonk, SyntheticNemoChonk, MockTrellisDecoder]:
    """Build a teacher and a scale-perturbed EXL3 student sharing trellis codes."""
    decoder = MockTrellisDecoder()
    teacher = SyntheticNemoChonk(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        expert_latent_dim=expert_latent_dim,
        expert_hidden_dim=expert_hidden_dim,
        num_experts=num_experts,
        top_k=top_k,
        num_layers=num_layers,
        had_dim=had_dim,
        seed=seed,
        decoder=decoder,
    )
    student = copy.deepcopy(teacher)
    generator = torch.Generator().manual_seed(seed + 1000)
    with torch.no_grad():
        for name, param in student.named_parameters():
            if name.endswith("suh") or name.endswith("svh"):
                noise_t = torch.randn(param.shape, generator=generator, dtype=param.dtype)
                param.add_(noise_t * noise)
    return teacher, student, decoder


def write_synthetic_teacher_cache(
    teacher: SyntheticNemoChonk,
    input_ids: Tensor,
    cache_dir: str | Path,
    top_k: int = 4,
    shard_size: int = 8,
) -> TeacherTopKCache:
    cache = TeacherTopKCache(cache_dir)
    was_training = teacher.training
    teacher.eval()
    try:
        with torch.no_grad():
            for start in range(0, input_ids.shape[0], shard_size):
                ids = input_ids[start : start + shard_size].to(torch.int64)
                logits = teacher(ids)
                probs = torch.softmax(logits.float(), dim=-1)
                topk_probs, topk_indices = torch.topk(probs, k=top_k, dim=-1)
                mask = torch.ones(ids.shape, dtype=torch.uint8)
                cache.write_shard(
                    input_ids=ids,
                    topk_indices=topk_indices,
                    topk_probs=topk_probs,
                    attention_mask=mask,
                )
    finally:
        teacher.train(was_training)
    return cache


def make_smoke_setup(
    *,
    save_dir: str | Path,
    cache_dir: str | Path,
    seed: int = 11,
    noise: float = 0.12,
    wave1_steps: int = 24,
    wave2_steps: int = 16,
) -> tuple[
    SyntheticNemoChonk,
    SyntheticNemoChonk,
    TeacherTopKCache,
    QADConfig,
    list[dict[str, Tensor]],
]:
    teacher, student, _ = build_synthetic_pair(seed=seed, noise=noise)
    vocab_size = teacher.vocab_size
    seq_len = 8
    generator = torch.Generator().manual_seed(seed + 1)
    train_ids = torch.randint(0, vocab_size, (16, seq_len), generator=generator)
    eval_ids = torch.randint(0, vocab_size, (4, seq_len), generator=generator)
    cache = write_synthetic_teacher_cache(
        teacher, train_ids, cache_dir, top_k=vocab_size
    )
    eval_loader = [
        {
            "input_ids": eval_ids,
            "attention_mask": torch.ones_like(eval_ids, dtype=torch.uint8),
        }
    ]
    config = QADConfig(
        wave1_steps=wave1_steps,
        wave2_steps=wave2_steps,
        batch_size=4,
        grad_accum=1,
        suh_svh_lr=1e-2,
        carrier_lr=5e-3,
        router_lr=5e-3,
        weight_decay=0.0,
        max_grad_norm=1.0,
        warmup_ratio=0.1,
        eval_every=max(1, (wave1_steps + wave2_steps) // 4),
        save_dir=save_dir,
        w_kl=1.0,
        w_tv=0.15,
        w_hmse=0.0,
        w_router=0.0,
        w_idx=0.0,
        vocab_chunk=8192,
        seed=42,
        eval_batches=1,
    )
    return teacher, student, cache, config, eval_loader
