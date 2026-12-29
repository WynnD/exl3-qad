"""Chunked Top-K distillation losses and exact FP64 KLD evaluation."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class _ChunkedLogSumExpFn(torch.autograd.Function):
    """Exact FP32 chunked logsumexp with O(chunk) memory in forward and backward."""

    @staticmethod
    def forward(ctx, logits: Tensor, tau: float, vocab_chunk: int) -> Tensor:
        vocab = logits.shape[-1]
        with torch.no_grad():
            m: Tensor | None = None
            s: Tensor | None = None
            for start in range(0, vocab, vocab_chunk):
                chunk = logits[..., start : start + vocab_chunk].to(torch.float32)
                if tau != 1.0:
                    chunk = chunk / tau
                chunk_max = chunk.max(dim=-1).values
                if m is None:
                    m = chunk_max
                    safe_m = torch.where(torch.isneginf(m), torch.zeros_like(m), m)
                    s = torch.exp(chunk - safe_m.unsqueeze(-1)).sum(dim=-1)
                else:
                    new_m = torch.maximum(m, chunk_max)
                    safe_new_m = torch.where(
                        torch.isneginf(new_m), torch.zeros_like(new_m), new_m
                    )
                    old_scale = torch.where(
                        torch.isneginf(m),
                        torch.zeros_like(m),
                        torch.exp(m - safe_new_m),
                    )
                    s = s * old_scale + torch.exp(
                        chunk - safe_new_m.unsqueeze(-1)
                    ).sum(dim=-1)
                    m = new_m
            assert m is not None and s is not None
            out = m + torch.log(s)
            lse = torch.where(
                torch.isneginf(m), torch.full_like(out, float("-inf")), out
            )
        ctx.save_for_backward(logits, lse)
        ctx.tau = tau
        ctx.vocab_chunk = vocab_chunk
        return lse

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        logits, lse = ctx.saved_tensors
        tau = ctx.tau
        vocab_chunk = ctx.vocab_chunk
        vocab = logits.shape[-1]
        grad_logits = torch.empty_like(logits)
        g_scaled = (grad_out.to(torch.float32) / tau).unsqueeze(-1)
        lse_u = lse.unsqueeze(-1)
        is_neginf = torch.isneginf(lse_u)
        safe_lse = torch.where(is_neginf, torch.zeros_like(lse_u), lse_u)
        for start in range(0, vocab, vocab_chunk):
            end = min(start + vocab_chunk, vocab)
            chunk = logits[..., start:end].to(torch.float32)
            if tau != 1.0:
                chunk = chunk / tau
            p = torch.exp(chunk - safe_lse)
            p = torch.where(is_neginf, torch.zeros_like(p), p)
            grad_logits[..., start:end] = (g_scaled * p).to(logits.dtype)
        return grad_logits, None, None


def chunked_logsumexp(
    logits: Tensor,
    tau: float = 1.0,
    vocab_chunk: int = 8192,
) -> Tensor:
    """Compute ``logsumexp(logits / tau, dim=-1)`` in FP32 without materializing
    the full ``[..., V]`` probability or ``exp`` tensor.
    """
    if tau <= 0:
        raise ValueError(f"tau must be positive, got {tau}")
    if vocab_chunk <= 0:
        raise ValueError(f"vocab_chunk must be positive, got {vocab_chunk}")
    vocab = logits.shape[-1]
    if vocab == 0:
        raise ValueError("logits must have a non-empty vocabulary dimension")
    return _ChunkedLogSumExpFn.apply(logits, float(tau), int(vocab_chunk))


def _masked_mean(values: Tensor, mask: Tensor | None) -> Tensor:
    flat = values.reshape(-1)
    if mask is None:
        return flat.mean()
    target_dtype = torch.float64 if values.dtype == torch.float64 else torch.float32
    m = mask.to(device=values.device, dtype=target_dtype).reshape(-1)
    if m.numel() != flat.numel():
        raise ValueError(
            f"mask has {m.numel()} elements, expected {flat.numel()} to match values"
        )
    return (flat * m).sum() / m.sum().clamp_min(1.0)


def _chunk_topk_mask(
    idx_2d: Tensor,
    start: int,
    width: int,
    device: torch.device,
) -> Tensor:
    """Boolean mask [N, width] marking indices in [start, start + width)."""
    n_rows = idx_2d.shape[0]
    local = idx_2d - start
    in_chunk = (local >= 0) & (local < width)
    # Route out-of-chunk indices to a sentinel column so scatter_ never overwrites hits.
    safe_local = torch.where(in_chunk, local, torch.full_like(local, width))
    mask_buf = torch.zeros((n_rows, width + 1), dtype=torch.bool, device=device)
    mask_buf.scatter_(1, safe_local, True)
    return mask_buf[:, :width]


def _online_lse_update(
    running_m: Tensor | None,
    running_s: Tensor | None,
    chunk: Tensor,
) -> tuple[Tensor, Tensor]:
    chunk_max = chunk.max(dim=-1).values
    if running_m is None or running_s is None:
        safe_m = torch.where(
            torch.isneginf(chunk_max), torch.zeros_like(chunk_max), chunk_max
        )
        return chunk_max, torch.exp(chunk - safe_m.unsqueeze(-1)).sum(dim=-1)
    new_m = torch.maximum(running_m, chunk_max)
    safe_new_m = torch.where(torch.isneginf(new_m), torch.zeros_like(new_m), new_m)
    old_scale = torch.where(
        torch.isneginf(running_m),
        torch.zeros_like(running_m),
        torch.exp(running_m - safe_new_m),
    )
    new_s = running_s * old_scale + torch.exp(
        chunk - safe_new_m.unsqueeze(-1)
    ).sum(dim=-1)
    return new_m, new_s


def _finalize_lse(running_m: Tensor, running_s: Tensor) -> Tensor:
    is_neg = torch.isneginf(running_m)
    safe_s = torch.where(is_neg, torch.ones_like(running_s), running_s)
    out = running_m + torch.log(safe_s)
    return torch.where(is_neg, torch.full_like(out, float("-inf")), out)


class _ChunkedFullAndTailLSEFn(torch.autograd.Function):
    """Exact chunked (full_lse, tail_lse) with O(chunk) memory and zero cancellation."""

    @staticmethod
    def forward(
        ctx, logits: Tensor, topk_indices: Tensor, tau: float, vocab_chunk: int
    ) -> tuple[Tensor, Tensor]:
        orig_shape = logits.shape
        leading = orig_shape[:-1]
        vocab = orig_shape[-1]
        n_rows = logits.numel() // vocab
        acc_dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
        logits_2d = logits.reshape(n_rows, vocab)
        idx_2d = topk_indices.reshape(n_rows, topk_indices.shape[-1]).long()

        with torch.no_grad():
            full_m: Tensor | None = None
            full_s: Tensor | None = None
            tail_m: Tensor | None = None
            tail_s: Tensor | None = None
            for start in range(0, vocab, vocab_chunk):
                end = min(start + vocab_chunk, vocab)
                width = end - start
                chunk = logits_2d[:, start:end].to(acc_dtype)
                if tau != 1.0:
                    chunk = chunk / tau
                full_m, full_s = _online_lse_update(full_m, full_s, chunk)

                is_topk = _chunk_topk_mask(idx_2d, start, width, logits.device)
                tail_chunk = chunk.masked_fill(is_topk, float("-inf"))
                tail_m, tail_s = _online_lse_update(tail_m, tail_s, tail_chunk)

            assert (
                full_m is not None
                and full_s is not None
                and tail_m is not None
                and tail_s is not None
            )
            full_lse = _finalize_lse(full_m, full_s).reshape(leading)
            tail_lse = _finalize_lse(tail_m, tail_s).reshape(leading)

        ctx.save_for_backward(logits, topk_indices, full_lse, tail_lse)
        ctx.tau = tau
        ctx.vocab_chunk = vocab_chunk
        return full_lse, tail_lse

    @staticmethod
    def backward(ctx, grad_full: Tensor | None, grad_tail: Tensor | None):
        logits, topk_indices, full_lse, tail_lse = ctx.saved_tensors
        tau = ctx.tau
        vocab_chunk = ctx.vocab_chunk
        orig_shape = logits.shape
        vocab = orig_shape[-1]
        n_rows = logits.numel() // vocab
        acc_dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32

        logits_2d = logits.reshape(n_rows, vocab)
        idx_2d = topk_indices.reshape(n_rows, topk_indices.shape[-1]).long()
        grad_logits = torch.empty_like(logits_2d)

        full_u = full_lse.reshape(n_rows, 1)
        full_neginf = torch.isneginf(full_u)
        safe_full_lse = torch.where(full_neginf, torch.zeros_like(full_u), full_u)

        tail_u = tail_lse.reshape(n_rows, 1)
        tail_neginf = torch.isneginf(tail_u)
        safe_tail_lse = torch.where(tail_neginf, torch.zeros_like(tail_u), tail_u)

        gf_scaled = (
            grad_full.to(acc_dtype).reshape(n_rows, 1) / tau
            if grad_full is not None
            else None
        )
        gt_scaled = (
            grad_tail.to(acc_dtype).reshape(n_rows, 1) / tau
            if grad_tail is not None
            else None
        )

        for start in range(0, vocab, vocab_chunk):
            end = min(start + vocab_chunk, vocab)
            width = end - start
            chunk = logits_2d[:, start:end].to(acc_dtype)
            if tau != 1.0:
                chunk = chunk / tau

            grad_chunk = torch.zeros_like(chunk)
            if gf_scaled is not None:
                p_full = torch.exp(chunk - safe_full_lse)
                p_full = torch.where(full_neginf, torch.zeros_like(p_full), p_full)
                grad_chunk = grad_chunk + gf_scaled * p_full

            if gt_scaled is not None:
                is_topk = _chunk_topk_mask(idx_2d, start, width, logits.device)
                # Mask top-K logits before exp so extreme head logits never overflow.
                tail_chunk = chunk.masked_fill(is_topk, float("-inf"))
                p_tail = torch.exp(tail_chunk - safe_tail_lse)
                p_tail = torch.where(
                    tail_neginf | is_topk, torch.zeros_like(p_tail), p_tail
                )
                grad_chunk = grad_chunk + gt_scaled * p_tail

            grad_logits[:, start:end] = grad_chunk.to(logits.dtype)

        return grad_logits.reshape(orig_shape), None, None, None


def chunked_full_and_tail_logsumexp(
    logits: Tensor,
    topk_indices: Tensor,
    tau: float = 1.0,
    vocab_chunk: int = 8192,
) -> tuple[Tensor, Tensor]:
    """Compute exact ``(full_lse, tail_lse)`` without materializing ``[..., V]`` probs.

    ``tail_lse`` excludes ``topk_indices`` per row and equals ``-inf`` when all
    vocab positions are covered by ``topk_indices`` (or masked to ``-inf``).
    """
    if tau <= 0:
        raise ValueError(f"tau must be positive, got {tau}")
    if vocab_chunk <= 0:
        raise ValueError(f"vocab_chunk must be positive, got {vocab_chunk}")
    if logits.ndim < 1 or logits.shape[-1] == 0:
        raise ValueError("logits must have a non-empty vocabulary dimension")
    if topk_indices.ndim != logits.ndim or topk_indices.shape[:-1] != logits.shape[:-1]:
        raise ValueError(
            f"topk_indices shape {tuple(topk_indices.shape)} must match leading "
            f"dims of logits {tuple(logits.shape)}"
        )
    return _ChunkedFullAndTailLSEFn.apply(
        logits, topk_indices, float(tau), int(vocab_chunk)
    )


class TopKKLDistillLoss(nn.Module):
    """Exact cancellation-free Top-K + lumped-tail forward KL over the full vocab."""

    def __init__(
        self,
        tau: float = 1.0,
        vocab_chunk: int = 8192,
        scale_by_tau_sq: bool = False,
    ) -> None:
        super().__init__()
        self.tau = tau
        self.vocab_chunk = vocab_chunk
        self.scale_by_tau_sq = scale_by_tau_sq

    def forward(
        self,
        student_logits: Tensor,
        teacher_indices: Tensor,
        teacher_probs: Tensor,
        mask: Tensor | None = None,
        tau: float | None = None,
        vocab_chunk: int | None = None,
        teacher_tail_mass: Tensor | None = None,
    ) -> Tensor:
        tau_val = self.tau if tau is None else tau
        chunk = self.vocab_chunk if vocab_chunk is None else vocab_chunk
        acc_dtype = (
            torch.float64 if student_logits.dtype == torch.float64 else torch.float32
        )

        full_lse, tail_lse = chunked_full_and_tail_logsumexp(
            student_logits, teacher_indices, tau=tau_val, vocab_chunk=chunk
        )
        s_topk = student_logits.gather(-1, teacher_indices.long()).to(acc_dtype)
        if tau_val != 1.0:
            s_topk = s_topk / tau_val
        log_p_s = s_topk - full_lse.unsqueeze(-1)
        log_q_tail = tail_lse - full_lse

        p_t = teacher_probs.to(
            device=student_logits.device, dtype=acc_dtype
        ).clamp_min(0.0)
        p_t_sum = p_t.sum(dim=-1)
        # Guard against fp16 rounding slightly > 1.0 while preserving genuine tail mass.
        over = p_t_sum > 1.0
        p_t = torch.where(
            over.unsqueeze(-1), p_t / p_t_sum.clamp_min(1.0).unsqueeze(-1), p_t
        )
        if teacher_tail_mass is not None:
            if teacher_tail_mass.shape != student_logits.shape[:-1]:
                raise ValueError(
                    f"teacher_tail_mass shape {tuple(teacher_tail_mass.shape)} does not "
                    f"match leading logits shape {tuple(student_logits.shape[:-1])}"
                )
            p_tail = teacher_tail_mass.to(
                device=student_logits.device, dtype=acc_dtype
            ).clamp(0.0, 1.0)
        else:
            p_tail = (1.0 - p_t.sum(dim=-1)).clamp_min(0.0)

        kl_head = torch.where(
            p_t > 0.0,
            p_t * (p_t.clamp_min(1e-30).log() - log_p_s),
            torch.zeros_like(p_t),
        ).sum(dim=-1)
        tail_valid = (p_tail > 0.0) & torch.isfinite(log_q_tail)
        safe_log_q_tail = torch.where(
            tail_valid, log_q_tail, torch.zeros_like(log_q_tail)
        )
        kl_tail = torch.where(
            tail_valid,
            p_tail * (p_tail.clamp_min(1e-30).log() - safe_log_q_tail),
            torch.zeros_like(p_tail),
        )
        kl = (kl_head + kl_tail).clamp_min(0.0)
        if self.scale_by_tau_sq:
            kl = kl * (tau_val**2)
        return _masked_mean(kl, mask)


class SmoothNucleusTVLoss(nn.Module):
    """Smooth total-variation loss over the teacher's nucleus within Top-K."""

    def __init__(
        self,
        tau: float = 1.0,
        vocab_chunk: int = 8192,
        p_nucleus: float = 0.95,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.tau = tau
        self.vocab_chunk = vocab_chunk
        self.p_nucleus = p_nucleus
        self.eps = eps

    def forward(
        self,
        student_logits: Tensor,
        teacher_indices: Tensor,
        teacher_probs: Tensor,
        mask: Tensor | None = None,
        tau: float | None = None,
        vocab_chunk: int | None = None,
        p_nucleus: float | None = None,
        eps: float | None = None,
    ) -> Tensor:
        tau_val = self.tau if tau is None else tau
        p_nuc = self.p_nucleus if p_nucleus is None else p_nucleus
        eps_val = self.eps if eps is None else eps

        s_topk = student_logits.gather(-1, teacher_indices.long()).float() / tau_val
        p_s_support = torch.softmax(s_topk, dim=-1)

        p_t = teacher_probs.float()
        p_t = p_t / p_t.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        order = torch.argsort(p_t, dim=-1, descending=True)
        p_t = p_t.gather(-1, order)
        p_s_support = p_s_support.gather(-1, order)

        cum = p_t.cumsum(dim=-1)
        nuc_mask = (cum - p_t) < p_nuc
        first = torch.zeros_like(nuc_mask)
        first[..., 0] = True
        nuc_mask = nuc_mask | first
        nuc_f = nuc_mask.to(p_t.dtype)

        diff = p_s_support - p_t
        terms = torch.sqrt(diff.pow(2) + eps_val * eps_val)
        k = nuc_f.sum(dim=-1)
        tv = 0.5 * (terms * nuc_f).sum(dim=-1) - 0.5 * k * eps_val
        tv = tv.clamp_min(0.0)
        return _masked_mean(tv, mask)


class _ExactChunkedSparseKLFn(torch.autograd.Function):
    """Exact cancellation-free Top-K + lumped-tail forward KL directly from hidden states.

    Supports dense linear weights ``[V, H]`` (with optional ``bias``) as well as
    EXL3 scale-only weights ``(w0 [H, V], suh [H], svh [V], bias)`` without
    materializing full ``[B, T, V]`` logits in autograd.
    """

    @staticmethod
    def forward(
        ctx,
        hidden: Tensor,
        weight: Tensor,
        suh: Tensor | None,
        svh: Tensor | None,
        bias: Tensor | None,
        teacher_indices: Tensor,
        teacher_probs: Tensor,
        teacher_tail_mass: Tensor | None,
        mask: Tensor | None,
        chunk_tokens: int,
        tau: float,
        output_multiplier: float = 1.0,
        final_logit_softcapping: float = 0.0,
    ) -> Tensor:
        # Note: _ExactChunkedSparseKLFn computes exact gradients wrt `hidden` only;
        # `lm_head` parameters are treated as frozen during QAD (see README).
        lead_shape = hidden.shape[:-1]
        h_dim = int(hidden.shape[-1])
        n_tok = int(hidden.numel() // h_dim)
        h_flat = hidden.reshape(n_tok, h_dim)
        t_ids = teacher_indices.reshape(n_tok, -1).to(
            device=hidden.device, dtype=torch.long
        )
        t_probs = (
            teacher_probs.reshape(n_tok, -1)
            .to(device=hidden.device, dtype=torch.float32)
            .clamp_min(0.0)
        )
        if teacher_tail_mass is not None:
            t_tail = (
                teacher_tail_mass.reshape(n_tok)
                .to(device=hidden.device, dtype=torch.float32)
                .clamp_min(0.0)
            )
        else:
            t_tail = (1.0 - t_probs.sum(dim=-1)).clamp_min(0.0)

        p_sum = t_probs.sum(dim=-1) + t_tail
        t_probs = t_probs / p_sum.unsqueeze(-1).clamp_min(1e-12)
        t_tail = t_tail / p_sum.clamp_min(1e-12)

        w_flat: Tensor | None = None
        if mask is not None:
            w_flat = (
                mask.reshape(n_tok)
                .to(device=hidden.device, dtype=torch.float32)
                .clamp_min(0.0)
            )
            inv_denom = 1.0 / max(float(w_flat.sum().item()), 1e-12)
        else:
            inv_denom = 1.0 / float(max(n_tok, 1))

        is_exl3 = suh is not None and svh is not None
        w_f32 = weight.detach().to(device=hidden.device, dtype=torch.float32)
        suh_f32 = (
            suh.detach().to(device=hidden.device, dtype=torch.float32)
            if suh is not None
            else None
        )
        svh_f32 = (
            svh.detach().to(device=hidden.device, dtype=torch.float32)
            if svh is not None
            else None
        )
        bias_f32 = (
            bias.detach().to(device=hidden.device, dtype=torch.float32)
            if bias is not None
            else None
        )
        vocab = int(w_f32.shape[1] if is_exl3 else w_f32.shape[0])

        need_grad = hidden.requires_grad
        grad_h_flat = (
            torch.empty((n_tok, h_dim), dtype=hidden.dtype, device=hidden.device)
            if need_grad
            else None
        )
        total_kl = torch.zeros((), dtype=torch.float32, device=hidden.device)
        eps = 1e-12

        for st in range(0, n_tok, chunk_tokens):
            en = min(st + chunk_tokens, n_tok)
            c = en - st
            hc = h_flat[st:en].detach().float()
            ic = t_ids[st:en]
            pc = t_probs[st:en]
            tc = t_tail[st:en]
            wc = (w_flat[st:en] * inv_denom) if w_flat is not None else None

            if is_exl3:
                assert suh_f32 is not None and svh_f32 is not None
                lg = ((hc * suh_f32) @ w_f32) * svh_f32
                if bias_f32 is not None:
                    lg = lg + bias_f32
            else:
                lg = F.linear(hc, w_f32, bias_f32)
            if output_multiplier != 1.0:
                lg = lg * output_multiplier
            t_tanh: Tensor | None = None
            if final_logit_softcapping > 0.0:
                t_tanh = torch.tanh(lg / final_logit_softcapping)
                lg = t_tanh * final_logit_softcapping
            if tau != 1.0:
                lg = lg / tau

            lse_max = lg.amax(dim=-1)
            exp_all = torch.exp((lg - lse_max.unsqueeze(-1)).clamp(max=0.0))
            sum_exp_all = exp_all.sum(dim=-1).clamp_min(1e-30)
            lse = lse_max + torch.log(sum_exp_all)

            cnt = torch.zeros((c, vocab), dtype=torch.int32, device=hidden.device)
            cnt.scatter_add_(1, ic, torch.ones_like(ic, dtype=torch.int32))
            is_top = cnt > 0

            log_q_top = lg.gather(1, ic) - lse.unsqueeze(-1)

            tail_max = lg.masked_fill(is_top, float("-inf")).amax(dim=-1)
            has_tail = torch.isfinite(tail_max)
            safe_tmax = torch.where(has_tail, tail_max, torch.zeros_like(tail_max))
            exp_tail = torch.where(
                is_top,
                torch.zeros_like(lg),
                torch.exp((lg - safe_tmax.unsqueeze(-1)).clamp(max=0.0)),
            )
            sum_exp_tail = exp_tail.sum(dim=-1)
            log_q_tail = safe_tmax + torch.log(sum_exp_tail.clamp_min(1e-30)) - lse

            kl_topk = torch.where(
                pc > 0.0,
                pc * (torch.log(pc.clamp_min(eps)) - log_q_top),
                torch.zeros_like(pc),
            ).sum(dim=-1)
            kl_tail = torch.where(
                (tc > 0.0) & has_tail,
                tc * (torch.log(tc.clamp_min(eps)) - log_q_tail),
                torch.zeros_like(tc),
            )
            kl_vec = kl_topk + kl_tail
            if wc is not None:
                total_kl = total_kl + (kl_vec * wc).sum()
            else:
                total_kl = total_kl + kl_vec.sum() * inv_denom

            if need_grad and grad_h_flat is not None:
                q_all = exp_all / sum_exp_all.unsqueeze(-1)
                p_top = torch.zeros((c, vocab), dtype=torch.float32, device=hidden.device)
                p_top.scatter_add_(1, ic, pc)
                tail_coef = torch.where(
                    (tc > 0.0) & has_tail & (sum_exp_tail > 1e-30),
                    tc / sum_exp_tail.clamp_min(1e-30),
                    torch.zeros_like(tc),
                )
                g_raw = q_all - p_top - exp_tail * tail_coef.unsqueeze(-1)
                g_z = g_raw * (wc.unsqueeze(-1) if wc is not None else inv_denom)
                if tau != 1.0:
                    g_z = g_z / tau
                if t_tanh is not None:
                    g_z = g_z * (1.0 - t_tanh * t_tanh)
                if output_multiplier != 1.0:
                    g_z = g_z * output_multiplier
                if is_exl3:
                    assert suh_f32 is not None and svh_f32 is not None
                    grad_h_flat[st:en] = (((g_z * svh_f32) @ w_f32.t()) * suh_f32).to(
                        hidden.dtype
                    )
                else:
                    grad_h_flat[st:en] = torch.matmul(g_z, w_f32).to(hidden.dtype)

        ctx.shape = (*lead_shape, h_dim)
        if need_grad and grad_h_flat is not None:
            ctx.save_for_backward(grad_h_flat)
        else:
            ctx.save_for_backward()
        return total_kl

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        saved = ctx.saved_tensors
        if not saved:
            return (None,) * 13
        (grad_h_flat,) = saved
        grad_h = (
            (grad_h_flat.float() * grad_out.float())
            .to(grad_h_flat.dtype)
            .view(ctx.shape)
        )
        return (grad_h,) + (None,) * 12


def build_token_loss_weights(
    attention_mask: Tensor,
    assistant_mask: Tensor | None = None,
    *,
    prompt_loss_weight: float = 1.0,
    assistant_loss_weight: float = 1.0,
) -> Tensor:
    """Build per-token loss weights blending prompt and assistant tokens.

    - Valid assistant tokens receive ``assistant_loss_weight``.
    - Valid non-assistant (prompt/system/prose) tokens receive ``prompt_loss_weight``.
    - Padded tokens (``attention_mask == 0``) always receive ``0.0``.
    - If ``assistant_mask is None`` or has no active tokens, valid tokens receive ``1.0``
      (when ``prompt_loss_weight > 0``) or ``prompt_loss_weight`` as fallback.
    """
    if float(prompt_loss_weight) < 0.0:
        raise ValueError(f"prompt_loss_weight must be >= 0, got {prompt_loss_weight}")
    if float(assistant_loss_weight) < 0.0:
        raise ValueError(f"assistant_loss_weight must be >= 0, got {assistant_loss_weight}")
    valid = attention_mask.bool()
    if assistant_mask is None:
        return valid.to(dtype=torch.float32) * float(
            assistant_loss_weight if prompt_loss_weight > 0.0 else 0.0
        )
    asst = assistant_mask.bool() & valid
    prompt = valid & (~asst)
    return (
        asst.to(dtype=torch.float32) * float(assistant_loss_weight)
        + prompt.to(dtype=torch.float32) * float(prompt_loss_weight)
    )


def exact_chunked_sparse_kl(
    hidden: Tensor,
    lm_head: nn.Module | Tensor,
    teacher_indices: Tensor,
    teacher_probs: Tensor,
    teacher_tail_mass: Tensor | None = None,
    mask: Tensor | None = None,
    chunk_tokens: int = 256,
    tau: float = 1.0,
    output_multiplier: float = 1.0,
    final_logit_softcapping: float = 0.0,
) -> Tensor:
    """Exact cancellation-free Top-K + lumped-tail forward KL from hidden states.

    Accepts a raw ``[V, H]`` weight tensor, an ``nn.Linear``, or an
    ``EXL3ScaleLinear`` (decoded via ``_get_w0`` without materializing full
    ``[B, T, V]`` logits in autograd). Supports optional post-projection
    ``output_multiplier`` and ``final_logit_softcapping``
    (``tanh(logits * (output_multiplier / softcap)) * softcap``).
    """
    if tau <= 0.0:
        raise ValueError(f"tau must be positive, got {tau}")
    if int(chunk_tokens) <= 0:
        raise ValueError(f"chunk_tokens must be positive, got {chunk_tokens}")
    if float(final_logit_softcapping) < 0.0:
        raise ValueError(
            f"final_logit_softcapping must be non-negative, got {final_logit_softcapping}"
        )

    suh: Tensor | None = None
    svh: Tensor | None = None
    bias: Tensor | None = None
    if isinstance(lm_head, Tensor):
        weight = lm_head
    elif hasattr(lm_head, "_get_w0") and hasattr(lm_head, "suh") and hasattr(lm_head, "svh"):
        weight = lm_head._get_w0(torch.float32, hidden.device)
        suh = lm_head.suh
        svh = lm_head.svh
        bias = getattr(lm_head, "bias", None)
    elif hasattr(lm_head, "weight") and isinstance(lm_head.weight, Tensor):
        weight = lm_head.weight
        bias = getattr(lm_head, "bias", None)
    else:
        raise TypeError(
            "lm_head must be a Tensor, nn.Linear, or EXL3ScaleLinear, "
            f"got {type(lm_head)!r}"
        )

    return _ExactChunkedSparseKLFn.apply(
        hidden,
        weight,
        suh,
        svh,
        bias,
        teacher_indices,
        teacher_probs,
        teacher_tail_mass,
        mask,
        int(chunk_tokens),
        float(tau),
        float(output_multiplier),
        float(final_logit_softcapping),
    )


def compute_router_margin_kl(
    student_router_logits: Tensor | Sequence[Tensor],
    teacher_topk_ids: Tensor | Sequence[Tensor],
    teacher_topk_probs: Tensor | Sequence[Tensor],
    *,
    tau: float = 0.25,
    stride: int = 8,
    mask: Tensor | None = None,
) -> Tensor:
    """Margin-sharpened (``tau=0.25``) sparse router KL over top-K teacher experts.

    Accepts either single tensors (``[B, T, E]`` vs ``[B, T_s, K]``) or
    per-layer sequences. When ``T != T_s``, student logits (and 2D ``mask`` if
    given at length ``T``) are strided by ``::stride``. Padded rows whose
    teacher probabilities sum to zero contribute exact zero loss and gradient.
    """
    if tau <= 0.0:
        raise ValueError(f"tau must be positive, got {tau}")
    if int(stride) <= 0:
        raise ValueError(f"stride must be positive, got {stride}")
    stride_i = int(stride)

    s_list = (
        [student_router_logits]
        if isinstance(student_router_logits, Tensor)
        else list(student_router_logits)
    )
    id_list = (
        [teacher_topk_ids]
        if isinstance(teacher_topk_ids, Tensor)
        else list(teacher_topk_ids)
    )
    p_list = (
        [teacher_topk_probs]
        if isinstance(teacher_topk_probs, Tensor)
        else list(teacher_topk_probs)
    )
    if not (len(s_list) == len(id_list) == len(p_list)):
        raise ValueError(
            f"router input lengths must match: student={len(s_list)}, "
            f"ids={len(id_list)}, probs={len(p_list)}"
        )
    if not s_list:
        return torch.zeros((), dtype=torch.float32)

    losses: list[Tensor] = []
    for s_lg, t_ids, t_probs in zip(s_list, id_list, p_list, strict=True):
        s_sel = s_lg
        if s_lg.ndim >= 3 and s_lg.shape[1] != t_ids.shape[1]:
            s_sel = s_lg[:, ::stride_i, :]
        if s_sel.shape[:-1] != t_ids.shape[:-1]:
            raise ValueError(
                f"router sequence shape mismatch after stride={stride_i}: "
                f"student {tuple(s_sel.shape[:-1])} vs teacher {tuple(t_ids.shape[:-1])}"
            )
        if t_ids.shape != t_probs.shape:
            raise ValueError(
                f"teacher_topk_ids shape {tuple(t_ids.shape)} does not match "
                f"teacher_topk_probs shape {tuple(t_probs.shape)}"
            )

        num_experts = int(s_sel.shape[-1])
        safe_ids = t_ids.to(device=s_sel.device, dtype=torch.long).clamp(
            0, max(num_experts - 1, 0)
        )
        probs = t_probs.to(device=s_sel.device, dtype=torch.float32).clamp_min(0.0)
        row_valid = probs.sum(dim=-1) > 0.0
        log_p_raw = torch.log(probs.clamp_min(1e-12))
        p_t = torch.softmax(log_p_raw / tau, dim=-1)
        log_p_t = torch.log_softmax(log_p_raw / tau, dim=-1)
        s_gathered = s_sel.float().gather(-1, safe_ids)
        log_q_s = torch.log_softmax(s_gathered / tau, dim=-1)
        kl_pos = (p_t * (log_p_t - log_q_s)).sum(dim=-1)
        kl_pos = torch.where(row_valid, kl_pos.clamp_min(0.0), torch.zeros_like(kl_pos))

        w = row_valid.to(torch.float32)
        if mask is not None:
            rm = mask
            if rm.ndim >= 2 and rm.shape[1] != t_ids.shape[1]:
                if s_lg.ndim >= 3 and rm.shape[1] == s_lg.shape[1]:
                    rm = rm[:, ::stride_i]
                else:
                    raise ValueError(
                        f"mask shape {tuple(mask.shape)} does not match router "
                        f"shape {tuple(t_ids.shape[:-1])}"
                    )
            w = w * rm.to(device=s_sel.device, dtype=torch.float32).clamp_min(0.0)
        losses.append((kl_pos * w).sum() / w.sum().clamp_min(1e-12))

    return torch.stack(losses).mean()


def _zero_scalar(device: torch.device) -> Tensor:
    return torch.zeros((), dtype=torch.float32, device=device)


def _as_tensor_list(value: Tensor | Sequence[Tensor] | None) -> list[Tensor]:
    if value is None:
        return []
    if isinstance(value, Tensor):
        return [value]
    return [torch.as_tensor(v) for v in value]


def _hidden_mse(
    student: Tensor | Sequence[Tensor] | None,
    teacher: Tensor | Sequence[Tensor] | None,
    device: torch.device,
) -> Tensor:
    s_list = _as_tensor_list(student)
    t_list = _as_tensor_list(teacher)
    if not s_list or not t_list:
        return _zero_scalar(device)
    losses: list[Tensor] = []
    for s, t in zip(s_list, t_list, strict=False):
        s_f = s.to(device=device, dtype=torch.float32)
        t_f = t.to(device=device, dtype=torch.float32)
        if s_f.shape != t_f.shape:
            raise ValueError(
                "hidden state shape mismatch: student "
                f"{tuple(s_f.shape)} vs teacher {tuple(t_f.shape)}"
            )
        losses.append(F.mse_loss(s_f, t_f))
    return torch.stack(losses).mean()


def _kl_logits(
    student: Tensor | Sequence[Tensor] | None,
    teacher: Tensor | Sequence[Tensor] | None,
    device: torch.device,
    tau: float = 1.0,
) -> Tensor:
    if tau <= 0.0:
        raise ValueError(f"tau must be positive, got {tau}")
    s_list = _as_tensor_list(student)
    t_list = _as_tensor_list(teacher)
    if not s_list or not t_list:
        return _zero_scalar(device)
    losses: list[Tensor] = []
    for s, t in zip(s_list, t_list, strict=False):
        acc_dtype = torch.float64 if s.dtype == torch.float64 else torch.float32
        s_f = s.to(device=device, dtype=acc_dtype)
        t_f = t.to(device=device, dtype=acc_dtype)
        if s_f.shape != t_f.shape:
            raise ValueError(
                f"logit shape mismatch: student {tuple(s_f.shape)} vs teacher {tuple(t_f.shape)}"
            )
        if tau != 1.0:
            s_f = s_f / tau
            t_f = t_f / tau
        log_p_s = F.log_softmax(s_f, dim=-1)
        log_p_t = F.log_softmax(t_f, dim=-1)
        p_t = log_p_t.exp()
        kl = torch.where(
            torch.isfinite(log_p_t) & (p_t > 0.0),
            p_t * (log_p_t - log_p_s),
            torch.zeros_like(p_t),
        ).sum(dim=-1)
        losses.append(kl.mean())
    return torch.stack(losses).mean()


def _indexer_sparse_kl(
    student: Tensor | Sequence[Tensor] | None,
    teacher: Tensor | Sequence[Tensor] | None,
    device: torch.device,
    idx_topk: int = 32,
    idx_stride: int = 4,
    vocab_chunk: int = 8192,
) -> Tensor:
    """Cancellation-free (idx_topk + lumped tail) forward KL for sparse indexers."""
    if idx_topk <= 0:
        raise ValueError(f"idx_topk must be positive, got {idx_topk}")
    if idx_stride <= 0:
        raise ValueError(f"idx_stride must be positive, got {idx_stride}")
    s_list = _as_tensor_list(student)
    t_list = _as_tensor_list(teacher)
    if not s_list or not t_list:
        return _zero_scalar(device)

    losses: list[Tensor] = []
    for s, t in zip(s_list, t_list, strict=False):
        acc_dtype = torch.float64 if s.dtype == torch.float64 else torch.float32
        s_f = s.to(device=device, dtype=acc_dtype)
        t_f = t.to(device=device, dtype=acc_dtype)
        if s_f.shape != t_f.shape:
            raise ValueError(
                f"indexer logit shape mismatch: student {tuple(s_f.shape)} "
                f"vs teacher {tuple(t_f.shape)}"
            )
        if s_f.ndim >= 2 and idx_stride > 1 and s_f.shape[-2] > idx_stride:
            s_f = s_f[..., ::idx_stride, :]
            t_f = t_f[..., ::idx_stride, :]

        key_dim = s_f.shape[-1]
        if key_dim == 0:
            losses.append(_zero_scalar(device).to(acc_dtype))
            continue

        t_valid = torch.isfinite(t_f)
        row_valid = t_valid.any(dim=-1)
        t_masked = t_f.masked_fill(~t_valid, float("-inf"))
        s_masked = s_f.masked_fill(~t_valid, float("-inf"))

        k_eff = min(int(idx_topk), key_dim)
        with torch.no_grad():
            t_topk_vals, topk_idx = torch.topk(t_masked, k_eff, dim=-1, sorted=True)
            t_full_lse, t_tail_lse = chunked_full_and_tail_logsumexp(
                t_masked, topk_idx, tau=1.0, vocab_chunk=vocab_chunk
            )
            t_topk_valid = torch.isfinite(t_topk_vals)
            safe_t_full_lse = torch.where(
                row_valid, t_full_lse, torch.zeros_like(t_full_lse)
            )
            safe_t_topk = torch.where(
                t_topk_valid, t_topk_vals, torch.zeros_like(t_topk_vals)
            )
            log_p_t = safe_t_topk - safe_t_full_lse.unsqueeze(-1)
            p_t = torch.where(
                t_topk_valid, torch.exp(log_p_t), torch.zeros_like(log_p_t)
            )

        s_full_lse, s_tail_lse = chunked_full_and_tail_logsumexp(
            s_masked, topk_idx, tau=1.0, vocab_chunk=vocab_chunk
        )
        safe_s_full_lse = torch.where(
            row_valid, s_full_lse, torch.zeros_like(s_full_lse)
        )
        s_topk_vals = s_masked.gather(-1, topk_idx)
        safe_s_topk = torch.where(
            t_topk_valid, s_topk_vals, torch.zeros_like(s_topk_vals)
        )
        log_p_s = safe_s_topk - safe_s_full_lse.unsqueeze(-1)

        kl_head = torch.where(
            t_topk_valid & (p_t > 0.0),
            p_t * (log_p_t - log_p_s),
            torch.zeros_like(p_t),
        ).sum(dim=-1)

        tail_valid = (
            row_valid & torch.isfinite(t_tail_lse) & torch.isfinite(s_tail_lse)
        )
        safe_log_p_t_tail = torch.where(
            tail_valid,
            t_tail_lse - safe_t_full_lse,
            torch.zeros_like(safe_t_full_lse),
        )
        p_t_tail = torch.where(
            tail_valid,
            torch.exp(safe_log_p_t_tail),
            torch.zeros_like(safe_t_full_lse),
        )
        safe_log_q_tail = torch.where(
            tail_valid,
            s_tail_lse - safe_s_full_lse,
            torch.zeros_like(safe_s_full_lse),
        )
        kl_tail = torch.where(
            tail_valid & (p_t_tail > 0.0),
            p_t_tail * (safe_log_p_t_tail - safe_log_q_tail),
            torch.zeros_like(safe_t_full_lse),
        )

        kl = torch.where(
            row_valid, (kl_head + kl_tail).clamp_min(0.0), torch.zeros_like(kl_head)
        )
        row_w = row_valid.to(acc_dtype)
        losses.append((kl * row_w).sum() / row_w.sum().clamp_min(1.0))

    return torch.stack(losses).mean()


class CompositeQADLoss(nn.Module):
    """Composite LIL-style QAD objective.

    ``total = w_kl*kl + w_tv*tv + w_hmse*hmse + w_router*router_kl + w_idx*idx_kl``
    """

    def __init__(
        self,
        w_kl: float = 1.0,
        w_tv: float = 0.15,
        w_hmse: float = 4.0,
        w_router: float = 0.05,
        w_idx: float = 0.05,
        tau: float = 1.0,
        vocab_chunk: int = 8192,
        p_nucleus: float = 0.95,
        eps: float = 1e-6,
        scale_by_tau_sq: bool = False,
        router_tau: float = 0.25,
        idx_topk: int = 32,
        idx_stride: int = 4,
    ) -> None:
        super().__init__()
        if router_tau <= 0.0:
            raise ValueError(f"router_tau must be positive, got {router_tau}")
        if idx_topk <= 0:
            raise ValueError(f"idx_topk must be positive, got {idx_topk}")
        if idx_stride <= 0:
            raise ValueError(f"idx_stride must be positive, got {idx_stride}")
        self.w_kl = float(w_kl)
        self.w_tv = float(w_tv)
        self.w_hmse = float(w_hmse)
        self.w_router = float(w_router)
        self.w_idx = float(w_idx)
        self.tau = tau
        self.vocab_chunk = vocab_chunk
        self.router_tau = float(router_tau)
        self.idx_topk = int(idx_topk)
        self.idx_stride = int(idx_stride)
        self.kl_loss = TopKKLDistillLoss(
            tau=tau, vocab_chunk=vocab_chunk, scale_by_tau_sq=scale_by_tau_sq
        )
        self.tv_loss = SmoothNucleusTVLoss(
            tau=tau,
            vocab_chunk=vocab_chunk,
            p_nucleus=p_nucleus,
            eps=eps,
        )

    def forward(
        self,
        student_logits: Tensor,
        teacher_indices: Tensor,
        teacher_probs: Tensor,
        mask: Tensor | None = None,
        hidden_student: Tensor | Sequence[Tensor] | None = None,
        hidden_teacher: Tensor | Sequence[Tensor] | None = None,
        router_student: Tensor | Sequence[Tensor] | None = None,
        router_teacher: Tensor | Sequence[Tensor] | None = None,
        idx_student: Tensor | Sequence[Tensor] | None = None,
        idx_teacher: Tensor | Sequence[Tensor] | None = None,
        tau: float | None = None,
        vocab_chunk: int | None = None,
        teacher_tail_mass: Tensor | None = None,
        **kwargs,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        # Accept common alias spellings for auxiliary inputs.
        aliases = {
            "student_hidden": "hidden_student",
            "teacher_hidden": "hidden_teacher",
            "student_router_logits": "router_student",
            "teacher_router_logits": "router_teacher",
            "router_logits_student": "router_student",
            "router_logits_teacher": "router_teacher",
            "student_router": "router_student",
            "teacher_router": "router_teacher",
            "student_idx_logits": "idx_student",
            "teacher_idx_logits": "idx_teacher",
            "idx_logits_student": "idx_student",
            "idx_logits_teacher": "idx_teacher",
            "student_indexer_logits": "idx_student",
            "teacher_indexer_logits": "idx_teacher",
        }
        local = {
            "hidden_student": hidden_student,
            "hidden_teacher": hidden_teacher,
            "router_student": router_student,
            "router_teacher": router_teacher,
            "idx_student": idx_student,
            "idx_teacher": idx_teacher,
        }
        for key, value in kwargs.items():
            target = aliases.get(key)
            if target is None:
                raise TypeError(f"CompositeQADLoss got an unexpected keyword argument {key!r}")
            if local[target] is None:
                local[target] = value
        hidden_student = local["hidden_student"]
        hidden_teacher = local["hidden_teacher"]
        router_student = local["router_student"]
        router_teacher = local["router_teacher"]
        idx_student = local["idx_student"]
        idx_teacher = local["idx_teacher"]

        device = student_logits.device
        kl = self.kl_loss(
            student_logits,
            teacher_indices,
            teacher_probs,
            mask=mask,
            tau=tau,
            vocab_chunk=vocab_chunk,
            teacher_tail_mass=teacher_tail_mass,
        )
        if self.w_tv == 0.0:
            tv = _zero_scalar(device)
        else:
            tv = self.tv_loss(
                student_logits,
                teacher_indices,
                teacher_probs,
                mask=mask,
                tau=tau,
                vocab_chunk=vocab_chunk,
            )
        hmse = _hidden_mse(hidden_student, hidden_teacher, device)
        router_kl = _kl_logits(
            router_student, router_teacher, device, tau=self.router_tau
        )
        idx_kl = _indexer_sparse_kl(
            idx_student,
            idx_teacher,
            device,
            idx_topk=self.idx_topk,
            idx_stride=self.idx_stride,
            vocab_chunk=self.vocab_chunk if vocab_chunk is None else vocab_chunk,
        )

        total = (
            self.w_kl * kl
            + self.w_tv * tv
            + self.w_hmse * hmse
            + self.w_router * router_kl
            + self.w_idx * idx_kl
        )
        metrics = {
            "kl": kl.detach(),
            "tv": tv.detach(),
            "hmse": hmse.detach(),
            "router_kl": router_kl.detach(),
            "idx_kl": idx_kl.detach(),
            "total": total.detach(),
        }
        return total, metrics


_QUANTILE_EXACT_THRESHOLD = 16_000_000


def _exact_quantiles_fp64(
    values: Tensor,
    quantiles: Sequence[float],
    *,
    quantile_threshold: int = _QUANTILE_EXACT_THRESHOLD,
) -> list[float]:
    """Compute exact linear-interpolated FP64 quantiles safe past PyTorch's 16M cap."""
    n = int(values.numel())
    if n <= 0:
        raise ValueError("cannot compute quantiles of an empty tensor")
    if n <= quantile_threshold:
        q_t = torch.tensor(list(quantiles), dtype=torch.float64, device=values.device)
        return [float(x) for x in torch.quantile(values, q_t).tolist()]
    sorted_vals = torch.sort(values).values
    out: list[float] = []
    for q in quantiles:
        pos = float(q) * (n - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        if lo == hi:
            out.append(float(sorted_vals[lo].item()))
        else:
            frac = pos - lo
            v_lo = float(sorted_vals[lo].item())
            v_hi = float(sorted_vals[hi].item())
            out.append(v_lo + frac * (v_hi - v_lo))
    return out


def exact_fp64_kld(
    ref_logits: Tensor,
    cand_logits: Tensor,
    mask: Tensor | None = None,
    nucleus_p: float = 0.95,
    row_chunk: int = 256,
) -> dict[str, float]:
    """Exact full-vocabulary IEEE-754 float64 KL(ref || cand) plus metrics.

    Valid rows are processed in FP64 chunks so peak memory stays bounded even
    for a full-vocabulary model.
    """
    if int(row_chunk) <= 0:
        raise ValueError(f"row_chunk must be positive, got {row_chunk}")
    ref = torch.as_tensor(ref_logits)
    cand = torch.as_tensor(cand_logits)
    if ref.shape != cand.shape:
        raise ValueError(
            f"logit shape mismatch: ref {tuple(ref.shape)} vs cand {tuple(cand.shape)}"
        )
    if ref.ndim < 1:
        raise ValueError("logits must have at least one dimension")
    vocab = int(ref.shape[-1])
    ref_2d = ref.reshape(-1, vocab)
    cand_2d = cand.reshape(-1, vocab)
    n_rows = int(ref_2d.shape[0])

    weights: Tensor | None = None
    if mask is None:
        ref_sel = ref_2d
        cand_sel = cand_2d
        denom = float(n_rows) if n_rows > 0 else 1.0
    else:
        m = torch.as_tensor(
            mask, device=ref.device, dtype=torch.float64
        ).reshape(-1)
        if m.numel() != n_rows:
            raise ValueError(
                f"mask has {m.numel()} elements, expected {n_rows}"
            )
        valid = m > 0
        ref_sel = ref_2d[valid]
        cand_sel = cand_2d[valid]
        weights = m[valid]
        denom = float(weights.sum().item())
        if denom <= 0.0:
            denom = 1.0

    n_valid = int(ref_sel.shape[0])
    kl_sum = 0.0
    top1_sum = 0.0
    tv_sum = 0.0
    h_sum = 0.0
    high_h_kl_sum = 0.0
    high_h_top1_sum = 0.0
    high_h_weight_sum = 0.0
    high_h_count = 0
    kl_chunks: list[Tensor] = []
    chunk_size = int(row_chunk)
    with torch.no_grad():
        for start in range(0, n_valid, chunk_size):
            end = min(start + chunk_size, n_valid)
            ref_chunk = ref_sel[start:end].to(torch.float64)
            cand_chunk = cand_sel[start:end].to(torch.float64)
            log_p_ref = F.log_softmax(ref_chunk, dim=-1)
            log_p_cand = F.log_softmax(cand_chunk, dim=-1)
            p_ref = log_p_ref.exp()
            p_cand = log_p_cand.exp()

            kl_per = (
                torch.where(
                    p_ref > 0.0,
                    p_ref * (log_p_ref - log_p_cand),
                    torch.zeros_like(p_ref),
                )
                .sum(dim=-1)
                .clamp_min(0.0)
            )
            h_per = (
                torch.where(
                    p_ref > 0.0,
                    -(p_ref * log_p_ref),
                    torch.zeros_like(p_ref),
                )
                .sum(dim=-1)
                .clamp_min(0.0)
            )
            top1_per = (
                ref_chunk.argmax(dim=-1) == cand_chunk.argmax(dim=-1)
            ).to(torch.float64)
            high_h_mask = h_per >= 1.0
            high_h_f = high_h_mask.to(torch.float64)

            sorted_ref, order = torch.sort(p_ref, dim=-1, descending=True)
            cum = sorted_ref.cumsum(dim=-1)
            keep_sorted = (cum - sorted_ref) < float(nucleus_p)
            keep_sorted[..., 0] = True
            nuc_f = keep_sorted.to(torch.float64)

            ref_nuc = sorted_ref * nuc_f
            cand_nuc = p_cand.gather(-1, order) * nuc_f
            ref_nuc = ref_nuc / ref_nuc.sum(dim=-1, keepdim=True).clamp_min(1e-300)
            cand_nuc = cand_nuc / cand_nuc.sum(dim=-1, keepdim=True).clamp_min(1e-300)
            tv_per = 0.5 * (ref_nuc - cand_nuc).abs().sum(dim=-1)

            kl_chunks.append(kl_per.detach().cpu())
            high_h_count += int(high_h_mask.sum().item())
            if weights is not None:
                w_chunk = weights[start:end]
                kl_sum += float((kl_per * w_chunk).sum().item())
                top1_sum += float((top1_per * w_chunk).sum().item())
                tv_sum += float((tv_per * w_chunk).sum().item())
                h_sum += float((h_per * w_chunk).sum().item())
                w_high = w_chunk * high_h_f
                high_h_kl_sum += float((kl_per * w_high).sum().item())
                high_h_top1_sum += float((top1_per * w_high).sum().item())
                high_h_weight_sum += float(w_high.sum().item())
            else:
                kl_sum += float(kl_per.sum().item())
                top1_sum += float(top1_per.sum().item())
                tv_sum += float(tv_per.sum().item())
                h_sum += float(h_per.sum().item())
                high_h_kl_sum += float((kl_per * high_h_f).sum().item())
                high_h_top1_sum += float((top1_per * high_h_f).sum().item())
                high_h_weight_sum += float(high_h_f.sum().item())
            del (
                ref_chunk,
                cand_chunk,
                log_p_ref,
                log_p_cand,
                p_ref,
                p_cand,
                kl_per,
                h_per,
                top1_per,
                high_h_mask,
                high_h_f,
                sorted_ref,
                order,
                cum,
                keep_sorted,
                nuc_f,
                ref_nuc,
                cand_nuc,
                tv_per,
            )

    kld = kl_sum / denom
    top1 = top1_sum / denom
    nucleus_tv = tv_sum / denom
    mean_entropy = h_sum / denom
    nkl = (kld / mean_entropy) if mean_entropy > 0.0 else 0.0
    high_h_frac = (high_h_weight_sum / denom) if n_valid > 0 else 0.0
    high_h_kld = (
        (high_h_kl_sum / high_h_weight_sum) if high_h_weight_sum > 0.0 else 0.0
    )
    high_h_top1 = (
        (high_h_top1_sum / high_h_weight_sum) if high_h_weight_sum > 0.0 else 0.0
    )
    if kl_chunks:
        all_kl = torch.cat(kl_chunks, dim=0)
        p90, p99, p99_9 = _exact_quantiles_fp64(all_kl, (0.90, 0.99, 0.999))
    else:
        p90 = 0.0
        p99 = 0.0
        p99_9 = 0.0
    return {
        "kld": kld,
        "top1": top1,
        "nucleus_tv": nucleus_tv,
        "mean_entropy": mean_entropy,
        "nkl": nkl,
        "high_h_kld": high_h_kld,
        "high_h_top1": high_h_top1,
        "high_h_frac": high_h_frac,
        "high_h_tokens": float(high_h_count),
        "p90": p90,
        "p99": p99,
        "p99_9": p99_9,
    }
