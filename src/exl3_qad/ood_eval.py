"""Martin-Vit-style exact FP64 zero-floor OOD KLD evaluator.

The evaluator compares candidate logits against reference (Pre-QAD/teacher) logits over the full
vocabulary in IEEE-754 ``float64``.  All KL calculations are zero-floored: an identical candidate
and reference produce exactly ``0.0`` nats.  Per-domain results are aggregated with token-count
weights (or explicit domain weights) to produce grand weighted metrics, and candidate runs are
compared against a named baseline (``pre_qad`` by default) with exact ``delta_kld`` and
percentage KLD reduction.

Metrics (per domain and grand weighted aggregate):
  * ``kld_full``       -- full-vocab KL(ref || cand), mean over valid tokens, nats
  * ``kld_top20``      -- KL over the teacher top-20 logits support, nats
  * ``top1_agreement`` -- fraction of tokens with the same argmax (stored in [0, 1], shown as %)
  * ``nucleus_tv``     -- total variation distance on the teacher p=0.95 nucleus, in [0, 1]
  * ``ppl_ratio``      -- ``exp(nll_cand - nll_ref)``
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

DOMAINS: tuple[str, ...] = ("code", "reasoning", "prose")
METRIC_KEYS: tuple[str, ...] = (
    "kld_full",
    "kld_top20",
    "top1_agreement",
    "nucleus_tv",
    "ppl_ratio",
)
_AGGREGATE_ARITHMETIC_KEYS: tuple[str, ...] = (
    "kld_full",
    "kld_top20",
    "top1_agreement",
    "nucleus_tv",
)
_TINY = 1e-300


def _prepare_rows(
    ref_logits: torch.Tensor,
    cand_logits: torch.Tensor,
    mask: torch.Tensor | None = None,
    target_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor | None]:
    """Flatten logits to valid token rows and return (ref, cand, count, target_ids)."""
    ref = torch.as_tensor(ref_logits)
    cand = torch.as_tensor(cand_logits)
    if ref.ndim < 1 or cand.ndim < 1:
        raise ValueError("logits must have at least one dimension [..., vocab]")
    if ref.shape != cand.shape:
        raise ValueError(
            f"ref_logits and cand_logits shapes must match, got {tuple(ref.shape)} vs "
            f"{tuple(cand.shape)}"
        )
    vocab = ref.shape[-1]
    if vocab < 1:
        raise ValueError("vocab dimension must be non-empty")
    lead_shape = ref.shape[:-1]
    n_rows = math.prod(lead_shape) if lead_shape else 1
    ref_2d = ref.reshape(n_rows, vocab)
    cand_2d = cand.reshape(n_rows, vocab)

    if mask is None:
        valid = torch.ones(n_rows, dtype=torch.bool, device=ref.device)
    else:
        m = torch.as_tensor(mask, device=ref.device)
        if m.shape == lead_shape or m.numel() == n_rows:
            valid = m.reshape(-1).bool()
        else:
            try:
                broadcast = torch.broadcast_to(m, lead_shape)
            except RuntimeError as exc:
                raise ValueError(
                    f"mask shape {tuple(m.shape)} is not broadcastable to logits leading "
                    f"shape {lead_shape}"
                ) from exc
            valid = broadcast.reshape(-1).bool()

    n_valid = int(valid.sum().item())
    if n_valid == 0:
        raise ValueError("no valid tokens after applying mask")
    ref_sel = ref_2d[valid]
    cand_sel = cand_2d[valid]

    tid_sel: torch.Tensor | None = None
    if target_ids is not None:
        tid = torch.as_tensor(target_ids, device=ref.device)
        if tid.shape == lead_shape or tid.numel() == n_rows:
            tid_flat = tid.reshape(-1)[valid]
        else:
            try:
                broadcast = torch.broadcast_to(tid, lead_shape)
            except RuntimeError as exc:
                raise ValueError(
                    f"target_ids shape {tuple(tid.shape)} is not broadcastable to logits "
                    f"leading shape {lead_shape}"
                ) from exc
            tid_flat = broadcast.reshape(-1)[valid]
        tid_sel = tid_flat.long()
        if tid_sel.numel() != n_valid:
            raise ValueError("target_ids could not be aligned with valid logits rows")
        if (tid_sel < 0).any() or (tid_sel >= vocab).any():
            raise ValueError("target_ids contains an id outside the vocabulary")
    return ref_sel, cand_sel, n_valid, tid_sel


def _metrics_from_selected(
    ref_sel: torch.Tensor,
    cand_sel: torch.Tensor,
    target_ids: torch.Tensor | None = None,
    *,
    nucleus_p: float = 0.95,
    top_k: int = 20,
    row_chunk: int = 256,
) -> dict[str, float]:
    """Compute all exact FP64 metrics on already-selected valid token rows."""
    if not (0.0 < float(nucleus_p) <= 1.0):
        raise ValueError(f"nucleus_p must be in (0, 1], got {nucleus_p!r}")
    if int(top_k) < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k!r}")
    if int(row_chunk) <= 0:
        raise ValueError(f"row_chunk must be positive, got {row_chunk!r}")

    ref_2d = torch.as_tensor(ref_sel)
    cand_2d = torch.as_tensor(cand_sel)
    if ref_2d.shape != cand_2d.shape:
        raise ValueError(
            f"ref and cand shapes must match, got {tuple(ref_2d.shape)} vs "
            f"{tuple(cand_2d.shape)}"
        )
    if ref_2d.ndim < 1:
        raise ValueError("logits must have at least one dimension")
    vocab = int(ref_2d.shape[-1])
    ref_2d = ref_2d.reshape(-1, vocab)
    cand_2d = cand_2d.reshape(-1, vocab)
    n_rows = int(ref_2d.shape[0])
    if n_rows <= 0:
        raise ValueError("no valid tokens to evaluate")
    tid_flat: torch.Tensor | None = None
    if target_ids is not None:
        tid_flat = torch.as_tensor(
            target_ids, device=ref_2d.device
        ).reshape(-1).long()
        if tid_flat.numel() != n_rows:
            raise ValueError(
                f"target_ids has {tid_flat.numel()} elements, expected {n_rows}"
            )

    kld_full_sum = 0.0
    kld_top20_sum = 0.0
    top1_sum = 0.0
    nucleus_tv_sum = 0.0
    nll_ref_sum = 0.0
    nll_cand_sum = 0.0
    chunk_size = int(row_chunk)
    with torch.no_grad():
        for start in range(0, n_rows, chunk_size):
            end = min(start + chunk_size, n_rows)
            ref64 = ref_2d[start:end].to(torch.float64)
            cand64 = cand_2d[start:end].to(torch.float64)
            if not torch.isfinite(ref64).all():
                raise ValueError("ref_logits contains non-finite values")
            if not torch.isfinite(cand64).all():
                raise ValueError("cand_logits contains non-finite values")

            log_p_ref = torch.log_softmax(ref64, dim=-1)
            log_p_cand = torch.log_softmax(cand64, dim=-1)
            p_ref = log_p_ref.exp()
            p_cand = log_p_cand.exp()

            # Exact full-vocab KL(ref || cand), zero-floored against negative IEEE roundoff.
            kld_full_per_token = torch.sum(
                p_ref * (log_p_ref - log_p_cand), dim=-1
            ).clamp_min(0.0)
            kld_full_sum += float(kld_full_per_token.sum().item())

            # KL on the teacher top-k support, renormalized on that support.
            k = min(int(top_k), vocab)
            top_idx = torch.topk(
                ref64, k=k, dim=-1, largest=True, sorted=True
            ).indices
            ref_top_logits = ref64.gather(-1, top_idx)
            cand_top_logits = cand64.gather(-1, top_idx)
            log_p_t_top = torch.log_softmax(ref_top_logits, dim=-1)
            p_t_top = log_p_t_top.exp()
            log_p_c_top = torch.log_softmax(cand_top_logits, dim=-1)
            kld_top_per_token = torch.sum(
                p_t_top * (log_p_t_top - log_p_c_top), dim=-1
            ).clamp_min(0.0)
            kld_top20_sum += float(kld_top_per_token.sum().item())

            top1_per_token = (
                ref64.argmax(dim=-1) == cand64.argmax(dim=-1)
            ).to(torch.float64)
            top1_sum += float(top1_per_token.sum().item())

            # Total variation on the teacher's minimal p-nucleus prefix.
            sorted_p, sorted_idx = torch.sort(p_ref, dim=-1, descending=True)
            cumsum = torch.cumsum(sorted_p, dim=-1)
            keep_sorted = (cumsum - sorted_p) < float(nucleus_p)
            keep_sorted[:, 0] = True
            nucleus_mask = torch.zeros_like(p_ref, dtype=torch.bool)
            nucleus_mask.scatter_(-1, sorted_idx, keep_sorted)
            p_t_nucleus = p_ref * nucleus_mask.to(torch.float64)
            p_c_nucleus = p_cand * nucleus_mask.to(torch.float64)
            p_t_nucleus = p_t_nucleus / p_t_nucleus.sum(
                dim=-1, keepdim=True
            ).clamp_min(_TINY)
            p_c_nucleus = p_c_nucleus / p_c_nucleus.sum(
                dim=-1, keepdim=True
            ).clamp_min(_TINY)
            tv_per_token = 0.5 * torch.abs(p_t_nucleus - p_c_nucleus).sum(dim=-1)
            nucleus_tv_sum += float(
                tv_per_token.clamp(0.0, 1.0).sum().item()
            )

            # Expected/target NLL and perplexity ratio.
            if tid_flat is not None:
                tid = tid_flat[start:end].unsqueeze(-1)
                nll_ref_per_token = -log_p_ref.gather(-1, tid).squeeze(-1)
                nll_cand_per_token = -log_p_cand.gather(-1, tid).squeeze(-1)
            else:
                nll_ref_per_token = -(p_ref * log_p_ref).sum(dim=-1)
                nll_cand_per_token = -(p_ref * log_p_cand).sum(dim=-1)
            nll_ref_sum += float(nll_ref_per_token.sum().item())
            nll_cand_sum += float(nll_cand_per_token.sum().item())
            del (
                ref64,
                cand64,
                log_p_ref,
                log_p_cand,
                p_ref,
                p_cand,
                kld_full_per_token,
                top_idx,
                ref_top_logits,
                cand_top_logits,
                log_p_t_top,
                p_t_top,
                log_p_c_top,
                kld_top_per_token,
                top1_per_token,
                sorted_p,
                sorted_idx,
                cumsum,
                keep_sorted,
                nucleus_mask,
                p_t_nucleus,
                p_c_nucleus,
                tv_per_token,
                nll_ref_per_token,
                nll_cand_per_token,
            )

    n = float(n_rows)
    kld_full = kld_full_sum / n
    kld_top20 = kld_top20_sum / n
    top1_agreement = top1_sum / n
    nucleus_tv = nucleus_tv_sum / n
    ppl_ratio = float(math.exp((nll_cand_sum - nll_ref_sum) / n))

    return {
        "kld_full": kld_full,
        "kld_top20": kld_top20,
        "top1_agreement": top1_agreement,
        "nucleus_tv": nucleus_tv,
        "ppl_ratio": ppl_ratio,
    }


def exact_fp64_kld(
    ref_logits: torch.Tensor | Any,
    cand_logits: torch.Tensor | Any,
    mask: torch.Tensor | None = None,
    nucleus_p: float = 0.95,
    target_ids: torch.Tensor | None = None,
    top_k: int = 20,
    row_chunk: int = 256,
) -> dict[str, float]:
    """Compute exact FP64 full-vocab OOD metrics for one candidate vs reference.

    Shapes are ``[..., vocab]``; leading dimensions are flattened with an optional ``mask``.
    If ``target_ids`` is supplied, NLL/PPL use those next-token labels; otherwise they use
    the teacher's expected negative log-likelihood under the reference distribution.
    """
    ref_sel, cand_sel, _, tid_sel = _prepare_rows(
        ref_logits, cand_logits, mask=mask, target_ids=target_ids
    )
    return _metrics_from_selected(
        ref_sel,
        cand_sel,
        tid_sel,
        nucleus_p=nucleus_p,
        top_k=top_k,
        row_chunk=row_chunk,
    )


@contextmanager
def strict_fp64_eval_mode() -> Iterator[None]:
    """Disable TF32 and force highest FP32 matmul precision for exact evaluation."""
    prev_fp32_prec = torch.get_float32_matmul_precision()
    prev_cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(prev_fp32_prec)
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32


def fp32_lm_head_logits(hidden_states: torch.Tensor, lm_head: nn.Module) -> torch.Tensor:
    """Compute LM head logits in exact FP32 for nn.Linear or EXL3ScaleLinear."""
    h = hidden_states.to(dtype=torch.float32)
    eff_fn = getattr(lm_head, "effective_weight", None)
    raw_bias = getattr(lm_head, "bias", None)
    bias = (
        raw_bias.to(device=h.device, dtype=torch.float32)
        if isinstance(raw_bias, torch.Tensor)
        else None
    )
    # Disable autocast explicitly so exact FP32 projection is never downcast to BF16/FP16.
    with torch.autocast(device_type=h.device.type, enabled=False):
        if callable(eff_fn):
            # EXL3ScaleLinear.forward(h_fp32) computes ((h * suh) @ w0) * svh in exact FP32
            # without materializing a full [hidden, vocab] effective_weight() copy.
            if hasattr(lm_head, "suh") and hasattr(lm_head, "svh"):
                return lm_head(h).to(dtype=torch.float32)
            # Generic effective_weight() fallback uses (in_features, out_features) convention.
            w = eff_fn(dtype=torch.float32).to(device=h.device, dtype=torch.float32)
            out = torch.matmul(h, w)
            if bias is not None:
                out = out + bias
            return out
        if hasattr(lm_head, "weight") and isinstance(lm_head.weight, torch.Tensor):
            w = lm_head.weight.to(device=h.device, dtype=torch.float32)
            return F.linear(h, w, bias)
        raise TypeError(
            f"lm_head must be nn.Linear or expose effective_weight(), got {type(lm_head).__name__}"
        )


class _FP32LMHeadWrapper(nn.Module):
    """Non-destructive wrapper that forces exact FP32 execution of a model's lm_head."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self._inner = inner

    @property
    def in_features(self) -> int:
        if hasattr(self._inner, "in_features"):
            return int(self._inner.in_features)
        w = getattr(self._inner, "weight", None)
        if isinstance(w, torch.Tensor):
            return int(w.shape[-1])
        raise AttributeError(f"{type(self._inner).__name__} has no in_features")

    @property
    def out_features(self) -> int:
        if hasattr(self._inner, "out_features"):
            return int(self._inner.out_features)
        w = getattr(self._inner, "weight", None)
        if isinstance(w, torch.Tensor):
            return int(w.shape[0])
        raise AttributeError(f"{type(self._inner).__name__} has no out_features")

    @property
    def weight(self) -> Any:
        # Proxy .weight for HF models (e.g. NemoChonk unemb_logits_in_fp32) that call
        # F.linear(h.float(), self.lm_head.weight.float()) directly.
        return self._inner.weight

    @property
    def bias(self) -> Any:
        return getattr(self._inner, "bias", None)

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self._inner, name)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return fp32_lm_head_logits(hidden_states, self._inner)


@contextmanager
def patch_fp32_lm_head(model: Any) -> Iterator[Any]:
    """Temporarily wrap ``model.lm_head`` (or ``model.language_model.lm_head``) in exact FP32."""
    owner: Any = None
    orig: Any = None
    if getattr(model, "lm_head", None) is not None:
        owner = model
        orig = model.lm_head
    else:
        lang = getattr(model, "language_model", None)
        if lang is not None and getattr(lang, "lm_head", None) is not None:
            owner = lang
            orig = lang.lm_head
    if owner is None or orig is None or isinstance(orig, _FP32LMHeadWrapper):
        yield model
        return
    owner.lm_head = _FP32LMHeadWrapper(orig)
    try:
        yield model
    finally:
        owner.lm_head = orig


def compute_per_token_fp64_stats(
    ref_logits: torch.Tensor | Any,
    cand_logits: torch.Tensor | Any,
    mask: torch.Tensor | None = None,
    row_chunk: int = 256,
) -> dict[str, torch.Tensor]:
    """Compute per-token FP64 KL, reference entropy H, top-1 match, and valid mask in chunks.

    Returns CPU tensors:
      * ``kl``: float64 ``(n_valid,)`` zero-floored ``KL(ref || cand)``
      * ``entropy``: float64 ``(n_valid,)`` zero-floored ``H(ref)``
      * ``top1_match``: float64 ``(n_valid,)`` indicator ``1.0`` or ``0.0``
      * ``mask``: bool matching ``ref_logits.shape[:-1]``
    """
    if int(row_chunk) <= 0:
        raise ValueError(f"row_chunk must be positive, got {row_chunk!r}")
    ref = torch.as_tensor(ref_logits)
    lead_shape = ref.shape[:-1]
    if mask is None:
        valid_mask = torch.ones(lead_shape, dtype=torch.bool, device=ref.device)
    else:
        m = torch.as_tensor(mask, device=ref.device)
        if m.shape == lead_shape:
            valid_mask = m.bool()
        elif m.numel() == (math.prod(lead_shape) if lead_shape else 1):
            valid_mask = m.reshape(lead_shape).bool()
        else:
            valid_mask = torch.broadcast_to(m, lead_shape).bool()

    ref_sel, cand_sel, n_valid, _ = _prepare_rows(ref_logits, cand_logits, mask=valid_mask)
    kl_out = torch.empty((n_valid,), dtype=torch.float64, device="cpu")
    ent_out = torch.empty((n_valid,), dtype=torch.float64, device="cpu")
    top1_out = torch.empty((n_valid,), dtype=torch.float64, device="cpu")

    chunk_size = int(row_chunk)
    with torch.no_grad():
        for start in range(0, n_valid, chunk_size):
            end = min(start + chunk_size, n_valid)
            ref64 = ref_sel[start:end].to(torch.float64)
            cand64 = cand_sel[start:end].to(torch.float64)
            if not torch.isfinite(ref64).all():
                raise ValueError("ref_logits contains non-finite values")
            if not torch.isfinite(cand64).all():
                raise ValueError("cand_logits contains non-finite values")

            log_p_ref = torch.log_softmax(ref64, dim=-1)
            log_p_cand = torch.log_softmax(cand64, dim=-1)
            p_ref = log_p_ref.exp()

            kl_chunk = torch.sum(p_ref * (log_p_ref - log_p_cand), dim=-1).clamp_min(0.0)
            ent_chunk = (-torch.sum(p_ref * log_p_ref, dim=-1)).clamp_min(0.0)
            top1_chunk = (ref64.argmax(dim=-1) == cand64.argmax(dim=-1)).to(torch.float64)

            kl_out[start:end] = kl_chunk.detach().cpu()
            ent_out[start:end] = ent_chunk.detach().cpu()
            top1_out[start:end] = top1_chunk.detach().cpu()
            del ref64, cand64, log_p_ref, log_p_cand, p_ref, kl_chunk, ent_chunk, top1_chunk

    return {
        "kl": kl_out,
        "entropy": ent_out,
        "top1_match": top1_out,
        "mask": valid_mask.detach().cpu(),
    }


def _exact_quantiles_fp64(values: torch.Tensor, quantiles: Sequence[float]) -> list[float]:
    n = int(values.numel())
    if n <= 0:
        raise ValueError("cannot compute quantiles of an empty tensor")
    if n <= 16_000_000:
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


def summarize_fp64_token_stats(
    kls: torch.Tensor | Sequence[float],
    entropies: torch.Tensor | Sequence[float],
    top1s: torch.Tensor | Sequence[float],
    *,
    high_h_threshold: float = 1.0,
    low_h_threshold: float = 0.2,
) -> dict[str, float | int | None]:
    """Summarize per-token FP64 KLD, entropy stratification, and tail quantiles."""
    kl64 = torch.as_tensor(kls, dtype=torch.float64, device="cpu").reshape(-1)
    ent64 = torch.as_tensor(entropies, dtype=torch.float64, device="cpu").reshape(-1)
    t1_64 = torch.as_tensor(top1s, dtype=torch.float64, device="cpu").reshape(-1)
    n = int(kl64.numel())
    if n <= 0:
        raise ValueError("cannot summarize empty token stats")
    if ent64.numel() != n or t1_64.numel() != n:
        raise ValueError(
            f"kls, entropies, and top1s must have equal length, got "
            f"{n}, {ent64.numel()}, {t1_64.numel()}"
        )

    kld = float(kl64.mean().item())
    top1 = float(t1_64.mean().item())
    mean_entropy = float(ent64.mean().item())
    nkl = (kld / mean_entropy) if mean_entropy > 0.0 else 0.0

    high_mask = ent64 >= float(high_h_threshold)
    low_mask = ent64 < float(low_h_threshold)
    high_tokens = int(high_mask.sum().item())
    low_tokens = int(low_mask.sum().item())
    high_frac = float(high_tokens) / float(n)
    low_frac = float(low_tokens) / float(n)

    if high_tokens > 0:
        high_kld = float(kl64[high_mask].mean().item())
        high_top1 = float(t1_64[high_mask].mean().item())
        high_mean_h = float(ent64[high_mask].mean().item())
        high_nkl = (high_kld / high_mean_h) if high_mean_h > 0.0 else 0.0
    else:
        high_kld = None
        high_top1 = None
        high_nkl = None

    p90, p99, p99_9 = _exact_quantiles_fp64(kl64, (0.90, 0.99, 0.999))
    return {
        "kld": kld,
        "top1": top1,
        "tokens": n,
        "mean_entropy": mean_entropy,
        "nkl": nkl,
        "high_h_kld": high_kld,
        "high_h_top1": high_top1,
        "high_h_nkl": high_nkl,
        "high_h_frac": high_frac,
        "high_h_tokens": high_tokens,
        "low_h_frac": low_frac,
        "p90": p90,
        "p99": p99,
        "p99_9": p99_9,
    }


def _is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _extract_p99_9(report: Mapping[str, Any]) -> float | None:
    if _is_real_number(report.get("p99_9")):
        return float(report["p99_9"])
    agg = report.get("aggregate")
    if isinstance(agg, Mapping):
        if _is_real_number(agg.get("p99_9")):
            return float(agg["p99_9"])
        all_stats = agg.get("all_stats")
        if isinstance(all_stats, Mapping) and _is_real_number(all_stats.get("p99_9")):
            return float(all_stats["p99_9"])
        all_entry = agg.get("all")
        if isinstance(all_entry, Mapping) and _is_real_number(all_entry.get("p99_9")):
            return float(all_entry["p99_9"])
        spans = agg.get("spans")
        if isinstance(spans, Mapping):
            sp_all = spans.get("all")
            if isinstance(sp_all, Mapping) and _is_real_number(sp_all.get("p99_9")):
                return float(sp_all["p99_9"])
    return None


def _extract_domain_klds(report: Mapping[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    per_domain = report.get("per_domain")
    if not isinstance(per_domain, Mapping):
        return out
    for domain, entry in per_domain.items():
        if _is_real_number(entry):
            out[str(domain)] = float(entry)
        elif isinstance(entry, Mapping):
            if _is_real_number(entry.get("kld_full")):
                out[str(domain)] = float(entry["kld_full"])
            elif isinstance(entry.get("all"), Mapping) and _is_real_number(
                entry["all"].get("kld_full")
            ):
                out[str(domain)] = float(entry["all"]["kld_full"])
            elif isinstance(entry.get("spans"), Mapping):
                sp_all = entry["spans"].get("all")
                if isinstance(sp_all, Mapping) and _is_real_number(sp_all.get("kld_full")):
                    out[str(domain)] = float(sp_all["kld_full"])
            elif isinstance(entry.get("all_stats"), Mapping) and _is_real_number(
                entry["all_stats"].get("kld")
            ):
                out[str(domain)] = float(entry["all_stats"]["kld"])
    return out


def check_regression_gate(
    baseline_report: Mapping[str, Any],
    candidate_report: Mapping[str, Any],
    max_p99_9_rel_increase: float = 0.01,
    max_domain_rel_increase: float = 0.015,
) -> dict[str, Any]:
    """Enforce playbook §4 regression gates on tail p99.9 and per-domain KLD.

    Rejects if ``p99.9`` regresses by more than ``max_p99_9_rel_increase`` (default 1.0%)
    or any single domain regresses by more than ``max_domain_rel_increase`` (default 1.5%).
    """
    reasons: list[str] = []
    base_p99_9 = _extract_p99_9(baseline_report)
    cand_p99_9 = _extract_p99_9(candidate_report)
    p99_9_rel_change: float | None = None
    if base_p99_9 is not None:
        if cand_p99_9 is None:
            reasons.append("candidate report is missing p99_9")
        elif base_p99_9 > 0.0:
            p99_9_rel_change = (cand_p99_9 - base_p99_9) / base_p99_9
            if p99_9_rel_change > float(max_p99_9_rel_increase) + 1e-12:
                reasons.append(
                    f"p99.9 regressed by {p99_9_rel_change * 100.0:.2f}% "
                    f"({base_p99_9:.6f} -> {cand_p99_9:.6f}, "
                    f"max +{float(max_p99_9_rel_increase) * 100.0:.2f}%)"
                )
        elif cand_p99_9 > 0.0:
            p99_9_rel_change = float("inf")
            reasons.append(
                f"p99.9 regressed from zero baseline ({base_p99_9:.6f} -> {cand_p99_9:.6f})"
            )
        else:
            p99_9_rel_change = 0.0

    base_domains = _extract_domain_klds(baseline_report)
    cand_domains = _extract_domain_klds(candidate_report)
    domain_rel_changes: dict[str, float] = {}
    for domain, base_kld in base_domains.items():
        if domain not in cand_domains:
            reasons.append(f"candidate report is missing domain {domain!r}")
            continue
        cand_kld = cand_domains[domain]
        if base_kld > 0.0:
            rel = (cand_kld - base_kld) / base_kld
            domain_rel_changes[domain] = rel
            if rel > float(max_domain_rel_increase) + 1e-12:
                reasons.append(
                    f"domain {domain!r} regressed by {rel * 100.0:.2f}% "
                    f"({base_kld:.6f} -> {cand_kld:.6f}, "
                    f"max +{float(max_domain_rel_increase) * 100.0:.2f}%)"
                )
        elif cand_kld > 0.0:
            domain_rel_changes[domain] = float("inf")
            reasons.append(
                f"domain {domain!r} regressed from zero baseline "
                f"({base_kld:.6f} -> {cand_kld:.6f})"
            )
        else:
            domain_rel_changes[domain] = 0.0

    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "p99_9_rel_change": p99_9_rel_change,
        "domain_rel_changes": domain_rel_changes,
    }


def _aggregate_metrics(
    per_domain: Mapping[str, Mapping[str, float]],
    weights: Mapping[str, float],
) -> dict[str, float]:
    domains = list(per_domain.keys())
    if not domains:
        raise ValueError("cannot aggregate an empty set of domains")
    total_weight = sum(float(weights[d]) for d in domains)
    if total_weight <= 0.0:
        raise ValueError("domain weights must sum to a positive value")

    aggregate: dict[str, float] = {}
    for key in _AGGREGATE_ARITHMETIC_KEYS:
        aggregate[key] = sum(
            float(weights[d]) * float(per_domain[d][key]) for d in domains
        ) / total_weight
    log_ppl = sum(
        float(weights[d]) * math.log(max(float(per_domain[d]["ppl_ratio"]), _TINY))
        for d in domains
    )
    aggregate["ppl_ratio"] = math.exp(log_ppl / total_weight)
    return aggregate


def evaluate_candidate(
    ref_by_domain: Mapping[str, torch.Tensor],
    cand_by_domain: Mapping[str, torch.Tensor],
    *,
    domain_weights: Mapping[str, float] | None = None,
    masks_by_domain: Mapping[str, torch.Tensor] | None = None,
    target_ids_by_domain: Mapping[str, torch.Tensor] | None = None,
    nucleus_p: float = 0.95,
    top_k: int = 20,
) -> dict[str, Any]:
    """Evaluate one candidate across domains and compute grand weighted aggregates."""
    if not ref_by_domain:
        raise ValueError("ref_by_domain must contain at least one domain")
    domains = list(ref_by_domain.keys())
    missing = [d for d in domains if d not in cand_by_domain]
    extra = [d for d in cand_by_domain if d not in ref_by_domain]
    if missing:
        raise ValueError(f"candidate is missing domains: {missing}")
    if extra:
        raise ValueError(f"candidate has unknown domains: {extra}")
    if domain_weights is not None:
        missing_w = [d for d in domains if d not in domain_weights]
        if missing_w:
            raise ValueError(f"domain_weights is missing domains: {missing_w}")

    per_domain: dict[str, dict[str, float | int]] = {}
    token_counts: dict[str, int] = {}
    for domain in domains:
        mask = masks_by_domain.get(domain) if masks_by_domain else None
        target_ids = target_ids_by_domain.get(domain) if target_ids_by_domain else None
        ref_sel, cand_sel, n_valid, tid_sel = _prepare_rows(
            ref_by_domain[domain],
            cand_by_domain[domain],
            mask=mask,
            target_ids=target_ids,
        )
        metrics = _metrics_from_selected(
            ref_sel, cand_sel, tid_sel, nucleus_p=nucleus_p, top_k=top_k
        )
        per_domain[domain] = {**metrics, "num_tokens": n_valid}
        token_counts[domain] = n_valid

    if domain_weights is not None:
        weights = {d: float(domain_weights[d]) for d in domains}
    else:
        weights = {d: float(token_counts[d]) for d in domains}
    aggregate = _aggregate_metrics(per_domain, weights)  # type: ignore[arg-type]
    return {
        "domains": domains,
        "weights": weights,
        "token_counts": token_counts,
        "per_domain": per_domain,
        "aggregate": aggregate,
    }


# Convenient alias for callers that describe suites rather than single candidates.
evaluate_domains = evaluate_candidate


def build_report(
    ref_by_domain: Mapping[str, torch.Tensor],
    candidates_by_domain: Mapping[str, Mapping[str, torch.Tensor]],
    *,
    baseline: str = "pre_qad",
    domain_weights: Mapping[str, float] | None = None,
    masks_by_domain: Mapping[str, torch.Tensor] | None = None,
    target_ids_by_domain: Mapping[str, torch.Tensor] | None = None,
    nucleus_p: float = 0.95,
    top_k: int = 20,
) -> dict[str, Any]:
    """Build a JSON-serializable comparison report with deltas vs *baseline*."""
    if not candidates_by_domain:
        raise ValueError("candidates_by_domain must contain at least one candidate")
    if baseline not in candidates_by_domain:
        raise ValueError(
            f"baseline {baseline!r} not found in candidates: {list(candidates_by_domain)}"
        )

    candidate_results: dict[str, dict[str, Any]] = {}
    for name, cand_by_domain in candidates_by_domain.items():
        candidate_results[name] = evaluate_candidate(
            ref_by_domain,
            cand_by_domain,
            domain_weights=domain_weights,
            masks_by_domain=masks_by_domain,
            target_ids_by_domain=target_ids_by_domain,
            nucleus_p=nucleus_p,
            top_k=top_k,
        )

    base = candidate_results[baseline]
    for _name, result in candidate_results.items():
        per_domain_delta: dict[str, dict[str, float]] = {}
        for domain in result["domains"]:
            base_kld = float(base["per_domain"][domain]["kld_full"])
            cand_kld = float(result["per_domain"][domain]["kld_full"])
            delta = cand_kld - base_kld
            pct = ((base_kld - cand_kld) / base_kld * 100.0) if base_kld > 0.0 else 0.0
            per_domain_delta[domain] = {
                "delta_kld": delta,
                "pct_reduction": pct,
            }
        base_agg = float(base["aggregate"]["kld_full"])
        cand_agg = float(result["aggregate"]["kld_full"])
        agg_delta = cand_agg - base_agg
        agg_pct = ((base_agg - cand_agg) / base_agg * 100.0) if base_agg > 0.0 else 0.0
        result["vs_baseline"] = {
            "baseline": baseline,
            "aggregate": {"delta_kld": agg_delta, "pct_reduction": agg_pct},
            "per_domain": per_domain_delta,
        }
        # Convenience top-level aggregate deltas.
        result["delta_kld"] = agg_delta
        result["pct_reduction"] = agg_pct

    first = next(iter(candidate_results.values()))
    metadata = {
        "title": "Stage-2 OOD KLD Evaluation (Martin-Vit Zero-Floor, FP64)",
        "baseline": baseline,
        "domains": list(first["domains"]),
        "weights": dict(first["weights"]),
        "token_counts": dict(first["token_counts"]),
        "nucleus_p": float(nucleus_p),
        "top_k": int(top_k),
        "metric_units": {
            "kld_full": "nats",
            "kld_top20": "nats",
            "top1_agreement": "fraction in [0, 1] (Markdown displays %)",
            "nucleus_tv": "total variation in [0, 1]",
            "ppl_ratio": "exp(nll_cand - nll_ref)",
        },
        "zero_floor": "kld_full == 0.000000 for Native vs Native",
    }
    return {
        "metadata": metadata,
        "domains": list(first["domains"]),
        "weights": dict(first["weights"]),
        "token_counts": dict(first["token_counts"]),
        "baseline": baseline,
        "candidates": candidate_results,
    }


def report_to_json(report: Mapping[str, Any]) -> str:
    return json.dumps(report, indent=2, ensure_ascii=False) + "\n"


def _markdown_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    widths = [
        max([len(headers[i])] + [len(str(row[i])) for row in rows])
        for i in range(len(headers))
    ]
    lines = [
        "| "
        + " | ".join(f"{headers[i]:<{widths[i]}}" for i in range(len(headers)))
        + " |",
        "| "
        + " | ".join("-" * widths[i] for i in range(len(headers)))
        + " |",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(f"{row[i]!s:<{widths[i]}}" for i in range(len(headers)))
            + " |"
        )
    return lines


def _format_metric_rows(
    result: Mapping[str, Any], candidate_name: str, domain: str | None = None
) -> list[str]:
    if domain is None:
        metrics = result["aggregate"]
        delta = result["vs_baseline"]["aggregate"]
        label = "**Grand weighted**"
    else:
        metrics = result["per_domain"][domain]
        delta = result["vs_baseline"]["per_domain"][domain]
        label = f"`{domain}`"
    return [
        candidate_name,
        label,
        f"{float(metrics['kld_full']):.6f}",
        f"{float(metrics['kld_top20']):.6f}",
        f"{float(metrics['top1_agreement']) * 100.0:.2f}%",
        f"{float(metrics['nucleus_tv']):.6f}",
        f"{float(metrics['ppl_ratio']):.4f}",
        f"{float(delta['delta_kld']):.6f}",
        f"{float(delta['pct_reduction']):.2f}%",
    ]


def render_markdown_report(report: Mapping[str, Any]) -> str:
    """Render a clean Markdown report with aggregate and per-domain tables."""
    meta = report["metadata"]
    baseline = report["baseline"]
    lines = [f"# {meta.get('title', 'Stage-2 OOD KLD Evaluation')}", ""]
    lines.append("- Reference distribution: exact full-vocab IEEE-754 `float64`, zero-floored KLD")
    lines.append(f"- Baseline for deltas: `{baseline}` (`delta_kld = candidate - baseline`)")
    lines.append("- Domains: " + ", ".join(f"`{d}`" for d in report["domains"]))
    eval_weighting = meta.get("eval_weighting", "token")
    lines.append(f"- Eval weighting mode: `{eval_weighting}`")
    lines.append(
        "- Grand weights: "
        + ", ".join(f"`{d}`={w:.1f}" for d, w in report["weights"].items())
        + " (token counts unless overridden)"
    )
    if report.get("token_counts"):
        lines.append(
            "- Eval token counts: "
            + ", ".join(
                f"`{d}`={count}" for d, count in report["token_counts"].items()
            )
        )
    lines.append(
        f"- Teacher nucleus: p = {meta['nucleus_p']:.2f}; teacher top-k support: {meta['top_k']}"
    )
    lines.append(
        "- `top1_agreement` is stored as a fraction in JSON and shown as a percentage here."
    )
    lines.append("")

    headers = [
        "Candidate",
        "Scope",
        "KLD full (nats)",
        "KLD top-20 (nats)",
        "Top-1 agreement",
        "Nucleus TV",
        "PPL ratio",
        "ΔKLD vs baseline",
        "% reduction",
    ]
    aggregate_rows = [
        _format_metric_rows(result, name)
        for name, result in report["candidates"].items()
    ]
    lines.append("## Grand weighted aggregate")
    lines.append("")
    lines.extend(_markdown_table(headers, aggregate_rows))
    lines.append("")

    per_domain_rows: list[list[str]] = []
    for name, result in report["candidates"].items():
        for domain in report["domains"]:
            per_domain_rows.append(_format_metric_rows(result, name, domain))
    lines.append("## Per-domain metrics")
    lines.append("")
    lines.extend(_markdown_table(headers, per_domain_rows))
    lines.append("")
    lines.append(
        "Note: `ppl_ratio = exp(nll_cand - nll_ref)`; when no target ids are supplied, NLL is "
        "the teacher-expected negative log-likelihood under each model's distribution."
    )
    lines.append("")
    return "\n".join(lines)


report_to_markdown = render_markdown_report


NEMOCHONK_SPAN_TOKEN_IDS: dict[str, int] = {
    "inst_end": 4,       # [/INST]
    "tool_end": 8,       # [/TOOL_RESULTS]
    "think_start": 34,   # [THINK]
    "think_end": 35,     # [/THINK]
    "eos": 2,            # </s>
}


def resolve_nemochonk_span_token_ids(
    tokenizer_dir: str | Path | None = None,
) -> dict[str, int]:
    """Resolve NemoChonk Tekken special-token IDs for assistant/think/prompt span masking."""
    if tokenizer_dir is None:
        return dict(NEMOCHONK_SPAN_TOKEN_IDS)
    tok_json = Path(tokenizer_dir) / "tokenizer.json"
    if not tok_json.is_file():
        raise FileNotFoundError(f"tokenizer.json not found in {tokenizer_dir}")
    payload = json.loads(tok_json.read_text(encoding="utf-8"))
    added = {
        str(entry["content"]): int(entry["id"])
        for entry in payload.get("added_tokens", [])
        if isinstance(entry, dict) and "content" in entry and "id" in entry
    }
    wanted = {
        "inst_end": "[/INST]",
        "tool_end": "[/TOOL_RESULTS]",
        "think_start": "[THINK]",
        "think_end": "[/THINK]",
        "eos": "</s>",
    }
    resolved: dict[str, int] = {}
    for key, token in wanted.items():
        if token not in added:
            raise ValueError(f"special token {token!r} not found in {tok_json}")
        resolved[key] = added[token]
    return resolved


def compute_nemochonk_span_masks(
    input_ids: torch.Tensor | Any,
    attention_mask: torch.Tensor | None = None,
    *,
    token_ids: Mapping[str, int] | None = None,
) -> dict[str, torch.Tensor]:
    """Partition valid next-token prediction positions into prompt, assistant, think, and answer.

    Because logits at position ``t`` predict ``input_ids[t + 1]``:
    - ``[/INST]`` and ``[/TOOL_RESULTS]`` begin an assistant span *at* position ``t``
      (predicting ``[THINK]`` or the first assistant token).
    - ``[/THINK]`` ends the think sub-span *at* position ``t`` (predicting the first
      answer / ``[TOOL_CALLS]`` token).
    - ``</s>`` ends the assistant turn *at* position ``t`` (the previous position ``t - 1``
      predicted ``</s>``).

    Returns boolean tensors matching ``input_ids.shape`` for keys
    ``("all", "assistant", "think", "answer", "prompt")`` where
    ``assistant == think | answer`` and ``all == assistant | prompt``.
    """
    ids = torch.as_tensor(input_ids, dtype=torch.long)
    orig_shape = tuple(ids.shape)
    if ids.ndim == 1:
        ids_2d = ids.unsqueeze(0)
    elif ids.ndim == 2:
        ids_2d = ids
    else:
        raise ValueError(f"input_ids must be 1D or 2D, got shape {orig_shape}")

    if attention_mask is None:
        valid_2d = torch.ones_like(ids_2d, dtype=torch.bool)
    else:
        valid_2d = torch.as_tensor(attention_mask, dtype=torch.bool, device=ids.device)
        if valid_2d.ndim == 1 and ids.ndim == 1:
            valid_2d = valid_2d.unsqueeze(0)
        if tuple(valid_2d.shape) != tuple(ids_2d.shape):
            raise ValueError(
                f"attention_mask shape {tuple(valid_2d.shape)} does not match "
                f"input_ids shape {tuple(ids_2d.shape)}"
            )

    tids = dict(NEMOCHONK_SPAN_TOKEN_IDS if token_ids is None else token_ids)
    inst_end = int(tids["inst_end"])
    tool_end = int(tids["tool_end"])
    think_start = int(tids["think_start"])
    think_end = int(tids["think_end"])
    eos = int(tids["eos"])

    bsz, seq_len = ids_2d.shape
    ids_list = ids_2d.detach().cpu().tolist()
    valid_list = valid_2d.detach().cpu().tolist()

    think_rows: list[list[bool]] = []
    answer_rows: list[list[bool]] = []
    for row_ids, row_valid in zip(ids_list, valid_list, strict=True):
        row_think = [False] * seq_len
        row_answer = [False] * seq_len
        in_asst = False
        in_think = False
        for t in range(seq_len):
            if not row_valid[t]:
                continue
            tid = row_ids[t]
            if tid in (inst_end, tool_end):
                in_asst = True
                next_tid = (
                    row_ids[t + 1]
                    if (t + 1 < seq_len and row_valid[t + 1])
                    else None
                )
                if next_tid == think_start:
                    in_think = True
                    row_think[t] = True
                else:
                    in_think = False
                    row_answer[t] = True
                continue
            if tid == eos:
                in_asst = False
                in_think = False
                continue
            if not in_asst:
                continue
            if tid == think_start:
                in_think = True
                row_think[t] = True
            elif tid == think_end:
                in_think = False
                row_answer[t] = True
            elif in_think:
                row_think[t] = True
            else:
                row_answer[t] = True
        think_rows.append(row_think)
        answer_rows.append(row_answer)

    think_2d = torch.tensor(think_rows, dtype=torch.bool, device=ids.device)
    answer_2d = torch.tensor(answer_rows, dtype=torch.bool, device=ids.device)
    asst_2d = think_2d | answer_2d
    prompt_2d = valid_2d & (~asst_2d)

    def _restore(t: torch.Tensor) -> torch.Tensor:
        return t.squeeze(0) if ids.ndim == 1 else t

    return {
        "all": _restore(valid_2d),
        "assistant": _restore(asst_2d),
        "think": _restore(think_2d),
        "answer": _restore(answer_2d),
        "prompt": _restore(prompt_2d),
    }


def write_json_report(report: Mapping[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report_to_json(report), encoding="utf-8")
    return path


def write_markdown_report(report: Mapping[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_markdown_report(report), encoding="utf-8")
    return path


def write_report(
    report: Mapping[str, Any],
    json_path: str | Path | None = None,
    markdown_path: str | Path | None = None,
) -> tuple[Path | None, Path | None]:
    """Write JSON and/or Markdown report files, creating parent directories."""
    if json_path is None and markdown_path is None:
        raise ValueError("write_report requires json_path or markdown_path")
    json_written = write_json_report(report, json_path) if json_path is not None else None
    md_written = (
        write_markdown_report(report, markdown_path) if markdown_path is not None else None
    )
    return json_written, md_written


def generate_synthetic_smoke(
    *,
    seed: int = 42,
    tokens_per_domain: Mapping[str, int] | None = None,
    vocab_size: int = 256,
    nucleus_p: float = 0.95,
    top_k: int = 20,
) -> tuple[dict[str, torch.Tensor], dict[str, dict[str, torch.Tensor]]]:
    """Create deterministic synthetic reference/candidate logits for a 3-domain smoke test."""
    if tokens_per_domain is None:
        tokens_per_domain = {"code": 32, "reasoning": 24, "prose": 28}
    missing = [d for d in DOMAINS if d not in tokens_per_domain]
    if missing:
        raise ValueError(f"tokens_per_domain is missing domains: {missing}")
    if vocab_size < 8:
        raise ValueError("vocab_size must be at least 8 for a meaningful smoke test")

    ref_by_domain: dict[str, torch.Tensor] = {}
    gen = torch.Generator(device="cpu")
    for di, domain in enumerate(DOMAINS):
        n_tokens = int(tokens_per_domain[domain])
        if n_tokens < 1:
            raise ValueError(f"tokens_per_domain[{domain!r}] must be >= 1")
        gen.manual_seed(seed + 1000 * (di + 1))
        base = torch.randn((n_tokens, vocab_size), generator=gen, dtype=torch.float64)
        # Add domain-specific peaks so the three domains are not statistically identical.
        peak_ids = (torch.arange(n_tokens) + di) % vocab_size
        base.scatter_add_(
            1,
            peak_ids.unsqueeze(1),
            torch.full((n_tokens, 1), 2.0, dtype=torch.float64),
        )
        ref_by_domain[domain] = base

    scales = {
        "native": 0.0,
        "pre_qad": 0.60,
        "post_qad": 0.12,
        "turboderp sc_2.12bpw": 0.80,
        "Xylolabs IQ2_XS": 1.00,
    }
    candidate_names = list(scales.keys())
    candidates_by_domain: dict[str, dict[str, torch.Tensor]] = {
        name: {} for name in candidate_names
    }
    for ci, name in enumerate(candidate_names):
        scale = scales[name]
        for di, domain in enumerate(DOMAINS):
            ref = ref_by_domain[domain]
            if scale == 0.0:
                candidates_by_domain[name][domain] = ref.clone()
                continue
            g = torch.Generator(device="cpu")
            g.manual_seed(seed + 7919 * (ci + 1) + 104729 * (di + 1))
            noise = torch.randn(ref.shape, generator=g, dtype=torch.float64) * scale
            candidates_by_domain[name][domain] = ref + noise

    # Validate the generated suite with the same parameters as the caller will use.
    for name in candidate_names:
        evaluate_candidate(
            ref_by_domain,
            candidates_by_domain[name],
            nucleus_p=nucleus_p,
            top_k=top_k,
        )
    return ref_by_domain, candidates_by_domain
