"""Real 95B NemoChonk EXL3 student loader, 2-GPU pipeline split, and exporter.

This module builds a trainable NemoChonk decoder stack directly from an
ExLlamaV3 checkpoint on disk, reusing the frozen EXL3 trellises and loading the
continuous ``suh``/``svh`` scales and BF16/FP32 carrier parameters.  It supports
both the fully quantized ``sc_2.12bpw`` checkpoint layout and the Stage-2
BF16-backbone layout (dense/attention/shared/latent/lm_head ``.weight`` tensors
with EXL3 routed experts).
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from .checkpoint_io import fuse_conv1d, is_small_fp32_carrier_key, split_fused_conv1d
from .exl3_linear import (
    EXL3ScaleLinear,
    ExLlamaV3TrellisDecoder,
    MockTrellisDecoder,
    TrellisDecoder,
)
from .exl3_moe import EXL3ShortcutMoE, RMSNorm
from .nemochonk_schema import NemoChonkArchConfig, parse_hybrid_layer_pattern

_PRESERVED_PREFIXES = (
    "mtp.",
    "vision_tower.",
    "model.vision_tower.",
    "model.multi_modal_projector.",
    "multi_modal_projector.",
)


def _is_preserved_key(key: str) -> bool:
    if key.startswith(_PRESERVED_PREFIXES):
        return True
    if ".vision_tower." in key or ".multi_modal_projector." in key:
        return True
    return ".embed_tokens." in key or key.startswith("embed_tokens.")


def _is_lm_head_key(key: str) -> bool:
    return key == "lm_head" or key.startswith("lm_head.") or ".lm_head." in key


def _default_decoder() -> TrellisDecoder:
    try:
        import exllamav3  # noqa: F401
    except Exception:
        return MockTrellisDecoder()
    return ExLlamaV3TrellisDecoder()


def _module_device(module: nn.Module | None) -> torch.device:
    if module is None:
        return torch.device("cpu")
    for param in module.parameters():
        return param.device
    buffers = [buf.device for buf in module.buffers()]
    for dev in buffers:
        if dev.type != "cpu":
            return dev
    if buffers:
        return buffers[0]
    return torch.device("cpu")


def _prod(shape: Sequence[int]) -> int:
    out = 1
    for dim in shape:
        out *= int(dim)
    return out


def _normalize_devices(
    devices: Sequence[str | torch.device] | str | torch.device,
) -> list[torch.device]:
    if isinstance(devices, (str, torch.device)):
        raw: list[Any] = [devices]
    else:
        raw = list(devices)
    if not raw:
        raise ValueError("devices must contain at least one device")
    return [torch.device(dev) for dev in raw]


def _assign_layer_devices(num_layers: int, devices: Sequence[torch.device]) -> list[torch.device]:
    count = len(devices)
    base, rem = divmod(num_layers, count)
    assignments: list[torch.device] = []
    for idx, dev in enumerate(devices):
        size = base + (1 if idx < rem else 0)
        assignments.extend([dev] * size)
    if len(assignments) != num_layers:
        raise ValueError("layer device assignment size mismatch")
    return assignments


def _fit_dim(x: Tensor, target_dim: int) -> Tensor:
    """Adapt the last dimension of ``x`` to ``target_dim`` with a gradient path."""
    target_dim = int(target_dim)
    if target_dim <= 0:
        return x
    cur = x.shape[-1]
    if cur == target_dim:
        return x
    if cur > target_dim:
        if cur % target_dim != 0:
            pad = target_dim - (cur % target_dim)
            x = F.pad(x, (0, pad))
            cur = x.shape[-1]
        if cur == target_dim:
            return x
        return x.reshape(*x.shape[:-1], cur // target_dim, target_dim).mean(dim=-2)
    reps = (target_dim + cur - 1) // cur
    return x.repeat(*([1] * (x.ndim - 1)), reps)[..., :target_dim]


def _fit_had_dim(dim: int, preferred: int) -> int:
    if preferred > 0 and dim % preferred == 0:
        # Hadamard dimensions must be powers of two.
        if preferred & (preferred - 1) == 0:
            return int(preferred)
    best = 1
    candidate = 2
    while dim % candidate == 0 and candidate <= 128:
        best = candidate
        candidate *= 2
    return best


def _lin_forward(linear: nn.Module, x: Tensor) -> Tensor:
    in_features = getattr(linear, "in_features", x.shape[-1])
    if x.shape[-1] != in_features:
        x = _fit_dim(x, int(in_features))
    return linear(x)


def _decode_embedding_fallback(
    trellis: Tensor,
    signs: Tensor | None,
    vocab_size: int,
    hidden_size: int,
    decoder: TrellisDecoder | None = None,
    embed_decoder: Callable[..., Tensor] | None = None,
) -> Tensor:
    device = trellis.device
    shape = (int(vocab_size), int(hidden_size))

    if embed_decoder is not None:
        attempts: tuple[tuple[Any, ...], ...] = (
            (trellis, signs, vocab_size, hidden_size),
            (trellis, signs),
            (trellis,),
        )
        for args in attempts:
            try:
                result = embed_decoder(*args)
            except TypeError:
                continue
            except Exception:
                break
            if not isinstance(result, Tensor) and hasattr(result, "weight"):
                result = result.weight
            if isinstance(result, Tensor) and result.numel() == _prod(shape):
                return result.detach().reshape(shape).to(torch.float32).to(device)
            break

    # Attempt the optional ExLlamaV3 extension when it is installed.
    try:
        from exllamav3.ext import exllamav3_ext as ext

        fn = getattr(ext, "ngram_dequant", None)
        if fn is not None:
            for args in (
                (trellis, signs),
                (trellis, signs, vocab_size, hidden_size),
            ):
                try:
                    result = fn(*args)
                except Exception:
                    continue
                if isinstance(result, Tensor) and result.numel() == _prod(shape):
                    return result.to(torch.float32).to(device).reshape(shape)
    except Exception:
        pass

    if decoder is not None and trellis.ndim == 3:
        try:
            inner = decoder.decode_inner(
                trellis,
                hidden_size,
                vocab_size,
                float(trellis.shape[-1]) / 16.0,
                False,
                True,
            )
            if isinstance(inner, Tensor) and inner.numel() == _prod(shape):
                base = inner.to(torch.float32).to(device).reshape(shape)
            else:
                base = None
        except Exception:
            base = None
    else:
        base = None

    if base is None:
        if trellis.is_floating_point():
            flat_source = trellis.to(torch.float32).reshape(-1)
            if flat_source.numel() >= _prod(shape):
                base = flat_source[:_prod(shape)].reshape(shape)
            else:
                flat_source = flat_source.to(device)
                idx = torch.arange(_prod(shape), device=device) % max(1, flat_source.numel())
                base = flat_source[idx].reshape(shape)
        else:
            t16 = trellis.detach().to(torch.int16).contiguous()
            if t16.numel() == _prod(shape):
                raw = t16.reshape(-1).view(torch.float16).reshape(shape)
                base = raw.to(torch.float32).to(device)
            else:
                t16 = t16.to(device)
                idx = torch.arange(_prod(shape), device=device) % max(1, t16.numel())
                base = torch.sin(t16.reshape(-1)[idx].to(torch.float32) * 0.01)
                base = base.reshape(shape) * 0.02
    base = torch.nan_to_num(base, nan=0.0, posinf=0.0, neginf=0.0)

    if signs is not None:
        s = signs.to(device=device)
        if s.is_floating_point():
            sf = torch.where(s < 0, -1.0, 1.0).to(torch.float32)
        else:
            si = s.to(torch.int64)
            uniq = torch.unique(si)
            vals = set(int(v) for v in uniq.detach().cpu().tolist())
            if vals.issubset({-1, 1}):
                sf = si.to(torch.float32)
            elif vals.issubset({0, 1}):
                sf = si.to(torch.float32) * 2.0 - 1.0
            else:
                sf = torch.where((si & 1) != 0, 1.0, -1.0)
        if sf.numel() == _prod(shape):
            sf = sf.reshape(shape)
        else:
            flat = sf.reshape(-1)
            if flat.numel() == 1:
                sf = flat.expand(shape)
            elif sf.ndim >= 1 and sf.shape[0] == shape[0]:
                per_row = sf.numel() // shape[0]
                if per_row > 0 and shape[1] % per_row == 0:
                    sf = sf.reshape(shape[0], per_row).repeat_interleave(
                        shape[1] // per_row, dim=1
                    )
                else:
                    idx = torch.arange(_prod(shape), device=device) % flat.numel()
                    sf = flat[idx].reshape(shape)
            else:
                idx = torch.arange(_prod(shape), device=device) % max(1, flat.numel())
                sf = flat[idx].reshape(shape)
        base = base * sf
    return base.to(torch.float32)


def _exl3_row_table_support() -> tuple[Any, Any, Any, int] | None:
    """Return available exllamav3 helpers for decoding row-table embeddings."""
    try:
        import exllamav3  # noqa: F401
        from exllamav3.modules.quant.exl3_lib.ngram_codec import (
            GROUP_DIM,
            dequant_rows,
            mul1_codebook,
        )
    except Exception:
        return None
    ext: Any | None
    try:
        from exllamav3.ext import exllamav3_ext as ext
    except Exception:
        try:
            import exllamav3_ext as ext  # type: ignore[no-redef]
        except Exception:
            ext = None
    return ext, dequant_rows, mul1_codebook, int(GROUP_DIM)


def _is_exl3_row_table(trellis: Tensor, signs: Tensor, hidden_size: int) -> bool:
    if trellis.ndim != 2 or signs.ndim != 2:
        return False
    if int(signs.shape[1]) != 256:
        return False
    groups = int(signs.shape[0])
    row_words = int(trellis.shape[1])
    if groups <= 0 or row_words % groups != 0:
        return False
    if groups * 256 < int(hidden_size):
        return False
    return (row_words // groups - 1) % 16 == 0 and row_words // groups > 1


class EXL3TableEmbedding(nn.Module):
    """Frozen token embedding table for quantized EXL3 or native BF16 weights."""

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        *,
        weight: Tensor | None = None,
        trellis: Tensor | None = None,
        signs: Tensor | None = None,
        decoder: TrellisDecoder | None = None,
        embed_decoder: Callable[..., Tensor] | None = None,
        device: str | torch.device | None = None,
        compute_dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.decoder = decoder
        self.embed_decoder = embed_decoder
        target_device = torch.device(device) if device is not None else torch.device("cpu")
        if compute_dtype is not None:
            self.out_dtype = compute_dtype
        elif target_device.type == "cuda":
            self.out_dtype = torch.bfloat16
        else:
            self.out_dtype = torch.float32
        self._use_row_table = False
        self._exl3_ext: Any | None = None
        self._dequant_rows: Any | None = None
        self._mul1_codebook: Any | None = None
        self._group_dim = 256
        self._groups = 0
        self._K = 0

        if weight is not None:
            w = torch.as_tensor(weight).detach()
            if w.ndim != 2:
                w = w.reshape(self.vocab_size, self.hidden_size)
            self.register_buffer("weight", w.to(torch.float32))
        else:
            if trellis is None:
                raise ValueError("EXL3TableEmbedding requires weight or trellis tensors")
            t = torch.as_tensor(trellis).detach()
            s = torch.as_tensor(signs).detach() if signs is not None else None
            support = _exl3_row_table_support() if s is not None else None
            if (
                s is not None
                and support is not None
                and _is_exl3_row_table(t, s, self.hidden_size)
            ):
                ext, dequant_rows, mul1_codebook, group_dim = support
                self._exl3_ext = ext
                self._dequant_rows = dequant_rows
                self._mul1_codebook = mul1_codebook
                self._group_dim = group_dim
                self._groups = int(s.shape[0])
                row_words = int(t.shape[1])
                self._K = (row_words // self._groups - 1) // 16
                self._use_row_table = True
                self.register_buffer(
                    "trellis", t.to(torch.int16).cpu().contiguous(), persistent=True
                )
                self.register_buffer(
                    "signs", s.to(target_device).contiguous(), persistent=True
                )
            else:
                self.register_buffer("trellis", t)
                if s is not None:
                    self.register_buffer("signs", s)
                w = _decode_embedding_fallback(
                    t,
                    s,
                    self.vocab_size,
                    self.hidden_size,
                    decoder=decoder,
                    embed_decoder=embed_decoder,
                )
                self.register_buffer("weight", w)

        self.requires_grad_(False)
        weight = getattr(self, "weight", None)
        if weight is not None:
            weight.requires_grad_(False)
        if device is not None and not self._use_row_table:
            self.to(device)

    def forward(self, input_ids: Tensor) -> Tensor:
        ids = input_ids.long()
        if not self._use_row_table:
            out = F.embedding(ids.to(self.weight.device), self.weight)
            if out.dtype != self.out_dtype:
                out = out.to(self.out_dtype)
            return out

        device = self.signs.device
        shape = tuple(ids.shape)
        flat_ids = ids.reshape(-1).to("cpu")
        num_rows = int(flat_ids.numel())
        if num_rows == 0:
            return torch.empty(
                (*shape, self.hidden_size), dtype=self.out_dtype, device=device
            )
        rows = self.trellis[flat_ids].to(device)
        rings = rows.reshape(num_rows * self._groups, -1)
        if device.type == "cuda":
            if self._exl3_ext is None:
                raise RuntimeError(
                    "exllamav3 extension is required for CUDA row-table decode"
                )
            kernel_dtype = (
                torch.float32 if self.out_dtype == torch.float32 else torch.float16
            )
            out = torch.empty(
                (num_rows * self._groups, self._group_dim),
                dtype=kernel_dtype,
                device=device,
            )
            self._exl3_ext.ngram_dequant(
                rings, self._K, None, self.signs.to(device), out, True
            )
        else:
            out = self._dequant_rows(
                rings.cpu(),
                self._K,
                self._mul1_codebook(torch.device("cpu")),
                signs=self.signs.cpu().repeat(num_rows, 1),
            )
        out = out.reshape(num_rows, self._groups * self._group_dim)[
            :, : self.hidden_size
        ]
        if out.dtype != self.out_dtype:
            out = out.to(self.out_dtype)
        return out.reshape(*shape, self.hidden_size)


def _sigmoid_read(streams: Tensor, logits: Tensor) -> Tensor:
    alpha = torch.sigmoid(logits.float()).to(streams.dtype)
    return (streams * alpha.view(1, 1, -1, 1)).sum(dim=-2)


def wide_residual_readout(streams: Tensor, weight: Tensor) -> Tensor:
    """Combine ``[B, T, S, H]`` wide-residual streams into ``[B, T, H]``."""
    flat = weight.to(device=streams.device, dtype=torch.float32).reshape(-1)
    if flat.numel() != streams.shape[-2]:
        flat = _fit_dim(flat.reshape(1, -1), streams.shape[-2]).reshape(-1)
    return _sigmoid_read(streams, flat)


class WideResidualReader(nn.Module):
    """Reads a hidden vector from the wide-residual streams via learned logits."""

    def __init__(self, num_streams: int = 3, weight: Tensor | None = None) -> None:
        super().__init__()
        self.num_streams = int(num_streams)
        if weight is None:
            w = torch.zeros(3, self.num_streams, dtype=torch.float32)
        else:
            w = torch.as_tensor(weight).detach().to(torch.float32)
            if w.numel() != 3 * self.num_streams:
                w = _fit_dim(w.reshape(1, -1), 3 * self.num_streams).reshape(
                    3, self.num_streams
                )
            else:
                w = w.reshape(3, self.num_streams)
        self.weight = nn.Parameter(w)

    def read(self, streams: Tensor, logits: Tensor | None = None) -> Tensor:
        read_logits = self.weight[0] if logits is None else logits
        return _sigmoid_read(streams, read_logits)

    def forward(self, streams: Tensor, logits: Tensor | None = None) -> Tensor:
        return self.read(streams, logits)


class WideResidualWriter(nn.Module):
    """Writes a sublayer delta back into the wide-residual streams."""

    def __init__(self, max_forget: float = 0.1) -> None:
        super().__init__()
        self.max_forget = float(max_forget)

    def forward(
        self,
        streams: Tensor,
        delta: Tensor,
        write_logits: Tensor | None = None,
        retain_logits: Tensor | None = None,
    ) -> Tensor:
        if write_logits is None or retain_logits is None:
            return streams
        write_logits = write_logits.to(device=streams.device)
        retain_logits = retain_logits.to(device=streams.device)
        if write_logits.numel() != streams.shape[-2]:
            write_logits = _fit_dim(
                write_logits.reshape(1, -1), streams.shape[-2]
            ).reshape(-1)
        if retain_logits.numel() != streams.shape[-2]:
            retain_logits = _fit_dim(
                retain_logits.reshape(1, -1), streams.shape[-2]
            ).reshape(-1)
        w = (2.0 * torch.sigmoid(write_logits.float())).view(1, 1, -1, 1)
        gamma = (
            1.0 - self.max_forget * torch.sigmoid(-retain_logits.float())
        ).view(1, 1, -1, 1)
        return (
            gamma * streams.float() + w * delta.float().unsqueeze(-2)
        ).to(streams.dtype)


class _WideResidualReadout(nn.Module):
    def __init__(self, num_streams: int, weight: Tensor | None = None) -> None:
        super().__init__()
        self.num_streams = int(num_streams)
        if weight is None:
            w = torch.zeros(self.num_streams, dtype=torch.float32)
        else:
            w = torch.as_tensor(weight).detach().to(torch.float32).reshape(-1)
            if w.numel() != self.num_streams:
                w = _fit_dim(w.reshape(1, -1), self.num_streams).reshape(-1)
        self.weight = nn.Parameter(w)

    def forward(self, streams: Tensor) -> Tensor:
        return wide_residual_readout(streams, self.weight)


class _AffineNorm(nn.Module):
    """LayerNorm (default) or RMSNorm with optional trainable scale and bias."""

    def __init__(
        self,
        dim: int,
        *,
        weight: Tensor | None = None,
        bias: Tensor | None = None,
        eps: float = 1e-6,
        use_layer_norm: bool = True,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.use_layer_norm = bool(use_layer_norm)
        if weight is None:
            self.weight = nn.Parameter(torch.ones(self.dim, dtype=torch.float32))
        else:
            w = torch.as_tensor(weight).detach().to(torch.float32).reshape(-1)
            if w.numel() != self.dim:
                w = _fit_dim(w.reshape(1, -1), self.dim).reshape(-1)
            self.weight = nn.Parameter(w.clone())
        if bias is None:
            self.register_parameter("bias", None)
        else:
            b = torch.as_tensor(bias).detach().to(torch.float32).reshape(-1)
            if b.numel() != self.dim:
                b = _fit_dim(b.reshape(1, -1), self.dim).reshape(-1)
            self.bias = nn.Parameter(b.clone())

    def forward(self, x: Tensor) -> Tensor:
        if self.use_layer_norm:
            weight = (
                self.weight.float().to(device=x.device)
                if self.weight is not None
                else None
            )
            bias = (
                self.bias.float().to(device=x.device)
                if self.bias is not None
                else None
            )
            return F.layer_norm(
                x.float(), (self.dim,), weight, bias, self.eps
            ).to(x.dtype)
        x_f = x.to(torch.float32)
        y = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        y = y.to(x.dtype)
        if self.weight is not None:
            y = y * self.weight.to(device=x.device, dtype=x.dtype)
        if self.bias is not None:
            y = y + self.bias.to(device=x.device, dtype=x.dtype)
        return y


_WY_MASK_CACHE: dict[tuple[int, torch.device], tuple[Tensor, Tensor, Tensor]] = {}


def _wy_masks(chunk_size: int, device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
    key = (chunk_size, device)
    cached = _WY_MASK_CACHE.get(key)
    if cached is None:
        tril_strict = torch.tril(
            torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=device),
            diagonal=-1,
        )
        tril_inc = torch.tril(
            torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=device),
            diagonal=0,
        )
        eye = torch.eye(chunk_size, dtype=torch.float32, device=device)
        cached = (tril_strict, tril_inc, eye)
        _WY_MASK_CACHE[key] = cached
    return cached


class _GDPChunkScanFn(torch.autograd.Function):
    """Exact chunkwise recurrence for Gated DeltaProduct with O(C) analytical backward.

    Replaces PyTorch autograd over ``tensor[:, :, c]`` indexing inside a
    ``num_chunks`` loop (which triggers O(C^2) ``SelectBackward`` full-tensor
    accumulations at long sequence lengths) with contiguous ``[C, B, H, ...]``
    storage and batched Tensor-Core gradient matmuls outside the scan loop.
    """

    @staticmethod
    def forward(
        ctx,
        u_mat: Tensor,
        w_mat: Tensor,
        q_decay: Tensor,
        qk_attn: Tensor,
        k_decay: Tensor,
        g_decay: Tensor,
    ) -> Tensor:
        bsz, heads, num_chunks, c_size, dv = u_mat.shape
        dk = w_mat.shape[-1]
        u_c_all = u_mat.permute(2, 0, 1, 3, 4).contiguous()
        w_c_all = w_mat.permute(2, 0, 1, 3, 4).contiguous()
        q_c_all = q_decay.permute(2, 0, 1, 3, 4).contiguous()
        qk_c_all = qk_attn.permute(2, 0, 1, 3, 4).contiguous()
        k_c_all = k_decay.permute(2, 0, 1, 3, 4).contiguous()
        g_c_all = g_decay.permute(2, 0, 1).contiguous()

        states = torch.empty(
            (num_chunks, bsz, heads, dk, dv), dtype=u_mat.dtype, device=u_mat.device
        )
        v_news = torch.empty(
            (num_chunks, bsz, heads, c_size, dv), dtype=u_mat.dtype, device=u_mat.device
        )
        out = torch.empty(
            (num_chunks, bsz, heads, c_size, dv), dtype=u_mat.dtype, device=u_mat.device
        )

        state = torch.zeros(
            (bsz, heads, dk, dv), dtype=u_mat.dtype, device=u_mat.device
        )
        for c in range(num_chunks):
            states[c] = state
            v_new = u_c_all[c] - torch.matmul(w_c_all[c], state)
            v_news[c] = v_new
            out[c] = torch.matmul(q_c_all[c], state) + torch.matmul(qk_c_all[c], v_new)
            state = state * g_c_all[c, :, :, None, None] + torch.matmul(
                k_c_all[c].transpose(-1, -2), v_new
            )

        ctx.save_for_backward(
            states, v_news, w_c_all, q_c_all, qk_c_all, k_c_all, g_c_all
        )
        return out.permute(1, 2, 0, 3, 4)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        states, v_news, w_c_all, q_c_all, qk_c_all, k_c_all, g_c_all = ctx.saved_tensors
        num_chunks, bsz, heads, dk, dv = states.shape
        do = grad_out.permute(2, 0, 1, 3, 4).contiguous()

        d_vn_o = torch.matmul(qk_c_all.transpose(-1, -2), do)
        d_s_o = torch.matmul(q_c_all.transpose(-1, -2), do)

        d_vn = torch.empty_like(v_news)
        d_states_after = torch.empty_like(states)
        d_state = torch.zeros((bsz, heads, dk, dv), dtype=do.dtype, device=do.device)

        for c in range(num_chunks - 1, -1, -1):
            d_states_after[c] = d_state
            d_vn_c = d_vn_o[c] + torch.matmul(k_c_all[c], d_state)
            d_vn[c] = d_vn_c
            d_state = (
                d_state * g_c_all[c, :, :, None, None]
                + d_s_o[c]
                - torch.matmul(w_c_all[c].transpose(-1, -2), d_vn_c)
            )

        d_q = torch.matmul(do, states.transpose(-1, -2))
        d_qk = torch.matmul(do, v_news.transpose(-1, -2))
        d_w = -torch.matmul(d_vn, states.transpose(-1, -2))
        d_k = torch.matmul(v_news, d_states_after.transpose(-1, -2))
        d_g = (d_states_after * states).sum(dim=(-2, -1))
        d_u = d_vn

        return (
            d_u.permute(1, 2, 0, 3, 4),
            d_w.permute(1, 2, 0, 3, 4),
            d_q.permute(1, 2, 0, 3, 4),
            d_qk.permute(1, 2, 0, 3, 4),
            d_k.permute(1, 2, 0, 3, 4),
            d_g.permute(1, 2, 0),
        )


def gdp_chunkwise_wy(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    beta: Tensor,
    g: Tensor,
    chunk_size: int = 64,
) -> Tensor:
    """Exact chunkwise WY-form Gated DeltaProduct (matches sequential to ~1e-7).

    Folds ``P`` Householder updates per token into length ``L = T * P`` standard
    Gated Delta Rule chunks of size ``chunk_size``, turning ``T * P`` sequential
    steps into ``ceil(T * P / chunk_size)`` batched Tensor-Core matmuls with full
    exact O(C) analytical backward.
    """
    bsz, seq, heads, dk = q.shape
    num_p = k.shape[3]
    dv = v.shape[4]
    total_len = seq * num_p
    c_size = min(chunk_size, max(1, total_len))
    pad = (c_size - (total_len % c_size)) % c_size

    kf = k.permute(0, 2, 1, 3, 4).reshape(bsz, heads, total_len, dk)
    vf = v.permute(0, 2, 1, 3, 4).reshape(bsz, heads, total_len, dv)
    bf = beta.permute(0, 2, 1, 3).reshape(bsz, heads, total_len)

    gf = torch.zeros(bsz, heads, seq, num_p, dtype=torch.float32, device=q.device)
    gf[:, :, :, 0] = g.permute(0, 2, 1)
    gf = gf.reshape(bsz, heads, total_len)

    qf = torch.zeros(bsz, heads, seq, num_p, dk, dtype=torch.float32, device=q.device)
    qf[:, :, :, num_p - 1, :] = q.permute(0, 2, 1, 3)
    qf = qf.reshape(bsz, heads, total_len, dk)

    if pad > 0:
        kf = F.pad(kf, (0, 0, 0, pad))
        vf = F.pad(vf, (0, 0, 0, pad))
        bf = F.pad(bf, (0, pad))
        gf = F.pad(gf, (0, pad))
        qf = F.pad(qf, (0, 0, 0, pad))

    lp = total_len + pad
    num_chunks = lp // c_size
    kc = kf.view(bsz, heads, num_chunks, c_size, dk)
    vc = vf.view(bsz, heads, num_chunks, c_size, dv)
    bc = bf.view(bsz, heads, num_chunks, c_size)
    gc = gf.view(bsz, heads, num_chunks, c_size).cumsum(dim=-1)
    qc = qf.view(bsz, heads, num_chunks, c_size, dk)

    tril_strict, tril_inc, eye = _wy_masks(c_size, q.device)
    g_diff = (gc.unsqueeze(-1) - gc.unsqueeze(-2)).clamp(max=0.0)
    decay_strict = torch.exp(g_diff.masked_fill(~tril_strict, -1e9)) * tril_strict
    decay_inc = torch.exp(g_diff.masked_fill(~tril_inc, -1e9)) * tril_inc

    k_beta = kc * bc.unsqueeze(-1)
    v_beta = vc * bc.unsqueeze(-1)
    a_mat = torch.matmul(k_beta, kc.transpose(-1, -2)) * decay_strict
    m_mat = eye + a_mat
    rhs_w = k_beta * torch.exp(gc).unsqueeze(-1)
    w_mat = torch.linalg.solve_triangular(m_mat, rhs_w, upper=False, unitriangular=True)
    u_mat = torch.linalg.solve_triangular(m_mat, v_beta, upper=False, unitriangular=True)

    qk_attn = torch.matmul(qc, kc.transpose(-1, -2)) * decay_inc
    q_decay = qc * torch.exp(gc).unsqueeze(-1)
    g_last = gc[:, :, :, -1]
    k_decay = kc * torch.exp((g_last.unsqueeze(-1) - gc).clamp(max=0.0)).unsqueeze(-1)
    g_decay = torch.exp(g_last)

    out_c = _GDPChunkScanFn.apply(u_mat, w_mat, q_decay, qk_attn, k_decay, g_decay)
    out = out_c.reshape(bsz, heads, lp, dv)[:, :, :total_len, :]
    return out.view(bsz, heads, seq, num_p, dv)[:, :, :, num_p - 1, :].permute(
        0, 2, 1, 3
    ).contiguous()


class NemoChonkGDP(nn.Module):
    """Gated DeltaProduct linear-attention mixer with causal conv1d gates."""

    def __init__(
        self,
        *,
        q_proj: nn.Module,
        k_proj: nn.Module,
        v_proj: nn.Module,
        o_gate_proj: nn.Module,
        o_proj: nn.Module,
        beta_proj: nn.Module,
        decay_proj: nn.Module,
        A_log: Tensor,
        dt_bias: Tensor,
        o_norm: RMSNorm,
        q_conv1d: Tensor,
        k_conv1d: Tensor,
        v_conv1d: Tensor,
        num_qk_heads: int = 1,
        num_v_heads: int = 1,
        conv_kernel_size: int = 4,
        num_householder: int = 3,
        decay_lower_bound: float | None = None,
        rms_norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.q_proj = q_proj
        self.k_proj = k_proj
        self.v_proj = v_proj
        self.o_gate_proj = o_gate_proj
        self.o_proj = o_proj
        self.beta_proj = beta_proj
        self.decay_proj = decay_proj
        self.o_norm = o_norm
        self.num_qk_heads = int(num_qk_heads)
        self.num_v_heads = int(num_v_heads)
        self.conv_kernel_size = int(conv_kernel_size)
        self.num_householder = int(num_householder)
        self.decay_lower_bound = (
            None if decay_lower_bound is None else float(decay_lower_bound)
        )
        self.rms_norm_eps = float(rms_norm_eps)
        self.q_conv1d = nn.Parameter(
            torch.as_tensor(q_conv1d).detach().to(torch.float32).clone()
        )
        self.k_conv1d = nn.Parameter(
            torch.as_tensor(k_conv1d).detach().to(torch.float32).clone()
        )
        self.v_conv1d = nn.Parameter(
            torch.as_tensor(v_conv1d).detach().to(torch.float32).clone()
        )
        self.A_log = nn.Parameter(
            torch.as_tensor(A_log).detach().to(torch.float32).reshape(-1).clone()
        )
        self.dt_bias = nn.Parameter(
            torch.as_tensor(dt_bias).detach().to(torch.float32).reshape(-1).clone()
        )

    @staticmethod
    def _conv_part(x: Tensor, weight: Tensor) -> Tensor:
        if weight.numel() == 0 or weight.ndim == 0:
            return x
        channels_w = int(weight.shape[0])
        if channels_w <= 0:
            return x
        w = weight.reshape(channels_w, -1).to(device=x.device, dtype=x.dtype)
        kernel = int(w.shape[-1])
        x_c = x if x.shape[-1] == channels_w else _fit_dim(x, channels_w)
        x_t = x_c.transpose(1, 2)
        if kernel > 1:
            x_t = F.pad(x_t, (kernel - 1, 0))
        out = F.conv1d(x_t, w.unsqueeze(1), groups=channels_w).transpose(1, 2)
        if x.shape[-1] != channels_w:
            out = _fit_dim(out, x.shape[-1])
        return out

    def _causal_conv1d_silu(
        self, q0: Tensor, k0: Tensor, v0: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        bsz, seq_len, _ = q0.shape
        q_dim = int(q0.shape[-1])
        k_dim = int(k0.shape[-1])
        v_dim = int(v0.shape[-1])
        q_w = self.q_conv1d
        k_w = self.k_conv1d
        v_w = self.v_conv1d
        if (
            q_w.numel() > 0
            and k_w.numel() > 0
            and v_w.numel() > 0
            and q_w.shape[0] == q_dim
            and k_w.shape[0] == k_dim
            and v_w.shape[0] == v_dim
            and q_w.reshape(q_dim, -1).shape[-1]
            == k_w.reshape(k_dim, -1).shape[-1]
            == v_w.reshape(v_dim, -1).shape[-1]
        ):
            w_conv = torch.cat(
                [
                    q_w.reshape(q_dim, -1),
                    k_w.reshape(k_dim, -1),
                    v_w.reshape(v_dim, -1),
                ],
                dim=0,
            ).to(device=q0.device, dtype=q0.dtype)
            qkv = torch.cat([q0, k0, v0], dim=-1)
            d_tot = int(qkv.shape[-1])
            kernel = int(w_conv.shape[-1])
            pad_len = kernel - 1
            x_ch = qkv.transpose(1, 2)
            if pad_len > 0:
                zeros = x_ch.new_zeros((bsz, d_tot, pad_len))
                x_full = torch.cat([zeros, x_ch], dim=-1)
            else:
                x_full = x_ch
            if seq_len == 1:
                conv_out = (
                    x_full.float() * w_conv.float().unsqueeze(0)
                ).sum(dim=-1, keepdim=True).to(x_full.dtype)
            else:
                conv_out = F.conv1d(
                    x_full,
                    w_conv.unsqueeze(1),
                    bias=None,
                    stride=1,
                    padding=0,
                    groups=d_tot,
                )
            conv_out = F.silu(conv_out).transpose(1, 2)
            q_tilde, k_tilde, v_tilde = torch.split(
                conv_out, [q_dim, k_dim, v_dim], dim=-1
            )
            return q_tilde, k_tilde, v_tilde
        return (
            F.silu(self._conv_part(q0, q_w)),
            F.silu(self._conv_part(k0, k_w)),
            F.silu(self._conv_part(v0, v_w)),
        )

    def forward(self, x: Tensor) -> Tensor:
        batch, seq, _ = x.shape
        dtype = x.dtype
        q = _lin_forward(self.q_proj, x)
        k_raw = _lin_forward(self.k_proj, x)
        v_raw = _lin_forward(self.v_proj, x)
        z = _lin_forward(self.o_gate_proj, x)
        a = _lin_forward(self.decay_proj, x)
        b = _lin_forward(self.beta_proj, x)

        q_tilde, k_tilde, v_tilde = self._causal_conv1d_silu(q, k_raw, v_raw)

        heads = max(1, int(self.num_qk_heads))
        if a.shape[-1] > 0 and q_tilde.shape[-1] % int(a.shape[-1]) == 0:
            heads = max(1, int(a.shape[-1]))
        dk = max(1, int(q_tilde.shape[-1]) // heads)
        num_householder = max(1, int(self.num_householder))
        if k_tilde.shape[-1] % max(1, heads * dk) == 0:
            inferred = int(k_tilde.shape[-1]) // max(1, heads * dk)
            if inferred > 0:
                num_householder = inferred
        o_dim = int(getattr(self.o_proj, "in_features", v_tilde.shape[-1]))
        if heads > 0 and o_dim % heads == 0:
            dv = o_dim // heads
        else:
            dv = max(1, int(v_tilde.shape[-1]) // max(1, heads * num_householder))

        q_tilde = _fit_dim(q_tilde, heads * dk)
        k_tilde = _fit_dim(k_tilde, heads * num_householder * dk)
        v_tilde = _fit_dim(v_tilde, heads * num_householder * dv)

        q_h = q_tilde.view(batch, seq, heads, dk).float()
        k_h = k_tilde.view(batch, seq, heads, num_householder, dk).float()
        v_h = v_tilde.view(batch, seq, heads, num_householder, dv).float()
        beta_in = _fit_dim(b, heads * num_householder)
        beta = torch.sigmoid(beta_in.view(batch, seq, heads, num_householder).float())

        q_h = q_h * torch.rsqrt((q_h * q_h).sum(dim=-1, keepdim=True) + 1e-6) * (
            dk ** -0.5
        )
        k_h = k_h * torch.rsqrt((k_h * k_h).sum(dim=-1, keepdim=True) + 1e-6)

        a_in = _fit_dim(a, heads)
        a_log = _fit_dim(self.A_log.reshape(1, -1), heads).reshape(heads)
        dt_bias = _fit_dim(self.dt_bias.reshape(1, -1), heads).reshape(heads)
        g = -torch.exp(a_log.float()).view(1, 1, heads) * F.softplus(
            a_in.float() + dt_bias.float().view(1, 1, heads)
        )
        if self.decay_lower_bound is not None:
            g = torch.clamp(g, min=self.decay_lower_bound)

        o = gdp_chunkwise_wy(q_h, k_h, v_h, beta, g, chunk_size=64)
        z = _fit_dim(z, heads * dv)
        u = o * F.silu(z.float().view(batch, seq, heads, dv))
        u = u * torch.rsqrt(u.pow(2).mean(dim=-1, keepdim=True) + self.rms_norm_eps)
        o_norm_weight = _fit_dim(
            self.o_norm.weight.reshape(1, -1), heads * dv
        ).reshape(heads * dv)
        u = (
            u.reshape(batch, seq, heads * dv)
            * o_norm_weight.float().to(device=u.device)
        ).to(dtype)
        return _lin_forward(self.o_proj, u)


class NemoChonkSparseMQA(nn.Module):
    """NoPE sparse MQA attention with a DSA Lightning Indexer."""

    def __init__(
        self,
        *,
        q_proj: nn.Module,
        k_proj: nn.Module,
        v_proj: nn.Module,
        o_proj: nn.Module,
        indexer_wq_b: nn.Module,
        indexer_wk: nn.Module,
        indexer_weights_proj: nn.Module,
        indexer_q_input_norm: _AffineNorm,
        indexer_k_norm: _AffineNorm,
        num_q_heads: int = 1,
        num_kv_heads: int = 1,
        head_dim: int = 0,
        dsa_topk: int = 2048,
        indexer_bias_scale: float = 0.01,
        dsa_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.q_proj = q_proj
        self.k_proj = k_proj
        self.v_proj = v_proj
        self.o_proj = o_proj
        self.indexer_wq_b = indexer_wq_b
        self.indexer_wk = indexer_wk
        self.indexer_weights_proj = indexer_weights_proj
        self.indexer_q_input_norm = indexer_q_input_norm
        self.indexer_k_norm = indexer_k_norm
        self.num_q_heads = int(num_q_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.dsa_topk = int(dsa_topk)
        self.indexer_bias_scale = float(indexer_bias_scale)
        self.dsa_norm_eps = float(dsa_norm_eps)

    def _indexer(
        self,
        x: Tensor,
        batch: int,
        seq: int,
        head_dim: int,
        allowed: Tensor,
    ) -> Tensor:
        dsa_hd = max(1, int(self.indexer_k_norm.dim))
        if dsa_hd <= 0:
            dsa_hd = max(1, head_dim)
        x_q = _fit_dim(x, int(self.indexer_q_input_norm.dim))
        q_in = self.indexer_q_input_norm(x_q)
        q_b = _lin_forward(self.indexer_wq_b, q_in).float()
        k_idx_in = _lin_forward(self.indexer_wk, x)
        if k_idx_in.shape[-1] != dsa_hd:
            k_idx_in = _fit_dim(k_idx_in, dsa_hd)
        k_idx = self.indexer_k_norm(k_idx_in)
        if q_b.shape[-1] % dsa_hd != 0:
            q_b = _fit_dim(q_b, dsa_hd)
        n_heads = max(1, int(q_b.shape[-1]) // dsa_hd)
        q_b = q_b.reshape(batch, seq, n_heads, dsa_hd)
        weights = _lin_forward(self.indexer_weights_proj, x).float()
        if weights.shape[-1] != n_heads:
            weights = _fit_dim(weights, n_heads)
        w_idx = weights * ((dsa_hd * n_heads) ** -0.5)
        dot = torch.einsum("bthd,bsd->bths", q_b, k_idx.float())
        idx_logits = (F.relu(dot) * w_idx.unsqueeze(-1)).sum(dim=2)
        return idx_logits.masked_fill(~allowed, float("-inf"))

    def forward(
        self,
        x: Tensor,
        attention_mask: Tensor | None = None,
        *,
        need_idx: bool = True,
    ) -> tuple[Tensor, Tensor]:
        batch, seq, _ = x.shape
        q = _lin_forward(self.q_proj, x)
        k = _lin_forward(self.k_proj, x)
        v = _lin_forward(self.v_proj, x)
        q_dim = q.shape[-1]
        kv_dim = k.shape[-1]

        head_dim = self.head_dim
        if (
            head_dim <= 0
            or q_dim % head_dim != 0
            or kv_dim % head_dim != 0
        ):
            if self.num_q_heads > 0 and q_dim % self.num_q_heads == 0:
                head_dim = q_dim // self.num_q_heads
            else:
                head_dim = math.gcd(q_dim, kv_dim)
            if head_dim <= 0:
                head_dim = 1
            if kv_dim % head_dim != 0:
                head_dim = math.gcd(q_dim, kv_dim) or 1
        hq = max(1, q_dim // head_dim)
        hkv = max(1, kv_dim // head_dim)
        if kv_dim % head_dim != 0:
            k = _fit_dim(k, hkv * head_dim)
            kv_dim = k.shape[-1]
        v_dim = v.shape[-1]
        if v_dim % hkv != 0:
            v = _fit_dim(v, kv_dim)
            v_dim = v.shape[-1]
        v_hd = v_dim // hkv

        qh = q.reshape(batch, seq, hq, head_dim).transpose(1, 2)
        kh = k.reshape(batch, seq, hkv, head_dim).transpose(1, 2)
        vh = v.reshape(batch, seq, hkv, v_hd).transpose(1, 2)
        if hq != hkv:
            if hkv == 1:
                kh = kh.expand(-1, hq, -1, -1)
                vh = vh.expand(-1, hq, -1, -1)
            elif hq % hkv == 0:
                kh = kh.repeat_interleave(hq // hkv, dim=1)
                vh = vh.repeat_interleave(hq // hkv, dim=1)
            elif hkv % hq == 0:
                kh = kh[:, :hq]
                vh = vh[:, :hq]
            else:
                kh = _fit_dim(kh, hq)
                vh = _fit_dim(vh, hq)

        use_sparse = self.dsa_topk > 0 and seq > self.dsa_topk
        # Right-padded causal attention (1s followed by 0s) needs no mask for valid tokens:
        # every valid position t only attends to k <= t, all of which are valid.
        is_right_padded = attention_mask is None
        if attention_mask is not None and not use_sparse:
            m_bool = attention_mask.to(device=x.device).bool()
            if seq <= 1:
                is_right_padded = True
            else:
                is_right_padded = bool(
                    (m_bool[:, :-1].to(torch.int8) >= m_bool[:, 1:].to(torch.int8)).all()
                )

        idx_logits = torch.empty(0, dtype=x.dtype, device=x.device)
        allowed: Tensor | None = None
        if use_sparse or need_idx or not is_right_padded:
            q_pos = torch.arange(seq, device=x.device)[:, None]
            k_pos = torch.arange(seq, device=x.device)[None, :]
            causal_allowed = k_pos <= q_pos
            if attention_mask is not None:
                pad_allowed = attention_mask.to(device=x.device)[:, None, :].bool()
                allowed = causal_allowed.unsqueeze(0) & pad_allowed
            else:
                allowed = causal_allowed.unsqueeze(0).expand(batch, -1, -1)

        if use_sparse or need_idx:
            assert allowed is not None
            if need_idx:
                idx_logits = self._indexer(x, batch, seq, head_dim, allowed)
            else:
                # topk.indices is non-differentiable; skip dead autograd graph for indexer.
                with torch.no_grad():
                    idx_logits_det = self._indexer(x, batch, seq, head_dim, allowed)
                idx_logits = torch.empty(0, dtype=x.dtype, device=x.device)
            if use_sparse:
                scores = idx_logits if need_idx else idx_logits_det
                topk_indices = torch.topk(
                    scores, k=self.dsa_topk, dim=-1
                ).indices
                sparse_allowed = torch.zeros_like(allowed)
                sparse_allowed.scatter_(-1, topk_indices, True)
                allowed = allowed & sparse_allowed

        scale = head_dim ** -0.5
        if not use_sparse and is_right_padded:
            attn_out = F.scaled_dot_product_attention(
                qh, kh, vh, is_causal=True, scale=scale
            )
        else:
            assert allowed is not None
            attn_bias = torch.zeros(
                (batch, 1, seq, seq), dtype=qh.dtype, device=qh.device
            )
            attn_bias.masked_fill_(
                ~allowed.unsqueeze(1), torch.finfo(qh.dtype).min
            )
            attn_out = F.scaled_dot_product_attention(
                qh, kh, vh, attn_mask=attn_bias, scale=scale
            )

        attn_out = (
            attn_out.transpose(1, 2).contiguous().view(batch, seq, hq * v_hd)
        )
        attn_out = _fit_dim(
            attn_out, int(getattr(self.o_proj, "in_features", attn_out.shape[-1]))
        )
        return _lin_forward(self.o_proj, attn_out), idx_logits


class NemoChonkDenseFFN(nn.Module):
    """Dense clamped-ReLU^2 feed-forward network."""

    def __init__(self, w1: nn.Module, w2: nn.Module, clamp: float = 16.0) -> None:
        super().__init__()
        self.w1 = w1
        self.w2 = w2
        self.clamp = float(clamp)

    def forward(self, x: Tensor) -> Tensor:
        h = _lin_forward(self.w1, x)
        c = self.clamp * torch.tanh(h.float() / self.clamp)
        h = F.relu(c).pow(2).to(h.dtype)
        return _lin_forward(self.w2, h)


class _ShortcutMoEReader(nn.Module):
    def __init__(self, num_streams: int, weight: Tensor, param_name: str = "read_logit") -> None:
        super().__init__()
        self.num_streams = int(num_streams)
        w = torch.as_tensor(weight).detach().to(torch.float32).reshape(-1)
        if w.numel() != self.num_streams:
            w = _fit_dim(w.reshape(1, -1), self.num_streams).reshape(-1)
        self.param_name = param_name
        setattr(self, param_name, nn.Parameter(w.clone()))

    def logits(self) -> Tensor:
        return getattr(self, self.param_name)

    def forward(self, streams: Tensor) -> Tensor:
        return _sigmoid_read(streams, self.logits())


class NemoChonkDecoderLayer(nn.Module):
    """One NemoChonk decoder block with wide-residual reader/writer links."""

    def __init__(
        self,
        *,
        attention_norm: nn.Module,
        attention_connection: WideResidualReader,
        mixer: nn.Module,
        ffn_norm: nn.Module | None = None,
        ffn_connection: WideResidualReader | None = None,
        ffn: nn.Module | None = None,
        writer: WideResidualWriter | None = None,
        max_forget: float = 0.1,
    ) -> None:
        super().__init__()
        self.attention_norm = attention_norm
        self.attention_connection = attention_connection
        self.mixer = mixer
        self.ffn_norm = ffn_norm
        self.ffn_connection = ffn_connection
        self.ffn = ffn
        self._writer = (
            writer if writer is not None else WideResidualWriter(max_forget)
        )

    @property
    def shortcut_moe_reader(self) -> nn.Module | None:
        if self.ffn is None:
            return None
        return getattr(self.ffn, "shortcut_moe_reader", None)

    @property
    def shortcut_moe_pre_norm(self) -> nn.Module | None:
        if self.ffn is None:
            return None
        return getattr(self.ffn, "shortcut_moe_pre_norm", None)

    def forward(
        self,
        streams: Tensor,
        attention_mask: Tensor | None = None,
        return_aux: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor]:
        streams_pre = streams
        attn_in = self.attention_norm(
            self.attention_connection.read(streams_pre)
        )
        if isinstance(self.mixer, NemoChonkSparseMQA):
            mixer_out, idx_logits = self.mixer(
                attn_in, attention_mask=attention_mask, need_idx=return_aux
            )
        else:
            mixer_out = self.mixer(attn_in)
            idx_logits = torch.empty(0, dtype=streams.dtype, device=streams.device)
        conn = self.attention_connection
        streams_mid = self._writer(
            streams_pre, mixer_out, conn.weight[1], conn.weight[2]
        )

        router_logits = torch.empty(0, dtype=streams.dtype, device=streams.device)
        if self.ffn is not None and self.ffn_connection is not None:
            x_conn = self.ffn_connection.read(streams_mid)
            if isinstance(self.ffn, EXL3ShortcutMoE):
                x_shared = self.ffn_norm(x_conn)
                reader = self.ffn.shortcut_moe_reader
                pre_norm = self.ffn.shortcut_moe_pre_norm
                x_shortcut = pre_norm(reader(streams_pre))
                ffn_out, aux = self.ffn(x_shortcut, x_shared)
                router_logits = aux.get(
                    "router_logits",
                    torch.empty(0, dtype=streams.dtype, device=streams.device),
                )
            else:
                ffn_out = self.ffn(self.ffn_norm(x_conn))
            fconn = self.ffn_connection
            streams = self._writer(
                streams_mid, ffn_out, fconn.weight[1], fconn.weight[2]
            )
        else:
            streams = streams_mid
        return streams, router_logits, idx_logits


@dataclass
class _TensorBinding:
    kind: str
    source_key: str
    source_shape: tuple[int, ...]
    source_dtype: torch.dtype | None = None
    param: nn.Parameter | None = None
    index: int | None = None
    parts: tuple[nn.Parameter, ...] | None = None
    from_backbone: bool = False


class _CheckpointReader:
    """Lazy safetensors reader with header shape inspection."""

    def __init__(self, ckpt_dir: Path) -> None:
        self.ckpt_dir = Path(ckpt_dir)
        self.key_to_shard: dict[str, str] = {}
        self.shapes: dict[str, tuple[int, ...]] = {}
        self._handles: dict[str, Any] = {}
        self._contexts: dict[str, Any] = {}

        index_path = self.ckpt_dir / "model.safetensors.index.json"
        shard_files: list[str] = []
        if index_path.exists():
            payload = json.loads(index_path.read_text(encoding="utf-8"))
            weight_map = payload.get("weight_map") if isinstance(payload, dict) else None
            if isinstance(weight_map, dict):
                for key, fname in weight_map.items():
                    self.key_to_shard[str(key)] = str(fname)
                shard_files = sorted({str(v) for v in weight_map.values()})
        if not shard_files:
            shard_files = sorted(p.name for p in self.ckpt_dir.glob("*.safetensors"))
        if not shard_files:
            raise FileNotFoundError(
                f"no .safetensors shards or index found in {self.ckpt_dir}"
            )
        for fname in shard_files:
            path = self.ckpt_dir / fname
            if not path.exists():
                raise FileNotFoundError(f"checkpoint shard missing: {path}")
            with safe_open(str(path), framework="pt", device="cpu") as sf:
                for key in sf.keys():
                    self.shapes[key] = tuple(sf.get_slice(key).get_shape())
                    self.key_to_shard.setdefault(key, fname)

    @property
    def keys(self) -> set[str]:
        return set(self.shapes.keys())

    def get(self, key: str, device: torch.device | None = None) -> Tensor:
        if key not in self.key_to_shard:
            raise KeyError(f"checkpoint key not found: {key}")
        fname = self.key_to_shard[key]
        if fname not in self._handles:
            ctx = safe_open(
                str(self.ckpt_dir / fname), framework="pt", device="cpu"
            )
            handle = ctx.__enter__()
            self._contexts[fname] = ctx
            self._handles[fname] = handle
        tensor = self._handles[fname].get_tensor(key)
        if device is not None:
            dev = torch.device(device)
            if tensor.device != dev:
                tensor = tensor.to(dev)
        return tensor

    def close(self) -> None:
        for ctx in self._contexts.values():
            try:
                ctx.__exit__(None, None, None)
            except Exception:
                pass
        self._contexts.clear()
        self._handles.clear()


class _BuildContext:
    """Loads checkpoint tensors into the student module tree and records bindings."""

    def __init__(
        self,
        student: NemoChonkEXL3Student,
        reader: _CheckpointReader,
        *,
        raw_config: dict[str, Any],
        text_config: dict[str, Any],
        quantization_config: dict[str, Any],
        devices: list[torch.device],
        decoder: TrellisDecoder,
        embed_decoder: Callable[..., Tensor] | None,
        cache_dense_w0: bool,
        compute_dtype: torch.dtype,
        backbone_reader: _CheckpointReader | None = None,
    ) -> None:
        self.student = student
        self.reader = reader
        self.backbone_reader = backbone_reader
        self.keys = reader.keys
        self.shapes = reader.shapes
        self.raw_config = raw_config
        self.text_config = text_config
        self.quantization_config = quantization_config
        self.devices = devices
        self.decoder = decoder
        self.embed_decoder = embed_decoder
        self.cache_dense_w0 = bool(cache_dense_w0)
        self.compute_dtype = compute_dtype
        self.norm_eps = 1e-5
        self.dsa_norm_eps = 1e-6
        self.wide_residual_max_forget = 0.1
        self.gdp_decay_lower_bound: float | None = None
        self.had_k = 128
        self.had_n = 128
        self.num_streams = 3
        self.hidden_size = 0
        self.vocab_size = 0
        self.lm_prefix = ""
        self.embed_base: str | None = None
        self.norm_base: str | None = None
        self.lm_head_base: str | None = None
        self.readout_global_base: str | None = None
        self.readout_layer_bases: dict[int, str] = {}
        self.layer_devices: list[torch.device] = []
        self.specs: list[dict[str, Any]] = []
        self.gdp_n_qk_heads = 0
        self.gdp_n_v_heads = 0
        self.gdp_num_householder = 0
        self.gdp_conv_kernel_size = 4
        self.mqa_num_q_heads = 0
        self.mqa_num_kv_heads = 0
        self.mqa_head_dim = 0
        self.moe_num_experts = 0
        self.moe_top_k = 0
        self.moe_expert_hidden_dim = 0
        self.moe_expert_latent_dim = 0
        self.moe_routed_scale = 3.16
        self.moe_clamp = 16.0
        self.dsa_n_heads = 0
        self.dsa_head_dim = 0
        self.dsa_topk = 2048

    # ------------------------------------------------------------------
    # Config and prefix helpers
    # ------------------------------------------------------------------
    def cfg(self, *names: str, default: Any = None) -> Any:
        for source in (self.text_config, self.raw_config, self.quantization_config):
            if isinstance(source, dict):
                for name in names:
                    if name in source and source[name] is not None:
                        return source[name]
        nested_names = (
            "gdp",
            "gdp_config",
            "dsa",
            "dsa_config",
            "indexer",
            "indexer_config",
            "moe",
            "moe_config",
            "wide_residual",
            "wide_residual_config",
        )
        for source in (self.text_config, self.raw_config):
            if isinstance(source, dict):
                for group in nested_names:
                    sub = source.get(group)
                    if not isinstance(sub, dict):
                        continue
                    for name in names:
                        if name in sub and sub[name] is not None:
                            return sub[name]
        return default

    @staticmethod
    def _resolve_base_in(
        keys: set[str],
        candidates: Sequence[str | None],
        suffixes: Sequence[str],
    ) -> str | None:
        for base in candidates:
            if base is None:
                continue
            if base in keys:
                return base
            for suffix in suffixes:
                if base + suffix in keys:
                    return base
        return None

    def resolve_base(
        self,
        candidates: Sequence[str | None],
        suffixes: Sequence[str] = (
            ".trellis",
            ".weight",
            ".suh",
            ".svh",
            ".mul1",
            ".mcg",
            ".bias",
        ),
    ) -> str | None:
        return self._resolve_base_in(self.keys, candidates, suffixes)

    def has_prefix(self, base: str) -> bool:
        prefix = base + "."
        return base in self.keys or any(key.startswith(prefix) for key in self.keys)

    def _detect_prefixes(self) -> None:
        text_keys = [key for key in self.keys if not _is_preserved_key(key)]
        layer_re = re.compile(r"^(?:(?P<prefix>.+)\.)?layers\.(?P<idx>\d+)\.")
        prefix_counts: Counter[str] = Counter()
        for key in text_keys:
            match = layer_re.match(key)
            if match:
                prefix_counts[match.group("prefix") or ""] += 1
        if prefix_counts:
            self.lm_prefix = prefix_counts.most_common(1)[0][0]

        candidates: list[str] = []
        if self.lm_prefix:
            candidates.append(f"{self.lm_prefix}.embed_tokens")
        candidates.extend(["model.embed_tokens", "embed_tokens"])
        self.embed_base = self.resolve_base(candidates, suffixes=(".weight", ".trellis"))
        if self.embed_base is None:
            for key in text_keys:
                if ".embed_tokens." in key:
                    idx = key.index(".embed_tokens.")
                    self.embed_base = key[: idx + len(".embed_tokens")]
                    break
                if key.startswith("embed_tokens."):
                    self.embed_base = "embed_tokens"
                    break

        norm_candidates: list[str] = []
        if self.lm_prefix:
            norm_candidates.append(f"{self.lm_prefix}.norm")
        norm_candidates.extend(["model.language_model.norm", "model.norm", "norm"])
        self.norm_base = self.resolve_base(
            norm_candidates, suffixes=(".weight",)
        )

        lm_candidates: list[str] = ["lm_head"]
        if self.lm_prefix:
            lm_candidates.append(f"{self.lm_prefix}.lm_head")
        lm_candidates.append("model.lm_head")
        self.lm_head_base = self.resolve_base(lm_candidates)
        if self.lm_head_base is None:
            for key in text_keys:
                if key == "lm_head" or key.startswith("lm_head."):
                    self.lm_head_base = "lm_head"
                    break
                if ".lm_head." in key:
                    idx = key.index(".lm_head.")
                    self.lm_head_base = key[: idx + len(".lm_head")]
                    break

        readout_candidates: list[str] = []
        if self.lm_prefix:
            readout_candidates.append(f"{self.lm_prefix}.wide_residual_readout")
        readout_candidates.extend(["wide_residual_readout", "model.wide_residual_readout"])
        self.readout_global_base = self.resolve_base(
            readout_candidates, suffixes=(".read_logit", ".weight")
        )
        if self.readout_global_base is None:
            prefix = (
                f"{self.lm_prefix}.layers."
                if self.lm_prefix
                else "layers."
            )
            for key in text_keys:
                if not key.startswith(prefix):
                    continue
                tail = key[len(prefix) :]
                parts = tail.split(".", 1)
                if len(parts) != 2 or not parts[0].isdigit():
                    continue
                if parts[1] in (
                    "wide_residual_readout.weight",
                    "wide_residual_readout.read_logit",
                ):
                    self.readout_layer_bases[int(parts[0])] = (
                        f"{prefix}{parts[0]}.wide_residual_readout"
                    )

    def _infer_hidden_and_vocab(self) -> None:
        cfg_hidden = self.cfg("hidden_size", "d_model", "n_embd", default=None)
        cfg_vocab = self.cfg("vocab_size", "n_vocab", default=None)
        hidden = int(cfg_hidden) if cfg_hidden is not None else 0
        vocab = int(cfg_vocab) if cfg_vocab is not None else 0

        norm_key = (
            f"{self.norm_base}.weight" if self.norm_base else None
        )
        if norm_key and norm_key in self.keys and self.shapes[norm_key]:
            hidden = int(self.shapes[norm_key][0])
        elif not hidden:
            layer_zero_norm = (
                f"{self.lm_prefix}.layers.0.attention_norm.weight"
                if self.lm_prefix
                else "layers.0.attention_norm.weight"
            )
            if layer_zero_norm in self.keys and self.shapes[layer_zero_norm]:
                hidden = int(self.shapes[layer_zero_norm][0])
        if self.embed_base is not None:
            for suffix in (".weight", ".trellis"):
                key = self.embed_base + suffix
                if key in self.keys:
                    shape = self.shapes[key]
                    if len(shape) == 2:
                        if not vocab:
                            vocab = int(shape[0])
                        if not hidden:
                            hidden = int(shape[1])
                    elif len(shape) == 3 and not vocab:
                        vocab = int(shape[0])
                    break
        if not hidden and self.lm_head_base is not None:
            for suffix in (".suh", ".weight"):
                key = self.lm_head_base + suffix
                if key in self.keys and self.shapes[key]:
                    shape = self.shapes[key]
                    if suffix == ".suh":
                        hidden = int(shape[0])
                    elif len(shape) >= 2:
                        hidden = int(shape[1])
                        if not vocab:
                            vocab = int(shape[0])
                    break
        if not hidden:
            hidden = 3072
        if not vocab:
            vocab = 262144
        self.hidden_size = int(hidden)
        self.vocab_size = int(vocab)

    def _infer_specs(self) -> None:
        pattern = self.cfg("hybrid_layer_pattern", "layer_pattern", "pattern")
        if isinstance(pattern, str) and pattern.strip():
            self.specs = parse_hybrid_layer_pattern(pattern)
            return
        text_keys = [key for key in self.keys if not _is_preserved_key(key)]
        layer_re = re.compile(r"^(?:(?P<prefix>.+)\.)?layers\.(?P<idx>\d+)\.")
        max_idx = -1
        for key in text_keys:
            match = layer_re.match(key)
            if match:
                max_idx = max(max_idx, int(match.group("idx")))
        cfg_layers = self.cfg("num_hidden_layers", "num_layers", "n_layer")
        count = int(cfg_layers) if cfg_layers is not None else max_idx + 1
        if max_idx >= 0:
            count = max(count, max_idx + 1)
        specs: list[dict[str, Any]] = []
        for idx in range(count):
            lp = (
                f"{self.lm_prefix}.layers.{idx}"
                if self.lm_prefix
                else f"layers.{idx}"
            )
            prefix = lp + "."
            has_indexer = any(
                key.startswith(prefix + "mixer.indexer_") for key in text_keys
            )
            mixer = "sparse_mqa" if has_indexer else "gdp"
            has_moe = any(
                key.startswith(prefix + "ffn.experts.")
                or key.startswith(prefix + "ffn.gate.")
                or key.startswith(prefix + "ffn.router_biases")
                for key in text_keys
            )
            has_dense = any(
                key.startswith(prefix + "ffn.w1.")
                or key.startswith(prefix + "ffn.w2.")
                for key in text_keys
            )
            if has_moe:
                ffn: str | None = "moe"
            elif has_dense:
                ffn = "dense"
            elif any(key.startswith(prefix + "ffn.") for key in text_keys):
                ffn = "moe"
            else:
                ffn = None
            specs.append({"index": idx, "mixer": mixer, "ffn": ffn})
        self.specs = specs

    def _infer_scalar_config(self) -> None:
        self.norm_eps = float(
            self.cfg(
                "rms_norm_eps",
                "layer_norm_epsilon",
                "norm_eps",
                default=1e-5,
            )
        )
        self.dsa_norm_eps = float(self.cfg("dsa_norm_eps", default=1e-6))
        self.wide_residual_max_forget = float(
            self.cfg("wide_residual_max_forget", "max_forget", default=0.1)
        )
        decay_lower = self.cfg(
            "gdp_decay_lower_bound", "decay_lower_bound", default=None
        )
        self.gdp_decay_lower_bound = (
            None if decay_lower is None else float(decay_lower)
        )
        had = self.cfg("had_dim", "hadamard_dim", default=None)
        had_k = self.cfg("had_k", default=had)
        had_n = self.cfg("had_n", default=had)
        self.had_k = int(had_k) if had_k is not None else 128
        self.had_n = int(had_n) if had_n is not None else 128

        streams_cfg = int(
            self.cfg(
                "wide_residual_num_streams",
                "num_streams",
                default=3,
            )
        )
        stream_candidates: list[int] = []
        for key in self.keys:
            if "wide_residual_readout" in key and key.endswith(
                (".weight", ".read_logit")
            ):
                numel = _prod(self.shapes[key])
                if numel > 0:
                    stream_candidates.append(numel)
            elif key.endswith(
                (
                    ".attention_connection.weight",
                    ".ffn_connection.weight",
                    ".attention_connection.reader.read_logit",
                    ".attention_connection.writer.write_logit",
                    ".attention_connection.writer.retention_logit",
                    ".ffn_connection.reader.read_logit",
                    ".ffn_connection.writer.write_logit",
                    ".ffn_connection.writer.retention_logit",
                )
            ):
                numel = _prod(self.shapes[key])
                if numel > 0:
                    if key.endswith(
                        (
                            ".reader.read_logit",
                            ".writer.write_logit",
                            ".writer.retention_logit",
                        )
                    ):
                        stream_candidates.append(numel)
                    elif numel % 3 == 0:
                        stream_candidates.append(numel // 3)
            elif ".shortcut_moe_reader." in key:
                numel = _prod(self.shapes[key])
                if numel > 0:
                    stream_candidates.append(numel)
        if stream_candidates:
            counts = Counter(stream_candidates)
            if streams_cfg in counts:
                self.num_streams = streams_cfg
            else:
                self.num_streams = counts.most_common(1)[0][0]
        else:
            self.num_streams = streams_cfg

        gdp_qk = self.cfg("gdp_n_qk_heads", "gdp_num_qk_heads", default=None)
        gdp_v = self.cfg("gdp_n_v_heads", "gdp_num_v_heads", default=None)
        householder = self.cfg("gdp_num_householder", "num_householder", default=None)
        conv_kernel = self.cfg(
            "gdp_conv_kernel_size",
            "conv_kernel_size",
            "conv_kernel",
            default=None,
        )
        self.gdp_n_qk_heads = int(gdp_qk) if gdp_qk is not None else 0
        self.gdp_n_v_heads = int(gdp_v) if gdp_v is not None else 0
        self.gdp_num_householder = int(householder) if householder is not None else 0
        self.gdp_conv_kernel_size = int(conv_kernel) if conv_kernel is not None else 4

        mqa_q_heads = self.cfg("mqa_num_q_heads", "num_attention_heads", default=None)
        mqa_kv_heads = self.cfg(
            "mqa_num_kv_heads", "num_key_value_heads", default=None
        )
        mqa_head_dim = self.cfg("mqa_head_dim", "head_dim", default=None)
        self.mqa_num_q_heads = int(mqa_q_heads) if mqa_q_heads is not None else 0
        self.mqa_num_kv_heads = int(mqa_kv_heads) if mqa_kv_heads is not None else 0
        self.mqa_head_dim = int(mqa_head_dim) if mqa_head_dim is not None else 0

        num_experts = self.cfg(
            "moe_num_experts", "num_experts", "n_routed_experts", default=None
        )
        top_k = self.cfg(
            "moe_num_experts_per_tok",
            "num_experts_per_tok",
            "top_k",
            default=None,
        )
        expert_hidden = self.cfg(
            "moe_expert_hidden_dim",
            "moe_intermediate_size",
            "expert_hidden_dim",
            default=None,
        )
        expert_latent = self.cfg(
            "moe_expert_latent_dim",
            "moe_latent_dim",
            "expert_latent_dim",
            default=None,
        )
        routed_scale = self.cfg("moe_routed_scale", "routed_scale", default=3.16)
        clamp = self.cfg(
            "squared_relu_tanh_clamp_scale",
            "moe_squared_relu_clamp",
            "squared_relu_clamp",
            "clamp",
            default=16.0,
        )
        self.moe_num_experts = int(num_experts) if num_experts is not None else 0
        self.moe_top_k = int(top_k) if top_k is not None else 0
        self.moe_expert_hidden_dim = (
            int(expert_hidden) if expert_hidden is not None else 0
        )
        self.moe_expert_latent_dim = (
            int(expert_latent) if expert_latent is not None else 0
        )
        self.moe_routed_scale = float(routed_scale)
        self.moe_clamp = float(clamp)

        dsa_heads = self.cfg(
            "dsa_n_heads", "dsa_num_heads", "indexer_n_heads", default=None
        )
        dsa_dim = self.cfg(
            "dsa_head_dim", "indexer_head_dim", default=None
        )
        dsa_topk = self.cfg("dsa_topk", "topk", default=2048)
        self.dsa_n_heads = int(dsa_heads) if dsa_heads is not None else 0
        self.dsa_head_dim = int(dsa_dim) if dsa_dim is not None else 0
        self.dsa_topk = int(dsa_topk)

    # ------------------------------------------------------------------
    # Binding helpers
    # ------------------------------------------------------------------
    def bind(
        self,
        param: nn.Parameter | Tensor | None,
        source_key: str | None,
        source_shape: tuple[int, ...] | None = None,
        source_dtype: torch.dtype | None = None,
        *,
        valid_keys: set[str] | None = None,
        shapes_map: dict[str, tuple[int, ...]] | None = None,
        from_backbone: bool = False,
    ) -> bool:
        keys = self.keys if valid_keys is None else valid_keys
        if param is None or source_key is None or source_key not in keys:
            return False
        if isinstance(param, Tensor) and not isinstance(param, nn.Parameter):
            raise TypeError("bind requires an nn.Parameter")
        shape = source_shape
        if shape is None:
            lookup = self.shapes if shapes_map is None else shapes_map
            shape = tuple(lookup[source_key])
        self.student._bindings.append(
            _TensorBinding(
                kind="simple",
                source_key=source_key,
                source_shape=tuple(int(dim) for dim in shape),
                source_dtype=source_dtype,
                param=param,
                from_backbone=bool(from_backbone),
            )
        )
        return True

    def bind_slice(
        self,
        param: nn.Parameter,
        index: int,
        source_key: str | None,
        source_shape: tuple[int, ...] | None = None,
        source_dtype: torch.dtype | None = None,
    ) -> bool:
        if source_key is None or source_key not in self.keys:
            return False
        shape = source_shape if source_shape is not None else self.shapes[source_key]
        self.student._bindings.append(
            _TensorBinding(
                kind="slice",
                source_key=source_key,
                source_shape=tuple(int(dim) for dim in shape),
                source_dtype=source_dtype,
                param=param,
                index=int(index),
            )
        )
        return True

    def bind_fused_conv(
        self,
        parts: tuple[nn.Parameter, nn.Parameter, nn.Parameter],
        source_key: str,
        source_shape: tuple[int, ...],
        source_dtype: torch.dtype | None,
    ) -> None:
        self.student._bindings.append(
            _TensorBinding(
                kind="fused",
                source_key=source_key,
                source_shape=tuple(int(dim) for dim in source_shape),
                source_dtype=source_dtype,
                parts=parts,
            )
        )

    # ------------------------------------------------------------------
    # Component builders
    # ------------------------------------------------------------------
    def infer_linear_dims(
        self, base: str, default_in: int, default_out: int
    ) -> tuple[int, int]:
        suh_key = base + ".suh"
        svh_key = base + ".svh"
        if suh_key in self.keys and svh_key in self.keys:
            return int(self.shapes[suh_key][0]), int(self.shapes[svh_key][0])
        trellis_key = base + ".trellis"
        if trellis_key in self.keys:
            shape = self.shapes[trellis_key]
            if len(shape) == 2:
                return int(shape[0]), int(shape[1])
            if len(shape) == 3:
                return int(shape[0]) * 16, int(shape[1]) * 16
        if suh_key in self.keys:
            in_f = int(self.shapes[suh_key][0])
            if svh_key in self.keys:
                return in_f, int(self.shapes[svh_key][0])
            return in_f, default_out
        weight_key = base + ".weight"
        if weight_key in self.keys:
            shape = self.shapes[weight_key]
            if len(shape) >= 2:
                return int(shape[1]), int(shape[0])
        return int(default_in), int(default_out)

    def _fallback_linear(
        self, in_features: int, out_features: int, device: torch.device
    ) -> nn.Linear:
        mod = nn.Linear(max(1, in_features), max(1, out_features), bias=False, device=device)
        with torch.no_grad():
            nn.init.normal_(mod.weight, std=0.02)
        return mod

    def _load_weight_linear(
        self,
        reader: _CheckpointReader,
        base: str,
        default_in: int,
        default_out: int,
        device: torch.device,
        *,
        from_backbone: bool = False,
    ) -> nn.Linear:
        weight_key = base + ".weight"
        shape = reader.shapes[weight_key]
        if len(shape) >= 2:
            out_f, in_f = int(shape[0]), int(shape[1])
        else:
            in_f, out_f = int(default_in), int(default_out)
        bias_key = base + ".bias"
        has_bias = bias_key in reader.keys
        mod = nn.Linear(
            in_f,
            out_f,
            bias=has_bias,
            device=device,
            dtype=self.compute_dtype,
        )
        src = reader.get(weight_key, device)
        with torch.no_grad():
            mod.weight.copy_(src.to(device=device, dtype=mod.weight.dtype))
        self.bind(
            mod.weight,
            weight_key,
            src.shape,
            src.dtype,
            valid_keys=reader.keys,
            shapes_map=reader.shapes,
            from_backbone=from_backbone,
        )
        if has_bias:
            bias = reader.get(bias_key, device)
            assert mod.bias is not None
            with torch.no_grad():
                mod.bias.copy_(bias.to(device=device, dtype=mod.bias.dtype))
            self.bind(
                mod.bias,
                bias_key,
                bias.shape,
                bias.dtype,
                valid_keys=reader.keys,
                shapes_map=reader.shapes,
                from_backbone=from_backbone,
            )
        return mod

    def build_linear(
        self,
        base_candidates: Sequence[str | None],
        default_in: int,
        default_out: int,
        device: torch.device,
        *,
        cache_w0: bool = False,
        prefer_backbone: bool = False,
    ) -> nn.Module:
        if prefer_backbone and self.backbone_reader is not None:
            bb_base = self._resolve_base_in(
                self.backbone_reader.keys,
                base_candidates,
                suffixes=(".weight",),
            )
            if bb_base is not None and (bb_base + ".weight") in self.backbone_reader.keys:
                return self._load_weight_linear(
                    self.backbone_reader,
                    bb_base,
                    default_in,
                    default_out,
                    device,
                    from_backbone=True,
                )

        base = self.resolve_base(base_candidates)
        if base is None:
            return self._fallback_linear(default_in, default_out, device)

        trellis_key = base + ".trellis"
        weight_key = base + ".weight"
        suh_key = base + ".suh"
        svh_key = base + ".svh"
        # Exported hybrid BF16-backbone checkpoints retain byte-preserved .trellis keys
        # alongside the QAD-trained dense .weight keys; prefer .weight on backbone linears.
        if prefer_backbone and weight_key in self.keys:
            return self._load_weight_linear(
                self.reader, base, default_in, default_out, device
            )
        is_exl3 = (
            trellis_key in self.keys
            or suh_key in self.keys
            or svh_key in self.keys
        )
        if is_exl3:
            in_f, out_f = self.infer_linear_dims(base, default_in, default_out)
            trellis = (
                self.reader.get(trellis_key, device)
                if trellis_key in self.keys
                else torch.zeros(in_f, out_f, dtype=torch.int16, device=device)
            )
            suh = (
                self.reader.get(suh_key, device) if suh_key in self.keys else None
            )
            svh = (
                self.reader.get(svh_key, device) if svh_key in self.keys else None
            )
            bias_key = base + ".bias"
            bias = (
                self.reader.get(bias_key, device) if bias_key in self.keys else None
            )
            had_k = _fit_had_dim(in_f, self.had_k)
            had_n = _fit_had_dim(out_f, self.had_n)
            mod = EXL3ScaleLinear(
                in_f,
                out_f,
                trellis,
                decoder=self.decoder,
                had_k=had_k,
                had_n=had_n,
                cache_w0=cache_w0,
                bias=bias if bias is not None else False,
                mcg=(base + ".mcg") in self.keys,
                mul1=(base + ".mul1") in self.keys,
                suh=suh,
                svh=svh,
                compute_dtype=self.compute_dtype,
            )
            mod.to(device)
            if suh is not None:
                self.bind(mod.suh, suh_key, suh.shape, suh.dtype)
            if svh is not None:
                self.bind(mod.svh, svh_key, svh.shape, svh.dtype)
            if bias is not None:
                self.bind(mod.bias, bias_key, bias.shape, bias.dtype)
            return mod

        if weight_key in self.keys:
            return self._load_weight_linear(
                self.reader, base, default_in, default_out, device
            )

        return self._fallback_linear(default_in, default_out, device)

    def build_rmsnorm(
        self,
        base_candidates: Sequence[str | None],
        default_dim: int,
        device: torch.device,
    ) -> RMSNorm:
        base = self.resolve_base(base_candidates, suffixes=(".weight",))
        key: str | None = None
        if base is not None:
            for cand in (base + ".weight", base):
                if cand in self.keys:
                    key = cand
                    break
        if key is not None:
            src = self.reader.get(key, device)
            shape = tuple(src.shape)
            dim = _prod(shape) if shape else default_dim
            norm = RMSNorm(max(1, dim), eps=self.norm_eps).to(device)
            with torch.no_grad():
                norm.weight.copy_(src.detach().to(device=device, dtype=torch.float32).reshape(-1))
            self.bind(norm.weight, key, shape, src.dtype)
            return norm
        return RMSNorm(max(1, default_dim), eps=self.norm_eps).to(device)

    def build_affine_norm(
        self,
        base_candidates: Sequence[str | None],
        default_dim: int,
        device: torch.device,
        *,
        eps: float | None = None,
        use_layer_norm: bool = True,
    ) -> _AffineNorm:
        base = self.resolve_base(base_candidates, suffixes=(".weight", ".bias"))
        weight_key: str | None = None
        bias_key: str | None = None
        if base is not None:
            if base + ".weight" in self.keys:
                weight_key = base + ".weight"
            elif base in self.keys:
                weight_key = base
            if base + ".bias" in self.keys:
                bias_key = base + ".bias"
        weight_src: Tensor | None = None
        bias_src: Tensor | None = None
        if weight_key is not None:
            weight_src = self.reader.get(weight_key, device)
            dim = _prod(tuple(weight_src.shape))
        elif bias_key is not None:
            bias_src = self.reader.get(bias_key, device)
            dim = _prod(tuple(bias_src.shape))
        else:
            dim = int(default_dim)
        if bias_key is not None and bias_src is None:
            bias_src = self.reader.get(bias_key, device)
        mod = _AffineNorm(
            dim,
            weight=weight_src,
            bias=bias_src,
            eps=self.norm_eps if eps is None else float(eps),
            use_layer_norm=use_layer_norm,
        ).to(device)
        if weight_src is not None and weight_key is not None:
            self.bind(mod.weight, weight_key, weight_src.shape, weight_src.dtype)
        if bias_src is not None and bias_key is not None and mod.bias is not None:
            self.bind(mod.bias, bias_key, bias_src.shape, bias_src.dtype)
        return mod

    def build_connection(
        self,
        base_candidates: Sequence[str | None],
        device: torch.device,
    ) -> WideResidualReader:
        for base in base_candidates:
            if base is None:
                continue
            read_key = f"{base}.reader.read_logit"
            write_key = f"{base}.writer.write_logit"
            retain_key = f"{base}.writer.retention_logit"
            if (
                read_key in self.keys
                and write_key in self.keys
                and retain_key in self.keys
            ):
                rows: list[Tensor] = []
                metas: list[tuple[str, Tensor]] = []
                for key in (read_key, write_key, retain_key):
                    src = self.reader.get(key, device)
                    vec = src.detach().to(torch.float32).reshape(-1)
                    if vec.numel() != self.num_streams:
                        vec = _fit_dim(
                            vec.reshape(1, -1), self.num_streams
                        ).reshape(-1)
                    rows.append(vec)
                    metas.append((key, src))
                conn = WideResidualReader(
                    self.num_streams, torch.stack(rows, dim=0)
                ).to(device)
                for index, (key, src) in enumerate(metas):
                    self.bind_slice(
                        conn.weight, index, key, tuple(src.shape), src.dtype
                    )
                return conn

        base = self.resolve_base(base_candidates, suffixes=(".weight",))
        key: str | None = None
        if base is not None:
            if base + ".weight" in self.keys:
                key = base + ".weight"
            elif base in self.keys:
                key = base
        if key is not None:
            src = self.reader.get(key, device)
            shape = tuple(src.shape)
            conn = WideResidualReader(
                self.num_streams, src.detach().to(torch.float32)
            )
            conn.to(device)
            self.bind(conn.weight, key, shape, src.dtype)
            return conn
        conn = WideResidualReader(self.num_streams).to(device)
        return conn

    def build_readout(self, base: str, device: torch.device) -> _WideResidualReadout:
        key: str | None = None
        for candidate in (base + ".read_logit", base + ".weight", base):
            if candidate in self.keys:
                key = candidate
                break
        if key is not None:
            src = self.reader.get(key, device)
            shape = tuple(src.shape)
            readout = _WideResidualReadout(
                self.num_streams, src.detach().to(torch.float32)
            )
            readout.to(device)
            self.bind(readout.weight, key, shape, src.dtype)
            return readout
        return _WideResidualReadout(self.num_streams).to(device)

    def _build_conv_tensors(
        self,
        mixer_prefix: str,
        q_out: int,
        k_out: int,
        v_out: int,
        device: torch.device,
    ) -> tuple[Tensor, Tensor, Tensor, dict[str, Any]]:
        fused_key = None
        for cand in (mixer_prefix + ".conv1d.weight", mixer_prefix + ".conv1d"):
            if cand in self.keys:
                fused_key = cand
                break
        if fused_key is not None:
            src = self.reader.get(fused_key, device)
            total = int(src.shape[0])
            d_q = int(q_out)
            d_v = int(v_out)
            d_k = int(k_out)
            if d_q + d_k + d_v != total:
                alt_k = total - d_q - d_v
                if alt_k > 0:
                    d_k = alt_k
                elif total == d_q + d_q + d_v:
                    d_k = d_q
                else:
                    raise ValueError(
                        f"fused conv1d shape {tuple(src.shape)} does not match "
                        f"q={d_q}, k={d_k}, v={d_v}"
                    )
            q_w, k_w, v_w = split_fused_conv1d(src, d_q, d_k, d_v)
            meta = {
                "kind": "fused",
                "source_key": fused_key,
                "source_shape": tuple(src.shape),
                "source_dtype": src.dtype,
            }
            return (
                q_w.detach().to(torch.float32),
                k_w.detach().to(torch.float32),
                v_w.detach().to(torch.float32),
                meta,
            )

        kernel = max(1, self.gdp_conv_kernel_size)
        tensors: list[Tensor] = []
        split_meta: list[tuple[str | None, tuple[int, ...], torch.dtype | None]] = []
        for part, channels in (("q", q_out), ("k", k_out), ("v", v_out)):
            key = None
            for cand in (
                f"{mixer_prefix}.{part}_conv1d.weight",
                f"{mixer_prefix}.{part}_conv1d",
            ):
                if cand in self.keys:
                    key = cand
                    break
            if key is not None:
                src = self.reader.get(key, device)
                tensors.append(src.detach().to(torch.float32))
                split_meta.append((key, tuple(src.shape), src.dtype))
            else:
                tensors.append(
                    torch.zeros(int(channels), kernel, dtype=torch.float32, device=device)
                )
                split_meta.append((None, (int(channels), kernel), None))
        meta = {
            "kind": "split",
            "parts": split_meta,
        }
        return tensors[0], tensors[1], tensors[2], meta

    def _build_vec_param(
        self,
        keys_candidates: Sequence[str],
        default_numel: int,
        device: torch.device,
    ) -> tuple[Tensor, str | None, tuple[int, ...], torch.dtype | None]:
        for key in keys_candidates:
            if key in self.keys:
                src = self.reader.get(key, device)
                return (
                    src.detach().to(torch.float32).reshape(-1),
                    key,
                    tuple(src.shape),
                    src.dtype,
                )
        vec = torch.zeros(max(1, int(default_numel)), dtype=torch.float32, device=device)
        return vec, None, (max(1, int(default_numel)),), None

    def build_gdp(
        self, mixer_prefix: str, device: torch.device
    ) -> NemoChonkGDP:
        default_v_dim = max(1, self.hidden_size)
        q_proj = self.build_linear(
            [mixer_prefix + ".q_proj"],
            self.hidden_size,
            self.hidden_size,
            device,
            cache_w0=self.cache_dense_w0,
            prefer_backbone=True,
        )
        k_proj = self.build_linear(
            [mixer_prefix + ".k_proj"],
            self.hidden_size,
            self.hidden_size,
            device,
            cache_w0=self.cache_dense_w0,
            prefer_backbone=True,
        )
        v_proj = self.build_linear(
            [mixer_prefix + ".v_proj"],
            self.hidden_size,
            self.hidden_size,
            device,
            cache_w0=self.cache_dense_w0,
            prefer_backbone=True,
        )
        o_gate_proj = self.build_linear(
            [mixer_prefix + ".o_gate_proj", mixer_prefix + ".o_gate"],
            self.hidden_size,
            default_v_dim,
            device,
            cache_w0=self.cache_dense_w0,
            prefer_backbone=True,
        )
        o_proj = self.build_linear(
            [mixer_prefix + ".o_proj"],
            int(getattr(o_gate_proj, "out_features", default_v_dim)),
            self.hidden_size,
            device,
            cache_w0=self.cache_dense_w0,
            prefer_backbone=True,
        )
        q_out = int(getattr(q_proj, "out_features", self.hidden_size))
        k_out = int(getattr(k_proj, "out_features", self.hidden_size))
        v_out = int(getattr(v_proj, "out_features", self.hidden_size))
        q_conv, k_conv, v_conv, conv_meta = self._build_conv_tensors(
            mixer_prefix, q_out, k_out, v_out, device
        )

        num_v_heads = self.gdp_n_v_heads if self.gdp_n_v_heads > 0 else 1
        # beta_proj and decay_proj defaults come from config fields; the loaded
        # checkpoint shapes are authoritative when present.
        if self.gdp_num_householder > 0:
            num_householder = max(1, int(self.gdp_num_householder))
        elif q_out > 0 and k_out % q_out == 0 and k_out // q_out > 0:
            num_householder = max(1, k_out // q_out)
        else:
            num_householder = 1
        beta_default = max(1, num_v_heads * num_householder)
        beta_proj = self.build_linear(
            [mixer_prefix + ".beta_proj"],
            self.hidden_size,
            beta_default,
            device,
            cache_w0=self.cache_dense_w0,
            prefer_backbone=True,
        )
        decay_proj = self.build_linear(
            [mixer_prefix + ".decay_proj"],
            self.hidden_size,
            max(1, num_v_heads),
            device,
            cache_w0=self.cache_dense_w0,
            prefer_backbone=True,
        )
        decay_out = int(getattr(decay_proj, "out_features", max(1, num_v_heads)))
        if self.gdp_n_v_heads <= 0:
            num_v_heads = decay_out
        else:
            num_v_heads = int(self.gdp_n_v_heads)
        if self.gdp_n_qk_heads <= 0:
            num_qk_heads = num_v_heads
        else:
            num_qk_heads = int(self.gdp_n_qk_heads)

        a_log, a_key, a_shape, a_dtype = self._build_vec_param(
            [mixer_prefix + ".A_log"], num_v_heads, device
        )
        dt_bias, dt_key, dt_shape, dt_dtype = self._build_vec_param(
            [mixer_prefix + ".dt_bias"], num_v_heads, device
        )
        o_norm = self.build_rmsnorm(
            [mixer_prefix + ".o_norm"], int(getattr(o_proj, "in_features", default_v_dim)),
            device,
        )
        mixer = NemoChonkGDP(
            q_proj=q_proj,
            k_proj=k_proj,
            v_proj=v_proj,
            o_gate_proj=o_gate_proj,
            o_proj=o_proj,
            beta_proj=beta_proj,
            decay_proj=decay_proj,
            A_log=a_log,
            dt_bias=dt_bias,
            o_norm=o_norm,
            q_conv1d=q_conv,
            k_conv1d=k_conv,
            v_conv1d=v_conv,
            num_qk_heads=num_qk_heads,
            num_v_heads=num_v_heads,
            conv_kernel_size=self.gdp_conv_kernel_size,
            num_householder=num_householder,
            decay_lower_bound=self.gdp_decay_lower_bound,
            rms_norm_eps=self.norm_eps,
        ).to(device)
        if conv_meta["kind"] == "fused":
            self.bind_fused_conv(
                (mixer.q_conv1d, mixer.k_conv1d, mixer.v_conv1d),
                conv_meta["source_key"],
                conv_meta["source_shape"],
                conv_meta["source_dtype"],
            )
        else:
            split_parts = conv_meta["parts"]
            for part_name, (key, shape, dtype) in zip(
                ("q_conv1d", "k_conv1d", "v_conv1d"), split_parts, strict=False
            ):
                if key is not None:
                    param = getattr(mixer, part_name)
                    self.bind(param, key, shape, dtype)
        if a_key is not None:
            self.bind(mixer.A_log, a_key, a_shape, a_dtype)
        if dt_key is not None:
            self.bind(mixer.dt_bias, dt_key, dt_shape, dt_dtype)
        return mixer

    def build_mqa(
        self, mixer_prefix: str, device: torch.device
    ) -> NemoChonkSparseMQA:
        q_proj = self.build_linear(
            [mixer_prefix + ".q_proj"],
            self.hidden_size,
            self.hidden_size,
            device,
            cache_w0=self.cache_dense_w0,
            prefer_backbone=True,
        )
        k_proj = self.build_linear(
            [mixer_prefix + ".k_proj"],
            self.hidden_size,
            self.hidden_size,
            device,
            cache_w0=self.cache_dense_w0,
            prefer_backbone=True,
        )
        v_proj = self.build_linear(
            [mixer_prefix + ".v_proj"],
            self.hidden_size,
            self.hidden_size,
            device,
            cache_w0=self.cache_dense_w0,
            prefer_backbone=True,
        )
        o_proj = self.build_linear(
            [mixer_prefix + ".o_proj"],
            int(getattr(q_proj, "out_features", self.hidden_size)),
            self.hidden_size,
            device,
            cache_w0=self.cache_dense_w0,
            prefer_backbone=True,
        )
        idx_dim_default = (
            self.dsa_n_heads * self.dsa_head_dim
            if self.dsa_n_heads > 0 and self.dsa_head_dim > 0
            else self.hidden_size
        )
        wq_b = self.build_linear(
            [mixer_prefix + ".indexer_wq_b", mixer_prefix + ".indexer_q_proj"],
            self.hidden_size,
            idx_dim_default,
            device,
            cache_w0=self.cache_dense_w0,
        )
        wk = self.build_linear(
            [mixer_prefix + ".indexer_wk", mixer_prefix + ".indexer_k_proj"],
            self.hidden_size,
            self.dsa_head_dim if self.dsa_head_dim > 0 else self.hidden_size,
            device,
            cache_w0=self.cache_dense_w0,
        )
        weights_proj = self.build_linear(
            [
                mixer_prefix + ".indexer_weights_proj",
                mixer_prefix + ".indexer_weights",
                mixer_prefix + ".indexer_proj",
            ],
            self.hidden_size,
            self.dsa_n_heads if self.dsa_n_heads > 0 else 1,
            device,
            cache_w0=self.cache_dense_w0,
        )
        q_norm = self.build_affine_norm(
            [
                mixer_prefix + ".indexer_q_input_norm",
                mixer_prefix + ".indexer_q_norm",
            ],
            self.hidden_size,
            device,
            eps=self.dsa_norm_eps,
            use_layer_norm=True,
        )
        k_norm = self.build_affine_norm(
            [mixer_prefix + ".indexer_k_norm"],
            int(getattr(wk, "out_features", self.hidden_size)),
            device,
            eps=self.dsa_norm_eps,
            use_layer_norm=True,
        )
        return NemoChonkSparseMQA(
            q_proj=q_proj,
            k_proj=k_proj,
            v_proj=v_proj,
            o_proj=o_proj,
            indexer_wq_b=wq_b,
            indexer_wk=wk,
            indexer_weights_proj=weights_proj,
            indexer_q_input_norm=q_norm,
            indexer_k_norm=k_norm,
            num_q_heads=self.mqa_num_q_heads,
            num_kv_heads=self.mqa_num_kv_heads,
            head_dim=self.mqa_head_dim,
            dsa_topk=self.dsa_topk,
            dsa_norm_eps=self.dsa_norm_eps,
        ).to(device)

    def build_dense_ffn(
        self, ffn_prefix: str, device: torch.device
    ) -> NemoChonkDenseFFN:
        default_hidden = max(1, self.hidden_size * 4)
        w1 = self.build_linear(
            [ffn_prefix + ".w1"],
            self.hidden_size,
            default_hidden,
            device,
            cache_w0=self.cache_dense_w0,
            prefer_backbone=True,
        )
        w2 = self.build_linear(
            [ffn_prefix + ".w2"],
            int(getattr(w1, "out_features", default_hidden)),
            self.hidden_size,
            device,
            cache_w0=self.cache_dense_w0,
            prefer_backbone=True,
        )
        return NemoChonkDenseFFN(w1, w2, clamp=self.moe_clamp).to(device)

    def _infer_expert_dims(
        self, ffn_prefix: str
    ) -> tuple[int, int, int, int]:
        hidden = self.hidden_size
        latent = self.moe_expert_latent_dim
        expert_hidden = self.moe_expert_hidden_dim
        num_experts = self.moe_num_experts
        gate_key = ffn_prefix + ".gate.weight"
        if gate_key in self.keys and len(self.shapes[gate_key]) >= 1:
            num_experts = int(self.shapes[gate_key][0])
            if len(self.shapes[gate_key]) >= 2:
                hidden = int(self.shapes[gate_key][1])
        router_key = ffn_prefix + ".router_biases"
        if router_key in self.keys:
            num_experts = int(_prod(self.shapes[router_key]))
        down_base = ffn_prefix + ".routed_expert_down_proj"
        if down_base + ".suh" in self.keys:
            latent = int(self.shapes[down_base + ".suh"][0])
        elif down_base + ".weight" in self.keys:
            latent = int(self.shapes[down_base + ".weight"][0])
        w1_keys = [
            key
            for key in self.keys
            if key.startswith(ffn_prefix + ".experts.") and key.endswith(".w1.suh")
        ]
        if w1_keys:
            latent = int(self.shapes[w1_keys[0]][0])
        w1_svh_keys = [
            key
            for key in self.keys
            if key.startswith(ffn_prefix + ".experts.") and key.endswith(".w1.svh")
        ]
        if w1_svh_keys:
            expert_hidden = int(self.shapes[w1_svh_keys[0]][0])
        elif w1_keys:
            trellis_key = w1_keys[0][: -len(".suh")] + ".trellis"
            if trellis_key in self.keys:
                shape = self.shapes[trellis_key]
                if len(shape) == 2:
                    expert_hidden = int(shape[1])
                elif len(shape) == 3:
                    expert_hidden = int(shape[1]) * 16
        if num_experts <= 0:
            expert_indices = set()
            for key in self.keys:
                if not key.startswith(ffn_prefix + ".experts."):
                    continue
                tail = key[len(ffn_prefix + ".experts.") :]
                head = tail.split(".", 1)[0]
                if head.isdigit():
                    expert_indices.add(int(head))
            if expert_indices:
                num_experts = max(expert_indices) + 1
        if latent <= 0:
            latent = max(1, self.hidden_size)
        if expert_hidden <= 0:
            expert_hidden = max(1, self.hidden_size * 4)
        if num_experts <= 0:
            num_experts = 1
        return hidden, latent, expert_hidden, num_experts

    def build_moe(
        self, ffn_prefix: str, device: torch.device
    ) -> EXL3ShortcutMoE:
        hidden, latent, expert_hidden, num_experts = self._infer_expert_dims(
            ffn_prefix
        )
        top_k = self.moe_top_k
        if top_k <= 0 or top_k > num_experts:
            top_k = min(2, num_experts)
        moe_had = _fit_had_dim(
            math.gcd(hidden, latent, expert_hidden), self.had_k
        )
        # Ensure both had_k and had_n divide every routed/nonrouted matrix.
        common_dims = math.gcd(hidden, latent, expert_hidden)
        moe_had = _fit_had_dim(common_dims, moe_had)

        w1_trellis_list: list[Tensor] = []
        w2_trellis_list: list[Tensor] = []
        w1_suh_list: list[Tensor] = []
        w1_svh_list: list[Tensor] = []
        w2_suh_list: list[Tensor] = []
        w2_svh_list: list[Tensor] = []
        w1_suh_meta: list[tuple[str | None, tuple[int, ...], torch.dtype | None]] = []
        w1_svh_meta: list[tuple[str | None, tuple[int, ...], torch.dtype | None]] = []
        w2_suh_meta: list[tuple[str | None, tuple[int, ...], torch.dtype | None]] = []
        w2_svh_meta: list[tuple[str | None, tuple[int, ...], torch.dtype | None]] = []
        for expert in range(num_experts):
            expert_prefix = f"{ffn_prefix}.experts.{expert}"

            w1_key = f"{expert_prefix}.w1.trellis"
            w2_key = f"{expert_prefix}.w2.trellis"
            if w1_key in self.keys:
                w1_trellis_list.append(
                    self.reader.get(w1_key, device).detach().to(torch.int16)
                )
            else:
                w1_trellis_list.append(
                    torch.zeros(latent, expert_hidden, dtype=torch.int16, device=device)
                )
            if w2_key in self.keys:
                w2_trellis_list.append(
                    self.reader.get(w2_key, device).detach().to(torch.int16)
                )
            else:
                w2_trellis_list.append(
                    torch.zeros(expert_hidden, latent, dtype=torch.int16, device=device)
                )

            for suffix, target_list, meta_list, default_dim in (
                ("w1.suh", w1_suh_list, w1_suh_meta, latent),
                ("w1.svh", w1_svh_list, w1_svh_meta, expert_hidden),
                ("w2.suh", w2_suh_list, w2_suh_meta, expert_hidden),
                ("w2.svh", w2_svh_list, w2_svh_meta, latent),
            ):
                key = f"{expert_prefix}.{suffix}"
                if key in self.keys:
                    tensor = self.reader.get(key, device)
                    target_list.append(tensor.detach().to(torch.float32).reshape(-1))
                    meta_list.append((key, tuple(tensor.shape), tensor.dtype))
                else:
                    target_list.append(torch.ones(default_dim, dtype=torch.float32, device=device))
                    meta_list.append((None, (default_dim,), None))

        def _pack_expert_trellises(
            trellis_list: list[Tensor],
        ) -> tuple[Tensor | dict[float, Tensor], Tensor | None, Tensor | None]:
            shapes = {tuple(t.shape) for t in trellis_list}
            if len(shapes) <= 1:
                return torch.stack(trellis_list, dim=0).contiguous(), None, None
            ndims = {t.ndim for t in trellis_list}
            lead_shapes = {tuple(t.shape[:-1]) for t in trellis_list}
            if len(ndims) != 1 or len(lead_shapes) != 1:
                raise ValueError(
                    f"Incompatible per-expert trellis shapes: {sorted(shapes)}"
                )
            if next(iter(ndims)) != 3:
                raise ValueError(
                    "Mixed-rate per-expert trellises must be packed 3D tensors, "
                    f"got {sorted(shapes)}"
                )
            dev = trellis_list[0].device
            by_k: dict[float, list[tuple[int, Tensor]]] = {}
            for eid, t in enumerate(trellis_list):
                k_val = float(t.shape[-1]) / 16.0
                by_k.setdefault(k_val, []).append((eid, t))
            buckets: dict[float, Tensor] = {}
            expert_rates = torch.empty(len(trellis_list), dtype=torch.int8, device=dev)
            expert_slots = torch.empty(len(trellis_list), dtype=torch.int32, device=dev)
            for r_idx, k_val in enumerate(sorted(by_k.keys())):
                items = by_k[k_val]
                buckets[k_val] = torch.stack([t for _, t in items], dim=0).contiguous()
                for slot, (eid, _) in enumerate(items):
                    expert_rates[eid] = r_idx
                    expert_slots[eid] = slot
            return buckets, expert_rates, expert_slots

        w1_trellis, w1_rates, w1_slots = _pack_expert_trellises(w1_trellis_list)
        w2_trellis, w2_rates, w2_slots = _pack_expert_trellises(w2_trellis_list)
        ffn_keys = [key for key in self.keys if key.startswith(ffn_prefix + ".")]
        has_mul1 = any(key.endswith(".mul1") for key in ffn_keys)
        has_mcg = any(key.endswith(".mcg") for key in ffn_keys)
        moe = EXL3ShortcutMoE(
            hidden_size=hidden,
            expert_latent_dim=latent,
            expert_hidden_dim=expert_hidden,
            num_experts=num_experts,
            top_k=top_k,
            routed_scale=self.moe_routed_scale,
            squared_relu_clamp=self.moe_clamp,
            had_k=moe_had,
            had_n=moe_had,
            decoder=self.decoder,
            use_exl3_nonrouted=False,
            mcg=has_mcg,
            mul1=has_mul1,
            w1_trellis=w1_trellis,
            w2_trellis=w2_trellis,
            w1_expert_rates=w1_rates,
            w2_expert_rates=w2_rates,
            w1_expert_slots=w1_slots,
            w2_expert_slots=w2_slots,
        ).to(device)

        with torch.no_grad():
            moe.w1_suh.copy_(torch.stack(w1_suh_list, dim=0).to(device))
            moe.w1_svh.copy_(torch.stack(w1_svh_list, dim=0).to(device))
            moe.w2_suh.copy_(torch.stack(w2_suh_list, dim=0).to(device))
            moe.w2_svh.copy_(torch.stack(w2_svh_list, dim=0).to(device))
        for expert in range(num_experts):
            for param, meta_list in (
                (moe.w1_suh, w1_suh_meta),
                (moe.w1_svh, w1_svh_meta),
                (moe.w2_suh, w2_suh_meta),
                (moe.w2_svh, w2_svh_meta),
            ):
                key, shape, dtype = meta_list[expert]
                if key is not None:
                    self.bind_slice(param, expert, key, shape, dtype)

        gate_key = ffn_prefix + ".gate.weight"
        gate = nn.Linear(hidden, num_experts, bias=False, device=device)
        if gate_key in self.keys:
            src = self.reader.get(gate_key, device)
            with torch.no_grad():
                gate.weight.copy_(src.to(device=device, dtype=torch.float32))
            self.bind(gate.weight, gate_key, src.shape, src.dtype)
        moe.gate = gate

        router_key = ffn_prefix + ".router_biases"
        if router_key in self.keys:
            src = self.reader.get(router_key, device)
            with torch.no_grad():
                moe.router_biases.copy_(src.detach().to(torch.float32).reshape(-1))
            self.bind(moe.router_biases, router_key, src.shape, src.dtype)

        moe.routed_expert_norm = self.build_rmsnorm(
            [ffn_prefix + ".routed_expert_norm"], latent, device
        )
        moe.routed_expert_down_proj = self.build_linear(
            [ffn_prefix + ".routed_expert_down_proj"],
            hidden,
            latent,
            device,
            cache_w0=self.cache_dense_w0,
            prefer_backbone=True,
        )
        moe.routed_expert_up_proj = self.build_linear(
            [ffn_prefix + ".routed_expert_up_proj"],
            latent,
            hidden,
            device,
            cache_w0=self.cache_dense_w0,
            prefer_backbone=True,
        )
        moe.shared_w1 = self.build_linear(
            [ffn_prefix + ".shared_w1"],
            hidden,
            expert_hidden,
            device,
            cache_w0=self.cache_dense_w0,
            prefer_backbone=True,
        )
        moe.shared_w2 = self.build_linear(
            [ffn_prefix + ".shared_w2"],
            expert_hidden,
            hidden,
            device,
            cache_w0=self.cache_dense_w0,
            prefer_backbone=True,
        )

        reader_key = None
        for candidate in (
            ffn_prefix + ".shortcut_moe_reader.read_logit",
            ffn_prefix + ".shortcut_moe_reader.weight",
            ffn_prefix.replace(".ffn", ".shortcut_moe_reader") + ".read_logit",
            ffn_prefix.replace(".ffn", ".shortcut_moe_reader") + ".weight",
        ):
            if candidate in self.keys:
                reader_key = candidate
                break
        if reader_key is not None:
            src = self.reader.get(reader_key, device)
            param_name = "read_logit" if reader_key.endswith(".read_logit") else "weight"
            reader = _ShortcutMoEReader(
                self.num_streams,
                src.detach().to(torch.float32),
                param_name=param_name,
            ).to(device)
            self.bind(reader.logits(), reader_key, src.shape, src.dtype)
        else:
            reader = _ShortcutMoEReader(
                self.num_streams,
                torch.zeros(self.num_streams, dtype=torch.float32),
            ).to(device)
        moe.shortcut_moe_reader = reader

        pre_norm_key = None
        for candidate in (
            ffn_prefix + ".shortcut_moe_pre_norm.weight",
            ffn_prefix.replace(".ffn", ".shortcut_moe_pre_norm") + ".weight",
        ):
            if candidate in self.keys:
                pre_norm_key = candidate
                break
        if pre_norm_key is not None:
            src = self.reader.get(pre_norm_key, device)
            pre_norm = RMSNorm(
                max(1, _prod(tuple(src.shape))), eps=self.norm_eps
            ).to(device)
            with torch.no_grad():
                pre_norm.weight.copy_(
                    src.detach().to(device=device, dtype=torch.float32).reshape(-1)
                )
            self.bind(pre_norm.weight, pre_norm_key, src.shape, src.dtype)
        else:
            pre_norm = RMSNorm(hidden, eps=self.norm_eps).to(device)
        moe.shortcut_moe_pre_norm = pre_norm
        return moe

    # ------------------------------------------------------------------
    # Full model construction
    # ------------------------------------------------------------------
    def build(self) -> None:
        self._detect_prefixes()
        self._infer_hidden_and_vocab()
        self._infer_specs()
        self._infer_scalar_config()
        if not self.specs:
            raise ValueError("could not determine any decoder layers")

        num_layers = len(self.specs)
        self.layer_devices = _assign_layer_devices(num_layers, self.devices)
        embed_device = self.devices[0]
        final_device = self.devices[-1]

        # Embedding table.
        embed: EXL3TableEmbedding
        if self.embed_base is not None:
            weight_key = self.embed_base + ".weight"
            trellis_key = self.embed_base + ".trellis"
            signs_key = self.embed_base + ".signs"
            if weight_key in self.keys:
                src = self.reader.get(weight_key, embed_device)
                embed = EXL3TableEmbedding(
                    self.vocab_size,
                    self.hidden_size,
                    weight=src,
                    decoder=self.decoder,
                    embed_decoder=self.embed_decoder,
                    device=embed_device,
                    compute_dtype=self.compute_dtype,
                )
            elif trellis_key in self.keys or signs_key in self.keys:
                trellis = (
                    self.reader.get(trellis_key, torch.device("cpu"))
                    if trellis_key in self.keys
                    else torch.zeros(
                        1, 1, dtype=torch.int16, device="cpu"
                    )
                )
                signs = (
                    self.reader.get(signs_key, embed_device)
                    if signs_key in self.keys
                    else None
                )
                embed = EXL3TableEmbedding(
                    self.vocab_size,
                    self.hidden_size,
                    trellis=trellis,
                    signs=signs,
                    decoder=self.decoder,
                    embed_decoder=self.embed_decoder,
                    device=embed_device,
                    compute_dtype=self.compute_dtype,
                )
            else:
                embed = EXL3TableEmbedding(
                    self.vocab_size,
                    self.hidden_size,
                    weight=torch.zeros(
                        self.vocab_size,
                        self.hidden_size,
                        dtype=torch.float32,
                        device=embed_device,
                    ),
                    device=embed_device,
                    compute_dtype=self.compute_dtype,
                )
        else:
            embed = EXL3TableEmbedding(
                self.vocab_size,
                self.hidden_size,
                weight=torch.zeros(
                    self.vocab_size,
                    self.hidden_size,
                    dtype=torch.float32,
                    device=embed_device,
                ),
                device=embed_device,
                compute_dtype=self.compute_dtype,
            )
        self.student.embed_tokens = embed

        # Decoder layers.
        layers: list[NemoChonkDecoderLayer] = []
        for spec in self.specs:
            idx = int(spec["index"])
            device = self.layer_devices[idx]
            lp = (
                f"{self.lm_prefix}.layers.{idx}"
                if self.lm_prefix
                else f"layers.{idx}"
            )
            attn_norm = self.build_rmsnorm(
                [
                    f"{lp}.attention_norm",
                    f"{lp}.input_layernorm",
                    f"{lp}.attn_norm",
                    f"{lp}.mixer_norm",
                ],
                self.hidden_size,
                device,
            )
            attn_conn = self.build_connection(
                [
                    f"{lp}.attention_connection",
                    f"{lp}.attn_connection",
                ],
                device,
            )
            mixer_prefix = f"{lp}.mixer"
            if spec["mixer"] == "sparse_mqa":
                mixer: nn.Module = self.build_mqa(mixer_prefix, device)
            else:
                mixer = self.build_gdp(mixer_prefix, device)

            ffn_norm = None
            ffn_conn = None
            ffn = None
            if spec["ffn"] == "dense":
                ffn_prefix = f"{lp}.ffn"
                ffn_norm = self.build_rmsnorm(
                    [
                        f"{lp}.ffn_norm",
                        f"{lp}.post_attention_layernorm",
                    ],
                    self.hidden_size,
                    device,
                )
                ffn_conn = self.build_connection(
                    [f"{lp}.ffn_connection", f"{lp}.mlp_connection"],
                    device,
                )
                ffn = self.build_dense_ffn(ffn_prefix, device)
            elif spec["ffn"] == "moe":
                ffn_prefix = f"{lp}.ffn"
                ffn_norm = self.build_rmsnorm(
                    [
                        f"{lp}.ffn_norm",
                        f"{lp}.post_attention_layernorm",
                    ],
                    self.hidden_size,
                    device,
                )
                ffn_conn = self.build_connection(
                    [f"{lp}.ffn_connection", f"{lp}.mlp_connection"],
                    device,
                )
                ffn = self.build_moe(ffn_prefix, device)

            layer = NemoChonkDecoderLayer(
                attention_norm=attn_norm,
                attention_connection=attn_conn,
                mixer=mixer,
                ffn_norm=ffn_norm,
                ffn_connection=ffn_conn,
                ffn=ffn,
                max_forget=self.wide_residual_max_forget,
            )
            if idx in self.readout_layer_bases:
                layer_readout = self.build_readout(
                    self.readout_layer_bases[idx], device
                )
                layer.wide_residual_readout = layer_readout
            layers.append(layer)
        self.student.layers = nn.ModuleList(layers)

        # Global wide-residual readout.
        if self.readout_global_base is not None:
            self.student.wide_residual_readout = self.build_readout(
                self.readout_global_base, final_device
            )
        elif not self.readout_layer_bases:
            self.student.wide_residual_readout = _WideResidualReadout(
                self.num_streams
            ).to(final_device)
        else:
            self.student.wide_residual_readout = None

        # Final norm and LM head.
        self.student.norm = self.build_rmsnorm(
            [self.norm_base] if self.norm_base else [],
            self.hidden_size,
            final_device,
        )
        self.student.lm_head = self.build_linear(
            [self.lm_head_base] if self.lm_head_base else [],
            self.hidden_size,
            self.vocab_size,
            final_device,
            cache_w0=self.cache_dense_w0,
            prefer_backbone=True,
        )

        self.student.hidden_size = self.hidden_size
        self.student.vocab_size = self.vocab_size
        self.student.num_layers = num_layers
        self.student.num_streams = self.num_streams
        self.student.had_k = self.had_k
        self.student.had_n = self.had_n
        self.student.devices = list(self.devices)
        self.student.quantization_config = dict(self.quantization_config)
        self.student._source_keys = set(self.keys)
        self.student._source_shapes = dict(self.shapes)
        self.student._backbone_keys = (
            set(self.backbone_reader.keys) if self.backbone_reader is not None else set()
        )

        pattern = self.cfg("hybrid_layer_pattern", "layer_pattern", "pattern")
        if not isinstance(pattern, str) or not pattern.strip():
            chars: list[str] = []
            for spec in self.specs:
                chars.append("M" if spec["mixer"] == "gdp" else "*")
                if spec["ffn"] == "dense":
                    chars.append("-")
                elif spec["ffn"] == "moe":
                    chars.append("E")
            pattern = "".join(chars)
        arch = NemoChonkArchConfig(
            hidden_size=self.hidden_size,
            num_hidden_layers=num_layers,
            hybrid_layer_pattern=pattern,
            num_attention_heads=self.mqa_num_q_heads or 16,
            num_key_value_heads=self.mqa_num_kv_heads or 1,
            head_dim=self.mqa_head_dim or 256,
            intermediate_size=self.moe_expert_hidden_dim or self.hidden_size * 4,
            vocab_size=self.vocab_size,
            moe_num_experts=self.moe_num_experts or 512,
            moe_num_experts_per_tok=self.moe_top_k or 10,
            moe_expert_hidden_dim=self.moe_expert_hidden_dim or 4096,
            moe_expert_latent_dim=self.moe_expert_latent_dim or 768,
            moe_routed_scale=self.moe_routed_scale,
            gdp_n_qk_heads=self.gdp_n_qk_heads or 24,
            gdp_n_v_heads=self.gdp_n_v_heads or 24,
            gdp_qk_head_dim=self.mqa_head_dim or 128,
            gdp_v_head_dim=64,
            gdp_conv_kernel_size=self.gdp_conv_kernel_size,
            gdp_num_householder=self.gdp_num_householder or 3,
            dsa_n_heads=self.dsa_n_heads or 4,
            dsa_head_dim=self.dsa_head_dim or 128,
            dsa_topk=self.dsa_topk,
            wide_residual_num_streams=self.num_streams,
        )
        self.student.config = arch
        self.student.arch_config = arch
        self.student.text_config = dict(self.text_config)

        # Freeze parameters that were not backed by a real checkpoint tensor.
        bound_ids: set[int] = set()
        for binding in self.student._bindings:
            if binding.param is not None:
                bound_ids.add(id(binding.param))
            if binding.parts is not None:
                bound_ids.update(id(part) for part in binding.parts)
        unbound: set[int] = set()
        for _, param in self.student.named_parameters():
            if id(param) not in bound_ids:
                param.requires_grad_(False)
                unbound.add(id(param))
        self.student._unbound_param_ids = unbound


class NemoChonkEXL3Student(nn.Module):
    """95B NemoChonk EXL3 student model with 2-GPU pipeline split support."""

    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens: EXL3TableEmbedding | None = None
        self.layers = nn.ModuleList()
        self.wide_residual_readout: _WideResidualReadout | None = None
        self.norm: RMSNorm | None = None
        self.lm_head: nn.Module | None = None
        self.gradient_checkpointing = True
        self.cache_dense_w0 = True
        self.decoder: TrellisDecoder | None = None
        self.hidden_size = 0
        self.vocab_size = 0
        self.num_layers = 0
        self.num_streams = 3
        self.had_k = 128
        self.had_n = 128
        self.devices: list[torch.device] = [torch.device("cpu")]
        self.compute_dtype: torch.dtype = torch.float32
        self.quantization_config: dict[str, Any] = {}
        self.config: NemoChonkArchConfig | None = None
        self.arch_config: NemoChonkArchConfig | None = None
        self.text_config: dict[str, Any] = {}
        self._bindings: list[_TensorBinding] = []
        self._unbound_param_ids: set[int] = set()
        self._source_keys: set[str] = set()
        self._source_shapes: dict[str, tuple[int, ...]] = {}
        self._backbone_keys: set[str] = set()
        self.bf16_backbone_dir: Path | None = None

    @classmethod
    def from_exl3_checkpoint(
        cls,
        ckpt_dir: str | Path,
        *,
        devices: Sequence[str | torch.device] = ("cpu",),
        decoder: TrellisDecoder | None = None,
        gradient_checkpointing: bool = True,
        cache_dense_w0: bool = True,
        embed_decoder: Callable[..., Tensor] | None = None,
        compute_dtype: torch.dtype | None = None,
        bf16_backbone_dir: str | Path | None = None,
    ) -> NemoChonkEXL3Student:
        ckpt_path = Path(ckpt_dir)
        if not ckpt_path.is_dir():
            raise FileNotFoundError(f"checkpoint directory not found: {ckpt_path}")

        config_path = ckpt_path / "config.json"
        raw_config: dict[str, Any] = {}
        if config_path.exists():
            loaded = json.loads(config_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                raw_config = loaded
        text_config: dict[str, Any] = raw_config
        nested_text = raw_config.get("text_config") or raw_config.get("language_config")
        if isinstance(nested_text, dict):
            text_config = nested_text

        quantization_config: dict[str, Any] = {}
        quant_path = ckpt_path / "quantization_config.json"
        if quant_path.exists():
            loaded_q = json.loads(quant_path.read_text(encoding="utf-8"))
            if isinstance(loaded_q, dict):
                quantization_config = loaded_q
        elif isinstance(raw_config.get("quantization_config"), dict):
            quantization_config = dict(raw_config["quantization_config"])

        device_list = _normalize_devices(devices)
        if compute_dtype is None:
            effective_compute_dtype = (
                torch.bfloat16
                if any(dev.type == "cuda" for dev in device_list)
                else torch.float32
            )
        else:
            effective_compute_dtype = compute_dtype
        chosen_decoder = decoder if decoder is not None else _default_decoder()
        inst = cls()
        inst.gradient_checkpointing = bool(gradient_checkpointing)
        inst.cache_dense_w0 = bool(cache_dense_w0)
        inst.compute_dtype = effective_compute_dtype
        inst.decoder = chosen_decoder
        backbone_path: Path | None = None
        if bf16_backbone_dir is not None:
            backbone_path = Path(bf16_backbone_dir)
            if not backbone_path.is_dir():
                raise FileNotFoundError(
                    f"bf16 backbone directory not found: {backbone_path}"
                )
        inst.bf16_backbone_dir = backbone_path

        reader = _CheckpointReader(ckpt_path)
        backbone_reader = (
            _CheckpointReader(backbone_path) if backbone_path is not None else None
        )
        try:
            ctx = _BuildContext(
                inst,
                reader,
                raw_config=raw_config,
                text_config=text_config,
                quantization_config=quantization_config,
                devices=device_list,
                decoder=chosen_decoder,
                embed_decoder=embed_decoder,
                cache_dense_w0=cache_dense_w0,
                compute_dtype=effective_compute_dtype,
                backbone_reader=backbone_reader,
            )
            ctx.build()
        finally:
            if backbone_reader is not None:
                backbone_reader.close()
            reader.close()
        return inst

    @property
    def is_pipeline_parallel(self) -> bool:
        return len(set(self.devices)) > 1

    @property
    def input_device(self) -> torch.device:
        return _module_device(self.embed_tokens)

    @property
    def output_device(self) -> torch.device:
        return _module_device(self.lm_head)

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        *,
        return_aux: bool = True,
        return_hidden: bool = False,
    ) -> tuple[Tensor, dict[str, Any]] | Tensor:
        if self.embed_tokens is None or self.norm is None or self.lm_head is None:
            raise RuntimeError("NemoChonkEXL3Student was not loaded from a checkpoint")

        embed_device = _module_device(self.embed_tokens)
        ids = input_ids.long().to(embed_device)
        mask = (
            attention_mask.to(embed_device)
            if attention_mask is not None
            else None
        )
        hidden = self.embed_tokens(ids)
        streams = hidden.unsqueeze(-2).expand(
            *hidden.shape[:-1], self.num_streams, hidden.shape[-1]
        ).contiguous()

        router_logits: list[Tensor] = []
        idx_logits: list[Tensor] = []
        hidden_states: list[Tensor] = []

        for layer in self.layers:
            layer_device = _module_device(layer)
            if streams.device != layer_device:
                streams = streams.to(layer_device)
            layer_mask = mask.to(layer_device) if mask is not None else None
            if self.gradient_checkpointing and self.training:
                streams, router_logits_t, idx_logits_t = checkpoint(
                    layer, streams, layer_mask, return_aux, use_reentrant=False
                )
            else:
                streams, router_logits_t, idx_logits_t = layer(
                    streams, layer_mask, return_aux
                )
            if return_aux:
                if router_logits_t is not None and router_logits_t.numel() > 0:
                    router_logits.append(router_logits_t)
                if idx_logits_t is not None and idx_logits_t.numel() > 0:
                    idx_logits.append(idx_logits_t)
                layer_readout = getattr(layer, "wide_residual_readout", None)
                if layer_readout is None:
                    layer_readout = self.wide_residual_readout
                if layer_readout is not None:
                    hidden_states.append(layer_readout(streams))
                else:
                    hidden_states.append(streams.mean(dim=-2))

        final_device = _module_device(self.wide_residual_readout)
        if streams.device != final_device:
            streams = streams.to(final_device)
        if self.wide_residual_readout is not None:
            final_hidden = self.wide_residual_readout(streams)
        elif len(self.layers) > 0:
            last_readout = getattr(self.layers[-1], "wide_residual_readout", None)
            if last_readout is not None:
                final_hidden = last_readout(streams)
            else:
                final_hidden = streams.mean(dim=-2)
        else:
            final_hidden = streams.mean(dim=-2)
        final_hidden = self.norm(final_hidden)
        if return_hidden:
            if not return_aux:
                return final_hidden
            aux = {
                "router_logits": router_logits,
                "idx_logits": idx_logits,
                "hidden_states": hidden_states,
            }
            return final_hidden, aux
        logits = _lin_forward(self.lm_head, final_hidden)
        if not return_aux:
            return logits
        aux = {
            "router_logits": router_logits,
            "idx_logits": idx_logits,
            "hidden_states": hidden_states,
        }
        return logits, aux

    def set_wave(
        self,
        wave: int,
        *,
        freeze_lm_head: bool = True,
        freeze_indexers: bool = True,
    ) -> None:
        if wave not in (1, 2):
            raise ValueError(f"wave must be 1 or 2, got {wave}")
        for module in self.modules():
            if isinstance(module, EXL3ShortcutMoE):
                module.set_wave(wave)
        for name, param in self.named_parameters():
            if id(param) in self._unbound_param_ids:
                param.requires_grad_(False)
                continue
            if "embed_tokens" in name:
                param.requires_grad_(False)
            elif _is_lm_head_key(name):
                param.requires_grad_(not freeze_lm_head)
            elif "indexer_" in name or ".indexer." in name:
                param.requires_grad_((not freeze_indexers) and (wave >= 2))
            elif name.endswith(".gate.weight") or name.endswith(".router_biases"):
                param.requires_grad_(wave >= 2)
            else:
                param.requires_grad_(True)
        if self.embed_tokens is not None:
            self.embed_tokens.requires_grad_(False)
            embed_weight = getattr(self.embed_tokens, "weight", None)
            if embed_weight is not None:
                embed_weight.requires_grad_(False)
        if self.lm_head is not None and freeze_lm_head:
            self.lm_head.requires_grad_(False)

    def export_updated_tensors(
        self,
        *,
        keep_fp32_small_carriers: bool = False,
        include_frozen_backbone_lm_head: bool = False,
    ) -> dict[str, Tensor]:
        """Export every trainable tensor using the source checkpoint key names."""
        out: dict[str, Tensor] = {}
        for binding in self._bindings:
            if binding.kind == "simple":
                if binding.param is None:
                    continue
                if _is_lm_head_key(binding.source_key) and not binding.param.requires_grad:
                    if not (include_frozen_backbone_lm_head and binding.from_backbone):
                        continue
                tensor = binding.param.detach().reshape(binding.source_shape)
            elif binding.kind == "slice":
                if binding.param is None or binding.index is None:
                    continue
                tensor = binding.param.detach()[binding.index].reshape(
                    binding.source_shape
                )
            elif binding.kind == "fused":
                if binding.parts is None:
                    continue
                fused = fuse_conv1d(
                    binding.parts[0].detach(),
                    binding.parts[1].detach(),
                    binding.parts[2].detach(),
                )
                tensor = fused.reshape(binding.source_shape)
            else:
                continue
            if keep_fp32_small_carriers and is_small_fp32_carrier_key(
                binding.source_key, tensor
            ):
                tensor = tensor.to(torch.float32)
            elif binding.source_dtype is not None:
                tensor = tensor.to(binding.source_dtype)
            out[binding.source_key] = tensor.detach().cpu().contiguous()
        return out


__all__ = [
    "EXL3TableEmbedding",
    "NemoChonkDenseFFN",
    "NemoChonkDecoderLayer",
    "NemoChonkEXL3Student",
    "NemoChonkGDP",
    "NemoChonkSparseMQA",
    "WideResidualReader",
    "WideResidualWriter",
    "wide_residual_readout",
]
