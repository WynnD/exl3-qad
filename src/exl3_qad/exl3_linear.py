"""Differentiable EXL3 scale-only linear layer with frozen trellis codes."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import torch
import torch.nn as nn
from torch import Tensor

from .hadamard import reconstruct_w0


@runtime_checkable
class TrellisDecoder(Protocol):
    """Decodes an EXL3 trellis into the inner (pre-Hadamard) matrix."""

    def decode_inner(
        self,
        trellis: Tensor,
        in_features: int,
        out_features: int,
        K: float,
        mcg: bool,
        mul1: bool,
    ) -> Tensor: ...


class MockTrellisDecoder:
    """Deterministic CPU-friendly decoder for tests.

    The mock stores an exact ``float16`` inner matrix in an ``int16`` trellis
    by reinterpreting the bit patterns.  This keeps trellis buffers in the
    standard EXL3 ``int16`` dtype while tests can control ``W_inner`` exactly.
    """

    def __init__(self, out_dtype: torch.dtype = torch.float16) -> None:
        self.out_dtype = out_dtype

    @staticmethod
    def encode(w_inner: Tensor) -> Tensor:
        """Encode a float matrix as an int16 trellis buffer."""
        w16 = w_inner.detach().to(torch.float16).cpu().contiguous()
        return w16.reshape(-1).view(torch.int16).reshape(w16.shape)

    def decode_inner(
        self,
        trellis: Tensor,
        in_features: int,
        out_features: int,
        K: float = 1.0,
        mcg: bool = False,
        mul1: bool = False,
    ) -> Tensor:
        t = torch.as_tensor(trellis)
        if t.numel() != in_features * out_features:
            raise ValueError(
                f"MockTrellisDecoder expected {in_features * out_features} values "
                f"for shape ({in_features}, {out_features}), got {t.numel()}"
            )
        if t.is_floating_point():
            w = t.to(self.out_dtype).reshape(in_features, out_features)
            return torch.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
        t = t.detach().to(torch.int16).contiguous()
        w = t.reshape(-1).view(torch.float16).reshape(in_features, out_features)
        # Protect arbitrary int16 buffers from bit patterns that look like NaN/Inf.
        w = torch.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
        return w.to(self.out_dtype)


class ExLlamaV3TrellisDecoder:
    """Decoder backed by the compiled ExLlamaV3 extension.

    ``exllamav3`` is an optional runtime dependency and is imported lazily so
    the package and its CPU test-suite work without it installed.
    """

    def decode_inner(
        self,
        trellis: Tensor,
        in_features: int,
        out_features: int,
        K: float,
        mcg: bool,
        mul1: bool,
    ) -> Tensor:
        try:
            from exllamav3.ext import exllamav3_ext as ext
        except ImportError:
            try:
                import exllamav3_ext as ext  # type: ignore[no-redef]
            except ImportError as exc:
                raise ImportError(
                    "ExLlamaV3TrellisDecoder requires the optional 'exllamav3' "
                    "package with its compiled extension. Install it with "
                    "'pip install exllamav3' (or use MockTrellisDecoder on CPU)."
                ) from exc

        w = torch.empty(
            (in_features, out_features),
            dtype=torch.float16,
            device=trellis.device,
        )
        k_val: int | float = int(K) if float(K).is_integer() else float(K)
        result = ext.reconstruct(w, trellis, k_val, mcg, mul1)
        return result if result is not None else w

    def decode_batch_inner(
        self,
        trellis_ptrs: Tensor,
        count: int,
        in_features: int,
        out_features: int,
        K: float,
        mcg: bool,
        mul1: bool,
        out_buf: Tensor | None = None,
    ) -> Tensor:
        """Batch-reconstruct ``count`` packed trellises in a single CUDA launch."""
        try:
            from exllamav3.ext import exllamav3_ext as ext
        except ImportError:
            try:
                import exllamav3_ext as ext  # type: ignore[no-redef]
            except ImportError as exc:
                raise ImportError(
                    "ExLlamaV3TrellisDecoder requires the optional 'exllamav3' package"
                ) from exc

        if out_buf is not None and out_buf.shape == (count, in_features, out_features):
            w = out_buf
        else:
            w = torch.empty(
                (count, in_features, out_features),
                dtype=torch.float16,
                device=trellis_ptrs.device,
            )
        k_val: int | float = int(K) if float(K).is_integer() else float(K)
        ext.reconstruct_batch(w, trellis_ptrs, k_val, mcg, mul1)
        return w


class _EXL3ScaleMatmulFn(torch.autograd.Function):
    """Matmul with trainable ``suh`` / ``svh`` scales around a frozen ``w0``."""

    @staticmethod
    def forward(ctx, x, w0, suh, svh, bias):
        orig_shape = x.shape
        dt = x.dtype
        x_2d = x.reshape(-1, x.shape[-1])
        suh_dt = suh.detach().to(device=x.device, dtype=dt)
        svh_dt = svh.detach().to(device=x.device, dtype=dt)
        bias_dt = (
            bias.detach().to(device=x.device, dtype=dt) if bias is not None else None
        )
        x_scaled = x_2d * suh_dt
        z = x_scaled @ w0
        y = z * svh_dt
        if bias_dt is not None:
            y = y + bias_dt
        ctx.save_for_backward(x_2d, w0, suh_dt, svh_dt, z)
        ctx.orig_shape = orig_shape
        ctx.has_bias = bias is not None
        ctx.suh_dtype = suh.dtype
        ctx.svh_dtype = svh.dtype
        ctx.suh_device = suh.device
        ctx.svh_device = svh.device
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.bias_device = bias.device if bias is not None else None
        return y.reshape(orig_shape[:-1] + (w0.shape[1],))

    @staticmethod
    def backward(ctx, grad_out):
        x_2d, w0, suh_dt, svh_dt, z = ctx.saved_tensors
        grad_2d = grad_out.reshape(-1, grad_out.shape[-1])
        acc_dtype = torch.promote_types(grad_2d.dtype, torch.float32)
        grad_svh = (
            (grad_2d.to(acc_dtype) * z.to(acc_dtype))
            .sum(dim=0)
            .to(device=ctx.svh_device, dtype=ctx.svh_dtype)
        )
        g_z = grad_2d * svh_dt
        g_x_scaled = g_z @ w0.t()
        grad_suh = (
            (g_x_scaled.to(acc_dtype) * x_2d.to(acc_dtype))
            .sum(dim=0)
            .to(device=ctx.suh_device, dtype=ctx.suh_dtype)
        )
        grad_x = (g_x_scaled * suh_dt).reshape(ctx.orig_shape)
        grad_bias = (
            grad_2d.to(acc_dtype)
            .sum(dim=0)
            .to(device=ctx.bias_device, dtype=ctx.bias_dtype)
            if ctx.has_bias
            else None
        )
        return grad_x, None, grad_suh, grad_svh, grad_bias


class EXL3ScaleLinear(nn.Module):
    """Linear layer with frozen EXL3 trellis and trainable ``suh`` / ``svh``."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        trellis: Tensor | None = None,
        decoder: TrellisDecoder | None = None,
        had_k: int = 128,
        had_n: int = 128,
        cache_w0: bool = False,
        bias: bool | Tensor | None = False,
        mcg: bool = False,
        mul1: bool = False,
        K: float = 1.0,
        suh: Tensor | None = None,
        svh: Tensor | None = None,
        compute_dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.had_k = had_k
        self.had_n = had_n
        self.cache_w0 = cache_w0
        self.compute_dtype = compute_dtype
        self.decoder = decoder if decoder is not None else MockTrellisDecoder()
        self.mcg = bool(mcg)
        self.mul1 = bool(mul1)
        self.K = float(K)

        if trellis is None:
            trellis = torch.zeros(in_features, out_features, dtype=torch.int16)
        trellis = torch.as_tensor(trellis).detach().to(torch.int16).contiguous()
        if trellis.ndim == 3:
            # Real packed EXL3 trellis shape: (in_features // 16, out_features // 16, int(16 * K))
            expected_tiles = (in_features // 16, out_features // 16)
            if (
                in_features % 16 != 0
                or out_features % 16 != 0
                or tuple(trellis.shape[:2]) != expected_tiles
            ):
                raise ValueError(
                    f"packed 3D trellis shape {tuple(trellis.shape)} incompatible "
                    f"with ({in_features}, {out_features})"
                )
            self.K = float(trellis.shape[-1]) / 16.0
        elif trellis.numel() != in_features * out_features:
            raise ValueError(
                f"trellis has {trellis.numel()} elements, expected "
                f"{in_features * out_features} for ({in_features}, {out_features}) "
                f"or packed 3D shape ({in_features // 16}, {out_features // 16}, 16*K)"
            )
        self.register_buffer("trellis", trellis, persistent=True)
        if self.mcg:
            self.register_buffer(
                "mcg_marker", torch.tensor([1], dtype=torch.uint8), persistent=True
            )
        if self.mul1:
            self.register_buffer(
                "mul1_marker", torch.tensor([1], dtype=torch.uint8), persistent=True
            )

        if suh is None:
            suh_val = torch.ones(in_features, dtype=torch.float32)
        else:
            suh_val = torch.as_tensor(suh, dtype=torch.float32).detach().clone()
        if svh is None:
            svh_val = torch.ones(out_features, dtype=torch.float32)
        else:
            svh_val = torch.as_tensor(svh, dtype=torch.float32).detach().clone()
        self.suh = nn.Parameter(suh_val)
        self.svh = nn.Parameter(svh_val)

        if bias is None or bias is False:
            self.register_parameter("bias", None)
        elif isinstance(bias, Tensor):
            self.bias = nn.Parameter(bias.detach().clone().to(torch.float32))
        else:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.float32))

        self._w0_cache: Tensor | None = None
        self._w0_cache_key: tuple | None = None

    def _get_w0(self, dtype: torch.dtype, device: torch.device) -> Tensor:
        device = torch.device(device)
        bypass_cache = (
            dtype == torch.float32
            and self.compute_dtype is not None
            and self.compute_dtype != torch.float32
        )
        use_cache = self.cache_w0 and not bypass_cache
        cache_dtype = dtype
        if use_cache and self.compute_dtype is not None:
            cache_dtype = self.compute_dtype
        key = (device, cache_dtype, int(self.trellis._version), self.trellis.data_ptr())
        if use_cache and self._w0_cache is not None and self._w0_cache_key == key:
            w0 = self._w0_cache
            return w0 if w0.dtype == dtype else w0.to(dtype=dtype)

        trellis = self.trellis.to(device=device)
        w_inner = self.decoder.decode_inner(
            trellis,
            self.in_features,
            self.out_features,
            self.K,
            self.mcg,
            self.mul1,
        )
        w_inner = w_inner.to(device=device, dtype=torch.float32).detach()
        w0 = reconstruct_w0(w_inner, self.had_k, self.had_n).detach()
        w0 = w0.to(dtype=cache_dtype)
        if use_cache:
            self._w0_cache = w0
            self._w0_cache_key = key
        return w0 if w0.dtype == dtype else w0.to(dtype=dtype)

    def effective_weight(self, dtype: torch.dtype | None = None) -> Tensor:
        dt = dtype if dtype is not None else self.suh.dtype
        device = self.suh.device
        w0 = self._get_w0(dt, device)
        return (
            self.suh.to(dtype=dt).unsqueeze(1)
            * w0
            * self.svh.to(dtype=dt).unsqueeze(0)
        )

    def forward(self, x: Tensor) -> Tensor:
        dt = x.dtype
        device = x.device
        w0 = self._get_w0(dt, device)
        return _EXL3ScaleMatmulFn.apply(x, w0, self.suh, self.svh, self.bias)

    def export_tensors(self, prefix: str) -> dict[str, Tensor]:
        out = {
            f"{prefix}.suh": self.suh.detach().to(torch.float16).cpu(),
            f"{prefix}.svh": self.svh.detach().to(torch.float16).cpu(),
        }
        if self.bias is not None:
            out[f"{prefix}.bias"] = self.bias.detach().to(torch.float32).cpu()
        return out
