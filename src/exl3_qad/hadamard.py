"""Exact blockwise Walsh-Hadamard transforms matching ExLlamaV3."""

from __future__ import annotations

from functools import lru_cache
from math import sqrt

import torch
from torch import Tensor


@lru_cache(maxsize=64)
def _cached_hadamard(dim: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    """Build the normalized Sylvester Hadamard matrix for ``dim``."""
    if dim <= 0 or (dim & (dim - 1)) != 0:
        raise ValueError(f"Hadamard dimension must be a positive power of 2, got {dim}")

    h = torch.tensor([[1.0]], dtype=torch.float64, device=device)
    while h.shape[0] < dim:
        h = torch.cat(
            [
                torch.cat([h, h], dim=1),
                torch.cat([h, -h], dim=1),
            ],
            dim=0,
        )
    h = (h / sqrt(dim)).to(dtype=dtype)
    h = h.contiguous()
    # A cached tensor should not be mutable by callers in a way that corrupts
    # subsequent transforms.
    h.requires_grad_(False)
    return h


def get_hadamard_matrix(
    dim: int = 128,
    device: str | torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Return the normalized Sylvester Hadamard matrix ``H_dim / sqrt(dim)``.

    The matrix is cached per ``(dim, device, dtype)``.  ``dim`` must be a
    positive power of two.
    """
    dev = torch.device(device) if device is not None else torch.device("cpu")
    return _cached_hadamard(dim, dev, dtype)


def _validate_shape(x: Tensor, dim: int, axis: int, had_dim: int) -> None:
    if not isinstance(x, Tensor):
        raise TypeError("x must be a torch.Tensor")
    if x.ndim <= axis:
        raise ValueError(
            f"preapply_had expected tensor with at least {axis + 1} dimensions, "
            f"got shape {tuple(x.shape)}"
        )
    if had_dim <= 0 or x.shape[axis] % had_dim != 0:
        raise ValueError(
            f"dimension {axis} of shape {tuple(x.shape)} is not divisible by "
            f"had_dim={had_dim}"
        )


def preapply_had_l(x: Tensor, had_dim: int = 128) -> Tensor:
    """Apply the Hadamard matrix to dimension 0 in blocks of ``had_dim``."""
    _validate_shape(x, 0, 0, had_dim)
    orig_dtype = x.dtype
    x32 = x.to(torch.float32)
    h = get_hadamard_matrix(had_dim, device=x.device, dtype=torch.float32)

    num_blocks = x.shape[0] // had_dim
    rest = x32.shape[1:]
    flat_tail = 1
    for s in rest:
        flat_tail *= s
    blocks = x32.reshape(num_blocks, had_dim, flat_tail)
    out = torch.einsum("ij,njk->nik", h, blocks)
    return out.reshape(x.shape).to(orig_dtype)


def preapply_had_r(x: Tensor, had_dim: int = 128) -> Tensor:
    """Apply the Hadamard matrix to dimension 1 in blocks of ``had_dim``."""
    _validate_shape(x, 0, 1, had_dim)
    orig_dtype = x.dtype
    x32 = x.to(torch.float32)
    h = get_hadamard_matrix(had_dim, device=x.device, dtype=torch.float32)

    num_blocks = x.shape[1] // had_dim
    rest = x32.shape[2:]
    flat_tail = 1
    for s in rest:
        flat_tail *= s
    blocks = x32.reshape(x.shape[0], num_blocks, had_dim, flat_tail)
    out = torch.einsum("abjc,ji->abic", blocks, h)
    return out.reshape(x.shape).to(orig_dtype)


def reconstruct_w0(w_inner: Tensor, had_k: int = 128, had_n: int = 128) -> Tensor:
    """Reconstruct the frozen original-basis base matrix ``W0``.

    ``W0 = H_n^T * W_inner * H_k`` (blockwise), computed as the right Hadamard
    transform of the left Hadamard transform, matching ExLlamaV3's EXL3
    reconstruction before ``suh`` / ``svh`` scaling.
    """
    return preapply_had_r(preapply_had_l(w_inner, had_k), had_n)
