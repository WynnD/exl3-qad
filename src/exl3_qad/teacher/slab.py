"""Reusable 64-byte-aligned pinned host-memory slab for pure-CPU mmap->pinned prefetch."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import Tensor

DEFAULT_SLAB_BYTES: int = 6 * 1024**3  # 6 GiB
DEFAULT_ALIGNMENT_BYTES: int = 64


@dataclass(frozen=True)
class SlabAllocationStats:
    """Telemetry from one layer prefetch cycle."""

    slab_bytes_used: int
    slab_capacity_bytes: int
    slab_tensor_count: int
    fallback_tensor_count: int
    fallback_bytes: int


class PinnedSlabAllocator:
    """Reusable uint8 host slab with 64-byte alignment and automatic overflow fallback.

    Designed for layer-streaming BF16 teacher passes:
      1. Page-faults safetensors mmap pages into a pre-pinned host buffer purely on
         CPU (releasing the Python GIL with zero CUDA stream stalls).
      2. Guarantees 64-byte alignment for every tensor view so DMA engines and SIMD
         loads operate at peak bandwidth.
      3. Falls back cleanly to a standalone tensor allocation if a single oversized
         layer exceeds ``slab_bytes``.
      4. Resets cursor to ``0`` between layers once the previous layer's H2D DMA
         event has completed.
    """

    def __init__(
        self,
        slab_bytes: int = DEFAULT_SLAB_BYTES,
        *,
        alignment: int = DEFAULT_ALIGNMENT_BYTES,
        pin_memory: bool = True,
    ) -> None:
        if slab_bytes < 0:
            raise ValueError(f"slab_bytes must be non-negative, got {slab_bytes}")
        if alignment <= 0 or (alignment & (alignment - 1)) != 0:
            raise ValueError(f"alignment must be a positive power of two, got {alignment}")
        self.slab_bytes = int(slab_bytes)
        self.alignment = int(alignment)
        self._pin = bool(pin_memory and torch.cuda.is_available())
        self._slab: Tensor = (
            torch.empty(self.slab_bytes, dtype=torch.uint8, pin_memory=self._pin)
            if self.slab_bytes > 0
            else torch.empty(0, dtype=torch.uint8)
        )
        self._cursor: int = 0
        self._slab_count: int = 0
        self._fallback_count: int = 0
        self._fallback_bytes: int = 0

    @property
    def cursor(self) -> int:
        return self._cursor

    @property
    def pin_memory(self) -> bool:
        return self._pin

    def reset(self) -> None:
        """Reset slab cursor for the next layer (call after H2D DMA event sync)."""
        self._cursor = 0
        self._slab_count = 0
        self._fallback_count = 0
        self._fallback_bytes = 0

    def align_offset(self, offset: int) -> int:
        mask = self.alignment - 1
        return (offset + mask) & ~mask

    def allocate_and_copy(self, src: Tensor, *, dtype: torch.dtype | None = None) -> Tensor:
        """Allocate a 64-byte-aligned view in the slab (or fallback) and copy *src*."""
        tgt_dtype = src.dtype if dtype is None else dtype
        nbytes = int(src.numel() * tgt_dtype.itemsize)
        aligned = self.align_offset(self._cursor)
        if nbytes == 0:
            return torch.empty(src.shape, dtype=tgt_dtype)
        if aligned + nbytes <= self.slab_bytes:
            dst = self._slab[aligned : aligned + nbytes].view(tgt_dtype).view(src.shape)
            self._cursor = aligned + nbytes
            self._slab_count += 1
        else:
            dst = torch.empty(src.shape, dtype=tgt_dtype, pin_memory=self._pin)
            self._fallback_count += 1
            self._fallback_bytes += nbytes
        dst.copy_(src)
        return dst

    def stage_state_dict(
        self,
        sd: Mapping[str, Tensor],
        *,
        default_dtype: torch.dtype = torch.bfloat16,
        fp32_suffixes: tuple[str, ...] = ("linear_attn.A_log", "linear_attn.dt_bias"),
    ) -> tuple[dict[str, Tensor], SlabAllocationStats]:
        """Reset slab and stage an entire decoder layer state_dict on CPU."""
        self.reset()
        staged: dict[str, Tensor] = {}
        for k, v in sd.items():
            if any(k == suf or k.endswith(suf) for suf in fp32_suffixes):
                tgt_dtype = torch.float32
            else:
                tgt_dtype = default_dtype
            staged[k] = self.allocate_and_copy(v, dtype=tgt_dtype)
        stats = SlabAllocationStats(
            slab_bytes_used=self._cursor,
            slab_capacity_bytes=self.slab_bytes,
            slab_tensor_count=self._slab_count,
            fallback_tensor_count=self._fallback_count,
            fallback_bytes=self._fallback_bytes,
        )
        return staged, stats
