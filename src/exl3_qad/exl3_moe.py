"""EXL3 scale-only shortcut MoE with lazy active-expert trellis decoding."""

from __future__ import annotations

from collections.abc import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .exl3_linear import (
    EXL3ScaleLinear,
    MockTrellisDecoder,
    TrellisDecoder,
)
from .hadamard import get_hadamard_matrix


class RMSNorm(nn.Module):
    """Simple RMSNorm with a trainable FP32 weight."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: Tensor) -> Tensor:
        x_f = x.float()
        y = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return y.to(x.dtype) * self.weight.to(device=x.device, dtype=x.dtype)


def _random_trellis(
    decoder: TrellisDecoder,
    in_features: int,
    out_features: int,
    scale: float = 0.02,
) -> Tensor:
    w = torch.randn(in_features, out_features, dtype=torch.float32) * scale
    encode = getattr(decoder, "encode", None)
    if encode is not None:
        return encode(w)
    return torch.zeros(in_features, out_features, dtype=torch.int16)


class EXL3ShortcutMoE(nn.Module):
    """Bottlenecked shortcut MoE with EXL3 scale-only routed experts.

    Routed expert weights are stored as per-expert EXL3 trellis buffers plus
    stacked FP32 ``suh`` / ``svh`` scale parameters.  During the forward pass
    only the experts selected for the current token batch are decoded.
    """

    def __init__(
        self,
        hidden_size: int,
        expert_latent_dim: int,
        expert_hidden_dim: int,
        num_experts: int,
        top_k: int,
        routed_scale: float = 3.16,
        squared_relu_clamp: float = 16.0,
        had_k: int = 128,
        had_n: int = 128,
        decoder: TrellisDecoder | None = None,
        use_exl3_nonrouted: bool = True,
        *,
        K: float = 1.0,
        mcg: bool = False,
        mul1: bool = False,
        init_scale: float = 0.02,
        w1_trellis: Tensor | Mapping[float, Tensor] | None = None,
        w2_trellis: Tensor | Mapping[float, Tensor] | None = None,
        w1_expert_rates: Tensor | None = None,
        w2_expert_rates: Tensor | None = None,
        w1_expert_slots: Tensor | None = None,
        w2_expert_slots: Tensor | None = None,
    ) -> None:
        super().__init__()
        if top_k <= 0 or top_k > num_experts:
            raise ValueError(f"top_k must be in [1, num_experts], got {top_k}")

        self.hidden_size = hidden_size
        self.expert_latent_dim = expert_latent_dim
        self.expert_hidden_dim = expert_hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.routed_scale = float(routed_scale)
        self.squared_relu_clamp = float(squared_relu_clamp)
        self.had_k = had_k
        self.had_n = had_n
        self.decoder = decoder if decoder is not None else MockTrellisDecoder()
        self.use_exl3_nonrouted = bool(use_exl3_nonrouted)
        self.K = float(K)
        self.mcg = bool(mcg)
        self.mul1 = bool(mul1)

        self.gate = nn.Linear(hidden_size, num_experts, bias=False)
        self.router_biases = nn.Parameter(torch.zeros(num_experts, dtype=torch.float32))

        def make_proj(in_f: int, out_f: int) -> nn.Module:
            if self.use_exl3_nonrouted:
                trellis = _random_trellis(self.decoder, in_f, out_f, init_scale)
                return EXL3ScaleLinear(
                    in_f,
                    out_f,
                    trellis,
                    decoder=self.decoder,
                    had_k=had_k,
                    had_n=had_n,
                    bias=False,
                    mcg=self.mcg,
                    mul1=self.mul1,
                    K=self.K,
                )
            return nn.Linear(in_f, out_f, bias=False)

        self.routed_expert_down_proj = make_proj(hidden_size, expert_latent_dim)
        self.routed_expert_norm = RMSNorm(expert_latent_dim)
        self.routed_expert_up_proj = make_proj(expert_latent_dim, hidden_size)
        self.shared_w1 = make_proj(hidden_size, expert_hidden_dim)
        self.shared_w2 = make_proj(expert_hidden_dim, hidden_size)

        if w1_trellis is None:
            w1_list = [
                _random_trellis(self.decoder, expert_latent_dim, expert_hidden_dim, init_scale)
                for _ in range(num_experts)
            ]
            w1_trellis = torch.stack(w1_list, dim=0)
        if w2_trellis is None:
            w2_list = [
                _random_trellis(self.decoder, expert_hidden_dim, expert_latent_dim, init_scale)
                for _ in range(num_experts)
            ]
            w2_trellis = torch.stack(w2_list, dim=0)

        def _validate_uniform_trellis(
            t_raw: Tensor, in_f: int, out_f: int, name: str
        ) -> tuple[Tensor, float]:
            t = torch.as_tensor(t_raw).detach().to(torch.int16).contiguous()
            if t.ndim == 4:
                expected_tiles = (num_experts, in_f // 16, out_f // 16)
                if in_f % 16 != 0 or out_f % 16 != 0 or tuple(t.shape[:3]) != expected_tiles:
                    raise ValueError(
                        f"packed 4D {name} shape {tuple(t.shape)} does not "
                        f"match prefix {expected_tiles}"
                    )
                return t, float(t.shape[-1]) / 16.0
            if t.shape != (num_experts, in_f, out_f):
                raise ValueError(
                    f"{name} shape {tuple(t.shape)} does not match "
                    f"({num_experts}, {in_f}, {out_f})"
                )
            return t, self.K

        self._mixed_rate = any(
            isinstance(t, Mapping) for t in (w1_trellis, w2_trellis)
        )
        self._rate_keys: dict[str, tuple[float, ...]] = {}
        if not self._mixed_rate:
            assert not isinstance(w1_trellis, Mapping)
            assert not isinstance(w2_trellis, Mapping)
            w1_buf, self.w1_K = _validate_uniform_trellis(
                w1_trellis, expert_latent_dim, expert_hidden_dim, "w1_trellis"
            )
            w2_buf, self.w2_K = _validate_uniform_trellis(
                w2_trellis, expert_hidden_dim, expert_latent_dim, "w2_trellis"
            )
            self.register_buffer("w1_trellis", w1_buf, persistent=True)
            self.register_buffer("w2_trellis", w2_buf, persistent=True)
        else:
            self.register_buffer(
                "w1_trellis", torch.empty((0, 1, 1, 1), dtype=torch.int16), persistent=True
            )
            self.register_buffer(
                "w2_trellis", torch.empty((0, 1, 1, 1), dtype=torch.int16), persistent=True
            )
            for which, t_obj, e_rates, e_slots, in_f, out_f in (
                (
                    "w1",
                    w1_trellis,
                    w1_expert_rates,
                    w1_expert_slots,
                    expert_latent_dim,
                    expert_hidden_dim,
                ),
                (
                    "w2",
                    w2_trellis,
                    w2_expert_rates,
                    w2_expert_slots,
                    expert_hidden_dim,
                    expert_latent_dim,
                ),
            ):
                if isinstance(t_obj, Mapping):
                    if not t_obj:
                        raise ValueError(f"{which}_trellis mapping must be non-empty")
                    if e_rates is None or e_slots is None:
                        raise ValueError(
                            f"{which}_expert_rates and {which}_expert_slots are required "
                            f"for mixed-rate {which}_trellis"
                        )
                    buckets: dict[float, Tensor] = {}
                    for k_raw, v_raw in sorted(t_obj.items(), key=lambda kv: float(kv[0])):
                        b = torch.as_tensor(v_raw).detach().to(torch.int16).contiguous()
                        if b.ndim == 4:
                            if (
                                in_f % 16 != 0
                                or out_f % 16 != 0
                                or tuple(b.shape[1:3]) != (in_f // 16, out_f // 16)
                            ):
                                raise ValueError(
                                    f"packed 4D {which} bucket K={k_raw} shape {tuple(b.shape)} "
                                    f"does not match tiles ({in_f // 16}, {out_f // 16})"
                                )
                        elif b.ndim == 3:
                            if tuple(b.shape[1:3]) != (in_f, out_f):
                                raise ValueError(
                                    f"3D {which} bucket K={k_raw} shape {tuple(b.shape)} "
                                    f"does not match ({in_f}, {out_f})"
                                )
                        else:
                            raise ValueError(
                                f"{which} bucket K={k_raw} must be 3D or 4D, got {b.ndim}D"
                            )
                        buckets[float(k_raw)] = b
                    r_arr = torch.as_tensor(e_rates).detach().to(torch.int8).contiguous()
                    s_arr = torch.as_tensor(e_slots).detach().to(torch.int32).contiguous()
                    if r_arr.shape != (num_experts,) or s_arr.shape != (num_experts,):
                        raise ValueError(
                            f"{which}_expert_rates/{which}_expert_slots must have shape "
                            f"({num_experts},), got {tuple(r_arr.shape)} and {tuple(s_arr.shape)}"
                        )
                    bucket_sizes = [int(b.shape[0]) for b in buckets.values()]
                    for eid in range(num_experts):
                        r_i = int(r_arr[eid].item())
                        s_i = int(s_arr[eid].item())
                        if r_i < 0 or r_i >= len(bucket_sizes):
                            raise ValueError(
                                f"{which}_expert_rates[{eid}]={r_i} out of range "
                                f"[0, {len(bucket_sizes)})"
                            )
                        if s_i < 0 or s_i >= bucket_sizes[r_i]:
                            raise ValueError(
                                f"{which}_expert_slots[{eid}]={s_i} out of range "
                                f"[0, {bucket_sizes[r_i]}) for rate bucket {r_i}"
                            )
                    default_k = next(iter(buckets))
                else:
                    buf_u, default_k = _validate_uniform_trellis(
                        t_obj, in_f, out_f, f"{which}_trellis"
                    )
                    buckets = {default_k: buf_u}
                    r_arr = torch.zeros(num_experts, dtype=torch.int8, device=buf_u.device)
                    s_arr = torch.arange(num_experts, dtype=torch.int32, device=buf_u.device)

                sorted_ks = tuple(buckets.keys())
                self._rate_keys[which] = sorted_ks
                for r_idx, k_val in enumerate(sorted_ks):
                    self.register_buffer(
                        f"_{which}_bucket_{r_idx}",
                        buckets[k_val].detach().to(torch.int16).contiguous(),
                        persistent=True,
                    )
                self.register_buffer(f"_{which}_expert_rate_idx", r_arr, persistent=True)
                self.register_buffer(f"_{which}_expert_slot", s_arr, persistent=True)
                if which == "w1":
                    self.w1_K = default_k
                else:
                    self.w2_K = default_k

        self.w1_suh = nn.Parameter(
            torch.ones(num_experts, expert_latent_dim, dtype=torch.float32)
        )
        self.w1_svh = nn.Parameter(
            torch.ones(num_experts, expert_hidden_dim, dtype=torch.float32)
        )
        self.w2_suh = nn.Parameter(
            torch.ones(num_experts, expert_hidden_dim, dtype=torch.float32)
        )
        self.w2_svh = nn.Parameter(
            torch.ones(num_experts, expert_latent_dim, dtype=torch.float32)
        )

        self.last_decoded_expert_count = 0
        self._last_decoded_experts: list[int] | None = []
        self._last_unique_experts_tensor: Tensor | None = None
        self._ptr_cache: dict[tuple[str, tuple[int, ...], torch.device], Tensor] = {}

    @property
    def last_decoded_experts(self) -> list[int]:
        if self._last_decoded_experts is None and self._last_unique_experts_tensor is not None:
            self._last_decoded_experts = [
                int(e) for e in self._last_unique_experts_tensor.detach().cpu().tolist()
            ]
        return self._last_decoded_experts or []

    @last_decoded_experts.setter
    def last_decoded_experts(self, value: list[int]) -> None:
        self._last_decoded_experts = value
        self._last_unique_experts_tensor = None

    def _trellis_ptr_table(self, which: str) -> Tensor:
        if self._mixed_rate:
            r_idx_t = getattr(self, f"_{which}_expert_rate_idx")
            slot_t = getattr(self, f"_{which}_expert_slot")
            dev = r_idx_t.device
            bufs = [
                getattr(self, f"_{which}_bucket_{r_i}")
                for r_i in range(len(self._rate_keys[which]))
            ]
            key = (which, tuple(b.data_ptr() for b in bufs), dev)
            cached = self._ptr_cache.get(key)
            if cached is not None:
                return cached
            ptrs = torch.empty(self.num_experts, dtype=torch.int64, device=dev)
            for r_i, buf in enumerate(bufs):
                stride_bytes = buf.stride(0) * buf.element_size()
                m = r_idx_t == r_i
                ptrs[m] = slot_t[m].to(torch.int64) * stride_bytes + buf.data_ptr()
            self._ptr_cache[key] = ptrs
            return ptrs
        buf = self.w1_trellis if which == "w1" else self.w2_trellis
        key = (which, (buf.data_ptr(),), buf.device)
        ptrs = self._ptr_cache.get(key)
        if ptrs is None:
            stride_bytes = buf.stride(0) * buf.element_size()
            ptrs = (
                buf.data_ptr()
                + torch.arange(self.num_experts, dtype=torch.int64, device=buf.device)
                * stride_bytes
            )
            self._ptr_cache[key] = ptrs
        return ptrs

    def _decode_grouped_proj(
        self,
        which: str,
        unique_eids: Tensor,
        in_features: int,
        out_features: int,
        default_k: float,
        dtype: torch.dtype,
    ) -> Tensor:
        n_active = int(unique_eids.numel())
        ptrs = self._trellis_ptr_table(which)[unique_eids].contiguous()
        if not self._mixed_rate:
            return self.decoder.decode_batch_inner(
                ptrs, n_active, in_features, out_features, default_k, self.mcg, self.mul1
            ).to(dtype=dtype)
        r_idx_active = getattr(self, f"_{which}_expert_rate_idx")[unique_eids]
        w_out = torch.empty(
            (n_active, in_features, out_features),
            dtype=dtype,
            device=unique_eids.device,
        )
        for r_i, k_val in enumerate(self._rate_keys[which]):
            m = r_idx_active == r_i
            cnt = int(m.sum().item())
            if cnt == 0:
                continue
            w_sub = self.decoder.decode_batch_inner(
                ptrs[m].contiguous(), cnt, in_features, out_features, k_val, self.mcg, self.mul1
            ).to(dtype=dtype)
            w_out[m] = w_sub
        return w_out

    def _can_use_grouped_mm(self, x: Tensor) -> bool:
        if not (
            x.is_cuda
            and hasattr(self.decoder, "decode_batch_inner")
            and hasattr(F, "grouped_mm")
            and x.dtype in (torch.bfloat16, torch.float16)
        ):
            return False
        if not self._mixed_rate:
            return (
                self.w1_trellis.is_cuda
                and self.w2_trellis.is_cuda
                and self.w1_trellis.ndim == 4
                and self.w2_trellis.ndim == 4
            )
        for which in ("w1", "w2"):
            for r_i in range(len(self._rate_keys[which])):
                buf = getattr(self, f"_{which}_bucket_{r_i}")
                if not buf.is_cuda or buf.ndim != 4:
                    return False
        return True

    def _forward_routed_grouped(
        self,
        sorted_x: Tensor,
        sorted_eids: Tensor,
        sorted_tok_idx: Tensor,
        sorted_weights: Tensor,
        unique_experts: Tensor,
        counts: Tensor,
        num_tokens: int,
        out_dtype: torch.dtype,
        chunk_experts: int = 256,
    ) -> Tensor:
        device = sorted_x.device
        n_active = int(unique_experts.numel())

        if n_active <= chunk_experts:
            chunk_offs = counts.cumsum(0).to(torch.int32)
            w1_inner = self._decode_grouped_proj(
                "w1",
                unique_experts,
                self.expert_latent_dim,
                self.expert_hidden_dim,
                self.w1_K,
                out_dtype,
            )
            x_scaled = sorted_x * self.w1_suh[sorted_eids].to(dtype=out_dtype)
            x_h = self._had_right_fast(x_scaled, self.had_k)
            z1_h = F.grouped_mm(x_h, w1_inner, offs=chunk_offs)
            del w1_inner
            z1 = self._had_right_fast(z1_h, self.had_n)
            h = self._clamped_sq_relu(z1 * self.w1_svh[sorted_eids].to(dtype=out_dtype))

            w2_inner = self._decode_grouped_proj(
                "w2",
                unique_experts,
                self.expert_hidden_dim,
                self.expert_latent_dim,
                self.w2_K,
                out_dtype,
            )
            h_scaled = h * self.w2_suh[sorted_eids].to(dtype=out_dtype)
            h_h = self._had_right_fast(h_scaled, self.had_k)
            z2_h = F.grouped_mm(h_h, w2_inner, offs=chunk_offs)
            del w2_inner
            z2 = self._had_right_fast(z2_h, self.had_n)
            out_e = z2 * self.w2_svh[sorted_eids].to(dtype=out_dtype)
            z_out = torch.zeros(
                (num_tokens, self.expert_latent_dim),
                dtype=torch.float32,
                device=device,
            )
            return z_out.index_add(
                0,
                sorted_tok_idx,
                out_e.float() * sorted_weights.to(dtype=torch.float32).unsqueeze(-1),
            )

        count_list = counts.detach().cpu().tolist()

        z_out = torch.zeros(
            (num_tokens, self.expert_latent_dim),
            dtype=torch.float32,
            device=device,
        )

        tok_offset = 0
        for e_start in range(0, n_active, chunk_experts):
            e_end = min(e_start + chunk_experts, n_active)
            c_toks = sum(count_list[e_start:e_end])
            if c_toks == 0:
                continue

            chunk_eids = unique_experts[e_start:e_end]
            chunk_counts = counts[e_start:e_end]
            chunk_offs = chunk_counts.cumsum(0).to(torch.int32)

            tok_end = tok_offset + c_toks
            tok_x = sorted_x[tok_offset:tok_end]
            tok_eids = sorted_eids[tok_offset:tok_end]
            tok_idx = sorted_tok_idx[tok_offset:tok_end]
            w_e = sorted_weights[tok_offset:tok_end].to(dtype=torch.float32)
            tok_offset = tok_end

            # W1: batch-reconstruct chunk_eids -> grouped_mm
            w1_inner = self._decode_grouped_proj(
                "w1",
                chunk_eids,
                self.expert_latent_dim,
                self.expert_hidden_dim,
                self.w1_K,
                out_dtype,
            )
            x_scaled = tok_x * self.w1_suh[tok_eids].to(dtype=out_dtype)
            x_h = self._had_right_fast(x_scaled, self.had_k)
            z1_h = F.grouped_mm(x_h, w1_inner, offs=chunk_offs)
            del w1_inner
            z1 = self._had_right_fast(z1_h, self.had_n)
            h = self._clamped_sq_relu(z1 * self.w1_svh[tok_eids].to(dtype=out_dtype))

            # W2: batch-reconstruct chunk_eids -> grouped_mm
            w2_inner = self._decode_grouped_proj(
                "w2",
                chunk_eids,
                self.expert_hidden_dim,
                self.expert_latent_dim,
                self.w2_K,
                out_dtype,
            )
            h_scaled = h * self.w2_suh[tok_eids].to(dtype=out_dtype)
            h_h = self._had_right_fast(h_scaled, self.had_k)
            z2_h = F.grouped_mm(h_h, w2_inner, offs=chunk_offs)
            del w2_inner
            z2 = self._had_right_fast(z2_h, self.had_n)
            out_e = z2 * self.w2_svh[tok_eids].to(dtype=out_dtype)

            z_out = z_out.index_add(0, tok_idx, out_e.float() * w_e.unsqueeze(-1))

        return z_out

    def _clamped_sq_relu(self, x: Tensor) -> Tensor:
        c = self.squared_relu_clamp * torch.tanh(x.float() / self.squared_relu_clamp)
        return F.relu(c).pow(2).to(x.dtype)

    def _decode_single_expert(
        self,
        which: str,
        eid: int,
        in_features: int,
        out_features: int,
        dtype: torch.dtype,
        device: torch.device | None = None,
    ) -> Tensor:
        if self._mixed_rate:
            r_idx = int(getattr(self, f"_{which}_expert_rate_idx")[eid].item())
            slot = int(getattr(self, f"_{which}_expert_slot")[eid].item())
            trellis = getattr(self, f"_{which}_bucket_{r_idx}")[slot]
            k_val = self._rate_keys[which][r_idx]
        else:
            trellis = (self.w1_trellis if which == "w1" else self.w2_trellis)[eid]
            k_val = self.w1_K if which == "w1" else self.w2_K
        if device is not None and trellis.device != device:
            trellis = trellis.to(device=device)
        return (
            self.decoder.decode_inner(
                trellis, in_features, out_features, k_val, self.mcg, self.mul1
            )
            .to(dtype=dtype)
            .detach()
        )

    def _decode_expert_inner(self, eid: int, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        w1_inner = self._decode_single_expert(
            "w1", eid, self.expert_latent_dim, self.expert_hidden_dim, dtype
        )
        w2_inner = self._decode_single_expert(
            "w2", eid, self.expert_hidden_dim, self.expert_latent_dim, dtype
        )
        return w1_inner, w2_inner

    @staticmethod
    def _had_right_fast(x: Tensor, had_dim: int) -> Tensor:
        h = get_hadamard_matrix(had_dim, device=x.device, dtype=x.dtype)
        m, d = x.shape
        return (x.reshape(m, d // had_dim, had_dim) @ h).reshape(m, d)

    def _exl3_expert_matmul(
        self,
        x: Tensor,
        w_inner: Tensor,
        suh: Tensor,
        svh: Tensor,
    ) -> Tensor:
        # Exact identity (H is symmetric orthogonal):
        # (x * suh) @ (H_k @ w_inner @ H_n) * svh == (((x * suh) @ H_k) @ w_inner) @ H_n * svh
        x_h = self._had_right_fast(x * suh, self.had_k)
        z_h = x_h @ w_inner
        z = self._had_right_fast(z_h, self.had_n)
        return z * svh

    def forward(self, x_shortcut: Tensor, x_shared: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        hidden = self.hidden_size
        lead_shape = x_shortcut.shape[:-1]
        num_tokens = 1
        for s in lead_shape:
            num_tokens *= s

        logits = F.linear(x_shortcut.float(), self.gate.weight.float())
        flat_logits = logits.reshape(num_tokens, self.num_experts)

        scores = torch.sigmoid(flat_logits)
        biased = scores + self.router_biases.to(device=scores.device, dtype=scores.dtype)
        topk_idx = torch.topk(biased, k=self.top_k, dim=-1).indices
        topk_scores = scores.gather(-1, topk_idx)
        norm_weights = topk_scores / topk_scores.sum(dim=-1, keepdim=True).clamp_min(1e-20)

        # Straight-through term for the trainable router bias: forward routing
        # weights stay the exact score-normalized weights, while allowing a
        # gradient signal to reach ``router_biases`` through the discrete
        # top-k choice.
        selected_bias = self.router_biases.to(
            device=norm_weights.device, dtype=norm_weights.dtype
        )[topk_idx]
        ste_factor = 1.0 + (selected_bias - selected_bias.detach())
        weights = norm_weights * ste_factor * self.routed_scale

        # Group token/slot assignments by expert with a single sort (zero per-expert syncs).
        flat_eids = topk_idx.reshape(-1)
        order = torch.argsort(flat_eids, stable=False)
        sorted_eids = flat_eids[order]
        unique_experts, counts = torch.unique_consecutive(sorted_eids, return_counts=True)
        self.last_decoded_expert_count = int(unique_experts.numel())
        self._last_decoded_experts = None
        self._last_unique_experts_tensor = unique_experts.detach()

        z_in = self.routed_expert_down_proj(x_shortcut)
        z_in_flat = z_in.reshape(num_tokens, self.expert_latent_dim)
        out_dtype = x_shortcut.dtype

        tok_order = torch.div(order, self.top_k, rounding_mode="floor")
        flat_weights = weights.reshape(-1)
        sorted_tok_idx = tok_order
        sorted_weights = flat_weights[order]
        sorted_x = z_in_flat[sorted_tok_idx]

        if self._can_use_grouped_mm(sorted_x):
            z_out = self._forward_routed_grouped(
                sorted_x,
                sorted_eids,
                sorted_tok_idx,
                sorted_weights,
                unique_experts,
                counts,
                num_tokens,
                out_dtype,
            )
        else:
            unique_list = [int(e) for e in unique_experts.detach().cpu().tolist()]
            count_list = [int(c) for c in counts.detach().cpu().tolist()]
            self._last_decoded_experts = unique_list
            z_out = torch.zeros(
                (num_tokens, self.expert_latent_dim),
                dtype=torch.float32,
                device=z_in_flat.device,
            )

            offset = 0
            for eid, cnt in zip(unique_list, count_list, strict=True):
                end = offset + cnt
                tok_x = sorted_x[offset:end]
                tok_idx = sorted_tok_idx[offset:end]
                w_e = sorted_weights[offset:end].to(
                    device=tok_x.device, dtype=torch.float32
                )
                offset = end

                w1_inner = self._decode_single_expert(
                    "w1",
                    eid,
                    self.expert_latent_dim,
                    self.expert_hidden_dim,
                    out_dtype,
                    device=tok_x.device,
                )
                w2_inner = self._decode_single_expert(
                    "w2",
                    eid,
                    self.expert_hidden_dim,
                    self.expert_latent_dim,
                    out_dtype,
                    device=tok_x.device,
                )
                w1_suh = self.w1_suh[eid].to(device=tok_x.device, dtype=tok_x.dtype)
                w1_svh = self.w1_svh[eid].to(device=tok_x.device, dtype=tok_x.dtype)
                h = self._exl3_expert_matmul(tok_x, w1_inner, w1_suh, w1_svh)
                h = self._clamped_sq_relu(h)
                w2_suh = self.w2_suh[eid].to(device=h.device, dtype=h.dtype)
                w2_svh = self.w2_svh[eid].to(device=h.device, dtype=h.dtype)
                out_e = self._exl3_expert_matmul(h, w2_inner, w2_suh, w2_svh)
                z_out = z_out.index_add(0, tok_idx, out_e.float() * w_e.unsqueeze(-1))

        z_out = self.routed_expert_norm(z_out.to(out_dtype))
        u_routed = self.routed_expert_up_proj(z_out).reshape(*lead_shape, hidden)

        u_shared = self.shared_w2(self._clamped_sq_relu(self.shared_w1(x_shared)))
        return u_routed + u_shared, {"router_logits": logits}

    def set_wave(self, wave: int) -> None:
        if wave not in (1, 2):
            raise ValueError(f"wave must be 1 or 2, got {wave}")
        for p in self.parameters():
            p.requires_grad_(True)
        if wave == 1:
            self.gate.weight.requires_grad_(False)
            self.router_biases.requires_grad_(False)

    def export_tensors(self, prefix: str) -> dict[str, Tensor]:
        out: dict[str, Tensor] = {
            f"{prefix}.gate.weight": self.gate.weight.detach().cpu(),
            f"{prefix}.router_biases": self.router_biases.detach().cpu(),
            f"{prefix}.routed_expert_norm.weight": self.routed_expert_norm.weight.detach().cpu(),
        }
        for e in range(self.num_experts):
            out[f"{prefix}.experts.{e}.w1.suh"] = self.w1_suh[e].detach().to(torch.float16).cpu()
            out[f"{prefix}.experts.{e}.w1.svh"] = self.w1_svh[e].detach().to(torch.float16).cpu()
            out[f"{prefix}.experts.{e}.w2.suh"] = self.w2_suh[e].detach().to(torch.float16).cpu()
            out[f"{prefix}.experts.{e}.w2.svh"] = self.w2_svh[e].detach().to(torch.float16).cpu()

        for name in (
            "routed_expert_down_proj",
            "routed_expert_up_proj",
            "shared_w1",
            "shared_w2",
        ):
            mod = getattr(self, name)
            sub_prefix = f"{prefix}.{name}"
            if isinstance(mod, EXL3ScaleLinear):
                out.update(mod.export_tensors(sub_prefix))
            elif isinstance(mod, nn.Linear):
                out[f"{sub_prefix}.weight"] = mod.weight.detach().cpu()
                if mod.bias is not None:
                    out[f"{sub_prefix}.bias"] = mod.bias.detach().cpu()
            else:
                raise TypeError(f"Unsupported non-routed module {type(mod)!r}")
        return out
