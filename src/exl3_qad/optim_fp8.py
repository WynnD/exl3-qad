"""Blockwise FP8 E5M2 AdamW with FP32 master weights (ported from LatticeQ / Brandon Music).

Eliminates two silent failure modes in BF16 QAD:
  1. Pure-BF16 AdamW round-to-nearest underflow: at lr=1e-6..1.5e-5, BF16 half-ULP
     (2^-8 * |w|) is 12x-780x larger than the step, freezing 93-99.8% of BF16 weights.
     Keeping FP32 ``st["master"]`` for every BF16 parameter ensures exact accumulation.
  2. Linear uint8/int8 second-moment underflow: block-scaled ``float8_e5m2`` on
     ``sqrt(v)`` preserves 4.5e15:1 dynamic range on ``v``, paired with elementwise
     update clamping ``[-3.0, 3.0]``.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


class Blockwise8BitAdamW:
    """Memory-efficient AdamW: block-scaled FP8 E5M2 moments (2 B/param) + FP32 master weights."""

    def __init__(
        self,
        param_groups: list[dict[str, Any]],
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        block_size: int = 2048,
        use_8bit_moments: bool = True,
        chunk_size: int = 64 * 1024 * 1024,
        update_clip: float = 3.0,
    ) -> None:
        self.param_groups: list[dict[str, Any]] = []
        for g in param_groups:
            lr = float(g.get("lr", 1e-5))
            self.param_groups.append(
                {
                    "params": list(g["params"]),
                    "lr": lr,
                    "base_lr": float(g.get("base_lr", lr)),
                    "weight_decay": float(g.get("weight_decay", weight_decay)),
                    "eps": float(g.get("eps", eps)),
                    "role": str(g.get("role", g.get("name", "default"))),
                    "stochastic_rounding_bf16": bool(g.get("stochastic_rounding_bf16", False)),
                    "sparse_row_mask": bool(g.get("sparse_row_mask", False)),
                }
            )
        self.betas = betas
        self.eps = eps
        self.block_size = int(block_size)
        self.use_8bit_moments = bool(use_8bit_moments)
        self.chunk_blocks = max(1, int(chunk_size) // self.block_size)
        self.update_clip = float(update_clip)
        self.state: dict[int, dict[str, Any]] = {}
        self._step = 0

    def zero_grad(self, set_to_none: bool = True) -> None:
        for g in self.param_groups:
            for p in g["params"]:
                if set_to_none:
                    p.grad = None
                elif p.grad is not None:
                    p.grad.zero_()

    @staticmethod
    def _quant_fp8_e5m2(x: torch.Tensor, block_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        n = x.numel()
        pad = (block_size - (n % block_size)) % block_size
        xf = x.reshape(-1)
        if pad:
            xf = F.pad(xf, (0, pad))
        xb = xf.view(-1, block_size)
        sc = (xb.abs().amax(dim=-1, keepdim=True) / 16384.0).clamp(min=1e-30)
        q = (xb / sc).clamp(-57344.0, 57344.0).to(torch.float8_e5m2)
        return q, sc.squeeze(-1).contiguous()

    @staticmethod
    def _dequant_fp8_e5m2(q: torch.Tensor, sc: torch.Tensor, orig_numel: int) -> torch.Tensor:
        return (q.float() * sc.unsqueeze(-1)).reshape(-1)[:orig_numel]

    @staticmethod
    def _fp32_to_bf16_sr(x: torch.Tensor) -> torch.Tensor:
        bits = x.view(torch.int32)
        rand = torch.randint(0, 65536, x.shape, device=x.device, dtype=torch.int32)
        rounded = (bits + rand) & (~0xFFFF)
        return rounded.view(torch.float32).to(torch.bfloat16)

    @torch.no_grad()
    def step(self) -> None:
        self._step += 1
        b1, b2 = self.betas
        bs = self.block_size
        cb = self.chunk_blocks
        clip = self.update_clip

        for g in self.param_groups:
            lr = float(g["lr"])
            if lr == 0.0:
                continue
            wd = float(g["weight_decay"])
            g_eps = float(g.get("eps", self.eps))
            sr_bf16 = bool(g.get("stochastic_rounding_bf16", False))
            sparse_rows = bool(g.get("sparse_row_mask", False))

            for p in g["params"]:
                if p.grad is None:
                    continue
                pid = id(p)
                st = self.state.get(pid)
                n = p.numel()

                if sparse_rows and p.ndim == 2:
                    g_2d = p.grad.detach()
                    active_mask = g_2d.abs().amax(dim=-1) > 0
                    active_idx = active_mask.nonzero(as_tuple=False).squeeze(-1)
                    if active_idx.numel() == 0:
                        continue
                    if st is None:
                        st = {
                            "step_row": torch.zeros(
                                (p.shape[0],), dtype=torch.int32, device=p.device
                            ),
                            "m": torch.zeros(p.shape, dtype=torch.float32, device=p.device),
                            "v": torch.zeros(p.shape, dtype=torch.float32, device=p.device),
                        }
                        if p.dtype in (torch.bfloat16, torch.float16) and not sr_bf16:
                            st["master"] = (
                                p.data.detach().to(torch.float32).contiguous().clone()
                            )
                        self.state[pid] = st
                    st["step_row"][active_idx] += 1
                    row_steps = st["step_row"][active_idx].to(torch.float32)
                    bc1 = (1.0 - (b1**row_steps)).unsqueeze(-1)
                    bc2 = (1.0 - (b2**row_steps)).unsqueeze(-1)
                    gf = g_2d[active_idx].float()
                    m_sub = st["m"][active_idx].mul(b1).add_(gf, alpha=1.0 - b1)
                    v_sub = st["v"][active_idx].mul(b2).addcmul_(gf, gf, value=1.0 - b2)
                    st["m"][active_idx] = m_sub
                    st["v"][active_idx] = v_sub
                    denom = (v_sub / bc2).sqrt_().add_(g_eps)
                    upd = ((m_sub / bc1) / denom).clamp_(-clip, clip)
                    row_lr_scale = getattr(p, "_adamw_row_lr_scale", None)
                    if row_lr_scale is not None:
                        upd = upd * row_lr_scale[active_idx].to(dtype=upd.dtype)
                    if "master" in st:
                        w_sub = st["master"][active_idx]
                        if wd != 0.0:
                            w_sub = w_sub * (1.0 - lr * wd)
                        w_sub = w_sub.add(upd, alpha=-lr)
                        st["master"][active_idx] = w_sub
                        p.data[active_idx] = w_sub.to(p.dtype)
                    else:
                        w_sub = p.data[active_idx].float()
                        if wd != 0.0:
                            w_sub = w_sub * (1.0 - lr * wd)
                        w_sub = w_sub.add(upd, alpha=-lr)
                        p.data[active_idx] = w_sub.to(p.dtype)
                    continue

                use_8b = self.use_8bit_moments and n >= 4096

                if use_8b:
                    n_blocks = (n + bs - 1) // bs
                    is_new = st is None
                    if is_new:
                        st = {
                            "step": 0,
                            "m_q": torch.empty(
                                (n_blocks, bs), dtype=torch.float8_e5m2, device=p.device
                            ),
                            "m_s": torch.empty((n_blocks,), dtype=torch.float32, device=p.device),
                            "v_q": torch.empty(
                                (n_blocks, bs), dtype=torch.float8_e5m2, device=p.device
                            ),
                            "v_s": torch.empty((n_blocks,), dtype=torch.float32, device=p.device),
                        }
                        if p.dtype == torch.bfloat16 and not sr_bf16:
                            st["master"] = (
                                p.data.detach().to(torch.float32).contiguous().clone()
                            )
                        self.state[pid] = st
                    st["step"] += 1
                    p_step = int(st["step"])
                    bc1 = 1.0 - (b1**p_step)
                    bc2 = 1.0 - (b2**p_step)

                    p_flat = p.data.view(-1) if p.data.is_contiguous() else p.data.reshape(-1)
                    g_flat = p.grad.detach().reshape(-1)
                    m_flat = st["master"].view(-1) if "master" in st else None

                    for b0 in range(0, n_blocks, cb):
                        b1_idx = min(b0 + cb, n_blocks)
                        s0 = b0 * bs
                        s1 = min(b1_idx * bs, n)
                        c_len = s1 - s0
                        gf = g_flat[s0:s1].float()

                        if is_new:
                            m_c = torch.zeros((c_len,), dtype=torch.float32, device=p.device)
                            v_c = torch.zeros((c_len,), dtype=torch.float32, device=p.device)
                        else:
                            m_c = self._dequant_fp8_e5m2(
                                st["m_q"][b0:b1_idx], st["m_s"][b0:b1_idx], c_len
                            )
                            sv_c = self._dequant_fp8_e5m2(
                                st["v_q"][b0:b1_idx], st["v_s"][b0:b1_idx], c_len
                            )
                            v_c = sv_c * sv_c
                            del sv_c

                        m_c.mul_(b1).add_(gf, alpha=1.0 - b1)
                        v_c.mul_(b2).addcmul_(gf, gf, value=1.0 - b2)
                        del gf

                        mq_c, ms_c = self._quant_fp8_e5m2(m_c, bs)
                        vq_c, vs_c = self._quant_fp8_e5m2(
                            torch.sqrt(v_c.clamp(min=0.0)), bs
                        )
                        st["m_q"][b0:b1_idx].copy_(mq_c)
                        st["m_s"][b0:b1_idx].copy_(ms_c)
                        st["v_q"][b0:b1_idx].copy_(vq_c)
                        st["v_s"][b0:b1_idx].copy_(vs_c)
                        del mq_c, ms_c, vq_c, vs_c

                        v_c.div_(bc2).sqrt_().add_(g_eps)
                        m_c.div_(bc1).div_(v_c).clamp_(-clip, clip)
                        del v_c

                        if m_flat is not None:
                            w_c = m_flat[s0:s1]
                            if wd != 0.0:
                                w_c.mul_(1.0 - lr * wd)
                            w_c.add_(m_c, alpha=-lr)
                            p_flat[s0:s1].copy_(w_c.to(p.dtype))
                        elif p.dtype == torch.bfloat16 and sr_bf16:
                            w_c = p_flat[s0:s1].float()
                            if wd != 0.0:
                                w_c.mul_(1.0 - lr * wd)
                            w_c.add_(m_c, alpha=-lr)
                            p_flat[s0:s1].copy_(self._fp32_to_bf16_sr(w_c))
                            del w_c
                        else:
                            if wd != 0.0:
                                p_flat[s0:s1].mul_(1.0 - lr * wd)
                            p_flat[s0:s1].add_(m_c.to(p.dtype), alpha=-lr)
                        del m_c
                    if not p.data.is_contiguous():
                        p.data.copy_(p_flat.view_as(p.data))
                else:
                    grad = p.grad.detach().float()
                    if st is None:
                        st = {
                            "step": 0,
                            "m": torch.zeros_like(grad),
                            "v": torch.zeros_like(grad),
                        }
                        if p.dtype == torch.bfloat16 and not sr_bf16:
                            st["master"] = (
                                p.data.detach().to(torch.float32).contiguous().clone()
                            )
                        self.state[pid] = st
                    st["step"] += 1
                    p_step = int(st["step"])
                    bc1 = 1.0 - (b1**p_step)
                    bc2 = 1.0 - (b2**p_step)
                    m = st["m"]
                    v = st["v"]
                    m.mul_(b1).add_(grad, alpha=1.0 - b1)
                    v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
                    denom = (v / bc2).sqrt().add_(g_eps)
                    upd = ((m / bc1) / denom).clamp_(-clip, clip)

                    if "master" in st:
                        w = st["master"]
                        if wd != 0.0:
                            w.mul_(1.0 - lr * wd)
                        w.add_(upd, alpha=-lr)
                        p.data.copy_(w.to(p.dtype))
                    elif p.dtype == torch.bfloat16 and sr_bf16:
                        w = p.data.float()
                        if wd != 0.0:
                            w.mul_(1.0 - lr * wd)
                        w.add_(upd, alpha=-lr)
                        p.data.copy_(self._fp32_to_bf16_sr(w))
                    else:
                        if wd != 0.0:
                            p.data.mul_(1.0 - lr * wd)
                        p.data.add_(upd.to(p.dtype), alpha=-lr)
