"""FP32 master-weight optimizers preventing BF16/FP16 sub-ULP underflow."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from copy import deepcopy
from itertools import chain
from typing import Any

import torch
from torch import Tensor

_FP8_E5M2_MAX = 57344.0
# Power-of-two target scale below _FP8_E5M2_MAX avoids rounding overflow to inf.
_FP8_E5M2_SCALE_TARGET = 16384.0
_INT8_MAX = 127.0
_VALID_8BIT_DTYPES: tuple[torch.dtype, ...] = (
    (torch.float8_e5m2, torch.int8) if hasattr(torch, "float8_e5m2") else (torch.int8,)
)

_FP8_SUPPORT_CACHE: dict[torch.device, bool] = {}


def _supports_fp8_e5m2(device: torch.device) -> bool:
    if not hasattr(torch, "float8_e5m2"):
        return False
    cached = _FP8_SUPPORT_CACHE.get(device)
    if cached is not None:
        return cached
    supported = False
    try:
        probe = torch.zeros(1, dtype=torch.float32, device=device)
        _ = probe.to(torch.float8_e5m2).to(torch.float32)
        supported = True
    except Exception:
        supported = False
    _FP8_SUPPORT_CACHE[device] = supported
    return supported


def _quantize_blockwise_8bit(
    value: Tensor,
    *,
    block_size: int,
    q_dtype: torch.dtype,
    non_negative: bool = False,
) -> tuple[Tensor, Tensor]:
    """Quantize a tensor into ``[num_blocks, block_size]`` 8-bit blocks + FP32 scales."""
    flat = value.reshape(-1)
    numel = int(flat.numel())
    num_blocks = (numel + block_size - 1) // block_size
    padded_len = num_blocks * block_size
    if padded_len != numel:
        pad = torch.zeros(padded_len - numel, dtype=torch.float32, device=flat.device)
        flat = torch.cat([flat, pad], dim=0)
    blocks = flat.view(num_blocks, block_size)
    absmax = blocks.abs().amax(dim=-1, keepdim=True)
    if q_dtype == torch.float8_e5m2:
        raw_scale = absmax / _FP8_E5M2_SCALE_TARGET
        valid = raw_scale > 0.0
        scale = torch.where(valid, raw_scale, torch.ones_like(raw_scale))
        scaled = torch.where(valid, blocks / scale, torch.zeros_like(blocks))
        low = 0.0 if non_negative else -_FP8_E5M2_MAX
        quant = scaled.clamp(low, _FP8_E5M2_MAX).to(torch.float8_e5m2)
    else:
        raw_scale = absmax / _INT8_MAX
        valid = raw_scale > 0.0
        scale = torch.where(valid, raw_scale, torch.ones_like(raw_scale))
        scaled = torch.where(valid, blocks / scale, torch.zeros_like(blocks))
        low = 0.0 if non_negative else -_INT8_MAX
        quant = scaled.round().clamp(low, _INT8_MAX).to(torch.int8)
    return quant, scale.to(torch.float32)


def _dequantize_blockwise_8bit(
    quant: Tensor,
    scale: Tensor,
    shape: torch.Size,
    numel: int,
) -> Tensor:
    """Restore an FP32 tensor from blockwise-scaled 8-bit storage."""
    return (quant.to(torch.float32) * scale).reshape(-1)[:numel].reshape(shape)


def _validate_adamw_args(
    lr: float,
    betas: tuple[float, float],
    eps: float,
    weight_decay: float,
    update_clamp: float | None,
) -> None:
    if lr < 0.0:
        raise ValueError(f"Invalid learning rate: {lr}")
    if eps < 0.0:
        raise ValueError(f"Invalid epsilon value: {eps}")
    if not 0.0 <= betas[0] < 1.0:
        raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
    if not 0.0 <= betas[1] < 1.0:
        raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
    if weight_decay < 0.0:
        raise ValueError(f"Invalid weight_decay value: {weight_decay}")
    if update_clamp is not None and update_clamp <= 0.0:
        raise ValueError(f"Invalid update_clamp value: {update_clamp}")


def _load_state_dict_preserving_dtypes(
    optimizer: torch.optim.Optimizer,
    state_dict: dict[str, Any],
    *,
    fp32_keys: frozenset[str],
    quant_8bit_keys: frozenset[str] = frozenset(),
    int32_keys: frozenset[str] = frozenset(("step_row",)),
) -> None:
    """Load optimizer state without casting master/quantized entries to ``param.dtype``.

    ``torch.optim.Optimizer.load_state_dict`` calls ``_process_value_according_to_param_policy``
    statically and casts all non-``step`` tensor state entries to ``param.dtype``, corrupting
    FP32 master weights, FP32 block scales, and 8-bit quantized moments on BF16/FP16 params.
    """
    state_dict = state_dict.copy()
    for pre_hook in optimizer._optimizer_load_state_dict_pre_hooks.values():
        hook_result = pre_hook(optimizer, state_dict)
        if hook_result is not None:
            state_dict = hook_result

    groups = optimizer.param_groups
    saved_groups = deepcopy(state_dict["param_groups"])
    if len(groups) != len(saved_groups):
        raise ValueError("loaded state dict has a different number of parameter groups")
    param_lens = (len(g["params"]) for g in groups)
    saved_lens = (len(g["params"]) for g in saved_groups)
    if any(p_len != s_len for p_len, s_len in zip(param_lens, saved_lens, strict=True)):
        raise ValueError(
            "loaded state dict contains a parameter group "
            "that doesn't match the size of optimizer's group"
        )

    id_map = dict(
        zip(
            chain.from_iterable(g["params"] for g in saved_groups),
            chain.from_iterable(g["params"] for g in groups),
            strict=True,
        )
    )

    state: dict[Any, Any] = {}
    for k, v in state_dict["state"].items():
        if k not in id_map:
            state[k] = deepcopy(v)
            continue
        param = id_map[k]
        if not isinstance(v, dict):
            state[param] = deepcopy(v)
            continue
        is_sparse_row = "step_row" in v
        restored: dict[str, Any] = {}
        for sk, sv in v.items():
            if sk == "step":
                if isinstance(sv, Tensor):
                    restored[sk] = sv.detach().clone()
                else:
                    restored[sk] = int(sv) if isinstance(sv, (int, float)) else deepcopy(sv)
            elif sk in int32_keys and isinstance(sv, Tensor):
                restored[sk] = sv.detach().to(
                    device=param.device, dtype=torch.int32, copy=True
                )
            elif (
                (sk in fp32_keys or (is_sparse_row and sk in ("master", "exp_avg", "exp_avg_sq")))
                and isinstance(sv, Tensor)
            ):
                restored[sk] = sv.detach().to(
                    device=param.device, dtype=torch.float32, copy=True
                )
            elif sk in quant_8bit_keys and isinstance(sv, Tensor):
                if sv.dtype not in _VALID_8BIT_DTYPES:
                    raise ValueError(
                        f"Expected 8-bit quantized dtype {_VALID_8BIT_DTYPES} for "
                        f"optimizer state {sk!r}, got {sv.dtype}"
                    )
                restored[sk] = sv.detach().to(
                    device=param.device, dtype=sv.dtype, copy=True
                )
            elif isinstance(sv, Tensor):
                restored[sk] = sv.detach().to(device=param.device, copy=True)
            else:
                restored[sk] = deepcopy(sv)
        state[param] = restored

    def update_group(group: dict[str, Any], new_group: dict[str, Any]) -> dict[str, Any]:
        new_group["params"] = group["params"]
        if "param_names" in group and "param_names" not in new_group:
            new_group["param_names"] = group["param_names"]
        return new_group

    param_groups = [
        update_group(g, ng) for g, ng in zip(groups, saved_groups, strict=True)
    ]
    optimizer.__setstate__({"state": state, "param_groups": param_groups})

    for post_hook in optimizer._optimizer_load_state_dict_post_hooks.values():
        post_hook(optimizer)


def _step_sparse_row_masked(
    p: Tensor,
    st: dict[str, Any],
    *,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    update_clamp: float | None,
) -> None:
    """Row-masked FP32 AdamW for stacked 2D MoE parameters (idle rows stay frozen)."""
    grad_2d = p.grad.detach()
    active_idx = (grad_2d.abs().amax(dim=-1) > 0).nonzero(as_tuple=False).squeeze(-1)
    if active_idx.numel() == 0:
        return
    if len(st) == 0:
        st["step_row"] = torch.zeros((p.shape[0],), dtype=torch.int32, device=p.device)
        st["exp_avg"] = torch.zeros(p.shape, dtype=torch.float32, device=p.device)
        st["exp_avg_sq"] = torch.zeros(p.shape, dtype=torch.float32, device=p.device)
        if p.dtype in (torch.bfloat16, torch.float16):
            st["master"] = p.detach().to(torch.float32).contiguous().clone()

    st["step_row"][active_idx] += 1
    row_steps = st["step_row"][active_idx].to(torch.float32)
    bc1 = (1.0 - (beta1**row_steps)).unsqueeze(-1)
    bc2 = (1.0 - (beta2**row_steps)).unsqueeze(-1)
    gf = grad_2d[active_idx].to(torch.float32)
    m_sub = st["exp_avg"][active_idx].mul(beta1).add_(gf, alpha=1.0 - beta1)
    v_sub = st["exp_avg_sq"][active_idx].mul(beta2).addcmul_(gf, gf, value=1.0 - beta2)
    st["exp_avg"][active_idx] = m_sub
    st["exp_avg_sq"][active_idx] = v_sub
    denom = (v_sub / bc2).sqrt_().add_(eps)
    upd = (m_sub / bc1) / denom
    if update_clamp is not None:
        upd.clamp_(-float(update_clamp), float(update_clamp))
    row_lr_scale = getattr(p, "_adamw_row_lr_scale", None)
    if row_lr_scale is not None:
        scale_sub = row_lr_scale[active_idx].to(device=upd.device, dtype=upd.dtype)
        if scale_sub.ndim == 1:
            scale_sub = scale_sub.unsqueeze(-1)
        upd = upd * scale_sub
    if "master" in st:
        w_sub = st["master"][active_idx]
        if weight_decay != 0.0:
            w_sub = w_sub * (1.0 - lr * weight_decay)
        w_sub = w_sub.add(upd, alpha=-lr)
        st["master"][active_idx] = w_sub
        p[active_idx] = w_sub.to(p.dtype)
    else:
        w_sub = p[active_idx].to(torch.float32)
        if weight_decay != 0.0:
            w_sub = w_sub * (1.0 - lr * weight_decay)
        w_sub = w_sub.add(upd, alpha=-lr)
        p[active_idx] = w_sub.to(p.dtype)


class FP32MasterAdamW(torch.optim.Optimizer):
    """AdamW keeping exact FP32 master weights and moments for every parameter.

    Prevents silent BF16/FP16 update freezing at small learning rates by
    accumulating updates losslessly in ``state[p]["master"]`` (FP32) before
    casting back into ``p.dtype``.
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        update_clamp: float | None = 3.0,
        sparse_row_mask: bool = False,
    ) -> None:
        _validate_adamw_args(lr, betas, eps, weight_decay, update_clamp)
        defaults: dict[str, Any] = {
            "lr": float(lr),
            "betas": (float(betas[0]), float(betas[1])),
            "eps": float(eps),
            "weight_decay": float(weight_decay),
            "update_clamp": None if update_clamp is None else float(update_clamp),
            "sparse_row_mask": bool(sparse_row_mask),
        }
        super().__init__(params, defaults)

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        _load_state_dict_preserving_dtypes(
            self,
            state_dict,
            fp32_keys=frozenset(("master", "exp_avg", "exp_avg_sq")),
            int32_keys=frozenset(("step_row",)),
        )

    @torch.no_grad()
    def step(self, closure: Callable[[], Tensor] | None = None) -> Tensor | None:
        loss: Tensor | None = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            weight_decay = float(group["weight_decay"])
            update_clamp = group["update_clamp"]
            sparse_row_mask = bool(group.get("sparse_row_mask", False))

            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError("FP32MasterAdamW does not support sparse gradients")

                st = self.state[p]
                if sparse_row_mask and p.ndim == 2:
                    _step_sparse_row_masked(
                        p,
                        st,
                        lr=lr,
                        beta1=beta1,
                        beta2=beta2,
                        eps=eps,
                        weight_decay=weight_decay,
                        update_clamp=update_clamp,
                    )
                    continue
                if len(st) == 0:
                    master = p.detach().to(torch.float32).clone()
                    st["step"] = 0
                    st["master"] = master
                    st["exp_avg"] = torch.zeros_like(master)
                    st["exp_avg_sq"] = torch.zeros_like(master)

                step = int(st["step"]) + 1
                st["step"] = step
                master: Tensor = st["master"]
                exp_avg: Tensor = st["exp_avg"]
                exp_avg_sq: Tensor = st["exp_avg_sq"]
                grad = p.grad.detach().to(torch.float32)

                if weight_decay != 0.0:
                    master.mul_(1.0 - lr * weight_decay)

                exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                bias_correction1 = 1.0 - (beta1**step)
                bias_correction2 = 1.0 - (beta2**step)
                m_hat = exp_avg / bias_correction1
                v_hat = exp_avg_sq / bias_correction2
                upd = m_hat / (v_hat.sqrt() + eps)
                if update_clamp is not None:
                    upd.clamp_(-float(update_clamp), float(update_clamp))

                master.add_(upd, alpha=-lr)
                p.copy_(master.to(p.dtype))

        return loss


class Blockwise8BitAdamW(torch.optim.Optimizer):
    """AdamW with exact FP32 master weights and blockwise-scaled 8-bit moments.

    Stores ``exp_avg`` and ``sqrt(exp_avg_sq)`` in blockwise-scaled
    ``torch.float8_e5m2`` when supported on the parameter's device, otherwise
    symmetric blockwise ``torch.int8`` with FP32 per-block scales. Storing
    ``sqrt(v)`` dramatically extends dynamic range against intra-block
    gradient outliers (e.g. ``100.0`` vs ``1e-4`` in the same block).
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        update_clamp: float | None = 3.0,
        block_size: int = 256,
        use_fp8: bool = True,
        sparse_row_mask: bool = False,
    ) -> None:
        _validate_adamw_args(lr, betas, eps, weight_decay, update_clamp)
        if int(block_size) <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")
        defaults: dict[str, Any] = {
            "lr": float(lr),
            "betas": (float(betas[0]), float(betas[1])),
            "eps": float(eps),
            "weight_decay": float(weight_decay),
            "update_clamp": None if update_clamp is None else float(update_clamp),
            "block_size": int(block_size),
            "use_fp8": bool(use_fp8),
            "sparse_row_mask": bool(sparse_row_mask),
        }
        super().__init__(params, defaults)

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        _load_state_dict_preserving_dtypes(
            self,
            state_dict,
            fp32_keys=frozenset(("master", "exp_avg_scale", "exp_avg_sq_scale")),
            quant_8bit_keys=frozenset(("exp_avg", "exp_avg_sq")),
            int32_keys=frozenset(("step_row",)),
        )

    @torch.no_grad()
    def step(self, closure: Callable[[], Tensor] | None = None) -> Tensor | None:
        loss: Tensor | None = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            weight_decay = float(group["weight_decay"])
            update_clamp = group["update_clamp"]
            block_size = int(group["block_size"])
            use_fp8 = bool(group["use_fp8"])
            sparse_row_mask = bool(group.get("sparse_row_mask", False))

            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError("Blockwise8BitAdamW does not support sparse gradients")

                st = self.state[p]
                if sparse_row_mask and p.ndim == 2:
                    _step_sparse_row_masked(
                        p,
                        st,
                        lr=lr,
                        beta1=beta1,
                        beta2=beta2,
                        eps=eps,
                        weight_decay=weight_decay,
                        update_clamp=update_clamp,
                    )
                    continue

                shape = p.shape
                numel = int(p.numel())
                if len(st) == 0:
                    q_dtype = (
                        torch.float8_e5m2
                        if (use_fp8 and _supports_fp8_e5m2(p.device))
                        else torch.int8
                    )
                    master = p.detach().to(torch.float32).clone()
                    zeros = torch.zeros_like(master)
                    exp_avg_q, exp_avg_s = _quantize_blockwise_8bit(
                        zeros, block_size=block_size, q_dtype=q_dtype, non_negative=False
                    )
                    exp_avg_sq_q, exp_avg_sq_s = _quantize_blockwise_8bit(
                        zeros, block_size=block_size, q_dtype=q_dtype, non_negative=True
                    )
                    st["step"] = 0
                    st["v_is_sqrt"] = True
                    st["master"] = master
                    st["exp_avg"] = exp_avg_q
                    st["exp_avg_scale"] = exp_avg_s
                    st["exp_avg_sq"] = exp_avg_sq_q
                    st["exp_avg_sq_scale"] = exp_avg_sq_s

                step = int(st["step"]) + 1
                st["step"] = step
                master = st["master"]
                q_dtype = st["exp_avg"].dtype

                exp_avg = _dequantize_blockwise_8bit(
                    st["exp_avg"], st["exp_avg_scale"], shape, numel
                )
                raw_v = _dequantize_blockwise_8bit(
                    st["exp_avg_sq"], st["exp_avg_sq_scale"], shape, numel
                )
                exp_avg_sq = raw_v * raw_v if st.get("v_is_sqrt", False) else raw_v
                grad = p.grad.detach().to(torch.float32)

                if weight_decay != 0.0:
                    master.mul_(1.0 - lr * weight_decay)

                exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                bias_correction1 = 1.0 - (beta1**step)
                bias_correction2 = 1.0 - (beta2**step)
                m_hat = exp_avg / bias_correction1
                v_hat = exp_avg_sq / bias_correction2
                upd = m_hat / (v_hat.sqrt() + eps)
                if update_clamp is not None:
                    upd.clamp_(-float(update_clamp), float(update_clamp))

                master.add_(upd, alpha=-lr)
                p.copy_(master.to(p.dtype))

                st["v_is_sqrt"] = True
                st["exp_avg"], st["exp_avg_scale"] = _quantize_blockwise_8bit(
                    exp_avg, block_size=block_size, q_dtype=q_dtype, non_negative=False
                )
                st["exp_avg_sq"], st["exp_avg_sq_scale"] = _quantize_blockwise_8bit(
                    exp_avg_sq.clamp_min(0.0).sqrt(),
                    block_size=block_size,
                    q_dtype=q_dtype,
                    non_negative=True,
                )

        return loss


__all__ = ["Blockwise8BitAdamW", "FP32MasterAdamW"]
