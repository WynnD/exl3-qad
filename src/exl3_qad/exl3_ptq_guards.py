"""Runtime safety guards for ExLlamaV3 PTQ conversion on NemoChonk-Nano-95B.

Fixes three upstream ExLlamaV3 issues encountered during multi-GPU ``--scaled_hessian``
PTQ conversion:
  1. ``exllamav3.util.hadamard.load_constants()`` has a 2-thread race where thread 1
     populates ``had_dict`` before ``primes``, causing thread 2 to raise
     ``NameError: name 'primes' is not defined``. Pre-loading on the main thread
     eliminates the race.
  2. ``refit_scales`` / ``refit_scales_batch`` solve unconstrained alternating scale
     updates (``c``, ``r``) without checking whether the refit actually reduced the
     Hessian error or exploded channel scales (observed on ``layers.30.ffn.shared_w1``
     and ``layers.37.ffn.shared_w1``, driving ``suh``/``svh`` to ``±239`` and layer
     SQNR to ``-16.8 dB``). Wrapping both functions with a monotonic rollback guard
     keeps every healthy refit while safely rejecting any unstable scale explosion.
  3. Dead-pair zeroing + post-PTQ scale lock for routed MoE experts whose ``w2``
     (``down_proj``) input rows are exact ``0.0`` in the MXFP4 teacher checkpoint:
     - Pre-PTQ on ``w1`` (ExLlamaV3 ``[in=768, out=4096]`` convention): zeroes
       ``weight[:, dead] = 0.0`` before ``origs[t] = weight.clone()`` and before
       ``regularize()``, freeing trellis capacity for live channels.
     - On ``w1`` with ``dead.any()`` and ``disable_w1_out_scales_on_dead=True``: sets
       ``quant_args["apply_out_scales"] = False``.
     - Post-PTQ zero-lock: enforces ``out_tensors["svh"][dead] = 0.0`` on ``w1`` and
       ``out_tensors["suh"][dead] = 0.0`` on ``w2`` (overriding ExLlamaV3's
       ``in_channel_scales[zero] = 0.1`` fallback).
"""

from __future__ import annotations

import math
import re
import sys
import threading
from pathlib import Path
from typing import Any

import torch

_EXPERT_KEY_RE = re.compile(
    r"(?:^|\.)layers\.(\d+)\.(?:ffn|mlp)\.experts\.(\d+)\.(w1|w2)$"
)

_DEAD_PAIR_TLS = threading.local()

_DEAD_PAIR_STATE: dict[str, Any] = {
    "mask_map": {},
    "disable_w1_out_scales_on_dead": True,
}


def parse_expert_linear_key(key: str | None) -> tuple[int, int, str] | None:
    """Parse ``(layer_idx, expert_idx, proj)`` from an ExLlamaV3 routed expert Linear key.

    Matches both ``*.layers.{L}.ffn.experts.{E}.{w1|w2}`` (NemoChonk) and
    ``*.layers.{L}.mlp.experts.{E}.{w1|w2}``, while excluding ``mtp.*`` draft keys.
    """
    if not key or key.startswith("mtp.") or ".mtp." in key:
        return None
    m = _EXPERT_KEY_RE.search(key)
    if m is None:
        return None
    return int(m.group(1)), int(m.group(2)), m.group(3)


def load_dead_neuron_mask_map(
    mask_path: str | Path,
) -> tuple[dict[tuple[int, int], torch.Tensor], int]:
    """Load ``dead_mask`` safetensors into a sparse O(1) lookup ``{(layer, expert): bool[H]}``.

    Only experts with at least one dead neuron (``mask.any()``) are stored.
    Returns ``(mask_map, total_dead_neurons)``.
    """
    from safetensors.torch import load_file

    payload = load_file(str(mask_path), device="cpu")
    if "dead_mask" not in payload or "moe_layers" not in payload:
        raise KeyError(
            f"{mask_path}: expected tensors 'dead_mask' and 'moe_layers', "
            f"found {sorted(payload.keys())}"
        )
    dead_mask = payload["dead_mask"].to(dtype=torch.bool, device="cpu")
    moe_layers = payload["moe_layers"].reshape(-1).to(dtype=torch.int64, device="cpu")
    if dead_mask.ndim != 3:
        raise ValueError(
            f"dead_mask must be 3D [L, E, H], got shape={tuple(dead_mask.shape)}"
        )
    if int(moe_layers.numel()) != int(dead_mask.shape[0]):
        raise ValueError(
            f"moe_layers length ({moe_layers.numel()}) does not match "
            f"dead_mask.shape[0] ({dead_mask.shape[0]})"
        )

    mask_map: dict[tuple[int, int], torch.Tensor] = {}
    total_dead = 0
    num_layers, num_experts, _ = dead_mask.shape
    for row_idx in range(num_layers):
        layer_idx = int(moe_layers[row_idx].item())
        row_mask = dead_mask[row_idx]
        per_expert_counts = row_mask.sum(dim=1)
        nonzero_experts = per_expert_counts.nonzero(as_tuple=False).reshape(-1).tolist()
        for expert_idx in nonzero_experts:
            m_1d = row_mask[expert_idx].contiguous()
            mask_map[(layer_idx, int(expert_idx))] = m_1d
            total_dead += int(per_expert_counts[expert_idx].item())
    return mask_map, total_dead


class _MaskedWeightSource:
    """Weight proxy that zeroes dead output columns on materialization.

    Supports both ``LinearFP16Packed`` (via ``dequant_weight(device)``) and plain
    ``torch.Tensor`` sources. ExLlamaV3's ``_WeightStager`` and ``_materialize`` both
    check ``hasattr(w, "dequant_weight")``, so zeroing happens automatically before
    ``origs[t] = weight.clone()`` and before ``regularize()``.
    """

    def __init__(self, src: Any, dead_cols: torch.Tensor) -> None:
        if dead_cols.ndim != 1 or dead_cols.dtype != torch.bool:
            raise ValueError(
                f"dead_cols must be 1D bool tensor, got shape={tuple(dead_cols.shape)} "
                f"dtype={dead_cols.dtype}"
            )
        src_shape = src.shape
        if len(src_shape) != 2 or int(src_shape[1]) != int(dead_cols.numel()):
            raise ValueError(
                f"dead_cols length ({dead_cols.numel()}) does not match weight "
                f"out_features in shape {tuple(src_shape)}"
            )
        self._src = src
        self._dead_cols = dead_cols

    @property
    def shape(self) -> torch.Size:
        return self._src.shape

    @property
    def dtype(self) -> torch.dtype:
        return getattr(self._src, "dtype", torch.half)

    def numel(self) -> int:
        if hasattr(self._src, "numel"):
            return int(self._src.numel())
        return int(self._src.shape.numel())

    def dequant_weight(self, device: Any) -> torch.Tensor:
        if hasattr(self._src, "dequant_weight"):
            w = self._src.dequant_weight(device)
        else:
            w = self._src.to(device=device, copy=True)
        mask = self._dead_cols.to(device=w.device)
        w[:, mask] = 0.0
        return w

    def __getattr__(self, name: str) -> Any:
        return getattr(self._src, name)


def _lock_dead_scales(
    out_tensors: dict[str, Any],
    proj: str,
    dead: torch.Tensor,
) -> None:
    """Enforce exact ``0.0`` on dead output (``w1.svh``) or input (``w2.suh``) scales."""
    scale_key = "svh" if proj == "w1" else "suh"
    scale = out_tensors.get(scale_key)
    if scale is None:
        return
    if int(scale.numel()) != int(dead.numel()):
        raise ValueError(
            f"dead mask length ({dead.numel()}) does not match {proj}.{scale_key} "
            f"length ({scale.numel()})"
        )
    scale_flat = scale.reshape(-1)
    scale_flat[dead.to(device=scale.device)] = 0.0
    out_tensors[scale_key] = scale_flat.reshape(scale.shape)


def _scale_ratio_exceeded(
    orig: torch.Tensor,
    updated: torch.Tensor,
    max_ratio: float,
    active_mask: torch.Tensor | None = None,
) -> bool:
    if not torch.isfinite(updated).all():
        return True
    orig_f = orig.detach().float().reshape(-1)
    upd_f = updated.detach().float().reshape(-1)
    if active_mask is not None:
        m = active_mask.to(device=orig_f.device, dtype=torch.bool).reshape(-1)
        if not bool(m.any().item()):
            return False
        orig_f = orig_f[m]
        upd_f = upd_f[m]
    orig_abs = orig_f.abs()
    upd_abs = upd_f.abs()
    floor = max(float(orig_abs.mean().item()) * 1e-2, 1e-6)
    ratio = upd_abs / orig_abs.clamp_min(floor)
    return bool((ratio > max_ratio).any().item())


def make_guarded_refit_scales(
    orig_fn: Any, *, max_scale_ratio: float = 8.0
) -> Any:
    """Wrap ``refit_scales`` to reject any refit that worsens error or explodes scales."""

    def _guarded(
        weight: torch.Tensor,
        weight_q: torch.Tensor,
        H: torch.Tensor,
        su: torch.Tensor,
        sv: torch.Tensor,
        rounds: int = 2,
        chunk: int = 16384,
        damping: float = 0.0,
        report_before: bool = True,
    ):
        q_bak = weight_q.detach().clone()
        su_bak = su.detach().clone()
        sv_bak = sv.detach().clone()
        q_new, su_new, sv_new, e_before, e_after = orig_fn(
            weight,
            weight_q,
            H,
            su,
            sv,
            rounds=rounds,
            chunk=chunk,
            damping=damping,
            report_before=True,
        )
        bad_err = (
            e_after is None
            or not math.isfinite(float(e_after))
            or (
                e_before is not None
                and math.isfinite(float(e_before))
                and float(e_after) > float(e_before) * 1.001 + 1e-12
            )
        )
        bad_scales = _scale_ratio_exceeded(
            su_bak, su_new, max_scale_ratio
        ) or _scale_ratio_exceeded(sv_bak, sv_new, max_scale_ratio)
        if bad_err or bad_scales:
            print(
                f" !! [ptq-guard] rejected unstable refit_scales "
                f"(e_before={e_before}, e_after={e_after}, "
                f"max_su={float(su_new.abs().max()):.3g}, "
                f"max_sv={float(sv_new.abs().max()):.3g}) -> keeping LDLQ scales",
                flush=True,
            )
            e_out = float(e_before) if e_before is not None else float(e_after)
            return (
                q_bak,
                su_bak.to(device=su_new.device, dtype=su_new.dtype).reshape(su_new.shape),
                sv_bak.to(device=sv_new.device, dtype=sv_new.dtype).reshape(sv_new.shape),
                e_before if report_before else None,
                e_out,
            )
        return q_new, su_new, sv_new, (e_before if report_before else None), e_after

    return _guarded


def make_guarded_refit_scales_batch(
    orig_fn: Any, *, max_scale_ratio: float = 8.0
) -> Any:
    """Wrap ``refit_scales_batch`` to roll back any unstable element in a batch."""

    def _guarded(
        W_list: list[torch.Tensor],
        Q_list: list[torch.Tensor],
        H_list: list[torch.Tensor],
        su_list: list[torch.Tensor],
        sv_list: list[torch.Tensor],
        shared_H: bool,
        rounds: int = 2,
        damping: float = 0.0,
    ):
        su_baks = [s.detach().clone() for s in su_list]
        sv_baks = [s.detach().clone() for s in sv_list]
        su_out, sv_out, err_out = orig_fn(
            W_list,
            Q_list,
            H_list,
            su_list,
            sv_list,
            shared_H,
            rounds=rounds,
            damping=damping,
        )
        rejected = 0
        for i in range(len(su_out)):
            e_i = err_out[i]
            bad_err = (not math.isfinite(float(e_i))) or float(e_i) > 1.0
            su_active = None
            sv_active = None
            w_i = W_list[i] if i < len(W_list) else None
            if isinstance(w_i, torch.Tensor) and w_i.ndim == 2:
                if w_i.shape[0] == su_baks[i].numel():
                    su_active = w_i.detach().abs().amax(dim=1) > 0
                if w_i.shape[1] == sv_baks[i].numel():
                    sv_active = w_i.detach().abs().amax(dim=0) > 0
            bad_scales = _scale_ratio_exceeded(
                su_baks[i], su_out[i], max_scale_ratio, active_mask=su_active
            ) or _scale_ratio_exceeded(
                sv_baks[i], sv_out[i], max_scale_ratio, active_mask=sv_active
            )
            if bad_err or bad_scales:
                su_out[i] = su_baks[i].to(
                    device=su_out[i].device, dtype=su_out[i].dtype
                ).reshape(su_out[i].shape)
                sv_out[i] = sv_baks[i].to(
                    device=sv_out[i].device, dtype=sv_out[i].dtype
                ).reshape(sv_out[i].shape)
                rejected += 1
        if rejected:
            print(
                f" !! [ptq-guard] rolled back {rejected}/{len(su_out)} unstable "
                "refit_scales_batch entries",
                flush=True,
            )
        return su_out, sv_out, err_out

    return _guarded


def make_dead_pair_quantize_exl3(
    orig_fn: Any,
    *,
    mask_map: dict[tuple[int, int], torch.Tensor] | None = None,
    disable_w1_out_scales_on_dead: bool | None = None,
) -> Any:
    """Wrap ``quantize_exl3`` to apply pre-PTQ dead-column zeroing and post-PTQ scale lock."""

    def _wrapped(
        weight: torch.Tensor,
        H_data: dict,
        quant_args: dict,
        return_weight_q: bool = False,
        progress_str: str | None = None,
        verbose: bool = False,
        swap_to_device: torch.device | None = None,
        save_reg: str | None = None,
    ):
        active_map = _DEAD_PAIR_STATE["mask_map"] if mask_map is None else mask_map
        disable_out_scales = (
            bool(_DEAD_PAIR_STATE["disable_w1_out_scales_on_dead"])
            if disable_w1_out_scales_on_dead is None
            else bool(disable_w1_out_scales_on_dead)
        )
        parsed = parse_expert_linear_key(quant_args.get("key") if isinstance(quant_args, dict) else None)
        dead: torch.Tensor | None = None
        proj: str | None = None
        layer_idx: int | None = None
        if parsed is not None and active_map:
            layer_idx, expert_idx, proj = parsed
            dead = active_map.get((layer_idx, expert_idx))

        weight_in = weight
        if dead is not None and proj == "w1":
            if weight.ndim != 2 or int(weight.shape[1]) != int(dead.numel()):
                raise ValueError(
                    f"dead mask length ({dead.numel()}) does not match w1 weight shape "
                    f"{tuple(weight.shape)} for key={quant_args.get('key')!r}"
                )
            weight_in = weight.clone()
            weight_in[:, dead.to(device=weight_in.device)] = 0.0
            if disable_out_scales:
                quant_args["apply_out_scales"] = False

        weight_q, proxy_err, out_tensors = orig_fn(
            weight_in,
            H_data,
            quant_args,
            return_weight_q,
            progress_str,
            verbose,
            swap_to_device,
            save_reg=save_reg,
        )

        if dead is not None and proj is not None:
            _lock_dead_scales(out_tensors, proj, dead)
            if weight_q is not None:
                dead_dev = dead.to(device=weight_q.device)
                if proj == "w1":
                    weight_q[:, dead_dev] = 0.0
                else:
                    weight_q[dead_dev, :] = 0.0
            if not getattr(_DEAD_PAIR_TLS, "in_batch", False):
                n_dead = int(dead.sum().item())
                w1_n = 1 if proj == "w1" else 0
                w2_n = 1 if proj == "w2" else 0
                print(
                    f" -- [ptq-guard] dead-pair lock (L{layer_idx:02d}): "
                    f"w1_zeroed+svh_locked={w1_n}, w2_suh_locked={w2_n} "
                    f"({n_dead} dead neurons)",
                    flush=True,
                )

        return weight_q, proxy_err, out_tensors

    return _wrapped


def make_dead_pair_quantize_exl3_batch(
    orig_fn: Any,
    *,
    mask_map: dict[tuple[int, int], torch.Tensor] | None = None,
    disable_w1_out_scales_on_dead: bool | None = None,
) -> Any:
    """Wrap ``quantize_exl3_batch`` to zero ``w1`` dead cols pre-PTQ and lock ``svh``/``suh``."""

    def _wrapped(
        weights: list[Any],
        H_datas: list[dict],
        quant_args_list: list[dict],
        progress_str: str | None = None,
        verbose: bool = False,
    ):
        active_map = _DEAD_PAIR_STATE["mask_map"] if mask_map is None else mask_map
        disable_out_scales = (
            bool(_DEAD_PAIR_STATE["disable_w1_out_scales_on_dead"])
            if disable_w1_out_scales_on_dead is None
            else bool(disable_w1_out_scales_on_dead)
        )

        weights_in = list(weights)
        w1_targets: list[tuple[int, torch.Tensor]] = []
        w2_targets: list[tuple[int, torch.Tensor]] = []
        touched_layers: set[int] = set()
        w1_dead_total = 0
        w2_dead_total = 0

        if active_map:
            for t, qa in enumerate(quant_args_list):
                parsed = parse_expert_linear_key(qa.get("key") if isinstance(qa, dict) else None)
                if parsed is None:
                    continue
                layer_idx, expert_idx, proj = parsed
                dead = active_map.get((layer_idx, expert_idx))
                if dead is None:
                    continue
                touched_layers.add(layer_idx)
                n_dead = int(dead.sum().item())
                if proj == "w1":
                    weights_in[t] = _MaskedWeightSource(weights_in[t], dead)
                    if disable_out_scales:
                        qa["apply_out_scales"] = False
                    w1_targets.append((t, dead))
                    w1_dead_total += n_dead
                else:
                    w2_targets.append((t, dead))
                    w2_dead_total += n_dead

        prev_in_batch = getattr(_DEAD_PAIR_TLS, "in_batch", False)
        _DEAD_PAIR_TLS.in_batch = True
        try:
            results = orig_fn(weights_in, H_datas, quant_args_list, progress_str, verbose)
        finally:
            _DEAD_PAIR_TLS.in_batch = prev_in_batch

        for t, dead in w1_targets:
            _proxy_err, out_tensors = results[t]
            _lock_dead_scales(out_tensors, "w1", dead)
        for t, dead in w2_targets:
            _proxy_err, out_tensors = results[t]
            _lock_dead_scales(out_tensors, "w2", dead)

        if w1_targets or w2_targets:
            layers_str = ",".join(f"L{l:02d}" for l in sorted(touched_layers))
            print(
                f" -- [ptq-guard] dead-pair lock (batch={len(weights)}, {layers_str}): "
                f"w1_zeroed+svh_locked={len(w1_targets)} ({w1_dead_total} dead cols, "
                f"disable_out_scales={disable_out_scales}), "
                f"w2_suh_locked={len(w2_targets)} ({w2_dead_total} dead rows)",
                flush=True,
            )

        return results

    return _wrapped


def install_exl3_ptq_guards(
    *,
    max_scale_ratio: float = 8.0,
    dead_neuron_mask_path: str | Path | None = None,
    disable_w1_out_scales_on_dead: bool = True,
) -> None:
    """Preload Hadamard constants and patch ExLlamaV3 PTQ with rollback and dead-pair guards."""
    import exllamav3.modules.linear as lmod
    import exllamav3.modules.quant.exl3_lib as exl3_lib_pkg
    import exllamav3.modules.quant.exl3_lib.quantize as qmod
    import exllamav3.util.hadamard as hmod

    hmod.load_constants()
    if not getattr(qmod, "_exl3_qad_refit_guarded", False):
        qmod.refit_scales = make_guarded_refit_scales(
            qmod.refit_scales, max_scale_ratio=max_scale_ratio
        )
        qmod.refit_scales_batch = make_guarded_refit_scales_batch(
            qmod.refit_scales_batch, max_scale_ratio=max_scale_ratio
        )
        qmod._exl3_qad_refit_guarded = True

    if dead_neuron_mask_path is not None:
        mask_map, total_dead = load_dead_neuron_mask_map(dead_neuron_mask_path)
        _DEAD_PAIR_STATE["mask_map"] = mask_map
        _DEAD_PAIR_STATE["disable_w1_out_scales_on_dead"] = bool(
            disable_w1_out_scales_on_dead
        )
        print(
            f" -- [ptq-guard] installed dead-pair mask from {dead_neuron_mask_path}: "
            f"{len(mask_map):,} experts with dead neurons ({total_dead:,d} dead total, "
            f"disable_w1_out_scales_on_dead={disable_w1_out_scales_on_dead})",
            flush=True,
        )

        if not getattr(qmod, "_exl3_qad_dead_pair_guarded", False):
            orig_q = qmod.quantize_exl3
            orig_qb = qmod.quantize_exl3_batch
            wrapped_q = make_dead_pair_quantize_exl3(orig_q)
            wrapped_qb = make_dead_pair_quantize_exl3_batch(orig_qb)

            qmod.quantize_exl3 = wrapped_q
            qmod.quantize_exl3_batch = wrapped_qb
            exl3_lib_pkg.quantize_exl3 = wrapped_q
            exl3_lib_pkg.quantize_exl3_batch = wrapped_qb
            lmod.quantize_exl3 = wrapped_q
            lmod.quantize_exl3_batch = wrapped_qb

            orig_convert_exl3 = lmod.Linear.convert_exl3

            def _wrapped_convert_exl3(self, H_data, quant_args, *args, **kwargs):
                if isinstance(quant_args, dict):
                    quant_args.setdefault("key", self.key)
                return orig_convert_exl3(self, H_data, quant_args, *args, **kwargs)

            lmod.Linear.convert_exl3 = _wrapped_convert_exl3

            orig_convert_group = lmod.convert_exl3_group

            def _wrapped_convert_group(linears, H_datas, quant_args_list, *args, **kwargs):
                for linear, qa in zip(linears, quant_args_list):
                    if isinstance(qa, dict):
                        qa.setdefault("key", linear.key)
                return orig_convert_group(linears, H_datas, quant_args_list, *args, **kwargs)

            lmod.convert_exl3_group = _wrapped_convert_group
            cmod = sys.modules.get("exllamav3.conversion.convert_model")
            if cmod is not None and hasattr(cmod, "convert_exl3_group"):
                cmod.convert_exl3_group = _wrapped_convert_group

            qmod._exl3_qad_dead_pair_guarded = True
    else:
        _DEAD_PAIR_STATE["mask_map"] = {}
        _DEAD_PAIR_STATE["disable_w1_out_scales_on_dead"] = bool(
            disable_w1_out_scales_on_dead
        )
