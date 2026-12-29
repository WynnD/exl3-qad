"""Two-wave EXL3 QAD trainer with offline teacher top-K cache support."""

from __future__ import annotations

import inspect
import json
import math
import re
from collections.abc import Iterable, Iterator
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
from torch import Tensor
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors

from .checkpoint_io import is_protected_key
from .losses import CompositeQADLoss, exact_fp64_kld
from .ood_eval import (
    compute_nemochonk_span_masks,
    patch_fp32_lm_head,
    strict_fp64_eval_mode,
)
from .optim import Blockwise8BitAdamW, FP32MasterAdamW
from .teacher_cache import TeacherTopKCache


@dataclass
class QADConfig:
    wave1_steps: int = 50
    wave2_steps: int = 50
    batch_size: int = 2
    grad_accum: int = 1
    suh_svh_lr: float = 5e-4
    suh_lr: float | None = None
    svh_lr: float | None = None
    dense_lr: float = 5e-6
    carrier_lr: float = 1e-4
    gdn_decay_lr: float = 1e-6
    router_lr: float = 5e-5
    indexer_lr: float = 2e-6
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    warmup_ratio: float = 0.05
    eval_every: int = 25
    save_dir: str | Path = "qad_out"
    w_kl: float = 1.0
    w_tv: float = 0.15
    w_hmse: float = 4.0
    w_router: float = 0.05
    vocab_chunk: int = 8192
    seed: int = 42
    w_idx: float = 0.05
    eval_batches: int = 4
    eval_micro_batch_size: int = 2
    p_nucleus: float = 0.95
    eval_weighting: str = "equal_domain"
    prompt_loss_weight: float = 1.0
    best_metric: str = "kld"
    trim_padding: bool = True
    trim_multiple: int = 64
    freeze_lm_head: bool = True
    freeze_indexers: bool = True
    freeze_routers: bool = False
    per_family_clip: bool = True
    optimizer_type: str = "fp32_master"
    normalize_loss_weights_per_seq: bool = True
    w_rms_scale_dense_lr: bool = False
    router_tau: float = 0.25
    router_stride: int = 8
    chunk_tokens: int = 256
    eval_disable_tf32: bool = True
    dead_neuron_mask_path: str | Path | None = None


_CARRIER_MARKERS = ("norm", "conv", "connection", "readout", "reader", "writer")
_DEAD_MASK_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_DEAD_MASK_EXPERT_RE = re.compile(r"(?:^|\.)experts\.(\d+)\.")
_DEAD_MASK_BUCKET_RE = re.compile(r"(?:^|\.)_?(w1_svh|w2_suh)_bucket_(\d+)$")


def _param_role(name: str, param: Tensor | None = None) -> str:
    lower = name.lower()
    if lower == "lm_head" or lower.startswith("lm_head.") or ".lm_head." in lower:
        return "lm_head"
    if "indexer_" in lower or ".indexer." in lower or lower.startswith("indexer."):
        return "indexers"
    if (
        "router" in lower
        or "routing" in lower
        or ".gate." in lower
        or lower.endswith((".gate.weight", ".gate.bias", ".router_biases"))
        or lower in ("gate.weight", "gate.bias", "router_biases")
    ):
        return "routers"
    if name.endswith(".suh") or "suh" in lower:
        return "suh"
    if name.endswith(".svh") or "svh" in lower:
        return "svh"
    if (
        lower.endswith((".a_log", ".dt_bias"))
        or lower in ("a_log", "dt_bias")
        or "decay_proj" in lower
        or "beta_proj" in lower
    ):
        return "gdn_decay"
    if lower.endswith(".weight") and not any(tok in lower for tok in _CARRIER_MARKERS):
        if param is None or param.ndim == 2:
            return "dense"
    return "carriers"


def _extract_layer_tensors(
    batch: dict[str, Tensor],
    prefixes: tuple[str, ...],
) -> list[Tensor] | None:
    found: list[tuple[int, str]] = []
    for key in batch:
        for prefix in prefixes:
            if key.startswith(prefix):
                suffix = key[len(prefix) :].lstrip("L")
                try:
                    idx = int(suffix)
                except ValueError:
                    continue
                found.append((idx, key))
                break
    if not found:
        return None
    found.sort(key=lambda pair: pair[0])
    return [batch[key] for _, key in found]


def _aux_get(aux: dict[str, Any], names: tuple[str, ...]) -> Any:
    for name in names:
        if name in aux:
            return aux[name]
    return None


def _forward_accepts(model: nn.Module, param_name: str) -> bool:
    try:
        sig = inspect.signature(model.forward)
        return param_name in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        return False


def _get_losses_attr(name: str) -> Any:
    from . import losses as _losses_mod

    return getattr(_losses_mod, name, None)


def _call_router_margin_kl(
    fn: Any,
    router_student: Tensor | list[Tensor] | tuple[Tensor, ...],
    router_topk_ids: Tensor,
    router_topk_probs: Tensor,
    *,
    tau: float,
    stride: int,
    mask: Tensor | None,
) -> Tensor:
    # Unpack 4D [B, L_moe, T_s, K] caches to per-layer [B, T_s, K] lists expected
    # by compute_router_margin_kl (and unwrap 4D [B, L_moe, T, E] student logits).
    s_arg: Any = router_student
    if isinstance(router_student, Tensor) and router_student.ndim == 4:
        s_arg = [router_student[:, i] for i in range(int(router_student.shape[1]))]
    if router_topk_ids.ndim == 4:
        ids_arg: Any = [
            router_topk_ids[:, i] for i in range(int(router_topk_ids.shape[1]))
        ]
        probs_arg: Any = [
            router_topk_probs[:, i] for i in range(int(router_topk_probs.shape[1]))
        ]
    else:
        ids_arg = router_topk_ids
        probs_arg = router_topk_probs
    return fn(
        s_arg,
        ids_arg,
        probs_arg,
        tau=tau,
        stride=stride,
        mask=mask,
    )


class EXL3QADTrainer:
    """Runs Wave 1 and Wave 2 QAD over a student module tree."""

    def __init__(
        self,
        student: nn.Module,
        teacher: nn.Module | None,
        cache: TeacherTopKCache,
        config: QADConfig,
        *,
        device: str | torch.device | None = None,
        eval_loader: Iterable[dict[str, Tensor]] | dict[str, Tensor] | None = None,
        loss_fn: CompositeQADLoss | None = None,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        self.student = student
        self.teacher = teacher
        self.cache = cache
        self.config = config
        if config.eval_weighting not in ("equal_domain", "token"):
            raise ValueError(
                f"unsupported eval_weighting {config.eval_weighting!r}; "
                "expected 'equal_domain' or 'token'"
            )
        if not (0.0 <= float(config.prompt_loss_weight) <= 1.0):
            raise ValueError(
                f"prompt_loss_weight must be in [0, 1], got {config.prompt_loss_weight!r}"
            )
        if config.best_metric not in ("kld", "assistant_kld"):
            raise ValueError(
                f"unsupported best_metric {config.best_metric!r}; "
                "expected 'kld' or 'assistant_kld'"
            )
        if config.optimizer_type not in ("fp32_master", "blockwise_8bit", "adamw"):
            raise ValueError(
                f"unsupported optimizer_type {config.optimizer_type!r}; "
                "expected 'fp32_master', 'blockwise_8bit', or 'adamw'"
            )
        self._effective_freeze_indexers = (
            bool(config.freeze_indexers) and float(config.w_idx) <= 0.0
        )
        self._effective_freeze_routers = (
            bool(config.freeze_routers) or float(config.router_lr) <= 0.0
        )
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self._is_main = self.rank == 0
        param_devices = {p.device for p in student.parameters()}
        self._is_pipeline_parallel = bool(
            getattr(student, "is_pipeline_parallel", False) or len(param_devices) > 1
        )
        if device is None:
            try:
                inferred = next(student.parameters()).device
            except StopIteration:
                try:
                    inferred = next(student.buffers()).device
                except StopIteration:
                    inferred = torch.device("cpu")
            self.device = torch.device(inferred)
        else:
            self.device = torch.device(device)
            if not self._is_pipeline_parallel:
                self.student.to(self.device)
            if self.teacher is not None:
                self.teacher.to(self.device)
        in_dev = getattr(student, "input_device", None)
        self._input_device = torch.device(in_dev) if in_dev is not None else self.device

        if self.teacher is not None:
            self.teacher.requires_grad_(False)
            self.teacher.eval()

        self._has_custom_loss_fn = loss_fn is not None
        if loss_fn is None:
            loss_init_kwargs: dict[str, Any] = {
                "w_kl": config.w_kl,
                "w_tv": config.w_tv,
                "w_hmse": config.w_hmse,
                "w_router": config.w_router,
                "w_idx": config.w_idx,
                "vocab_chunk": config.vocab_chunk,
                "p_nucleus": config.p_nucleus,
            }
            if "router_tau" in inspect.signature(CompositeQADLoss.__init__).parameters:
                loss_init_kwargs["router_tau"] = config.router_tau
            self.loss_fn = CompositeQADLoss(**loss_init_kwargs)
        else:
            self.loss_fn = loss_fn

        self.eval_loader = eval_loader
        self._optimizer: torch.optim.Optimizer | None = None
        self._metrics_path: Path | None = None
        self._dead_pair_masks: list[tuple[str, nn.Parameter, Tensor]] = []
        self._dead_pair_summary: dict[str, Any] | None = None
        if config.dead_neuron_mask_path is not None:
            self._dead_pair_summary = self._load_dead_pair_masks(
                Path(config.dead_neuron_mask_path)
            )

    # ------------------------------------------------------------------
    # Dead-pair gradient masking helpers
    # ------------------------------------------------------------------
    def _load_dead_pair_masks(self, mask_path: Path) -> dict[str, Any]:
        from safetensors.torch import load_file

        path = Path(mask_path)
        if not path.is_file():
            raise FileNotFoundError(f"dead_neuron_mask_path not found: {path}")
        tensors = load_file(str(path), device="cpu")
        if "dead_mask" not in tensors or "moe_layers" not in tensors:
            raise ValueError(
                f"{path} must contain 'dead_mask' and 'moe_layers' tensors; "
                f"found {sorted(tensors.keys())}"
            )
        dead_mask = tensors["dead_mask"]
        moe_layers = tensors["moe_layers"]
        if dead_mask.dtype != torch.bool or dead_mask.ndim != 3:
            raise ValueError(
                f"dead_mask must be 3D torch.bool [L_moe, E, H], got "
                f"dtype={dead_mask.dtype}, shape={tuple(dead_mask.shape)}"
            )
        if moe_layers.ndim != 1 or int(moe_layers.shape[0]) != int(dead_mask.shape[0]):
            raise ValueError(
                f"moe_layers must be 1D with length {dead_mask.shape[0]}, got "
                f"shape={tuple(moe_layers.shape)}"
            )

        layer_to_mask: dict[int, Tensor] = {
            int(layer_id): dead_mask[idx].bool().contiguous()
            for idx, layer_id in enumerate(moe_layers.tolist())
        }
        named_modules = dict(self.student.named_modules())
        matched: list[tuple[str, nn.Parameter, Tensor]] = []
        matched_layer_ids: set[int] = set()

        for name, param in self.student.named_parameters():
            parent_name = name.rsplit(".", 1)[0] if "." in name else ""
            parent_mod = named_modules.get(parent_name)

            layer_match = _DEAD_MASK_LAYER_RE.search(name)
            layer_idx: int | None = (
                int(layer_match.group(1)) if layer_match is not None else None
            )
            if layer_idx is None and parent_mod is not None:
                attr_idx = getattr(parent_mod, "layer_idx", None)
                if isinstance(attr_idx, int):
                    layer_idx = attr_idx
            if layer_idx is None or layer_idx not in layer_to_mask:
                continue

            layer_mask = layer_to_mask[layer_idx]  # [num_experts, hidden_dim]
            bucket_match = _DEAD_MASK_BUCKET_RE.search(name)
            expert_match = _DEAD_MASK_EXPERT_RE.search(name)

            if bucket_match is not None and parent_mod is not None:
                scale_kind = bucket_match.group(1)  # w1_svh or w2_suh
                bucket_idx = int(bucket_match.group(2))
                which = "w1" if scale_kind == "w1_svh" else "w2"
                r_idx_t = getattr(parent_mod, f"_{which}_expert_rate_idx", None)
                slot_t = getattr(parent_mod, f"_{which}_expert_slot", None)
                if r_idx_t is None or slot_t is None:
                    raise ValueError(
                        f"bucketed parameter {name!r} missing _{which}_expert_rate_idx / "
                        f"_{which}_expert_slot buffers on {parent_name!r}"
                    )
                r_cpu = r_idx_t.detach().cpu()
                s_cpu = slot_t.detach().cpu()
                if param.ndim != 2 or int(param.shape[1]) != int(layer_mask.shape[1]):
                    raise ValueError(
                        f"bucketed parameter {name!r} shape {tuple(param.shape)} "
                        f"incompatible with hidden_dim={layer_mask.shape[1]}"
                    )
                b_mask = torch.zeros(param.shape, dtype=torch.bool)
                eids = (r_cpu == bucket_idx).nonzero(as_tuple=False).squeeze(-1)
                if eids.numel() > 0:
                    slots = s_cpu[eids].long()
                    b_mask[slots] = layer_mask[eids.long()]
                matched.append((name, param, b_mask.to(device=param.device)))
                matched_layer_ids.add(layer_idx)
                continue

            if expert_match is not None and (
                name.endswith((".w1.svh", ".w2.suh", ".w1_svh", ".w2_suh"))
            ):
                eid = int(expert_match.group(1))
                if eid < 0 or eid >= int(layer_mask.shape[0]):
                    raise ValueError(
                        f"expert index {eid} in {name!r} out of range for "
                        f"dead_mask shape {tuple(layer_mask.shape)}"
                    )
                e_mask = layer_mask[eid]
                if tuple(param.shape) != tuple(e_mask.shape):
                    raise ValueError(
                        f"per-expert parameter {name!r} shape {tuple(param.shape)} "
                        f"does not match dead_mask expert slice {tuple(e_mask.shape)}"
                    )
                matched.append((name, param, e_mask.to(device=param.device)))
                matched_layer_ids.add(layer_idx)
                continue

            if name.endswith((".w1_svh", ".w2_suh", ".w1.svh", ".w2.suh")) or name in (
                "w1_svh",
                "w2_suh",
            ):
                if tuple(param.shape) != tuple(layer_mask.shape):
                    raise ValueError(
                        f"stacked MoE parameter {name!r} shape {tuple(param.shape)} "
                        f"does not match dead_mask layer {layer_idx} shape "
                        f"{tuple(layer_mask.shape)}"
                    )
                matched.append((name, param, layer_mask.to(device=param.device)))
                matched_layer_ids.add(layer_idx)

        if not matched:
            raise ValueError(
                f"dead_neuron_mask_path={path} matched 0 student w1_svh/w2_suh "
                f"parameters (moe_layers={moe_layers.tolist()})"
            )

        self._dead_pair_masks = matched
        locked_dead_channels = sum(
            int(layer_to_mask[lid].sum().item()) for lid in matched_layer_ids
        )
        locked_param_elements = sum(int(m.sum().item()) for _, _, m in matched)
        return {
            "path": str(path),
            "total_mask_layers": len(layer_to_mask),
            "matched_layers": len(matched_layer_ids),
            "matched_params": len(matched),
            "locked_dead_channels": locked_dead_channels,
            "locked_param_elements": locked_param_elements,
        }

    def _enforce_dead_pair_zero_weights(self) -> None:
        if not self._dead_pair_masks:
            return
        opt_state = self._optimizer.state if self._optimizer is not None else None
        with torch.no_grad():
            for _name, param, mask in self._dead_pair_masks:
                m = mask if mask.device == param.device else mask.to(param.device)
                param.data.masked_fill_(m, 0.0)
                if opt_state is not None and param in opt_state:
                    st = opt_state[param]
                    master = st.get("master")
                    if isinstance(master, Tensor) and tuple(master.shape) == tuple(m.shape):
                        master.masked_fill_(m.to(master.device), 0.0)

    def _zero_dead_pair_grads(self) -> None:
        if not self._dead_pair_masks:
            return
        with torch.no_grad():
            for _name, param, mask in self._dead_pair_masks:
                if param.grad is None:
                    continue
                m = mask if mask.device == param.grad.device else mask.to(param.grad.device)
                param.grad.masked_fill_(m, 0.0)

    # ------------------------------------------------------------------
    # Forward / evaluation helpers
    # ------------------------------------------------------------------
    def _call_model(
        self,
        model: nn.Module,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        *,
        force_no_aux: bool = False,
        return_hidden: bool = False,
    ) -> tuple[Tensor, dict[str, Any]]:
        accepts_mask = _forward_accepts(model, "attention_mask")
        accepts_return_aux = _forward_accepts(model, "return_aux")
        accepts_return_hidden = _forward_accepts(model, "return_hidden")

        no_aux = force_no_aux or (
            self.config.w_hmse == 0.0
            and self.config.w_router == 0.0
            and self.config.w_idx == 0.0
        )
        kwargs: dict[str, Any] = {}
        if accepts_mask:
            kwargs["attention_mask"] = attention_mask
        if accepts_return_aux and no_aux:
            kwargs["return_aux"] = False
        if return_hidden and accepts_return_hidden:
            kwargs["return_hidden"] = True
        out = model(input_ids, **kwargs)

        if isinstance(out, dict):
            primary_key = "hidden" if (return_hidden and "hidden" in out) else "logits"
            if primary_key not in out:
                raise TypeError(f"model returned a dict without a {primary_key!r} entry")
            primary = out[primary_key]
            aux = {k: v for k, v in out.items() if k != primary_key}
        elif isinstance(out, (tuple, list)):
            primary = out[0]
            aux = out[1] if len(out) > 1 and isinstance(out[1], dict) else {}
        else:
            primary = out
            aux = {}

        if not isinstance(primary, Tensor):
            label = "hidden" if return_hidden else "logits"
            raise TypeError(f"model {label} must be a Tensor, got {type(primary)!r}")
        return primary, aux

    def _move_batch(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        return {k: v.to(self.device) if isinstance(v, Tensor) else v for k, v in batch.items()}

    def _collect_eval_batches(self) -> list[dict[str, Tensor]]:
        limit = max(1, int(self.config.eval_batches))
        if self.eval_loader is not None:
            if isinstance(self.eval_loader, dict):
                raw_batches = [self.eval_loader]
            else:
                raw_batches = []
                for i, batch in enumerate(self.eval_loader):
                    raw_batches.append(batch)
                    if i + 1 >= limit:
                        break
        else:
            raw_batches = []
            for i, batch in enumerate(
                self.cache.iter_batches(
                    self.config.batch_size,
                    shuffle=False,
                    seed=self.config.seed,
                    device="cpu",
                )
            ):
                raw_batches.append(batch)
                if i + 1 >= limit:
                    break
        if not raw_batches:
            raise ValueError("No evaluation batches available for KLD evaluation")
        return raw_batches

    def _prepare_eval(self) -> list[dict[str, Any]]:
        batches = self._collect_eval_batches()
        items: list[dict[str, Any]] = []
        with torch.no_grad():
            for batch in batches:
                domain_raw = batch.get("domain")
                domain = str(domain_raw) if domain_raw else None
                if "shard_paths" in batch:
                    shard_paths = [Path(p) for p in batch["shard_paths"]]
                    if not shard_paths:
                        raise ValueError(f"eval domain {domain!r} has no shard_paths")
                    items.append(
                        {
                            "shard_paths": shard_paths,
                            "domain": domain,
                        }
                    )
                    continue
                ids_cpu = batch["input_ids"].detach().cpu()
                mask_raw = batch.get("attention_mask")
                mask_cpu = mask_raw.detach().cpu() if mask_raw is not None else None
                if "ref_logits" in batch:
                    ref_logits = batch["ref_logits"].detach().cpu()
                elif "full_logits" in batch:
                    ref_logits = batch["full_logits"].detach().cpu()
                elif self.teacher is not None:
                    ids_dev = ids_cpu.to(self.device)
                    mask_dev = mask_cpu.to(self.device) if mask_cpu is not None else None
                    ref_logits_dev, _ = self._call_model(
                        self.teacher, ids_dev, mask_dev, force_no_aux=True
                    )
                    ref_logits = ref_logits_dev.detach().cpu()
                else:
                    raise ValueError(
                        "Offline eval (teacher=None) requires 'full_logits' or "
                        "'ref_logits' in eval_loader batches"
                    )
                item: dict[str, Any] = {
                    "input_ids": ids_cpu,
                    "attention_mask": mask_cpu,
                    "ref_logits": ref_logits,
                    "domain": domain,
                }
                items.append(item)
        return items

    def _iter_eval_chunks(
        self, item: dict[str, Any]
    ) -> Iterator[tuple[Tensor, Tensor | None, Tensor]]:
        if "shard_paths" in item:
            from safetensors.torch import load_file

            for shard_path in item["shard_paths"]:
                tensors = load_file(str(shard_path), device="cpu")
                ids_all = tensors["input_ids"].long()
                mask_raw = tensors.get("attention_mask")
                mask_all = mask_raw.bool() if mask_raw is not None else None
                ref_all = tensors["full_logits"]
                del tensors
                yield ids_all, mask_all, ref_all
                del ids_all, mask_all, ref_all
        else:
            ids_all = item["input_ids"]
            mask_all = item["attention_mask"]
            ref_all = item["ref_logits"]
            assert ids_all is not None and ref_all is not None
            yield ids_all, mask_all, ref_all

    def _evaluate(self, items: list[dict[str, Any]]) -> dict[str, Any]:
        was_training = self.student.training
        self.student.eval()
        total_weight = 0.0
        kld_sum = 0.0
        top1_sum = 0.0
        asst_total_weight = 0.0
        asst_kld_sum = 0.0
        asst_top1_sum = 0.0
        domain_acc: dict[str, dict[str, float]] = {}
        micro_bs = max(1, int(self.config.eval_micro_batch_size))
        eval_prec_ctx = (
            strict_fp64_eval_mode()
            if self.config.eval_disable_tf32
            else nullcontext()
        )
        try:
            with eval_prec_ctx, patch_fp32_lm_head(self.student), torch.no_grad():
                for item in items:
                    domain = item.get("domain")
                    for ids_all, mask_all, ref_all in self._iter_eval_chunks(item):
                        n_rows = int(ids_all.shape[0])
                        for start in range(0, n_rows, micro_bs):
                            end = min(start + micro_bs, n_rows)
                            ids_cpu = ids_all[start:end].long()
                            mask_cpu = (
                                mask_all[start:end].bool()
                                if mask_all is not None
                                else None
                            )
                            ids = ids_cpu.to(self._input_device)
                            mask = (
                                mask_cpu.to(self._input_device)
                                if mask_cpu is not None
                                else None
                            )
                            cand_logits, _ = self._call_model(
                                self.student, ids, mask, force_no_aux=True
                            )
                            out_dev = cand_logits.device
                            ref_slice = ref_all[start:end].to(out_dev)
                            mask_out = mask.to(out_dev) if mask is not None else None
                            result = exact_fp64_kld(ref_slice, cand_logits, mask=mask_out)
                            if mask_out is not None:
                                weight = float(mask_out.to(torch.float32).sum().item())
                            else:
                                weight = float(ids.numel())

                            spans_cpu = compute_nemochonk_span_masks(ids_cpu, mask_cpu)
                            asst_mask = spans_cpu["assistant"]
                            asst_w = float(asst_mask.sum().item())
                            asst_res = (
                                exact_fp64_kld(
                                    ref_slice, cand_logits, mask=asst_mask.to(out_dev)
                                )
                                if asst_w > 0.0
                                else None
                            )
                            del ref_slice, cand_logits
                            if weight <= 0:
                                continue
                            total_weight += weight
                            kld_sum += result["kld"] * weight
                            top1_sum += result["top1"] * weight
                            if asst_res is not None:
                                asst_total_weight += asst_w
                                asst_kld_sum += asst_res["kld"] * asst_w
                                asst_top1_sum += asst_res["top1"] * asst_w
                            if domain:
                                acc = domain_acc.setdefault(
                                    str(domain),
                                    {
                                        "kld_sum": 0.0,
                                        "top1_sum": 0.0,
                                        "weight": 0.0,
                                        "asst_kld_sum": 0.0,
                                        "asst_top1_sum": 0.0,
                                        "asst_weight": 0.0,
                                    },
                                )
                                acc["kld_sum"] += result["kld"] * weight
                                acc["top1_sum"] += result["top1"] * weight
                                acc["weight"] += weight
                                if asst_res is not None:
                                    acc["asst_kld_sum"] += asst_res["kld"] * asst_w
                                    acc["asst_top1_sum"] += asst_res["top1"] * asst_w
                                    acc["asst_weight"] += asst_w
        finally:
            self.student.train(was_training)
        per_domain: dict[str, dict[str, float]] = {}
        for domain, acc in domain_acc.items():
            if acc["weight"] <= 0:
                continue
            dom_entry: dict[str, float] = {
                "kld": acc["kld_sum"] / acc["weight"],
                "top1": acc["top1_sum"] / acc["weight"],
                "tokens": acc["weight"],
            }
            if acc["asst_weight"] > 0:
                dom_entry["assistant_kld"] = acc["asst_kld_sum"] / acc["asst_weight"]
                dom_entry["assistant_top1"] = acc["asst_top1_sum"] / acc["asst_weight"]
                dom_entry["assistant_tokens"] = acc["asst_weight"]
            per_domain[domain] = dom_entry
        if (
            self.config.eval_weighting == "equal_domain"
            and per_domain
        ):
            kld = sum(value["kld"] for value in per_domain.values()) / len(per_domain)
            top1 = sum(value["top1"] for value in per_domain.values()) / len(per_domain)
        elif total_weight > 0:
            kld = kld_sum / total_weight
            top1 = top1_sum / total_weight
        else:
            kld = 0.0
            top1 = 0.0
        result_payload: dict[str, Any] = {"kld": kld, "top1": top1}
        asst_domains = [v for v in per_domain.values() if "assistant_kld" in v]
        if self.config.eval_weighting == "equal_domain" and asst_domains:
            result_payload["assistant_kld"] = (
                sum(v["assistant_kld"] for v in asst_domains) / len(asst_domains)
            )
            result_payload["assistant_top1"] = (
                sum(v["assistant_top1"] for v in asst_domains) / len(asst_domains)
            )
        elif asst_total_weight > 0:
            result_payload["assistant_kld"] = asst_kld_sum / asst_total_weight
            result_payload["assistant_top1"] = asst_top1_sum / asst_total_weight
        if per_domain:
            result_payload["per_domain"] = per_domain
        return result_payload

    # ------------------------------------------------------------------
    # Training helpers
    # ------------------------------------------------------------------
    def _build_loss_mask(
        self,
        ids_cpu: Tensor,
        attn_mask_cpu: Tensor | None,
        out_dev: torch.device,
        assistant_mask_cpu: Tensor | None = None,
    ) -> Tensor | None:
        pw = float(self.config.prompt_loss_weight)
        if pw >= 1.0:
            return attn_mask_cpu.to(out_dev) if attn_mask_cpu is not None else None
        if assistant_mask_cpu is not None:
            asst = assistant_mask_cpu.to(device=ids_cpu.device, dtype=torch.bool)
            all_m = (
                attn_mask_cpu.to(device=ids_cpu.device, dtype=torch.bool)
                if attn_mask_cpu is not None
                else torch.ones_like(asst, dtype=torch.bool)
            )
            if tuple(asst.shape) != tuple(all_m.shape):
                raise ValueError(
                    f"assistant_mask shape {tuple(asst.shape)} does not match "
                    f"input_ids shape {tuple(all_m.shape)}"
                )
            asst = asst & all_m
            prm = all_m & (~asst)
        else:
            spans = compute_nemochonk_span_masks(ids_cpu, attn_mask_cpu)
            asst = spans["assistant"]
            prm = spans["prompt"]
            all_m = spans["all"]
        all_f = all_m.to(torch.float32)
        weights = all_f
        if asst.ndim == 2:
            has_asst = asst.any(dim=1, keepdim=True)
            weighted = asst.to(torch.float32) + prm.to(torch.float32) * pw
            weights = torch.where(has_asst, weighted, weights)
            if self.config.normalize_loss_weights_per_seq:
                valid_count = all_f.sum(dim=1, keepdim=True)
                row_sum = (weights * all_f).sum(dim=1, keepdim=True)
                row_mean = row_sum / valid_count.clamp_min(1.0)
                safe_mean = torch.where(
                    row_mean > 0.0, row_mean, torch.ones_like(row_mean)
                )
                weights = torch.where(
                    valid_count > 0.0, (weights / safe_mean) * all_f, weights
                )
        else:
            if bool(asst.any()):
                weights = asst.to(torch.float32) + prm.to(torch.float32) * pw
            if self.config.normalize_loss_weights_per_seq:
                valid_count = all_f.sum()
                row_mean = (weights * all_f).sum() / valid_count.clamp_min(1.0)
                if float(valid_count.item()) > 0.0 and float(row_mean.item()) > 0.0:
                    weights = (weights / row_mean) * all_f
        return weights.to(out_dev)

    def _trim_right_padding(
        self, batch: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        if not self.config.trim_padding or "attention_mask" not in batch:
            return batch
        mask = batch["attention_mask"].bool()
        if mask.ndim != 2:
            return batch
        seq_len = int(mask.shape[1])
        mult = max(1, int(self.config.trim_multiple))
        if seq_len <= mult:
            return batch
        # Only trim pure right-padding (all 1s precede all 0s in every row).
        if not bool(
            (mask[:, :-1].to(torch.int8) >= mask[:, 1:].to(torch.int8)).all()
        ):
            return batch
        max_valid = int(mask.sum(dim=-1).max().item())
        if max_valid <= 0:
            return batch
        trim_len = min(seq_len, max(mult, ((max_valid + mult - 1) // mult) * mult))
        if trim_len >= seq_len:
            return batch
        stride = max(1, int(self.config.router_stride))
        r_trim = (trim_len + stride - 1) // stride
        trimmed: dict[str, Tensor] = {}
        for key, val in batch.items():
            if (
                isinstance(val, Tensor)
                and key in ("router_topk_ids", "router_topk_probs")
                and val.ndim == 4
            ):
                trimmed[key] = val[:, :, : min(r_trim, int(val.shape[2])), :]
            elif isinstance(val, Tensor) and val.ndim >= 2 and val.shape[1] == seq_len:
                trimmed[key] = val[:, :trim_len]
            else:
                trimmed[key] = val
        return trimmed

    def _training_step_loss(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict[str, Tensor]]:
        batch = self._trim_right_padding(batch)
        ids_raw = batch["input_ids"]
        mask_raw = batch.get("attention_mask")
        asst_raw = batch.get("assistant_mask")
        ids = ids_raw.to(self._input_device)
        mask = mask_raw.to(self._input_device) if mask_raw is not None else None

        chunked_kl_fn = _get_losses_attr("exact_chunked_sparse_kl")
        router_margin_kl_fn = _get_losses_attr("compute_router_margin_kl")
        use_chunked_hidden = (
            not self._has_custom_loss_fn
            and bool(self.config.freeze_lm_head)
            and float(self.config.w_tv) == 0.0
            and float(self.config.w_hmse) == 0.0
            and int(self.config.chunk_tokens) > 0
            and _forward_accepts(self.student, "return_hidden")
            and getattr(self.student, "lm_head", None) is not None
            and callable(chunked_kl_fn)
        )

        if use_chunked_hidden:
            final_hidden, aux = self._call_model(
                self.student, ids, mask, return_hidden=True
            )
            out_dev = final_hidden.device
            teacher_indices = batch["topk_indices"].to(out_dev)
            teacher_probs = batch["topk_probs"].to(out_dev)
            tail_mass_raw = batch.get("tail_mass")
            tail_mass_out = tail_mass_raw.to(out_dev) if tail_mass_raw is not None else None
            mask_out = self._build_loss_mask(
                ids_raw.detach().cpu(),
                mask_raw.detach().cpu() if mask_raw is not None else None,
                out_dev,
                assistant_mask_cpu=asst_raw.detach().cpu() if asst_raw is not None else None,
            )
            kl = chunked_kl_fn(
                final_hidden,
                self.student.lm_head,
                teacher_indices,
                teacher_probs,
                tail_mass_out,
                mask=mask_out,
                chunk_tokens=int(self.config.chunk_tokens),
            )
            zero = torch.zeros((), dtype=torch.float32, device=out_dev)
            router_student = _aux_get(aux, ("router_logits", "router_student"))
            idx_student = _aux_get(
                aux, ("idx_logits", "indexer_logits", "idx_student", "idx")
            )
            router_kl = zero
            if float(self.config.w_router) > 0.0 and router_student is not None:
                if (
                    "router_topk_ids" in batch
                    and "router_topk_probs" in batch
                    and callable(router_margin_kl_fn)
                ):
                    router_kl = _call_router_margin_kl(
                        router_margin_kl_fn,
                        router_student,
                        batch["router_topk_ids"].to(device=out_dev, dtype=torch.long),
                        batch["router_topk_probs"].to(out_dev),
                        tau=self.config.router_tau,
                        stride=int(self.config.router_stride),
                        mask=mask_raw.to(out_dev) if mask_raw is not None else None,
                    )
                else:
                    router_teacher = _extract_layer_tensors(batch, ("router_logits_L",))
                    kl_logits_fn = _get_losses_attr("_kl_logits")
                    if router_teacher is not None and callable(kl_logits_fn):
                        router_kl = kl_logits_fn(
                            router_student,
                            router_teacher,
                            out_dev,
                            tau=self.config.router_tau,
                        )
            idx_kl = zero
            if float(self.config.w_idx) > 0.0 and idx_student is not None:
                idx_teacher = _extract_layer_tensors(
                    batch, ("idx_logits_L", "indexer_logits_L", "idx_L")
                )
                idx_kl_fn = _get_losses_attr("_indexer_sparse_kl")
                if idx_teacher is not None and callable(idx_kl_fn):
                    idx_kl = idx_kl_fn(
                        idx_student,
                        idx_teacher,
                        out_dev,
                        vocab_chunk=int(self.config.vocab_chunk),
                    )
            total = (
                float(self.config.w_kl) * kl
                + float(self.config.w_router) * router_kl
                + float(self.config.w_idx) * idx_kl
            )
            return total, {
                "kl": kl.detach(),
                "tv": zero,
                "hmse": zero,
                "router_kl": router_kl.detach(),
                "idx_kl": idx_kl.detach(),
                "total": total.detach(),
            }

        student_logits, aux = self._call_model(self.student, ids, mask)
        out_dev = student_logits.device

        teacher_indices = batch["topk_indices"].to(out_dev)
        teacher_probs = batch["topk_probs"].to(out_dev)
        mask_out = self._build_loss_mask(
            ids_raw.detach().cpu(),
            mask_raw.detach().cpu() if mask_raw is not None else None,
            out_dev,
            assistant_mask_cpu=asst_raw.detach().cpu() if asst_raw is not None else None,
        )

        hidden_teacher = _extract_layer_tensors(batch, ("hidden_L",))
        router_teacher = _extract_layer_tensors(batch, ("router_logits_L",))
        idx_teacher = _extract_layer_tensors(
            batch, ("idx_logits_L", "indexer_logits_L", "idx_L")
        )

        hidden_student = _aux_get(aux, ("hidden", "hidden_states", "hidden_student"))
        router_student = _aux_get(aux, ("router_logits", "router_student"))
        idx_student = _aux_get(
            aux, ("idx_logits", "indexer_logits", "idx_student", "idx")
        )

        use_sparse_router_kl = (
            "router_topk_ids" in batch
            and "router_topk_probs" in batch
            and float(self.config.w_router) > 0.0
            and router_student is not None
            and callable(router_margin_kl_fn)
        )

        loss_kwargs: dict[str, Any] = {
            "mask": mask_out,
            "hidden_student": hidden_student,
            "hidden_teacher": hidden_teacher,
            "router_student": None if use_sparse_router_kl else router_student,
            "router_teacher": None if use_sparse_router_kl else router_teacher,
            "idx_student": idx_student,
            "idx_teacher": idx_teacher,
            "vocab_chunk": self.config.vocab_chunk,
        }
        tail_mass = batch.get("tail_mass")
        if tail_mass is not None:
            try:
                loss_sig = inspect.signature(self.loss_fn.forward)
                if "teacher_tail_mass" in loss_sig.parameters:
                    loss_kwargs["teacher_tail_mass"] = tail_mass.to(out_dev)
            except (TypeError, ValueError):
                pass

        total, metrics = self.loss_fn(
            student_logits,
            teacher_indices,
            teacher_probs,
            **loss_kwargs,
        )
        if use_sparse_router_kl:
            sparse_router_kl = _call_router_margin_kl(
                router_margin_kl_fn,
                router_student,
                batch["router_topk_ids"].to(device=out_dev, dtype=torch.long),
                batch["router_topk_probs"].to(out_dev),
                tau=self.config.router_tau,
                stride=int(self.config.router_stride),
                mask=mask_raw.to(out_dev) if mask_raw is not None else None,
            )
            total = total + float(self.config.w_router) * sparse_router_kl
            metrics["router_kl"] = sparse_router_kl.detach()
            metrics["total"] = total.detach()
        return total, metrics

    def _apply_wave(self, wave: int) -> None:
        freeze_lm_head = bool(self.config.freeze_lm_head)
        freeze_indexers = self._effective_freeze_indexers
        freeze_routers = self._effective_freeze_routers
        for module in self.student.modules():
            setter = getattr(module, "set_wave", None)
            if callable(setter):
                try:
                    params = inspect.signature(setter).parameters
                    accepts_kw = any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                    )
                    kwargs: dict[str, Any] = {}
                    if accepts_kw or "freeze_lm_head" in params:
                        kwargs["freeze_lm_head"] = freeze_lm_head
                    if accepts_kw or "freeze_indexers" in params:
                        kwargs["freeze_indexers"] = freeze_indexers
                    setter(wave, **kwargs)
                except (TypeError, ValueError):
                    setter(wave)
        unbound = getattr(self.student, "_unbound_param_ids", set())
        for name, param in self.student.named_parameters():
            if is_protected_key(name) or id(param) in unbound:
                param.requires_grad_(False)
                continue
            role = _param_role(name, param)
            if role == "lm_head":
                param.requires_grad_(not freeze_lm_head)
            elif role == "indexers":
                param.requires_grad_((not freeze_indexers) and (wave >= 2))
            elif role == "routers":
                param.requires_grad_((not freeze_routers) and (wave >= 2))
            else:
                param.requires_grad_(True)

    def _make_optimizer(self) -> torch.optim.Optimizer:
        roles: dict[str, list[nn.Parameter]] = {
            "suh": [],
            "svh": [],
            "dense": [],
            "carriers": [],
            "gdn_decay": [],
            "routers": [],
            "indexers": [],
            "lm_head": [],
        }
        unbound = getattr(self.student, "_unbound_param_ids", set())
        freeze_lm_head = bool(self.config.freeze_lm_head)
        freeze_indexers = self._effective_freeze_indexers
        freeze_routers = self._effective_freeze_routers
        for name, param in self.student.named_parameters():
            if is_protected_key(name) or id(param) in unbound:
                param.requires_grad_(False)
                continue
            role = _param_role(name, param)
            if role == "lm_head" and freeze_lm_head:
                param.requires_grad_(False)
                continue
            if role == "indexers" and freeze_indexers:
                param.requires_grad_(False)
                continue
            if role == "routers" and freeze_routers:
                param.requires_grad_(False)
                continue
            roles[role].append(param)

        eff_suh_lr = (
            float(self.config.suh_lr)
            if self.config.suh_lr is not None
            else float(self.config.suh_svh_lr)
        )
        eff_svh_lr = (
            float(self.config.svh_lr)
            if self.config.svh_lr is not None
            else float(self.config.suh_svh_lr)
        )
        lr_map = {
            "suh": eff_suh_lr,
            "svh": eff_svh_lr,
            "dense": self.config.dense_lr,
            "carriers": self.config.carrier_lr,
            "gdn_decay": self.config.gdn_decay_lr,
            "routers": self.config.router_lr,
            "indexers": self.config.indexer_lr,
            "lm_head": self.config.dense_lr,
        }
        groups: list[dict[str, Any]] = []
        for role in (
            "suh",
            "svh",
            "dense",
            "carriers",
            "gdn_decay",
            "routers",
            "indexers",
            "lm_head",
        ):
            if not roles[role]:
                continue
            if role == "dense" and self.config.w_rms_scale_dense_lr:
                base_lr = float(lr_map[role])
                for param in roles[role]:
                    w_rms = float(param.detach().float().pow(2).mean().sqrt().item())
                    eff_lr = min(base_lr, (base_lr / 0.04) * max(w_rms, 1e-6))
                    groups.append(
                        {
                            "params": [param],
                            "name": role,
                            "lr": eff_lr,
                            "base_lr": eff_lr,
                        }
                    )
            else:
                group_cfg: dict[str, Any] = {
                    "params": roles[role],
                    "name": role,
                    "lr": lr_map[role],
                    "base_lr": lr_map[role],
                }
                if role in ("suh", "svh"):
                    group_cfg["sparse_row_mask"] = True
                groups.append(group_cfg)
        if not groups:
            raise ValueError("student has no parameters to optimize")
        opt_type = self.config.optimizer_type
        if opt_type == "fp32_master":
            optimizer: torch.optim.Optimizer = FP32MasterAdamW(
                groups,
                lr=self.config.suh_svh_lr,
                weight_decay=self.config.weight_decay,
            )
        elif opt_type == "blockwise_8bit":
            optimizer = Blockwise8BitAdamW(
                groups,
                lr=self.config.suh_svh_lr,
                weight_decay=self.config.weight_decay,
            )
        else:
            all_cuda_same_dev = (
                not self._is_pipeline_parallel
                and self.device.type == "cuda"
                and all(
                    p.is_cuda and p.device == self.device
                    for g in groups
                    for p in g["params"]
                )
            )
            opt_kwargs: dict[str, Any] = {
                "lr": self.config.suh_svh_lr,
                "weight_decay": self.config.weight_decay,
            }
            if all_cuda_same_dev:
                opt_kwargs["fused"] = True
            optimizer = torch.optim.AdamW(groups, **opt_kwargs)
        self._optimizer = optimizer
        return optimizer

    @staticmethod
    def _allreduce_grads_bucketed(
        trainable: list[nn.Parameter],
        bucket_bytes: int = 64 * 1024 * 1024,
    ) -> None:
        if not dist.is_available() or not dist.is_initialized():
            return
        by_key: dict[tuple[torch.dtype, torch.device], list[Tensor]] = {}
        for p in trainable:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            key = (p.grad.dtype, p.grad.device)
            by_key.setdefault(key, []).append(p.grad)
        for grads in by_key.values():
            bucket: list[Tensor] = []
            cur_bytes = 0
            for g in grads:
                g_bytes = g.numel() * g.element_size()
                if bucket and cur_bytes + g_bytes > bucket_bytes:
                    flat = _flatten_dense_tensors(bucket)
                    dist.all_reduce(flat, op=dist.ReduceOp.AVG)
                    unflat = _unflatten_dense_tensors(flat, bucket)
                    for dst, src in zip(bucket, unflat, strict=True):
                        dst.copy_(src)
                    bucket = []
                    cur_bytes = 0
                bucket.append(g)
                cur_bytes += g_bytes
            if bucket:
                flat = _flatten_dense_tensors(bucket)
                dist.all_reduce(flat, op=dist.ReduceOp.AVG)
                unflat = _unflatten_dense_tensors(flat, bucket)
                for dst, src in zip(bucket, unflat, strict=True):
                    dst.copy_(src)

    @staticmethod
    def _lr_scale(step: int, total_steps: int, warmup_ratio: float) -> float:
        if total_steps <= 1:
            return 1.0
        if warmup_ratio > 0:
            min_wu = 5 if total_steps >= 10 else max(1, total_steps // 3)
            warmup_steps = min(
                total_steps - 1,
                max(min_wu, int(round(warmup_ratio * total_steps))),
            )
        else:
            warmup_steps = 0
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps + 1) / max(1, total_steps - warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return 0.1 + 0.9 * cosine

    def _batch_stream(self) -> Iterator[dict[str, Tensor]]:
        if self.cache.num_samples() <= 0:
            raise ValueError("TeacherTopKCache is empty; cannot train")
        batch_device: str | torch.device = (
            "cpu" if self._is_pipeline_parallel else self.device
        )
        epoch = 0
        global_idx = 0
        while True:
            for batch in self.cache.iter_batches(
                self.config.batch_size,
                shuffle=True,
                seed=self.config.seed + epoch,
                device=batch_device,
                group_by_length=bool(self.config.trim_padding),
                ddp_world_size=self.world_size,
            ):
                if self.world_size == 1 or (global_idx % self.world_size) == self.rank:
                    yield batch
                global_idx += 1
            epoch += 1

    def _log(self, record: dict[str, Any]) -> None:
        assert self._metrics_path is not None
        with self._metrics_path.open("a") as f:
            f.write(json.dumps(record) + "\n")

    def _snapshot_trainable_state(self) -> dict[str, Tensor]:
        unbound = getattr(self.student, "_unbound_param_ids", set())
        freeze_lm_head = bool(self.config.freeze_lm_head)
        freeze_indexers = self._effective_freeze_indexers
        freeze_routers = self._effective_freeze_routers
        state: dict[str, Tensor] = {}
        for name, param in self.student.named_parameters():
            if is_protected_key(name) or id(param) in unbound:
                continue
            role = _param_role(name, param)
            if role == "lm_head" and freeze_lm_head:
                continue
            if role == "indexers" and freeze_indexers:
                continue
            if role == "routers" and freeze_routers:
                continue
            state[name] = param.detach().cpu().clone()
        return state

    def _restore_trainable_state(self, state: dict[str, Tensor]) -> None:
        with torch.no_grad():
            params = dict(self.student.named_parameters())
            for name, value in state.items():
                if name in params:
                    target = params[name]
                    target.copy_(value.to(device=target.device, dtype=target.dtype))

    def _save_best_checkpoint(
        self,
        step: int,
        kld: float,
        top1: float,
        state_dict: dict[str, Tensor],
    ) -> None:
        save_dir = Path(self.config.save_dir)
        torch.save(
            {
                "step": step,
                "kld": kld,
                "top1": top1,
                "trainable_only": True,
                "state_dict": state_dict,
            },
            save_dir / "best_checkpoint.pt",
        )

    # ------------------------------------------------------------------
    # Public run loop
    # ------------------------------------------------------------------
    def run(self) -> dict[str, Any]:
        cfg = self.config
        if self.device.type == "cuda":
            torch.set_float32_matmul_precision("high")
        torch.manual_seed(cfg.seed)
        save_dir = Path(cfg.save_dir)
        if self._is_main:
            save_dir.mkdir(parents=True, exist_ok=True)
            self._metrics_path = save_dir / "metrics.jsonl"
            self._metrics_path.write_text("")

        if self._dead_pair_masks:
            self._enforce_dead_pair_zero_weights()
            if self._is_main and self._dead_pair_summary is not None:
                s = self._dead_pair_summary
                print(
                    f"[dead-pair-mask] startup zero enforced from {s['path']}: "
                    f"matched_layers={s['matched_layers']}/{s['total_mask_layers']} "
                    f"matched_params={s['matched_params']} "
                    f"locked_dead_channels={s['locked_dead_channels']:,} "
                    f"locked_param_elements={s['locked_param_elements']:,}",
                    flush=True,
                )

        eval_items = self._prepare_eval() if self._is_main else []

        def _select_score(metrics: dict[str, Any]) -> float:
            if cfg.best_metric == "assistant_kld" and "assistant_kld" in metrics:
                return float(metrics["assistant_kld"])
            return float(metrics["kld"])

        if self._is_main:
            pre_metrics = self._evaluate(eval_items)
            pre_kld = float(pre_metrics["kld"])
            pre_top1 = float(pre_metrics["top1"])
            best_score = _select_score(pre_metrics)
            best_kld = pre_kld
            best_top1 = pre_top1
            best_step = 0
            best_state = self._snapshot_trainable_state()
            pre_record: dict[str, Any] = {
                "type": "eval",
                "phase": "pre",
                "step": 0,
                "kld": pre_kld,
                "top1": pre_top1,
            }
            if "assistant_kld" in pre_metrics:
                pre_record["assistant_kld"] = float(pre_metrics["assistant_kld"])
                pre_record["assistant_top1"] = float(pre_metrics["assistant_top1"])
            if "per_domain" in pre_metrics:
                pre_record["per_domain"] = pre_metrics["per_domain"]
            self._log(
                pre_record
            )
            self._save_best_checkpoint(best_step, best_kld, best_top1, best_state)
        else:
            pre_metrics = {"kld": 0.0, "top1": 0.0}
            pre_kld = 0.0
            pre_top1 = 0.0
            best_score = 0.0
            best_kld = 0.0
            best_top1 = 0.0
            best_step = 0
            best_state = {}
        if self.world_size > 1 and dist.is_available() and dist.is_initialized():
            dist.barrier()

        total_steps = max(0, int(cfg.wave1_steps) + int(cfg.wave2_steps))
        final_metrics = pre_metrics
        steps_completed = 0
        tokens_seen = 0
        current_wave = 0

        if total_steps > 0:
            optimizer = self._make_optimizer()
            current_wave = 1 if cfg.wave1_steps > 0 else 2
            self._apply_wave(current_wave)
            self.student.train()
            stream = self._batch_stream()
            gradient_accumulation = max(1, int(cfg.grad_accum))

            for step in range(total_steps):
                wave = 1 if step < cfg.wave1_steps else 2
                if wave != current_wave:
                    self._apply_wave(wave)
                    current_wave = wave

                lr_scale = self._lr_scale(step, total_steps, cfg.warmup_ratio)
                if wave == 2 and cfg.wave2_steps > 0:
                    w2_step = step - int(cfg.wave1_steps)
                    router_scale = self._lr_scale(w2_step, int(cfg.wave2_steps), 0.1)
                else:
                    router_scale = lr_scale
                for group in optimizer.param_groups:
                    scale = (
                        router_scale
                        if group.get("name") in ("routers", "indexers")
                        else lr_scale
                    )
                    group["lr"] = group["base_lr"] * scale

                optimizer.zero_grad(set_to_none=True)
                accum_loss = 0.0
                accum_metrics: dict[str, float] = {}
                for _ in range(gradient_accumulation):
                    batch = next(stream)
                    loss, components = self._training_step_loss(batch)
                    (loss / gradient_accumulation).backward()
                    accum_loss += float(loss.detach()) / gradient_accumulation
                    for key, value in components.items():
                        accum_metrics[key] = accum_metrics.get(key, 0.0) + (
                            float(value) / gradient_accumulation
                        )
                    if "attention_mask" in batch:
                        real_tokens = int(
                            batch["attention_mask"].bool().sum().item()
                        )
                    else:
                        real_tokens = int(batch["input_ids"].numel())
                    tokens_seen += real_tokens * self.world_size

                trainable = [p for p in self.student.parameters() if p.requires_grad]
                if self.world_size > 1 and trainable:
                    self._allreduce_grads_bucketed(trainable)
                if self._dead_pair_masks:
                    self._zero_dead_pair_grads()
                grad_norm_by_family: dict[str, float] = {}
                if cfg.per_family_clip:
                    family_params: dict[str, list[nn.Parameter]] = {}
                    for group in optimizer.param_groups:
                        fam = str(group.get("name", "other"))
                        for p in group["params"]:
                            if p.requires_grad and p.grad is not None:
                                family_params.setdefault(fam, []).append(p)
                    sq_total = 0.0
                    for fam, params in family_params.items():
                        fnorm = float(
                            torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
                        )
                        grad_norm_by_family[fam] = fnorm
                        sq_total += fnorm * fnorm
                    grad_norm_value = math.sqrt(sq_total)
                elif trainable:
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        trainable, cfg.max_grad_norm
                    )
                    grad_norm_value = float(grad_norm)
                else:
                    grad_norm_value = 0.0
                is_finite = math.isfinite(grad_norm_value) and math.isfinite(
                    float(accum_loss)
                )
                if self.world_size > 1 and dist.is_available() and dist.is_initialized():
                    flag = torch.tensor(
                        [1 if is_finite else 0],
                        dtype=torch.int32,
                        device=self.device,
                    )
                    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
                    all_finite = bool(flag.item() == 1)
                else:
                    all_finite = is_finite
                skipped_nonfinite = False
                if all_finite:
                    optimizer.step()
                    if self._dead_pair_masks:
                        self._enforce_dead_pair_zero_weights()
                    steps_completed += 1
                    optimizer.zero_grad(set_to_none=True)
                else:
                    skipped_nonfinite = True
                    optimizer.zero_grad(set_to_none=True)

                if self._is_main:
                    record: dict[str, Any] = {
                        "type": "train",
                        "step": step + 1,
                        "wave": wave,
                        "lr_scale": lr_scale,
                        "loss": accum_loss,
                        "grad_norm": grad_norm_value,
                        "tokens_seen": tokens_seen,
                    }
                    if skipped_nonfinite:
                        record["skipped_nonfinite"] = True
                    if grad_norm_by_family:
                        record["grad_norm_by_family"] = grad_norm_by_family
                    for key, value in accum_metrics.items():
                        record[f"loss_{key}"] = value
                    self._log(record)

                if ((step + 1) % max(1, int(cfg.eval_every)) == 0) or (
                    step + 1 == total_steps
                ):
                    if self._is_main:
                        eval_metrics = self._evaluate(eval_items)
                        kld = float(eval_metrics["kld"])
                        top1 = float(eval_metrics["top1"])
                        score = _select_score(eval_metrics)
                        improved = score < best_score
                        if improved:
                            best_score = score
                            best_kld = kld
                            best_top1 = top1
                            best_step = step + 1
                            best_state = self._snapshot_trainable_state()
                            self._save_best_checkpoint(
                                best_step, best_kld, best_top1, best_state
                            )
                        final_metrics = eval_metrics
                        periodic_record: dict[str, Any] = {
                            "type": "eval",
                            "phase": "periodic",
                            "step": step + 1,
                            "wave": wave,
                            "kld": kld,
                            "top1": top1,
                            "best_kld": best_kld,
                            "best_metric": cfg.best_metric,
                            "best_score": best_score,
                            "best_step": best_step,
                            "improved": improved,
                        }
                        if "assistant_kld" in eval_metrics:
                            periodic_record["assistant_kld"] = float(
                                eval_metrics["assistant_kld"]
                            )
                            periodic_record["assistant_top1"] = float(
                                eval_metrics["assistant_top1"]
                            )
                        if "per_domain" in eval_metrics:
                            periodic_record["per_domain"] = eval_metrics["per_domain"]
                        self._log(
                            periodic_record
                        )
                    if self.world_size > 1 and dist.is_available() and dist.is_initialized():
                        dist.barrier()

            if self._is_main:
                self._restore_trainable_state(best_state)
                if self._dead_pair_masks:
                    self._enforce_dead_pair_zero_weights()
        self.student.eval()

        run_summary: dict[str, Any] = {
            "pre_kld": pre_kld,
            "best_kld": float(best_kld),
            "final_kld": float(final_metrics["kld"]),
            "pre_top1": pre_top1,
            "best_top1": float(best_top1),
            "steps_completed": steps_completed,
            "tokens_seen": tokens_seen,
            "best_step": best_step,
        }
        if self._dead_pair_summary is not None:
            run_summary["dead_pair_mask"] = dict(self._dead_pair_summary)
        return run_summary
