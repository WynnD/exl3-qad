"""Declarative YAML campaign schema, validation, and unified stage planner."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .adapters import get_adapter

PIPELINE_STAGES: tuple[str, ...] = (
    "data",
    "cache",
    "mckp",
    "ptq",
    "qad",
    "serve-bundle",
    "eval",
)


@dataclass(frozen=True)
class CampaignConfig:
    """Validated declarative configuration for an end-to-end EXL3 PTQ + QAD campaign."""

    name: str
    adapter: str
    teacher_dir: Path
    work_dir: Path
    devices: tuple[str, ...] = ("cuda:0", "cuda:1")
    data: dict[str, Any] = field(default_factory=dict)
    cache: dict[str, Any] = field(default_factory=dict)
    mckp: dict[str, Any] = field(default_factory=dict)
    ptq: dict[str, Any] = field(default_factory=dict)
    qad: dict[str, Any] = field(default_factory=dict)
    serve_bundle: dict[str, Any] = field(default_factory=dict)
    eval: dict[str, Any] = field(default_factory=dict)
    ops: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> CampaignConfig:
        if not isinstance(raw, Mapping):
            raise ValueError("campaign config must be a YAML mapping")
        for req in ("name", "adapter", "teacher_dir", "work_dir"):
            if req not in raw or not str(raw[req]).strip():
                raise ValueError(f"campaign config missing required field {req!r}")

        adapter_name = str(raw["adapter"]).strip()
        # Validate adapter is registered (supports aliases)
        resolved = get_adapter(adapter_name)

        devs_raw = raw.get("devices", ["cuda:0"])
        if isinstance(devs_raw, str):
            devices = tuple(d.strip() for d in devs_raw.split(",") if d.strip())
        elif isinstance(devs_raw, (list, tuple)):
            devices = tuple(str(d).strip() for d in devs_raw if str(d).strip())
        else:
            raise ValueError("devices must be a list of device strings or comma-separated string")
        if not devices:
            raise ValueError("devices must be non-empty")

        cfg = cls(
            name=str(raw["name"]).strip(),
            adapter=resolved.name,
            teacher_dir=Path(str(raw["teacher_dir"])),
            work_dir=Path(str(raw["work_dir"])),
            devices=devices,
            data=dict(raw.get("data") or {}),
            cache=dict(raw.get("cache") or {}),
            mckp=dict(raw.get("mckp") or {}),
            ptq=dict(raw.get("ptq") or {}),
            qad=dict(raw.get("qad") or {}),
            serve_bundle=dict(raw.get("serve_bundle") or {}),
            eval=dict(raw.get("eval") or {}),
            ops=dict(raw.get("ops") or {}),
        )
        cfg.validate()
        return cfg

    @classmethod
    def from_yaml(cls, path: str | Path) -> CampaignConfig:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"campaign config not found: {p}")
        loaded = yaml.safe_load(p.read_text(encoding="utf-8"))
        return cls.from_mapping(loaded)

    def validate(self) -> None:
        # Ensure adapter exists
        get_adapter(self.adapter)

        # Validate cache settings
        if self.cache:
            if int(self.cache.get("seq_len", 4096)) <= 0:
                raise ValueError("cache.seq_len must be > 0")
            if int(self.cache.get("topk", 128)) <= 0:
                raise ValueError("cache.topk must be > 0")
            if int(self.cache.get("pass_group_size", 1)) < 1:
                raise ValueError("cache.pass_group_size must be >= 1")

        # Validate MCKP settings (optional for dense models)
        if self.mckp and self.mckp.get("enabled", True):
            target_bpw = self.mckp.get("target_bpw")
            if target_bpw is not None and float(target_bpw) <= 0.0:
                raise ValueError("mckp.target_bpw must be > 0")
            if int(self.mckp.get("min_rate_idx", 0)) < 0:
                raise ValueError("mckp.min_rate_idx must be >= 0")

        # Validate QAD settings
        if self.qad:
            if float(self.qad.get("prompt_loss_weight", 1.0)) < 0.0:
                raise ValueError("qad.prompt_loss_weight must be >= 0")
            if int(self.qad.get("total_steps", 1)) <= 0:
                raise ValueError("qad.total_steps must be > 0")


def plan_stage(cfg: CampaignConfig, stage: str) -> dict[str, Any]:
    """Produce a deterministic dry-run execution plan for a single pipeline stage."""
    if stage not in PIPELINE_STAGES:
        raise ValueError(f"unknown stage {stage!r}; expected one of {PIPELINE_STAGES}")

    adapter = get_adapter(cfg.adapter)
    wd = cfg.work_dir

    if stage == "data":
        return {
            "stage": "data",
            "adapter": adapter.name,
            "out_data_dir": str(wd / "data"),
            "out_ptq_cal": str(wd / "ptq-cal" / "eidocal_55_20_25.safetensors"),
            "target_tokens": int(cfg.data.get("target_tokens", 25_000_000)),
            "eidocal_active_tokens": int(cfg.data.get("eidocal_active_tokens", 1_100_000)),
            "source_weights": cfg.data.get(
                "source_weights", {"opd": 0.50, "canonical": 0.37, "prose": 0.13}
            ),
            "per_file_cap_multiplier": 1.0,
            "in_stream_license_filter": True,
        }

    if stage == "cache":
        return {
            "stage": "cache",
            "adapter": adapter.name,
            "teacher_dir": str(cfg.teacher_dir),
            "out_cache_dir": str(wd / "teacher_cache"),
            "devices": list(cfg.devices),
            "launcher_mode": "independent_os_processes",
            "pinned_slab_gib": float(cfg.cache.get("pinned_slab_gib", 6.0)),
            "seq_len": int(cfg.cache.get("seq_len", 4096)),
            "topk": int(cfg.cache.get("topk", 128)),
            "router_topk": int(cfg.cache.get("router_topk", 16)),
            "pass_group_size": int(cfg.cache.get("pass_group_size", 2)),
            "eval_pack_mode": str(cfg.cache.get("eval_pack_mode", "intact")),
        }

    if stage == "mckp":
        enabled = bool(cfg.mckp.get("enabled", True))
        return {
            "stage": "mckp",
            "enabled": enabled,
            "adapter": adapter.name,
            "out_recipe_yaml": str(wd / "recipes" / f"{cfg.name}_bf16bb.yaml"),
            "target_bpw": cfg.mckp.get("target_bpw"),
            "prob_power": float(cfg.mckp.get("prob_power", 0.30)),
            "min_rate_idx": int(cfg.mckp.get("min_rate_idx", 0)),
            "protect_boundaries": bool(cfg.mckp.get("protect_boundaries", True)),
            "uniform_fast_path_eligible": bool(cfg.mckp.get("uniform_rate_idx") is not None),
        }

    if stage == "ptq":
        return {
            "stage": "ptq",
            "adapter": adapter.name,
            "teacher_dir": str(cfg.teacher_dir),
            "cal_data": str(wd / "ptq-cal" / "eidocal_55_20_25.safetensors"),
            "recipe_yaml": str(wd / "recipes" / f"{cfg.name}_bf16bb.yaml"),
            "out_ptq_dir": str(wd / "models" / f"{cfg.name}-ptq-bf16bb"),
            "dead_pair_zeroing": bool(cfg.ptq.get("dead_pair_zeroing", False)),
            "refit_scale_guard_ratio": float(cfg.ptq.get("refit_scale_guard_ratio", 8.0)),
            "checkpoint_interval_sec": int(cfg.ptq.get("checkpoint_interval_sec", 86400)),
            "ldlq_blk_k": int(cfg.ptq.get("ldlq_blk_k", 32)),
        }

    if stage == "qad":
        return {
            "stage": "qad",
            "adapter": adapter.name,
            "ptq_dir": str(wd / "models" / f"{cfg.name}-ptq-bf16bb"),
            "cache_dir": str(wd / "teacher_cache"),
            "out_qad_dir": str(wd / "models" / f"{cfg.name}-qad-bf16bb"),
            "devices": list(cfg.devices),
            "total_steps": int(cfg.qad.get("total_steps", 100)),
            "suh_lr": float(
                cfg.qad.get(
                    "suh_lr",
                    adapter.default_family_lrs().get(
                        "expert_suh", adapter.default_family_lrs().get("mlp_suh", 1e-5)
                    ),
                )
            ),
            "svh_lr": float(
                cfg.qad.get(
                    "svh_lr",
                    adapter.default_family_lrs().get(
                        "expert_svh", adapter.default_family_lrs().get("mlp_svh", 2.5e-4)
                    ),
                )
            ),
            "prompt_loss_weight": float(cfg.qad.get("prompt_loss_weight", 1.0)),
            "router_kl_weight": float(cfg.qad.get("router_kl_weight", 0.02)),
            "use_fp8_optimizer": bool(cfg.qad.get("use_fp8_optimizer", True)),
            "max_grad_norm_per_family": float(cfg.qad.get("max_grad_norm_per_family", 0.5)),
        }

    if stage == "serve-bundle":
        return {
            "stage": "serve-bundle",
            "adapter": adapter.name,
            "src_qad_dir": str(wd / "models" / f"{cfg.name}-qad-bf16bb"),
            "out_serving_dir": str(wd / "models" / f"{cfg.name}-serving"),
            "dense_bits": float(cfg.serve_bundle.get("dense_bits", 5.0)),
            "head_bits": float(cfg.serve_bundle.get("head_bits", 5.0)),
            "dense_requant_suffixes": list(adapter.dense_requant_suffixes()),
            "transplant_mtp": bool(cfg.serve_bundle.get("transplant_mtp", True)),
        }

    # stage == "eval"
    return {
        "stage": "eval",
        "adapter": adapter.name,
        "serving_dir": str(wd / "models" / f"{cfg.name}-serving"),
        "cache_dir": str(wd / "teacher_cache"),
        "fp64_tf32_disabled": True,
        "ood_domains": list(cfg.eval.get("ood_domains", ["code", "reasoning", "tool_use", "prose"])),
        "gpqa_items": int(cfg.eval.get("gpqa_items", 24)),
        "long_context_seq_len": int(cfg.eval.get("long_context_seq_len", 8192)),
        "max_serving_delta_nats": float(cfg.eval.get("max_serving_delta_nats", 0.01)),
    }


def plan_campaign(
    cfg: CampaignConfig,
    *,
    stages: tuple[str, ...] | list[str] | None = None,
) -> dict[str, Any]:
    """Build a complete multi-stage dry-run plan for a campaign YAML."""
    selected = tuple(stages) if stages is not None else PIPELINE_STAGES
    return {
        "campaign": cfg.name,
        "adapter": cfg.adapter,
        "teacher_dir": str(cfg.teacher_dir),
        "work_dir": str(cfg.work_dir),
        "devices": list(cfg.devices),
        "gpu_fence_enabled": bool(cfg.ops.get("gpu_fence", {}).get("enabled", False)),
        "dashboard_enabled": bool(cfg.ops.get("dashboard", {}).get("enabled", False)),
        "stages": [plan_stage(cfg, st) for st in selected],
    }


def format_plan_json(plan: Mapping[str, Any]) -> str:
    return json.dumps(plan, indent=2, sort_keys=False)
