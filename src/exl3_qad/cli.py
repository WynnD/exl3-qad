"""Unified command-line entrypoint for exl3-qad."""

from __future__ import annotations

import argparse
import importlib
import json
import tempfile
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch
import yaml
from safetensors.torch import load_file as load_safetensors

from ._synthetic import make_smoke_setup
from .checkpoint_io import export_exl3_checkpoint
from .losses import exact_fp64_kld
from .pipeline import PIPELINE_STAGES, CampaignConfig, format_plan_json, plan_campaign, plan_stage
from .teacher_cache import TeacherTopKCache
from .trainer import EXL3QADTrainer, QADConfig


def _load_logits(path: str, key: str | None = None) -> torch.Tensor:
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".npy":
        arr = np.load(p, allow_pickle=False)
        return torch.as_tensor(arr)
    if suffix == ".npz":
        data = np.load(p, allow_pickle=False)
        if key is not None:
            return torch.as_tensor(data[key])
        return torch.as_tensor(data[data.files[0]])
    if suffix == ".safetensors":
        data = load_safetensors(str(p), device="cpu")
        if key is not None:
            return data[key]
        if "logits" in data:
            return data["logits"]
        return next(iter(data.values()))
    data = torch.load(p, map_location="cpu", weights_only=True)
    if isinstance(data, dict):
        if key is not None:
            return torch.as_tensor(data[key])
        if "logits" in data:
            return torch.as_tensor(data["logits"])
        for value in data.values():
            if isinstance(value, (torch.Tensor, np.ndarray)):
                return torch.as_tensor(value)
        raise ValueError(f"could not find a logits tensor in {path}")
    return torch.as_tensor(data)


def _load_updated_tensors(path: str) -> dict[str, torch.Tensor]:
    p = Path(path)
    if p.suffix.lower() == ".safetensors":
        return load_safetensors(str(p), device="cpu")
    data = torch.load(p, map_location="cpu", weights_only=True)
    if not isinstance(data, dict):
        raise ValueError(f"updated tensor file {path} must contain a dict")
    return {k: torch.as_tensor(v) for k, v in data.items()}


def _cmd_smoke(args: argparse.Namespace) -> int:
    del args
    with tempfile.TemporaryDirectory(prefix="exl3_qad_smoke_") as tmp:
        tmp_path = Path(tmp)
        teacher, student, cache, config, eval_loader = make_smoke_setup(
            save_dir=tmp_path / "out",
            cache_dir=tmp_path / "cache",
        )
        trainer = EXL3QADTrainer(
            student,
            teacher,
            cache,
            config,
            device="cpu",
            eval_loader=eval_loader,
        )
        result = trainer.run()
    pre = result["pre_kld"]
    post = result["best_kld"]
    reduction = 1.0 - (post / pre if pre > 0 else 0.0)
    print(f"EXL3 QAD smoke pre_kld -> post_kld: {pre:.6f} -> {post:.6f}")
    print(
        f"KLD reduction: {reduction:.2%}, top1: {result['pre_top1']:.4f} -> "
        f"{result['best_top1']:.4f}, steps: {result['steps_completed']}, "
        f"best_step: {result['best_step']}"
    )
    if not post < pre:
        print("ERROR: smoke run did not reduce KLD")
        return 1
    return 0


def _cmd_eval_kld(args: argparse.Namespace) -> int:
    ref = _load_logits(args.ref, args.ref_key)
    cand = _load_logits(args.cand, args.cand_key)
    mask = _load_logits(args.mask) if args.mask else None
    if mask is not None:
        mask = mask.bool() if mask.dtype != torch.bool else mask
    result = exact_fp64_kld(ref, cand, mask=mask, nucleus_p=args.nucleus_p)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    updated = _load_updated_tensors(args.updated)
    manifest = None
    if args.manifest:
        manifest = json.loads(Path(args.manifest).read_text())
    summary = export_exl3_checkpoint(
        args.src,
        args.dst,
        updated,
        qad_manifest=manifest,
        allow_new_keys=args.allow_new_keys,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _candidate_config_fields() -> set[str]:
    return {f.name for f in fields(QADConfig)}


def _cmd_train(args: argparse.Namespace) -> int:
    raw: dict = {}
    if args.config:
        loaded = yaml.safe_load(Path(args.config).read_text())
        if not isinstance(loaded, dict):
            raise ValueError("training config YAML must be a mapping")
        raw = loaded

    cfg_kwargs = {k: v for k, v in raw.items() if k in _candidate_config_fields()}
    if args.save_dir:
        cfg_kwargs["save_dir"] = args.save_dir
    if args.eval_batches is not None:
        cfg_kwargs["eval_batches"] = args.eval_batches
    config = QADConfig(**cfg_kwargs)

    cache_dir = args.cache or raw.get("cache") or raw.get("cache_dir")
    if not cache_dir:
        raise ValueError("train requires --cache or a 'cache'/'cache_dir' entry in config")
    builder_spec = args.model_builder or raw.get("model_builder")
    if not builder_spec:
        raise ValueError(
            "train requires --model-builder MODULE:FUNCTION returning "
            "(student, teacher) or a 'model_builder' config entry"
        )
    module_name, func_name = builder_spec.split(":", 1)
    builder = getattr(importlib.import_module(module_name), func_name)
    cache = TeacherTopKCache(cache_dir)
    try:
        built = builder(cache=cache, config=config, device=args.device)
    except TypeError:
        built = builder()
    if isinstance(built, dict):
        student = built["student"]
        teacher = built["teacher"]
        eval_loader = built.get("eval_loader")
    else:
        student, teacher = built[:2]
        eval_loader = None
    trainer = EXL3QADTrainer(
        student,
        teacher,
        cache,
        config,
        device=args.device,
        eval_loader=eval_loader,
    )
    result = trainer.run()
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def _cmd_stage(args: argparse.Namespace) -> int:
    cfg = CampaignConfig.from_yaml(args.config)
    plan = plan_stage(cfg, args.command)
    print(format_plan_json(plan))
    if not args.dry_run:
        raise NotImplementedError(
            f"CLI stage {args.command!r} currently operates as a declarative planner; "
            f"pass --dry-run to validate and emit the stage plan, or invoke the stage "
            f"Python API (exl3_qad.{args.command.replace('-', '_')}) directly for GPU execution"
        )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    cfg = CampaignConfig.from_yaml(args.config)
    stages = (
        [s.strip() for s in args.stages.split(",") if s.strip()]
        if args.stages
        else None
    )
    plan = plan_campaign(cfg, stages=stages)
    print(format_plan_json(plan))
    if not args.dry_run:
        raise NotImplementedError(
            f"CLI campaign runner for {cfg.name!r} currently operates as a declarative planner; "
            f"pass --dry-run to validate and emit the multi-stage plan, or invoke the stage "
            f"Python APIs directly for GPU execution"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="exl3-qad",
        description="Unified model-agnostic EXL3 PTQ + QAD pipeline CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # Declarative pipeline stage planner subcommands
    for stage_name in PIPELINE_STAGES:
        p_st = sub.add_parser(
            stage_name,
            help=f"validate and plan the {stage_name!r} pipeline stage from a campaign YAML",
        )
        p_st.add_argument("--config", required=True, help="Path to campaign YAML file")
        p_st.add_argument(
            "--dry-run",
            action="store_true",
            help="Validate config and print the stage execution plan without running GPUs",
        )
        p_st.set_defaults(func=_cmd_stage)

    p_run = sub.add_parser(
        "run",
        help="validate and plan a full multi-stage campaign from a declarative YAML config",
    )
    p_run.add_argument("--config", required=True, help="Path to campaign YAML file")
    p_run.add_argument(
        "--stages",
        default=None,
        help="Optional comma-separated subset of stages (data,cache,mckp,ptq,qad,serve-bundle,eval)",
    )
    p_run.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config and print the full multi-stage plan without running GPUs",
    )
    p_run.set_defaults(func=_cmd_run)

    # Backward-compatible low-level subcommands
    p_smoke = sub.add_parser(
        "smoke",
        help="run a synthetic CPU 2-Wave (scale/backbone then router-unfreeze) QAD smoke test",
    )
    p_smoke.set_defaults(func=_cmd_smoke)

    p_eval = sub.add_parser("eval-kld", help="compute exact FP64 KLD between logit files")
    p_eval.add_argument("--ref", required=True)
    p_eval.add_argument("--cand", required=True)
    p_eval.add_argument("--ref-key", default=None)
    p_eval.add_argument("--cand-key", default=None)
    p_eval.add_argument("--mask", default=None)
    p_eval.add_argument("--nucleus-p", type=float, default=0.95)
    p_eval.set_defaults(func=_cmd_eval_kld)

    p_export = sub.add_parser("export", help="export a lossless updated EXL3 checkpoint")
    p_export.add_argument("--src", required=True)
    p_export.add_argument("--dst", required=True)
    p_export.add_argument("--updated", required=True)
    p_export.add_argument("--manifest", default=None)
    p_export.add_argument("--allow-new-keys", action="store_true")
    p_export.set_defaults(func=_cmd_export)

    p_train = sub.add_parser("train", help="run offline QAD training against a top-K cache")
    p_train.add_argument("--config", default=None)
    p_train.add_argument("--cache", default=None)
    p_train.add_argument("--save-dir", default=None)
    p_train.add_argument("--model-builder", default=None)
    p_train.add_argument("--device", default="cpu")
    p_train.add_argument("--eval-batches", type=int, default=None)
    p_train.set_defaults(func=_cmd_train)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
