"""Comprehensive CPU-only tests for the unified model-agnostic EXL3 PTQ+QAD pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from exl3_qad import adapters, data, eval as eval_mod, mckp, ops, pipeline, qad, serving, teacher
from exl3_qad.cli import main as cli_main

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Adapter registry & auto-detection
# ---------------------------------------------------------------------------


def test_adapter_registry_and_auto_detect(tmp_path: Path) -> None:
    names = adapters.list_adapters()
    assert {"mistral5", "muse_glimmer", "qwen38"}.issubset(set(names))
    assert adapters.get_adapter("qfn").name == "qwen38"
    assert adapters.get_adapter("nemochonk").name == "mistral5"
    assert adapters.get_adapter("glimmer").name == "muse_glimmer"

    synthetic_configs = {
        "qwen38": {
            "model_type": "qwen4_exp",
            "text_config": {
                "hidden_size": 256,
                "num_hidden_layers": 4,
                "vocab_size": 1024,
                "num_experts": 16,
                "num_experts_per_tok": 2,
                "hc_count": 4,
                "ple_layer_ids": [2],
                "indexer_budget": 2048,
            },
        },
        "muse_glimmer": {
            "model_type": "muse_glimmer",
            "text_config": {
                "hidden_size": 256,
                "num_hidden_layers": 6,
                "vocab_size": 1024,
                "output_multiplier": 1.2,
                "final_logit_softcapping": 30.0,
            },
        },
        "mistral5": {
            "model_type": "nemochonk",
            "text_config": {
                "hidden_size": 256,
                "num_hidden_layers": 4,
                "vocab_size": 1024,
                "hybrid_layer_pattern": "M-M*EM",
                "gdp_n_qk_heads": 8,
                "moe_num_experts": 16,
                "moe_num_experts_per_tok": 2,
                "wide_residual_num_streams": 3,
            },
        },
    }

    for expected_name, raw_cfg in synthetic_configs.items():
        mdir = tmp_path / expected_name
        mdir.mkdir()
        (mdir / "config.json").write_text(json.dumps(raw_cfg), encoding="utf-8")
        det = adapters.auto_detect_adapter(mdir)
        assert det.name == expected_name
        arch = det.parse_arch_config(raw_cfg)
        summary = det.arch_summary(arch)
        assert summary.adapter_name == expected_name
        assert summary.hidden_size == 256
        assert summary.vocab_size == 1024
        assert det.dense_requant_suffixes()
        assert det.default_family_lrs()

    # Unknown config fails closed
    unknown_dir = tmp_path / "unknown"
    unknown_dir.mkdir()
    (unknown_dir / "config.json").write_text(json.dumps({"model_type": "mystery"}), encoding="utf-8")
    with pytest.raises(ValueError, match="no registered adapter matched"):
        adapters.auto_detect_adapter(unknown_dir)


def test_adapter_span_masks_and_glimmer_softcap() -> None:
    q_ad = adapters.get_adapter("qwen38")
    tids = q_ad.resolve_span_token_ids()
    seq = torch.tensor(
        [[10, tids["im_start"], tids["assistant"], tids["newline"], 42, tids["im_end"], 99]],
        dtype=torch.long,
    )
    masks = q_ad.compute_span_masks(seq)
    assert masks["assistant"][0].tolist() == [False, False, False, True, True, False, False]
    assert masks["prompt"][0].tolist() == [True, True, True, False, False, True, True]

    g_ad = adapters.get_adapter("muse_glimmer")
    arch = g_ad.parse_arch_config({"output_multiplier": 0.5, "final_logit_softcapping": 10.0})
    h = torch.randn(2, 4, 16)
    w = torch.randn(32, 16)
    logits = g_ad.apply_lm_head_fp32(h, w, arch_cfg=arch)
    expected = torch.tanh((F.linear(h, w) * 0.5) / 10.0) * 10.0
    assert torch.allclose(logits, expected, atol=1e-5)


# ---------------------------------------------------------------------------
# 2. Pinned-slab allocator, pass-group accounting, crash-resume & batched PLE
# ---------------------------------------------------------------------------


def test_pinned_slab_alignment_cursor_and_fallback() -> None:
    # 512-byte slab, 64-byte alignment
    alloc = teacher.PinnedSlabAllocator(slab_bytes=512, alignment=64, pin_memory=False)
    t1 = torch.arange(5, dtype=torch.bfloat16)  # 10 bytes -> cursor 10
    v1 = alloc.allocate_and_copy(t1)
    assert alloc.cursor == 10
    assert torch.equal(v1, t1)

    t2 = torch.arange(16, dtype=torch.float32)  # 64 bytes -> aligned to 64, cursor 128
    v2 = alloc.allocate_and_copy(t2)
    assert alloc.cursor == 128
    assert torch.equal(v2, t2)

    # Oversized tensor (1024 bytes > remaining slab) triggers clean fallback
    big = torch.ones(256, dtype=torch.float32)
    v_big = alloc.allocate_and_copy(big)
    assert torch.equal(v_big, big)
    assert alloc.cursor == 128  # unchanged on fallback

    # Full layer stage_state_dict resets cursor and preserves FP32 A_log / dt_bias
    sd = {
        "linear_attn.A_log": torch.ones(4, dtype=torch.float32),
        "linear_attn.dt_bias": torch.ones(4, dtype=torch.float32) * 2.0,
        "mlp.proj.weight": torch.ones(8, 8, dtype=torch.float32),
    }
    staged, stats = alloc.stage_state_dict(sd, default_dtype=torch.bfloat16)
    assert staged["linear_attn.A_log"].dtype == torch.float32
    assert staged["linear_attn.dt_bias"].dtype == torch.float32
    assert staged["mlp.proj.weight"].dtype == torch.bfloat16
    assert stats.slab_tensor_count == 3
    assert stats.fallback_tensor_count == 0


def test_pass_group_accounting_atomic_writes_and_crash_resume(tmp_path: Path) -> None:
    train_dir = tmp_path / "train"
    specs, shard_names = teacher.build_pass_specs(
        total_seqs=20, pass_seqs=6, shard_seqs=4, train_dir=train_dir
    )
    # 4 passes: [0:6] (2 shards), [6:12] (2 shards), [12:18] (2 shards), [18:20] (1 shard)
    assert len(specs) == 4
    assert len(shard_names) == 7

    # Worker 0 owns passes 0 and 2; group_size=2 groups them together
    pending_w0 = teacher.pending_passes_for_worker(
        specs, worker_rank=0, worker_world=2, resume=True, require_router_stats=True
    )
    assert [s.pass_num for s in pending_w0] == [0, 2]
    groups = teacher.group_pending_passes(pending_w0, pass_group_size=2)
    assert len(groups) == 1
    seq_gids = teacher.build_seq_group_ids(groups[0])
    assert seq_gids == [0] * 6 + [1] * 6

    # Commit group outputs atomically (shards + per-pass stats)
    outputs = {
        "input_ids": torch.arange(12 * 8, dtype=torch.int32).view(12, 8),
        "attention_mask": torch.ones((12, 8), dtype=torch.uint8),
    }
    hit_counts = torch.tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], dtype=torch.int64)
    prob_mass = torch.tensor([[[0.2, 0.8], [0.4, 0.6]], [[0.5, 0.5], [0.9, 0.1]]], dtype=torch.float64)
    teacher.commit_pass_group_outputs(
        group=groups[0],
        outputs=outputs,
        train_dir=train_dir,
        shard_seqs=4,
        hit_counts=hit_counts,
        prob_mass=prob_mass,
    )

    # On resume, worker 0 has 0 pending passes
    assert (
        teacher.pending_passes_for_worker(
            specs, worker_rank=0, worker_world=2, resume=True, require_router_stats=True
        )
        == []
    )

    # Simulate crash before stats file written for pass 2 -> pass 2 must be re-queued!
    specs[2].stats_path.unlink()
    requeued = teacher.pending_passes_for_worker(
        specs, worker_rank=0, worker_world=2, resume=True, require_router_stats=True
    )
    assert [s.pass_num for s in requeued] == [2]

    # Merge stats across passes 0 and 2 after restoring pass 2 stats
    teacher.write_pass_stats_atomic(specs[2].stats_path, hit_counts=hit_counts[1], prob_mass=prob_mass[1])
    merged = teacher.merge_pass_stats(
        [specs[0].stats_path, specs[2].stats_path],
        out_path=train_dir / "expert_stats_merged.safetensors",
    )
    assert torch.equal(merged["hit_counts"], hit_counts.sum(dim=0))
    assert torch.allclose(merged["prob_mass"], prob_mass.sum(dim=0))
    reloaded = load_file(str(train_dir / "expert_stats_merged.safetensors"))
    assert torch.equal(reloaded["hit_counts"], merged["hit_counts"])


def test_trimmed_batched_ple_preserves_original_order() -> None:
    input_ids = torch.tensor([[1, 2, 0, 0], [3, 4, 5, 6], [7, 8, 9, 0]], dtype=torch.long)
    attn_mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1], [1, 1, 1, 0]], dtype=torch.uint8)

    def _dummy_ple(history: torch.Tensor) -> torch.Tensor:
        # Strip context_len=2 prefix and embed token id as scalar feature
        core = history[:, 2:].to(torch.bfloat16)
        return core.unsqueeze(-1).expand(-1, -1, 4)

    embeds = teacher.precompute_trimmed_ple_batched(
        input_ids, attn_mask, eos_token_id=99, context_len=2, ple_forward_fn=_dummy_ple, batch_size=2
    )
    assert [e.shape for e in embeds] == [(2, 4), (4, 4), (3, 4)]
    assert embeds[0][:, 0].tolist() == [1.0, 2.0]
    assert embeds[1][:, 0].tolist() == [3.0, 4.0, 5.0, 6.0]
    assert embeds[2][:, 0].tolist() == [7.0, 8.0, 9.0]


# ---------------------------------------------------------------------------
# 3. Canonical-v2 data sampling, license filter, EidoCal & QC
# ---------------------------------------------------------------------------


def test_data_sampling_per_file_cap_license_and_qc(tmp_path: Path) -> None:
    # Exact 1.0x cap (not 1.15x)
    assert data.compute_per_file_cap(100, 4) == 25
    assert data.compute_per_file_cap(101, 4) == 26
    assert data.compute_per_file_cap(100, 1) is None

    # Permissive math shards exclude ShareAlike shards 3..6, 9..11
    assert len(data.PERMISSIVE_NEMOTRON_MATH_SHARDS) == 5
    assert all(
        f"train-{i:05d}-of-00012.parquet" not in data.PERMISSIVE_NEMOTRON_MATH_SHARDS
        for i in (3, 4, 5, 6, 9, 10, 11)
    )

    # Token-boundary license filter
    assert data.is_license_allowed("cc-by-4.0")
    assert data.is_license_allowed("apache-2.0")
    assert data.is_license_allowed("odc-by")
    assert not data.is_license_allowed("cc-by-sa-4.0")
    assert not data.is_license_allowed("cc-by-nc-4.0")
    assert not data.is_license_allowed("GPL-3.0")

    file_rows = {
        "shard_0.parquet": [
            {"text": f"doc0_{i}", "license": "cc-by-sa-4.0" if i == 0 else "cc-by-4.0"}
            for i in range(6)
        ],
        "shard_1.parquet": [
            {"text": f"doc1_{i}", "license": "apache-2.0"} for i in range(6)
        ],
    }
    sampled = data.sample_with_per_file_cap(file_rows, domain_target=6)
    assert len(sampled) == 6
    assert sum(1 for r in sampled if r["_source_file"] == "shard_0.parquet") == 3
    assert sum(1 for r in sampled if r["_source_file"] == "shard_1.parquet") == 3
    assert all(r["license"] != "cc-by-sa-4.0" for r in sampled)

    # Corpus QC drift & science subfield check
    qc_ok = data.evaluate_corpus_qc(
        {"opd": 500, "canonical": 370, "prose": 130},
        {"opd": 0.50, "canonical": 0.37, "prose": 0.13},
        science_subfield_tokens={"biology": 100, "chemistry": 100, "physics": 100},
    )
    assert qc_ok.passed
    qc_bad = data.evaluate_corpus_qc(
        {"opd": 800, "canonical": 100, "prose": 100},
        {"opd": 0.50, "canonical": 0.37, "prose": 0.13},
        science_subfield_tokens={"biology": 99, "chemistry": 1},
    )
    assert not qc_bad.passed
    assert len(qc_bad.failures) >= 2

    # Routing balance gate (Gini & p99/p10)
    balanced = data.compute_routing_balance_metrics([100] * 64)
    assert balanced["passed"] == 1.0
    skewed = data.compute_routing_balance_metrics([1] * 60 + [500] * 4)
    assert skewed["passed"] == 0.0

    # EidoCal 55/20/25 pack with pos-0 BOS hygiene (strips mid-sequence BOS)
    docs_by_style = {
        "raw_text": [(f"raw {i}", [10 + i, 1, 20 + i] * 6) for i in range(10)],
        "assistant": [(f"asst {i}", [50 + i] * 20) for i in range(5)],
        "agentic_reasoning": [(f"agent {i}", [80 + i] * 20) for i in range(5)],
    }
    cal_path = tmp_path / "eidocal.safetensors"
    cal = data.build_eidocal_pack(
        docs_by_style,
        target_active_tokens=200,
        seq_len=32,
        pad_token_id=0,
        bos_token_id=1,
        out_path=cal_path,
    )
    assert cal_path.is_file()
    assert cal.total_active_tokens >= 180
    assert cal.style_tokens["raw_text"] > cal.style_tokens["assistant"]
    # Every row starts with BOS=1 and has zero internal BOS tokens
    assert bool((cal.input_ids[:, 0] == 1).all().item())
    assert bool((cal.input_ids[:, 1:] != 1).all().item())


# ---------------------------------------------------------------------------
# 4. MCKP solver (mixed + uniform fast path + min_rate_idx floor)
# ---------------------------------------------------------------------------


def test_mckp_mixed_uniform_fast_path_and_floors(tmp_path: Path) -> None:
    # Default 3-tier and 4-tier rate tables are strictly convex; collinear table fails closed
    mckp.validate_rate_table_convexity(mckp.DEFAULT_EXPERT_RATES_3TIER)
    mckp.validate_rate_table_convexity(mckp.DEFAULT_EXPERT_RATES_4TIER)
    collinear = (
        mckp.ExpertRate("a", 1.5, 1.5, 1.5, 1.5, 0.125),
        mckp.ExpertRate("b", 1.75, 1.75, 1.75, 1.75, 0.090),
        mckp.ExpertRate("c", 2.0, 2.0, 2.0, 2.0, 0.055),
    )
    with pytest.raises(ValueError, match="non-convex"):
        mckp.validate_rate_table_convexity(collinear)

    # Uniform fast path skips sensitivities entirely (sensitivities=None!)
    uni = mckp.solve_global_mckp(
        num_layers=4,
        num_experts=8,
        target_bpw=2.0,
        sensitivities=None,
        min_rate_idx=1,
    )
    assert uni.used_uniform_fast_path
    assert uni.achieved_bpw == pytest.approx(2.0)
    assert int((uni.assignments == 3).sum().item()) == 32

    # Mixed solve with min_rate_idx=1 floor (no r0_100 experts) and boundary protection
    sens = torch.linspace(0.1, 10.0, steps=4 * 8, dtype=torch.float64).view(4, 8)
    mixed = mckp.solve_global_mckp(
        num_layers=4,
        num_experts=8,
        target_bpw=1.40,
        sensitivities=sens,
        min_rate_idx=1,
        protect_boundaries=True,
        boundary_rate_idx=2,
    )
    assert not mixed.used_uniform_fast_path
    assert mixed.rate_counts["r0_100"] == 0
    assert int(mixed.assignments[0].min().item()) >= 2
    assert int(mixed.assignments[-1].min().item()) >= 2
    assert mixed.achieved_bpw <= 1.40 + 1e-6

    out_yaml = tmp_path / "recipe.yaml"
    payload = mckp.emit_exl3_recipe_yaml(mixed, out_yaml=out_yaml)
    assert out_yaml.is_file()
    assert payload["tensors"]["*"] == 16


# ---------------------------------------------------------------------------
# 5. QAD losses (softcap + prompt_loss_weight), split LR & per-family clip
# ---------------------------------------------------------------------------


def test_qad_chunked_kl_softcap_and_split_param_groups() -> None:
    torch.manual_seed(0)
    h = torch.randn(2, 5, 16, requires_grad=True)
    lm_head = nn.Linear(16, 32, bias=False)
    with torch.no_grad():
        t_logits = torch.tanh(lm_head(h) * 0.8 / 15.0) * 15.0
        t_probs_full = torch.softmax(t_logits, dim=-1)
        topk_p, topk_i = torch.topk(t_probs_full, k=8, dim=-1)
        tail = (1.0 - topk_p.sum(dim=-1)).clamp_min(0.0)

    attn_m = torch.ones((2, 5), dtype=torch.bool)
    asst_m = torch.tensor([[0, 0, 1, 1, 1], [0, 1, 1, 1, 0]], dtype=torch.bool)
    tok_w = qad.build_token_loss_weights(attn_m, asst_m, prompt_loss_weight=0.25)
    assert tok_w[0, 0].item() == pytest.approx(0.25)
    assert tok_w[0, 2].item() == pytest.approx(1.0)

    loss = qad.exact_chunked_sparse_kl(
        h,
        lm_head,
        topk_i,
        topk_p,
        tail,
        mask=tok_w,
        chunk_tokens=4,
        output_multiplier=0.8,
        final_logit_softcapping=15.0,
    )
    assert float(loss.item()) < 1e-5
    loss.backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()

    # Split suh/svh + per-family clip
    cfg = qad.BF16BackboneQADConfig(suh_lr=1e-5, svh_lr=2.5e-4, max_grad_norm_per_family=0.5)
    named = [
        ("layers.0.mlp.suh", nn.Parameter(torch.ones(4))),
        ("layers.0.mlp.svh", nn.Parameter(torch.ones(4))),
        ("layers.0.self_attn.q_proj.weight", nn.Parameter(torch.ones(4, 4))),
        ("layers.0.input_layernorm.weight", nn.Parameter(torch.ones(4))),
        ("layers.0.mlp.gate.weight", nn.Parameter(torch.ones(4, 4))),
        ("layers.0.linear_attn.A_log", nn.Parameter(torch.ones(4))),
        ("layers.0.self_attn.indexer.index_qk_proj.weight", nn.Parameter(torch.ones(4, 4))),
    ]
    groups = qad.build_split_param_groups(named, cfg)
    by_name = {g["name"]: g for g in groups}
    assert by_name["exl3_suh"]["lr"] == pytest.approx(1e-5)
    assert by_name["exl3_svh"]["lr"] == pytest.approx(2.5e-4)
    assert not named[-1][1].requires_grad  # indexer frozen by default

    for g in groups:
        for p in g["params"]:
            p.grad = torch.ones_like(p) * 10.0
    norms = qad.clip_grad_norm_per_family(groups, max_norm=0.5)
    assert all(v > 0.5 for v in norms.values())
    for g in groups:
        fam_norm = torch.sqrt(sum((p.grad.pow(2).sum() for p in g["params"])))
        assert float(fam_norm.item()) <= 0.5 + 1e-4


# ---------------------------------------------------------------------------
# 6. Serving bundle & Eval FP64 gates
# ---------------------------------------------------------------------------


def test_serving_targets_mtp_transplant_and_eval_gates(tmp_path: Path) -> None:
    g_ad = adapters.get_adapter("muse_glimmer")

    class _TinyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(8, 8, bias=False)
            self.self_attn.k_proj = nn.Linear(8, 8, bias=False)
            self.self_attn.v_proj = nn.Linear(8, 8, bias=False)
            self.self_attn.gate_proj = nn.Linear(8, 8, bias=False)
            self.self_attn.o_proj = nn.Linear(8, 8, bias=False)
            self.lm_head = nn.Linear(8, 16, bias=False)

    targets = serving.collect_dense_requant_targets(_TinyBlock(), g_ad)
    grouped = serving.group_shared_hessian_targets(targets, g_ad)
    assert grouped["model.language_model.self_attn.k_proj"] == "model.language_model.self_attn.q_proj"
    assert grouped["model.language_model.self_attn.o_proj"] == "model.language_model.self_attn.o_proj"

    # MTP transplant
    t_dir = tmp_path / "teacher"
    d_dir = tmp_path / "dst"
    t_dir.mkdir()
    d_dir.mkdir()
    save_file({"mtp.fc_hidden.weight": torch.ones(4, 4, dtype=torch.bfloat16)}, str(t_dir / "model.safetensors"))
    (d_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {}}), encoding="utf-8")
    copied = serving.transplant_bf16_mtp_tensors(
        teacher_dir=t_dir, dst_dir=d_dir, adapter=adapters.get_adapter("qwen38")
    )
    assert copied == ["mtp.fc_hidden.weight"]

    # FP64 stratified eval gate
    ref = torch.randn(2, 8, 32)
    cand = ref + 0.05 * torch.randn_like(ref)
    metrics = eval_mod.compute_entropy_stratified_fp64_kld(ref, cand)
    assert metrics["kld"] > 0.0
    assert metrics["p999_kld"] >= metrics["p90_kld"]
    rep = eval_mod.evaluate_gate_suite(
        {"code": metrics, "reasoning": metrics},
        assistant_metrics=metrics,
        pre_serving_kld=0.050,
        post_serving_kld=0.055,
        thresholds=eval_mod.GateThresholds(max_serving_delta_nats=0.01),
    )
    assert rep.passed
    assert rep.serving_delta_nats == pytest.approx(0.005)


# ---------------------------------------------------------------------------
# 7. Ops GPU fence dry-run & dashboard payload builder
# ---------------------------------------------------------------------------


def test_ops_gpu_fence_dry_run_and_dashboard_payload(tmp_path: Path) -> None:
    cfg_path = tmp_path / "llama-swap.yaml"
    bak_path = tmp_path / "llama-swap.yaml.bak"
    original = "models:\n  demo: {}\n"
    cfg_path.write_text(original, encoding="utf-8")

    fence = ops.GPUFence(
        ops.GPUFenceConfig(
            config_path=cfg_path,
            backup_path=bak_path,
            warmup_url="http://127.0.0.1:8080/v1/chat/completions",
            warmup_model="demo-model",
            dry_run=True,
        )
    )
    with fence:
        assert bak_path.is_file()
        assert cfg_path.read_text(encoding="utf-8") == original

    assert "dry_run:write_fenced_config" in fence.audit.events
    assert "dry_run:restore_config" in fence.audit.events
    assert "dry_run:warmup:demo-model" in fence.audit.events

    payload = ops.build_dashboard_payload(
        slug="qwen38-2bpw",
        title="Qwen3.8 2bpw",
        state={
            "training": {
                "cur_step": 50,
                "total_steps": 100,
                "wave": 2,
                "tokens_seen": 6_500_000,
                "best_assistant_eval": {"assistant_kld": 0.052, "assistant_top1": 0.89},
            }
        },
        overlay={
            "pipeline": {
                "overall_pct": "auto",
                "stages": [
                    {"id": "qad", "label": "QAD", "status": "running", "auto_progress": "training"}
                ],
            }
        },
    )
    assert payload["slug"] == "qwen38-2bpw"
    assert payload["pipeline"]["stages"][0]["pct"] == 50.0
    assert payload["pipeline"]["overall_pct"] == 50.0


# ---------------------------------------------------------------------------
# 8. Campaign YAML validation & CLI dry-run across all 3 configs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("config_rel", "expected_adapter"),
    [
        ("configs/qwen38_2bpw.yaml", "qwen38"),
        ("configs/muse_glimmer_2.6bpw.yaml", "muse_glimmer"),
        ("configs/mistral5_1.5bpw.yaml", "mistral5"),
    ],
)
def test_campaign_configs_and_cli_dry_run(
    config_rel: str, expected_adapter: str, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_path = REPO_ROOT / config_rel
    cfg = pipeline.CampaignConfig.from_yaml(cfg_path)
    assert cfg.adapter == expected_adapter

    rc = cli_main(["run", "--config", str(cfg_path), "--dry-run"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["adapter"] == expected_adapter
    assert [s["stage"] for s in out["stages"]] == list(pipeline.PIPELINE_STAGES)

    # Individual stage dry-run
    rc_stage = cli_main(["mckp", "--config", str(cfg_path), "--dry-run"])
    assert rc_stage == 0
    st_out = json.loads(capsys.readouterr().out)
    assert st_out["stage"] == "mckp"


def test_adversarial_regression_fixes(tmp_path: Path) -> None:
    # 1. Odd final pass-group with 3D (1, L, E) stats writes 2D (L, E) & merges cleanly
    train_dir = tmp_path / "train"
    specs, _ = teacher.build_pass_specs(
        total_seqs=10, pass_seqs=4, shard_seqs=4, train_dir=train_dir
    )
    odd_group = [specs[2]]  # 2 seqs
    teacher.commit_pass_group_outputs(
        group=odd_group,
        outputs={"input_ids": torch.zeros((2, 4), dtype=torch.int32)},
        train_dir=train_dir,
        shard_seqs=4,
        hit_counts=torch.ones((1, 2, 4), dtype=torch.int64),
        prob_mass=torch.ones((1, 2, 4), dtype=torch.float64),
    )
    saved = load_file(str(specs[2].stats_path))
    assert saved["hit_counts"].shape == (2, 4)

    # 2. mix_qad_corpus_exact_tokens rejects disallowed 'license' even when 'source_license' is None
    mixed = data.mix_qad_corpus_exact_tokens(
        {
            "opd": [
                {"text": "bad row", "tokens": 100, "source_license": None, "license": "cc-by-sa-4.0"},
                {"text": "good row", "tokens": 100, "source_license": None, "license": "cc-by-4.0"},
            ]
        },
        target_tokens=100,
        source_weights={"opd": 1.0},
    )
    assert len(mixed.records) == 1
    assert mixed.records[0]["text"] == "good row"

    # 3. check_gpus_vram_free fails closed on empty output or missing requested GPU
    ok_empty, v_empty = teacher.check_gpus_vram_free(smi_output="")
    assert not ok_empty and v_empty
    ok_miss, v_miss = teacher.check_gpus_vram_free(smi_output="0, 100\n", gpu_indices=[0, 1])
    assert not ok_miss and any("GPU 1" in m for m in v_miss)

    # 4. transplant_bf16_mtp_tensors prunes conflicting EXL3 MTP keys from index
    t_dir = tmp_path / "teacher"
    d_dir = tmp_path / "dst"
    t_dir.mkdir()
    d_dir.mkdir()
    save_file({"mtp.fc_hidden.weight": torch.ones(4, 4, dtype=torch.bfloat16)}, str(t_dir / "model.safetensors"))
    (d_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "mtp.fc_hidden.trellis": "old.safetensors",
                    "mtp.fc_hidden.suh": "old.safetensors",
                    "model.language_model.norm.weight": "keep.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    serving.transplant_bf16_mtp_tensors(
        teacher_dir=t_dir, dst_dir=d_dir, adapter=adapters.get_adapter("qwen38")
    )
    idx = json.loads((d_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert "mtp.fc_hidden.trellis" not in idx["weight_map"]
    assert "mtp.fc_hidden.suh" not in idx["weight_map"]
    assert idx["weight_map"]["mtp.fc_hidden.weight"] == "model-mtp-bf16.safetensors"
    assert idx["weight_map"]["model.language_model.norm.weight"] == "keep.safetensors"

