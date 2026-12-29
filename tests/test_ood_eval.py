"""Tests for the exact FP64 zero-floor OOD KLD evaluator and CLI smoke run."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from exl3_qad.ood_eval import (
    DOMAINS,
    METRIC_KEYS,
    build_report,
    exact_fp64_kld,
    generate_synthetic_smoke,
    write_report,
)

ROOT = Path(__file__).resolve().parents[1]


def _nocuda_env() -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def test_zero_floor_identity() -> None:
    gen = torch.Generator(device="cpu").manual_seed(1234)
    ref = torch.randn((2, 5, 64), generator=gen, dtype=torch.float32)
    cand = ref.clone()
    metrics = exact_fp64_kld(ref, cand, nucleus_p=0.95)
    assert set(metrics) == set(METRIC_KEYS)
    assert metrics["kld_full"] == 0.0
    assert metrics["kld_top20"] == 0.0
    assert metrics["top1_agreement"] == 1.0
    assert metrics["nucleus_tv"] == 0.0
    assert metrics["ppl_ratio"] == 1.0

    # Masked tokens and explicit target ids preserve the zero-floor identity.
    mask = torch.ones((2, 5), dtype=torch.bool)
    mask[0, 2] = False
    target_ids = torch.randint(0, 64, (2, 5), generator=gen, dtype=torch.long)
    masked = exact_fp64_kld(
        ref, cand, mask=mask, nucleus_p=0.95, target_ids=target_ids
    )
    assert masked["kld_full"] == 0.0
    assert masked["kld_top20"] == 0.0
    assert masked["top1_agreement"] == 1.0
    assert masked["nucleus_tv"] == 0.0
    assert masked["ppl_ratio"] == 1.0


def test_identity_accepts_2d_and_1d_logits() -> None:
    gen = torch.Generator(device="cpu").manual_seed(99)
    ref_2d = torch.randn((7, 32), generator=gen)
    metrics_2d = exact_fp64_kld(ref_2d, ref_2d)
    assert metrics_2d["kld_full"] == 0.0
    assert metrics_2d["top1_agreement"] == 1.0
    assert metrics_2d["nucleus_tv"] == 0.0

    ref_1d = ref_2d[0]
    metrics_1d = exact_fp64_kld(ref_1d, ref_1d)
    assert metrics_1d["kld_full"] == 0.0
    assert metrics_1d["top1_agreement"] == 1.0
    assert metrics_1d["nucleus_tv"] == 0.0


def _make_domain_suite() -> tuple[dict[str, torch.Tensor], dict[str, dict[str, torch.Tensor]]]:
    tokens = {"code": 8, "reasoning": 6, "prose": 10}
    vocab = 96
    ref: dict[str, torch.Tensor] = {}
    gen = torch.Generator(device="cpu")
    for di, domain in enumerate(DOMAINS):
        gen.manual_seed(100 + di)
        base = torch.randn((tokens[domain], vocab), generator=gen, dtype=torch.float32)
        peak = (torch.arange(tokens[domain]) + di) % vocab
        base.scatter_add_(1, peak.unsqueeze(1), torch.full((tokens[domain], 1), 1.2))
        ref[domain] = base

    scales = {
        "native": 0.0,
        "pre_qad": 0.75,
        "post_qad": 0.15,
        "turboderp sc_2.12bpw": 0.95,
        "Xylolabs IQ2_XS": 1.20,
    }
    candidates: dict[str, dict[str, torch.Tensor]] = {
        name: {} for name in scales
    }
    for ci, name in enumerate(scales):
        scale = scales[name]
        for di, domain in enumerate(DOMAINS):
            if scale == 0.0:
                candidates[name][domain] = ref[domain].clone()
                continue
            g = torch.Generator(device="cpu")
            g.manual_seed(5000 + 977 * ci + 131 * di)
            noise = torch.randn(ref[domain].shape, generator=g, dtype=torch.float32) * scale
            candidates[name][domain] = ref[domain] + noise
    return ref, candidates


def test_multi_domain_aggregation_and_report(tmp_path: Path) -> None:
    ref, candidates = _make_domain_suite()
    report = build_report(ref, candidates, baseline="pre_qad", nucleus_p=0.95, top_k=20)
    assert report["domains"] == ["code", "reasoning", "prose"]
    assert report["baseline"] == "pre_qad"
    assert set(report["candidates"]) == set(candidates)

    # Weighted aggregate uses token counts by default.
    assert report["weights"] == {"code": 8.0, "reasoning": 6.0, "prose": 10.0}

    # Native vs Native is exactly zero-floored in the aggregate and every domain.
    native = report["candidates"]["native"]
    assert native["aggregate"]["kld_full"] == 0.0
    assert native["aggregate"]["top1_agreement"] == 1.0
    assert native["aggregate"]["nucleus_tv"] == 0.0
    assert native["aggregate"]["kld_top20"] == 0.0
    assert native["aggregate"]["ppl_ratio"] == 1.0
    for domain in DOMAINS:
        assert native["per_domain"][domain]["kld_full"] == 0.0
        assert native["per_domain"][domain]["num_tokens"] == {
            "code": 8,
            "reasoning": 6,
            "prose": 10,
        }[domain]

    pre = report["candidates"]["pre_qad"]
    post = report["candidates"]["post_qad"]
    for name, result in report["candidates"].items():
        assert set(result["aggregate"]) == set(METRIC_KEYS)
        assert set(result["per_domain"]["code"]) == set(METRIC_KEYS) | {"num_tokens"}
        assert result["vs_baseline"]["baseline"] == "pre_qad"
        if name == "pre_qad":
            assert result["delta_kld"] == 0.0
            assert result["pct_reduction"] == 0.0
            assert result["vs_baseline"]["aggregate"]["delta_kld"] == 0.0

    # Post-QAD reduces KLD versus Pre-QAD and delta/pct are exact and consistent.
    assert post["aggregate"]["kld_full"] < pre["aggregate"]["kld_full"]
    expected_delta = post["aggregate"]["kld_full"] - pre["aggregate"]["kld_full"]
    expected_pct = (pre["aggregate"]["kld_full"] - post["aggregate"]["kld_full"]) / (
        pre["aggregate"]["kld_full"]
    ) * 100.0
    assert post["delta_kld"] == pytest.approx(expected_delta, abs=1e-12)
    assert post["pct_reduction"] == pytest.approx(expected_pct, abs=1e-12)
    assert post["pct_reduction"] > 0.0
    assert post["vs_baseline"]["aggregate"]["delta_kld"] == pytest.approx(
        expected_delta, abs=1e-12
    )
    assert post["vs_baseline"]["aggregate"]["pct_reduction"] == pytest.approx(
        expected_pct, abs=1e-12
    )
    for domain in DOMAINS:
        pre_kld = pre["per_domain"][domain]["kld_full"]
        post_kld = post["per_domain"][domain]["kld_full"]
        delta = post["vs_baseline"]["per_domain"][domain]["delta_kld"]
        reduction = post["vs_baseline"]["per_domain"][domain]["pct_reduction"]
        assert delta == pytest.approx(post_kld - pre_kld, abs=1e-12)
        expected_domain_pct = (
            ((pre_kld - post_kld) / pre_kld * 100.0) if pre_kld > 0 else 0.0
        )
        assert reduction == pytest.approx(expected_domain_pct, abs=1e-12)

    # Explicit domain weights override token-count weighting.
    weighted = build_report(
        ref,
        candidates,
        baseline="pre_qad",
        domain_weights={"code": 1.0, "reasoning": 2.0, "prose": 3.0},
    )
    assert weighted["weights"] == {"code": 1.0, "reasoning": 2.0, "prose": 3.0}
    manual_kld = (
        1.0 * weighted["candidates"]["post_qad"]["per_domain"]["code"]["kld_full"]
        + 2.0
        * weighted["candidates"]["post_qad"]["per_domain"]["reasoning"]["kld_full"]
        + 3.0 * weighted["candidates"]["post_qad"]["per_domain"]["prose"]["kld_full"]
    ) / 6.0
    assert weighted["candidates"]["post_qad"]["aggregate"]["kld_full"] == pytest.approx(
        manual_kld, abs=1e-12
    )

    # JSON and Markdown reports are written with the expected content.
    json_path = tmp_path / "reports" / "ood_kld_report.json"
    md_path = tmp_path / "reports" / "ood_kld_report.md"
    json_written, md_written = write_report(report, json_path, md_path)
    assert json_written == json_path and md_written == md_path
    assert json_path.exists() and md_path.exists()
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["baseline"] == "pre_qad"
    assert set(loaded["domains"]) == set(DOMAINS)
    assert loaded["candidates"]["native"]["aggregate"]["kld_full"] == 0.0
    assert loaded["candidates"]["post_qad"]["pct_reduction"] == pytest.approx(
        expected_pct, abs=1e-12
    )

    md = md_path.read_text(encoding="utf-8")
    assert "# Stage-2 OOD KLD Evaluation" in md
    assert "Grand weighted aggregate" in md
    assert "Per-domain metrics" in md
    assert "- Eval weighting mode: `token`" in md
    assert "- Grand weights: " in md
    assert "- Eval token counts: " in md
    assert "0.000000" in md  # zero-floor Native vs Native
    assert "100.00%" in md  # top-1 agreement identity
    for candidate_name in candidates:
        assert candidate_name in md
    for domain in DOMAINS:
        assert domain in md
    assert "ΔKLD vs baseline" in md


def test_masked_tokens_are_excluded() -> None:
    gen = torch.Generator(device="cpu").manual_seed(7)
    ref = torch.randn((1, 4, 32), generator=gen, dtype=torch.float32)
    cand = ref + 0.2 * torch.randn((1, 4, 32), generator=gen, dtype=torch.float32)
    mask = torch.tensor([[True, False, True, False]])
    masked = exact_fp64_kld(ref, cand, mask=mask)
    subset = exact_fp64_kld(ref[:, [0, 2], :], cand[:, [0, 2], :])
    for key in METRIC_KEYS:
        assert masked[key] == pytest.approx(subset[key], abs=1e-12)


def test_chunked_metrics_match_unchunked_with_mask_and_targets() -> None:
    gen = torch.Generator(device="cpu").manual_seed(77)
    ref = torch.randn((7, 37), generator=gen, dtype=torch.float32)
    cand = ref + 0.2 * torch.randn((7, 37), generator=gen, dtype=torch.float32)
    mask = torch.ones((7,), dtype=torch.bool)
    mask[0] = False
    mask[3] = False
    target_ids = torch.randint(0, 37, (7,), generator=gen, dtype=torch.long)

    chunked = exact_fp64_kld(
        ref,
        cand,
        mask=mask,
        target_ids=target_ids,
        nucleus_p=0.9,
        row_chunk=2,
    )
    unchunked = exact_fp64_kld(
        ref,
        cand,
        mask=mask,
        target_ids=target_ids,
        nucleus_p=0.9,
        row_chunk=1000,
    )
    for key in METRIC_KEYS:
        assert abs(chunked[key] - unchunked[key]) < 1e-12, key




def test_synthetic_smoke_generator_is_deterministic() -> None:
    toks = {"code": 4, "reasoning": 4, "prose": 4}
    ref_a, cands_a = generate_synthetic_smoke(seed=123, tokens_per_domain=toks, vocab_size=32)
    ref_b, cands_b = generate_synthetic_smoke(seed=123, tokens_per_domain=toks, vocab_size=32)
    for domain in DOMAINS:
        assert torch.equal(ref_a[domain], ref_b[domain])
        for name in cands_a:
            assert torch.equal(cands_a[name][domain], cands_b[name][domain])
    assert set(cands_a) == {
        "native",
        "pre_qad",
        "post_qad",
        "turboderp sc_2.12bpw",
        "Xylolabs IQ2_XS",
    }


def test_compute_nemochonk_span_masks_exact_partition_and_alignment() -> None:
    from exl3_qad.ood_eval import (
        NEMOCHONK_SPAN_TOKEN_IDS,
        compute_nemochonk_span_masks,
        resolve_nemochonk_span_token_ids,
    )

    t = NEMOCHONK_SPAN_TOKEN_IDS
    # Single-turn chat + tool-result second turn + right padding:
    # 0:<s>  1:[INST]  2:q  3:[/INST]  4:[THINK]  5:r1  6:[/THINK]  7:tc  8:</s>
    # 9:[TOOL_RESULTS]  10:res  11:[/TOOL_RESULTS]  12:[THINK]  13:r2  14:[/THINK]
    # 15:ans  16:</s>  17:<pad>
    ids = torch.tensor(
        [
            [
                1, 3, 50, t["inst_end"], t["think_start"], 51, t["think_end"],
                52, t["eos"], 7, 53, t["tool_end"], t["think_start"], 54,
                t["think_end"], 55, t["eos"], 11,
            ]
        ],
        dtype=torch.long,
    )
    attn = torch.tensor([[1] * 17 + [0]], dtype=torch.bool)
    masks = compute_nemochonk_span_masks(ids, attn)

    # Exact partition of valid tokens:
    assert torch.equal(masks["assistant"], masks["think"] | masks["answer"])
    assert not bool((masks["think"] & masks["answer"]).any())
    assert not bool((masks["assistant"] & masks["prompt"]).any())
    assert torch.equal(masks["all"], masks["assistant"] | masks["prompt"])
    assert not bool(masks["all"][0, 17])

    # Exact position alignment (logits[pos] predicts ids[pos+1]):
    assert masks["think"][0].nonzero(as_tuple=False).flatten().tolist() == [3, 4, 5, 11, 12, 13]
    assert masks["answer"][0].nonzero(as_tuple=False).flatten().tolist() == [6, 7, 14, 15]
    assert masks["prompt"][0].nonzero(as_tuple=False).flatten().tolist() == [0, 1, 2, 8, 9, 10, 16]

    # Additive KLD identity across spans:
    gen = torch.Generator().manual_seed(13)
    ref = torch.randn((1, 18, 32), generator=gen)
    cand = ref + 0.3 * torch.randn((1, 18, 32), generator=gen)
    all_k = exact_fp64_kld(ref, cand, mask=masks["all"])["kld_full"]
    asst_k = exact_fp64_kld(ref, cand, mask=masks["assistant"])["kld_full"]
    prm_k = exact_fp64_kld(ref, cand, mask=masks["prompt"])["kld_full"]
    n_all = float(masks["all"].sum())
    n_asst = float(masks["assistant"].sum())
    n_prm = float(masks["prompt"].sum())
    assert abs(all_k * n_all - (asst_k * n_asst + prm_k * n_prm)) < 1e-12

    # Real local NemoChonk tokenizer check if present:
    local_tok = Path(os.environ.get("EXL3_QAD_TEST_MODEL_DIR", "/nonexistent/model"))
    if local_tok.is_dir():
        assert resolve_nemochonk_span_token_ids(local_tok) == NEMOCHONK_SPAN_TOKEN_IDS










def test_trainer_assistant_weighted_loss_mask() -> None:
    from exl3_qad.ood_eval import NEMOCHONK_SPAN_TOKEN_IDS
    from exl3_qad.trainer import EXL3QADTrainer, QADConfig

    t = NEMOCHONK_SPAN_TOKEN_IDS
    # Row 0: chat doc with prompt + assistant; Row 1: pure prose doc (no [/INST])
    ids = torch.tensor(
        [
            [1, 10, t["inst_end"], t["think_start"], 20, t["think_end"], 30, t["eos"]],
            [1, 40, 41, 42, 43, 44, 45, 0],
        ],
        dtype=torch.long,
    )
    attn = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1, 0]], dtype=torch.bool)

    class _DummyRaw:
        config = QADConfig(
            prompt_loss_weight=0.2,
            best_metric="assistant_kld",
            normalize_loss_weights_per_seq=False,
        )

    w_raw = EXL3QADTrainer._build_loss_mask(_DummyRaw(), ids, attn, torch.device("cpu"))
    assert w_raw is not None
    # Row 0: prompt positions [0, 1, 7] -> 0.2; assistant positions [2, 3, 4, 5, 6] -> 1.0
    assert torch.allclose(w_raw[0], torch.tensor([0.2, 0.2, 1.0, 1.0, 1.0, 1.0, 1.0, 0.2]))
    # Row 1 (prose fallback): all valid positions -> 1.0, pad -> 0.0
    assert torch.allclose(w_raw[1], torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0]))

    class _DummyNorm:
        config = QADConfig(prompt_loss_weight=0.2, best_metric="assistant_kld")

    assert _DummyNorm.config.normalize_loss_weights_per_seq is True
    w_norm = EXL3QADTrainer._build_loss_mask(_DummyNorm(), ids, attn, torch.device("cpu"))
    assert w_norm is not None
    assert torch.allclose(w_norm[0].mean(), torch.tensor(1.0))
    assert torch.allclose(w_norm[1, :7].mean(), torch.tensor(1.0))
    assert float(w_norm[1, 7].item()) == 0.0
    assert torch.allclose(w_norm[0, 2] / w_norm[0, 0], torch.tensor(5.0))


def test_sparse_mqa_right_pad_fast_path_exact_parity() -> None:
    from exl3_qad.nemochonk_student import NemoChonkSparseMQA, _AffineNorm

    torch.manual_seed(7)
    d = 32
    mqa = NemoChonkSparseMQA(
        q_proj=torch.nn.Linear(d, d, bias=False),
        k_proj=torch.nn.Linear(d, 8, bias=False),
        v_proj=torch.nn.Linear(d, 8, bias=False),
        o_proj=torch.nn.Linear(d, d, bias=False),
        indexer_q_input_norm=_AffineNorm(d),
        indexer_wq_b=torch.nn.Linear(d, 16, bias=False),
        indexer_wk=torch.nn.Linear(d, 8, bias=False),
        indexer_k_norm=_AffineNorm(8),
        indexer_weights_proj=torch.nn.Linear(d, 2, bias=False),
        head_dim=8,
        num_q_heads=4,
        dsa_topk=64,
    )
    x = torch.randn(2, 20, d)
    # Row 0 valid=12, Row 1 valid=20 (pure right-padding)
    mask = torch.zeros(2, 20, dtype=torch.bool)
    mask[0, :12] = True
    mask[1, :20] = True
    out_fast, idx_fast = mqa(x, attention_mask=mask, need_idx=False)
    assert idx_fast.numel() == 0
    # Compare against unpadded slices individually (ground truth causal)
    out_r0, _ = mqa(x[0:1, :12], attention_mask=None, need_idx=True)
    out_r1, _ = mqa(x[1:2, :20], attention_mask=None, need_idx=True)
    assert torch.allclose(out_fast[0, :12], out_r0[0], atol=1e-5)
    assert torch.allclose(out_fast[1, :20], out_r1[0], atol=1e-5)


def test_trim_padding_and_length_grouped_ddp_batches(tmp_path: Path) -> None:
    from exl3_qad.teacher_cache import TeacherTopKCache
    from exl3_qad.trainer import EXL3QADTrainer, QADConfig

    class _Dummy:
        config = QADConfig(trim_padding=True, trim_multiple=64)

    batch = {
        "input_ids": torch.ones((2, 256), dtype=torch.long),
        "attention_mask": torch.zeros((2, 256), dtype=torch.bool),
        "topk_indices": torch.zeros((2, 256, 4), dtype=torch.int32),
        "topk_probs": torch.zeros((2, 256, 4), dtype=torch.float16),
    }
    batch["attention_mask"][0, :70] = True
    batch["attention_mask"][1, :110] = True
    trimmed = EXL3QADTrainer._trim_right_padding(_Dummy(), batch)
    assert trimmed["input_ids"].shape == (2, 128)
    assert trimmed["topk_indices"].shape == (2, 128, 4)

    # Length-grouped DDP batches keep paired ranks at matching lengths:
    cache = TeacherTopKCache(tmp_path / "len_cache")
    lens = [64, 256, 70, 250, 80, 240, 90, 230]
    ids = torch.ones((8, 256), dtype=torch.int32)
    am = torch.zeros((8, 256), dtype=torch.uint8)
    for i, ln in enumerate(lens):
        am[i, :ln] = 1
    cache.write_shard(
        input_ids=ids,
        topk_indices=torch.zeros((8, 256, 2), dtype=torch.int32),
        topk_probs=torch.full((8, 256, 2), 0.5, dtype=torch.float16),
        attention_mask=am,
    )
    batches = list(
        cache.iter_batches(2, shuffle=False, group_by_length=True, ddp_world_size=2)
    )
    max_lens = [int(b["attention_mask"].sum(dim=-1).max().item()) for b in batches]
    # Pairs (0, 1) and (2, 3) are grouped by short vs long:
    assert max(max_lens[:2]) <= 90 and min(max_lens[2:]) >= 230


def test_exl3_ptq_refit_scales_guard_rejects_explosion_and_keeps_good() -> None:
    from exl3_qad.exl3_ptq_guards import make_guarded_refit_scales

    w = torch.ones((4, 4))
    q = torch.ones((4, 4))
    h = torch.eye(4)
    su = torch.ones((4, 1))
    sv = torch.ones((1, 4))

    def _exploding_refit(weight, weight_q, H, su_in, sv_in, **kwargs):
        del weight, H, kwargs
        return weight_q * 50.0, su_in * 50.0, sv_in * 100.0, 0.001, 250.0

    guarded_bad = make_guarded_refit_scales(_exploding_refit, max_scale_ratio=8.0)
    q_out, su_out, sv_out, _, e_after = guarded_bad(w, q.clone(), h, su.clone(), sv.clone())
    assert torch.equal(q_out, q)
    assert torch.equal(su_out, su)
    assert torch.equal(sv_out, sv)
    assert e_after == 0.001

    def _good_refit(weight, weight_q, H, su_in, sv_in, **kwargs):
        del weight, H, kwargs
        return weight_q * 1.1, su_in * 1.05, sv_in * 1.05, 0.002, 0.0015

    guarded_ok = make_guarded_refit_scales(_good_refit, max_scale_ratio=8.0)
    q_ok, su_ok, sv_ok, _, e_ok = guarded_ok(w, q.clone(), h, su.clone(), sv.clone())
    assert torch.allclose(su_ok, su * 1.05)
    assert torch.allclose(sv_ok, sv * 1.05)
    assert e_ok == 0.0015


def test_strict_fp64_eval_mode_toggles_and_restores() -> None:
    from exl3_qad.ood_eval import strict_fp64_eval_mode

    prev_prec = torch.get_float32_matmul_precision()
    prev_cudnn = bool(torch.backends.cudnn.allow_tf32)
    try:
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True
        assert torch.backends.cuda.matmul.allow_tf32 is True
        with strict_fp64_eval_mode():
            assert torch.backends.cuda.matmul.allow_tf32 is False
            assert torch.backends.cudnn.allow_tf32 is False
            assert torch.get_float32_matmul_precision() == "highest"
        assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.backends.cudnn.allow_tf32 is True
        assert torch.get_float32_matmul_precision() == "high"

        with pytest.raises(RuntimeError, match="boom"), strict_fp64_eval_mode():
            assert torch.backends.cuda.matmul.allow_tf32 is False
            assert torch.get_float32_matmul_precision() == "highest"
            raise RuntimeError("boom")
        assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.backends.cudnn.allow_tf32 is True
        assert torch.get_float32_matmul_precision() == "high"
    finally:
        torch.set_float32_matmul_precision(prev_prec)
        torch.backends.cudnn.allow_tf32 = prev_cudnn


def test_fp32_lm_head_logits_linear_and_exl3_scale() -> None:
    from exl3_qad.ood_eval import fp32_lm_head_logits, patch_fp32_lm_head

    gen = torch.Generator(device="cpu").manual_seed(2026)
    h_fp32 = torch.randn((2, 4, 16), generator=gen, dtype=torch.float32) * 5.0
    w_bf16 = torch.randn((24, 16), generator=gen, dtype=torch.bfloat16)
    b_bf16 = torch.randn((24,), generator=gen, dtype=torch.bfloat16)

    lin = torch.nn.Linear(16, 24, bias=True).to(dtype=torch.bfloat16)
    with torch.no_grad():
        lin.weight.copy_(w_bf16)
        lin.bias.copy_(b_bf16)

    exact_ref = torch.nn.functional.linear(h_fp32, w_bf16.float(), b_bf16.float())
    got = fp32_lm_head_logits(h_fp32.to(torch.bfloat16), lin)
    bf16_out = lin(h_fp32.to(torch.bfloat16))
    # Compare against exact FP32 projection of the exact BF16 input actually passed in.
    exact_from_bf16_in = torch.nn.functional.linear(
        h_fp32.to(torch.bfloat16).float(), w_bf16.float(), b_bf16.float()
    )
    assert got.dtype == torch.float32
    assert torch.allclose(got, exact_from_bf16_in, atol=1e-6, rtol=1e-6)
    # Exact FP32 on FP32 hidden states matches exact_ref to float32 precision and beats BF16 matmul.
    got_fp32_in = fp32_lm_head_logits(h_fp32, lin)
    assert torch.allclose(got_fp32_in, exact_ref, atol=1e-6, rtol=1e-6)
    err_fp32 = (got - exact_from_bf16_in).abs().max().item()
    err_bf16 = (bf16_out.float() - exact_from_bf16_in).abs().max().item()
    assert err_fp32 < err_bf16

    from exl3_qad.exl3_linear import EXL3ScaleLinear

    class _ConstDecoder:
        def decode_inner(self, trellis, in_features, out_features, K, mcg=False, mul1=False):
            del trellis, in_features, out_features, K, mcg, mul1
            return w_bf16.t().to(dtype=torch.float32)

    # Real EXL3ScaleLinear exposes effective_weight() with shape (in_features, out_features)
    # matching torch.matmul(x, w) in EXL3ScaleLinear.forward().
    trellis = torch.zeros((16, 24), dtype=torch.int16)
    exl3_head = EXL3ScaleLinear(
        16,
        24,
        trellis,
        decoder=_ConstDecoder(),
        had_k=1,
        had_n=1,
        suh=torch.ones(16, dtype=torch.float16),
        svh=torch.ones(24, dtype=torch.float16),
        bias=b_bf16.float(),
        compute_dtype=torch.bfloat16,
    )
    got_exl3 = fp32_lm_head_logits(h_fp32, exl3_head)
    assert got_exl3.dtype == torch.float32
    assert torch.allclose(got_exl3, exact_ref, atol=1e-5, rtol=1e-5)

    class _Holder:
        lm_head = exl3_head

    holder = _Holder()
    with patch_fp32_lm_head(holder):
        wrapped_out = holder.lm_head(h_fp32)
        assert wrapped_out.dtype == torch.float32
        assert torch.allclose(wrapped_out, exact_ref, atol=1e-5, rtol=1e-5)
        assert holder.lm_head.in_features == 16
        assert holder.lm_head.out_features == 24
    assert holder.lm_head is exl3_head

    # Also verify _FP32LMHeadWrapper proxies .weight and .bias for HF models using
    # F.linear(h.float(), self.lm_head.weight.float()) (e.g. NemoChonk unemb_logits_in_fp32).
    class _HFHolder:
        lm_head = lin

    hf_holder = _HFHolder()
    with patch_fp32_lm_head(hf_holder):
        assert hf_holder.lm_head.weight is lin.weight
        assert hf_holder.lm_head.bias is lin.bias
        direct_out = torch.nn.functional.linear(
            h_fp32, hf_holder.lm_head.weight.float(), hf_holder.lm_head.bias.float()
        )
        assert torch.allclose(direct_out, exact_ref, atol=1e-6, rtol=1e-6)
    assert hf_holder.lm_head is lin


def test_compute_per_token_fp64_stats_and_summary() -> None:
    from exl3_qad.ood_eval import compute_per_token_fp64_stats, summarize_fp64_token_stats

    # 4 valid tokens + 1 masked token across vocab=4:
    # Row 0: sharp ref [20, 0, 0, 0] -> H ~ 0 (< 0.2), identical cand -> KL=0, top1=1
    # Row 1: uniform ref [0, 0, 0, 0] -> H = log(4) ~ 1.3863 (>= 1.0), same top1, non-zero KL
    # Row 2: uniform ref [0, 0, 0, 0] -> H = log(4), shifted cand -> top1=0, larger KL
    # Row 3: mid ref [2.0, 0.0, 0.0, 0.0] -> H in (0.2, 1.0)
    # Row 4: masked out with large difference (must be ignored)
    ref = torch.tensor(
        [
            [20.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    cand = torch.tensor(
        [
            [20.0, 0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0, 0.0],
            [1.5, 0.2, 0.0, 0.0],
            [0.0, 0.0, 0.0, 50.0],
        ],
        dtype=torch.float32,
    )
    mask = torch.tensor([True, True, True, True, False])
    stats_c = compute_per_token_fp64_stats(ref, cand, mask=mask, row_chunk=2)
    stats_u = compute_per_token_fp64_stats(ref, cand, mask=mask, row_chunk=100)
    assert torch.equal(stats_c["mask"], mask)
    assert stats_c["kl"].dtype == torch.float64
    assert stats_c["entropy"].dtype == torch.float64
    assert stats_c["top1_match"].dtype == torch.float64
    assert torch.allclose(stats_c["kl"], stats_u["kl"], atol=1e-12)
    assert torch.allclose(stats_c["entropy"], stats_u["entropy"], atol=1e-12)
    assert torch.equal(stats_c["top1_match"], stats_u["top1_match"])
    assert stats_c["kl"].shape == (4,)

    # Hand-verified summary:
    summary = summarize_fp64_token_stats(
        stats_c["kl"], stats_c["entropy"], stats_c["top1_match"]
    )
    kl_vals = stats_c["kl"]
    h_vals = stats_c["entropy"]
    t1_vals = stats_c["top1_match"]
    assert summary["tokens"] == 4
    assert summary["kld"] == pytest.approx(float(kl_vals.mean()), abs=1e-12)
    assert summary["mean_entropy"] == pytest.approx(float(h_vals.mean()), abs=1e-12)
    assert summary["nkl"] == pytest.approx(summary["kld"] / summary["mean_entropy"], abs=1e-12)
    assert summary["top1"] == pytest.approx(float(t1_vals.mean()), abs=1e-12)
    assert summary["high_h_tokens"] == 2
    assert summary["high_h_frac"] == pytest.approx(0.5, abs=1e-12)
    assert summary["low_h_frac"] == pytest.approx(0.25, abs=1e-12)
    expected_hh_kld = float(kl_vals[[1, 2]].mean())
    expected_hh_h = float(h_vals[[1, 2]].mean())
    assert summary["high_h_kld"] == pytest.approx(expected_hh_kld, abs=1e-12)
    assert summary["high_h_top1"] == pytest.approx(0.5, abs=1e-12)
    assert summary["high_h_nkl"] == pytest.approx(expected_hh_kld / expected_hh_h, abs=1e-12)
    q_expected = torch.quantile(
        kl_vals, torch.tensor([0.90, 0.99, 0.999], dtype=torch.float64)
    ).tolist()
    assert summary["p90"] == pytest.approx(q_expected[0], abs=1e-12)
    assert summary["p99"] == pytest.approx(q_expected[1], abs=1e-12)
    assert summary["p99_9"] == pytest.approx(q_expected[2], abs=1e-12)

    # Zero high_H stratum edge case:
    low_only = summarize_fp64_token_stats([0.1, 0.2], [0.05, 0.15], [1.0, 1.0])
    assert low_only["high_h_tokens"] == 0
    assert low_only["high_h_frac"] == 0.0
    assert low_only["high_h_kld"] is None
    assert low_only["high_h_top1"] is None
    assert low_only["high_h_nkl"] is None
    assert low_only["low_h_frac"] == 1.0


def test_check_regression_gate_thresholds() -> None:
    from exl3_qad.ood_eval import check_regression_gate

    base = {
        "aggregate": {"p99_9": 1.000},
        "per_domain": {
            "code": {"spans": {"all": {"kld_full": 0.200}}},
            "prose": {"spans": {"all": {"kld_full": 0.100}}},
        },
    }
    good = {
        "aggregate": {"p99_9": 1.009},  # +0.9% <= 1.0%
        "per_domain": {
            "code": {"spans": {"all": {"kld_full": 0.202}}},   # +1.0% <= 1.5%
            "prose": {"spans": {"all": {"kld_full": 0.1015}}},  # +1.5% <= 1.5%
        },
    }
    res_ok = check_regression_gate(base, good)
    assert res_ok["passed"] is True
    assert res_ok["reasons"] == []

    bad_tail = {
        "aggregate": {"p99_9": 1.011},  # +1.1% > 1.0%
        "per_domain": {
            "code": {"spans": {"all": {"kld_full": 0.190}}},
            "prose": {"spans": {"all": {"kld_full": 0.095}}},
        },
    }
    res_tail = check_regression_gate(base, bad_tail)
    assert res_tail["passed"] is False
    assert any("p99.9" in r for r in res_tail["reasons"])

    bad_dom = {
        "aggregate": {"p99_9": 0.990},
        "per_domain": {
            "code": {"spans": {"all": {"kld_full": 0.195}}},
            "prose": {"spans": {"all": {"kld_full": 0.102}}},  # +2.0% > 1.5%
        },
    }
    res_dom = check_regression_gate(base, bad_dom)
    assert res_dom["passed"] is False
    assert any("prose" in r for r in res_dom["reasons"])













