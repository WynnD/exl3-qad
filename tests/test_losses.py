import pytest
import torch

from exl3_qad.exl3_linear import EXL3ScaleLinear, MockTrellisDecoder
from exl3_qad.losses import (
    CompositeQADLoss,
    SmoothNucleusTVLoss,
    TopKKLDistillLoss,
    _exact_quantiles_fp64,
    _indexer_sparse_kl,
    chunked_full_and_tail_logsumexp,
    chunked_logsumexp,
    compute_router_margin_kl,
    exact_chunked_sparse_kl,
    exact_fp64_kld,
)


@pytest.mark.parametrize("tau", [1.0, 0.7])
@pytest.mark.parametrize("chunk", [1, 7, 16, 64, 1000])
def test_chunked_logsumexp_matches_reference(tau, chunk):
    torch.manual_seed(0)
    logits = torch.randn(4, 5, 37, dtype=torch.float32)
    got = chunked_logsumexp(logits, tau=tau, vocab_chunk=chunk)
    ref = torch.logsumexp(logits.float() / tau, dim=-1)
    assert got.shape == logits.shape[:-1]
    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5)


def test_chunked_logsumexp_handles_all_neg_inf():
    logits = torch.full((2, 3, 5), float("-inf"))
    got = chunked_logsumexp(logits, vocab_chunk=2)
    assert torch.isneginf(got).all()


def test_exact_fp64_kld_identity_is_exact():
    torch.manual_seed(1)
    x = torch.randn(2, 3, 17)
    result = exact_fp64_kld(x, x)
    assert result["kld"] == 0.0
    assert result["top1"] == 1.0
    assert result["nucleus_tv"] == 0.0

    mask = torch.tensor([[1, 0, 1], [0, 1, 1]], dtype=torch.bool)
    masked = exact_fp64_kld(x, x, mask=mask)
    assert masked["kld"] == 0.0
    assert masked["top1"] == 1.0


def test_exact_fp64_kld_detects_divergence():
    torch.manual_seed(2)
    ref = torch.randn(2, 4, 21)
    cand = ref + 0.2 * torch.randn_like(ref)
    result = exact_fp64_kld(ref, cand)
    assert result["kld"] > 0.0
    assert 0.0 <= result["top1"] <= 1.0
    assert 0.0 <= result["nucleus_tv"] <= 1.0


def test_exact_fp64_kld_chunk_parity_and_ood_eval_boundary():
    from exl3_qad.ood_eval import exact_fp64_kld as ood_exact_fp64_kld

    torch.manual_seed(6)
    ref = torch.randn(2, 4, 41)
    cand = ref + 0.25 * torch.randn_like(ref)
    mask = torch.tensor([[1, 1, 1, 0], [1, 0, 1, 1]], dtype=torch.bool)

    chunked = exact_fp64_kld(
        ref, cand, mask=mask, nucleus_p=0.9, row_chunk=3
    )
    unchunked = exact_fp64_kld(
        ref, cand, mask=mask, nucleus_p=0.9, row_chunk=1000
    )
    for key in (
        "kld",
        "top1",
        "nucleus_tv",
        "mean_entropy",
        "nkl",
        "high_h_kld",
        "high_h_top1",
        "high_h_frac",
        "high_h_tokens",
        "p90",
        "p99",
        "p99_9",
    ):
        assert abs(chunked[key] - unchunked[key]) < 1e-12, key

    ood = ood_exact_fp64_kld(
        ref, cand, mask=mask, nucleus_p=0.9, row_chunk=3
    )
    assert abs(chunked["kld"] - ood["kld_full"]) < 1e-12
    assert abs(chunked["top1"] - ood["top1_agreement"]) < 1e-12
    assert abs(chunked["nucleus_tv"] - ood["nucleus_tv"]) < 1e-12


def test_composite_loss_gradients_reduce_kld_on_toy_logits():
    torch.manual_seed(3)
    ref_logits = torch.randn(2, 4, 8)
    teacher_probs = torch.softmax(ref_logits, dim=-1)
    top_k = 8
    topk_probs, topk_idx = torch.topk(teacher_probs, k=top_k, dim=-1)

    student = (ref_logits + 0.5 * torch.randn_like(ref_logits)).clone().requires_grad_(True)
    loss_fn = CompositeQADLoss(
        w_kl=1.0,
        w_tv=0.15,
        w_hmse=0.0,
        w_router=0.0,
        w_idx=0.0,
    )
    initial_kld = exact_fp64_kld(ref_logits, student.detach())["kld"]
    assert initial_kld > 0.0

    optimizer = torch.optim.AdamW([student], lr=0.05)
    first_metrics = None
    for _ in range(120):
        total, metrics = loss_fn(student, topk_idx, topk_probs)
        assert torch.isfinite(total)
        assert total.item() > 0.0
        assert set(metrics) == {
            "kl",
            "tv",
            "hmse",
            "router_kl",
            "idx_kl",
            "total",
        }
        for value in metrics.values():
            assert torch.isfinite(value)
        if first_metrics is None:
            first_metrics = metrics
        optimizer.zero_grad()
        total.backward()
        assert student.grad is not None and torch.isfinite(student.grad).all()
        optimizer.step()

    final_kld = exact_fp64_kld(ref_logits, student.detach())["kld"]
    assert final_kld < initial_kld * 0.5
    assert final_kld < first_metrics["total"].item()


def test_smooth_nucleus_tv_zero_when_student_matches_teacher():
    torch.manual_seed(4)
    logits = torch.randn(2, 3, 10)
    probs = torch.softmax(logits, dim=-1)
    topk_probs, topk_idx = torch.topk(probs, k=6, dim=-1)
    tv_loss = SmoothNucleusTVLoss(p_nucleus=0.95)
    tv = tv_loss(logits, topk_idx, topk_probs)
    assert tv.item() < 1e-4

    kl_loss = TopKKLDistillLoss()
    kl = kl_loss(logits, topk_idx, topk_probs)
    assert torch.isfinite(kl)
    assert kl.item() >= 0.0


def test_composite_aux_terms_and_backward():
    torch.manual_seed(5)
    ref_logits = torch.randn(2, 3, 12)
    probs = torch.softmax(ref_logits, dim=-1)
    topk_probs, topk_idx = torch.topk(probs, k=6, dim=-1)
    student = torch.randn(2, 3, 12, requires_grad=True)

    hidden_s = torch.randn(2, 3, 8, requires_grad=True)
    hidden_t = torch.randn(2, 3, 8)
    router_s = torch.randn(2, 3, 4, requires_grad=True)
    router_t = torch.randn(2, 3, 4)
    idx_s = torch.randn(2, 3, 5, requires_grad=True)
    idx_t = torch.randn(2, 3, 5)

    loss_fn = CompositeQADLoss()
    total, metrics = loss_fn(
        student,
        topk_idx,
        topk_probs,
        hidden_student=hidden_s,
        hidden_teacher=hidden_t,
        router_student=router_s,
        router_teacher=router_t,
        idx_student=idx_s,
        idx_teacher=idx_t,
    )
    assert torch.isfinite(total)
    assert metrics["hmse"].item() > 0.0
    assert metrics["router_kl"].item() > 0.0
    assert metrics["idx_kl"].item() > 0.0
    total.backward()
    assert hidden_s.grad is not None and hidden_s.grad.abs().sum() > 0
    assert router_s.grad is not None and router_s.grad.abs().sum() > 0
    assert idx_s.grad is not None and idx_s.grad.abs().sum() > 0


@pytest.mark.parametrize("tau", [1.0, 0.5])
@pytest.mark.parametrize("chunk", [1, 5, 13, 100])
def test_chunked_full_and_tail_lse_matches_fp64_and_handles_k_eq_v(tau, chunk):
    torch.manual_seed(13)
    logits = torch.randn(3, 4, 19, dtype=torch.float64)
    idx = torch.topk(logits, k=6, dim=-1).indices

    full_lse, tail_lse = chunked_full_and_tail_logsumexp(
        logits, idx, tau=tau, vocab_chunk=chunk
    )
    scaled = logits / tau
    ref_full = torch.logsumexp(scaled, dim=-1)
    mask = torch.zeros_like(scaled, dtype=torch.bool).scatter_(-1, idx, True)
    ref_tail = torch.logsumexp(scaled.masked_fill(mask, float("-inf")), dim=-1)
    assert torch.allclose(full_lse, ref_full, atol=1e-12, rtol=1e-12)
    assert torch.allclose(tail_lse, ref_tail, atol=1e-12, rtol=1e-12)

    all_idx = torch.arange(logits.shape[-1]).expand_as(logits)
    full_all, tail_all = chunked_full_and_tail_logsumexp(
        logits, all_idx, tau=tau, vocab_chunk=chunk
    )
    assert torch.allclose(full_all, ref_full, atol=1e-12, rtol=1e-12)
    assert torch.isneginf(tail_all).all()


def test_chunked_full_and_tail_lse_gradcheck_and_all_neginf():
    torch.manual_seed(14)
    logits = torch.randn(2, 3, 11, dtype=torch.float64, requires_grad=True)
    # Give index 0 a dominant logit to stress tail masking in backward.
    with torch.no_grad():
        logits[..., 0] = 25.0
    idx = torch.tensor([[[0, 2, 5]] * 3] * 2, dtype=torch.int32)

    assert torch.autograd.gradcheck(
        lambda x: chunked_full_and_tail_logsumexp(x, idx, tau=0.7, vocab_chunk=4),
        (logits,),
        eps=1e-6,
        atol=1e-6,
    )

    # Verify exact zero tail gradient on top-K positions and finite grad on all -inf.
    logits_tail = logits.detach().clone().requires_grad_(True)
    _, tail_lse = chunked_full_and_tail_logsumexp(
        logits_tail, idx, tau=1.0, vocab_chunk=3
    )
    tail_lse.sum().backward()
    assert logits_tail.grad is not None
    gathered = logits_tail.grad.gather(-1, idx.long())
    assert (gathered == 0.0).all()
    assert torch.isfinite(logits_tail.grad).all()

    neginf = torch.full((2, 5), float("-inf"), dtype=torch.float32, requires_grad=True)
    idx_small = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    f_lse, t_lse = chunked_full_and_tail_logsumexp(neginf, idx_small, vocab_chunk=2)
    assert torch.isneginf(f_lse).all() and torch.isneginf(t_lse).all()
    (f_lse.sum() + t_lse.sum()).backward()
    assert neginf.grad is not None and (neginf.grad == 0.0).all()


@pytest.mark.parametrize("q_tail_target", [1e-7, 1e-10])
def test_topk_kl_cancellation_free_extreme_q_head(q_tail_target):
    vocab = 32
    head_k = 2
    s64 = torch.full((2, vocab), -10.0, dtype=torch.float64)
    # Put exact mass (1 - q_tail_target) on head [0, 1] and q_tail_target on tail [2:].
    head_mass = 1.0 - q_tail_target
    s64[:, 0] = 0.0
    s64[:, 1] = -0.5
    head_lse = torch.logsumexp(s64[:, :head_k], dim=-1)
    tail_target_lse = head_lse + torch.log(
        torch.tensor(q_tail_target / head_mass, dtype=torch.float64)
    )
    s64[:, head_k:] = (
        tail_target_lse.unsqueeze(-1)
        - torch.log(torch.tensor(float(vocab - head_k), dtype=torch.float64))
    )
    # Teacher puts genuine mass in the tail so tail KL dominates gradient on tail logits.
    t_idx = torch.tensor([[0, 1], [0, 1]], dtype=torch.int32)
    p_t = torch.tensor([[0.7, 0.25], [0.5, 0.4]], dtype=torch.float64)
    p_tail = torch.tensor([0.05, 0.10], dtype=torch.float64)

    # Naive exact FP64 lumped-tail KL reference.
    s64_ref = s64.clone().requires_grad_(True)
    log_z_ref = torch.logsumexp(s64_ref, dim=-1)
    log_ps_ref = s64_ref[:, :head_k] - log_z_ref.unsqueeze(-1)
    tail_lse_ref = torch.logsumexp(s64_ref[:, head_k:], dim=-1)
    log_qt_ref = tail_lse_ref - log_z_ref
    kl_head_ref = (p_t * (p_t.log() - log_ps_ref)).sum(dim=-1)
    kl_tail_ref = p_tail * (p_tail.log() - log_qt_ref)
    loss_ref = (kl_head_ref + kl_tail_ref).mean()
    loss_ref.backward()

    # FP32 student logits through TopKKLDistillLoss with chunking.
    s32 = s64.to(torch.float32).clone().requires_grad_(True)
    loss_fn = TopKKLDistillLoss(vocab_chunk=7)
    loss = loss_fn(
        s32,
        t_idx,
        p_t.to(torch.float32),
        teacher_tail_mass=p_tail.to(torch.float32),
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert torch.allclose(
        loss.to(torch.float64), loss_ref, atol=1e-5, rtol=1e-5
    ), (loss.item(), loss_ref.item())
    assert s32.grad is not None and torch.isfinite(s32.grad).all()
    assert torch.allclose(
        s32.grad.to(torch.float64), s64_ref.grad, atol=1e-5, rtol=1e-4
    )


def test_topk_kl_gradcheck_and_full_coverage_k_eq_v():
    torch.manual_seed(15)
    logits = torch.randn(2, 3, 9, dtype=torch.float64, requires_grad=True)
    probs = torch.softmax(torch.randn(2, 3, 9, dtype=torch.float64), dim=-1)
    top_p, top_idx = torch.topk(probs, k=4, dim=-1)
    tail_m = 1.0 - top_p.sum(dim=-1)
    mask = torch.tensor([[1, 1, 0], [1, 0, 1]], dtype=torch.bool)
    loss_fn = TopKKLDistillLoss(tau=0.8, vocab_chunk=3)

    assert torch.autograd.gradcheck(
        lambda x: loss_fn(x, top_idx, top_p, mask=mask, teacher_tail_mass=tail_m),
        (logits,),
        eps=1e-6,
        atol=1e-6,
    )
    # Legacy fallback without explicit teacher_tail_mass.
    assert torch.autograd.gradcheck(
        lambda x: loss_fn(x, top_idx, top_p, mask=mask),
        (logits,),
        eps=1e-6,
        atol=1e-6,
    )

    # K == V: tail_lse is -inf, kl_tail must be cleanly 0 with no NaN even if tail_mass > 0.
    all_p, all_idx = torch.topk(probs, k=9, dim=-1)
    logits_kv = logits.detach().clone().requires_grad_(True)
    kv_loss = loss_fn(
        logits_kv,
        all_idx,
        all_p,
        teacher_tail_mass=torch.full((2, 3), 0.1, dtype=torch.float64),
    )
    assert torch.isfinite(kv_loss)
    kv_loss.backward()
    assert logits_kv.grad is not None and torch.isfinite(logits_kv.grad).all()


def test_composite_skips_tv_when_zero_and_forwards_tail_mass():
    torch.manual_seed(16)
    s = torch.randn(2, 3, 12, requires_grad=True)
    t_probs_full = torch.softmax(torch.randn(2, 3, 12), dim=-1)
    t_probs, t_idx = torch.topk(t_probs_full, k=4, dim=-1)
    t_tail = torch.full((2, 3), 0.2, dtype=torch.float32)

    loss_fn = CompositeQADLoss(w_tv=0.0, w_hmse=0.0, w_router=0.0, w_idx=0.0)

    class _BoomTV(torch.nn.Module):
        def forward(self, *_args, **_kwargs):
            raise AssertionError("tv_loss must not be called when w_tv == 0.0")

    loss_fn.tv_loss = _BoomTV()
    total, metrics = loss_fn(s, t_idx, t_probs, teacher_tail_mass=t_tail)
    expected_kl = TopKKLDistillLoss()(s, t_idx, t_probs, teacher_tail_mass=t_tail)
    assert metrics["tv"].item() == 0.0
    assert torch.allclose(total, expected_kl, atol=1e-6)


def test_composite_router_tau_margin_sharpening():
    torch.manual_seed(17)
    logits = torch.randn(2, 3, 8)
    t_probs, t_idx = torch.topk(torch.softmax(logits, dim=-1), k=4, dim=-1)
    router_s = torch.randn(2, 3, 6, requires_grad=True)
    router_t = torch.randn(2, 3, 6)

    loss_sharp = CompositeQADLoss(
        w_kl=0.0, w_tv=0.0, w_hmse=0.0, w_router=1.0, w_idx=0.0, router_tau=0.25
    )
    loss_unit = CompositeQADLoss(
        w_kl=0.0, w_tv=0.0, w_hmse=0.0, w_router=1.0, w_idx=0.0, router_tau=1.0
    )

    _, m_sharp = loss_sharp(
        logits, t_idx, t_probs, router_student=router_s, router_teacher=router_t
    )
    _, m_unit = loss_unit(
        logits, t_idx, t_probs, router_student=router_s, router_teacher=router_t
    )

    p_t_s = torch.softmax(router_t.float() / 0.25, dim=-1)
    ref_sharp = (
        p_t_s
        * (
            torch.log_softmax(router_t.float() / 0.25, dim=-1)
            - torch.log_softmax(router_s.float() / 0.25, dim=-1)
        )
    ).sum(dim=-1).mean()
    assert torch.allclose(m_sharp["router_kl"], ref_sharp, atol=1e-6)
    assert not torch.allclose(m_sharp["router_kl"], m_unit["router_kl"])


def test_indexer_sparse_kl_causal_mask_and_stride():
    torch.manual_seed(18)
    bsz, seq, keys = 2, 9, 48
    t_idx_logits = torch.randn(bsz, seq, keys, dtype=torch.float64)
    # Build causal mask (q=0 has 1 valid key, q=8 has 9 valid keys) and an all -inf row.
    q_pos = torch.arange(seq).view(1, seq, 1)
    k_pos = torch.arange(keys).view(1, 1, keys)
    # Mix tail-active and single-row masks.
    causal = (k_pos <= (q_pos + 32)).expand(bsz, seq, keys).clone()
    causal[:, 0, :] = False
    causal[:, 0, 0] = True
    causal[1, 4, :] = False  # completely masked padded query row (stride=4 hits row 4!)
    t_idx_logits = t_idx_logits.masked_fill(~causal, float("-inf"))

    # Give student huge finite logits on masked positions to verify causal masking holds.
    s_base = torch.randn(bsz, seq, keys, dtype=torch.float64)
    s_base = s_base.masked_fill(~causal, 50.0)
    s_idx_logits = s_base.clone().requires_grad_(True)

    got = _indexer_sparse_kl(
        s_idx_logits,
        t_idx_logits,
        torch.device("cpu"),
        idx_topk=32,
        idx_stride=4,
        vocab_chunk=13,
    )
    got.backward()

    # Reference over subsampled rows [0, 4, 8] using exact 33-bucket KL.
    t_sub = t_idx_logits[:, ::4, :]
    s_sub = s_base[:, ::4, :].clone().requires_grad_(True)
    row_losses = []
    for b in range(bsz):
        for q in range(t_sub.shape[1]):
            tr = t_sub[b, q]
            valid = torch.isfinite(tr)
            if not bool(valid.any()):
                continue
            sr = s_sub[b, q].masked_fill(~valid, float("-inf"))
            k_eff = min(32, keys)
            tv, ti = torch.topk(tr, k_eff, dim=-1)
            t_full = torch.logsumexp(tr, dim=-1)
            s_full = torch.logsumexp(sr, dim=-1)
            t_mask = torch.zeros(keys, dtype=torch.bool).scatter_(0, ti, True)
            t_tail = torch.logsumexp(tr.masked_fill(t_mask, float("-inf")), dim=-1)
            s_tail = torch.logsumexp(sr.masked_fill(t_mask, float("-inf")), dim=-1)
            tv_ok = torch.isfinite(tv)
            pt = torch.where(tv_ok, torch.exp(tv - t_full), torch.zeros_like(tv))
            head = torch.where(
                tv_ok & (pt > 0),
                pt * ((tv - t_full) - (sr.gather(0, ti) - s_full)),
                torch.zeros_like(tv),
            ).sum()
            tail = (
                torch.exp(t_tail - t_full) * ((t_tail - t_full) - (s_tail - s_full))
                if torch.isfinite(t_tail) and torch.isfinite(s_tail)
                else torch.zeros((), dtype=torch.float64)
            )
            row_losses.append(head + tail)
    ref = torch.stack(row_losses).mean()
    ref.backward()

    assert torch.isfinite(got)
    assert torch.allclose(got, ref, atol=1e-10, rtol=1e-10)
    assert s_idx_logits.grad is not None and torch.isfinite(s_idx_logits.grad).all()
    # Non-subsampled rows and causally masked positions must have exact zero grad.
    assert (s_idx_logits.grad[:, 1::4, :] == 0.0).all()
    assert (s_idx_logits.grad[:, 2::4, :] == 0.0).all()
    assert (s_idx_logits.grad[:, 3::4, :] == 0.0).all()
    assert (s_idx_logits.grad[~causal] == 0.0).all()
    assert torch.allclose(s_idx_logits.grad[:, ::4, :], s_sub.grad, atol=1e-10, rtol=1e-10)

    # When seq == idx_stride (4 == 4), no subsampling happens.
    s_eq = torch.randn(1, 4, 40, dtype=torch.float64, requires_grad=True)
    t_eq = torch.randn(1, 4, 40, dtype=torch.float64)
    got_eq = _indexer_sparse_kl(s_eq, t_eq, torch.device("cpu"), idx_topk=32, idx_stride=4)
    got_eq.backward()
    assert s_eq.grad is not None
    for q in range(4):
        assert s_eq.grad[0, q].abs().sum() > 0.0


def test_exact_fp64_kld_entropy_high_h_and_quantiles():
    # Row 0: sharp low-entropy (H < 1.0), top-1 matches
    # Row 1: uniform over 4 tokens (H = ln(4) ~ 1.386 >= 1.0), top-1 differs
    # Row 2: high-entropy (H = ln(8) ~ 2.079 >= 1.0), top-1 matches
    # Row 3: masked out (weight 0) with huge divergence
    ref = torch.tensor(
        [
            [10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, -50.0, -50.0, -50.0, -50.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [20.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float64,
    )
    cand = torch.tensor(
        [
            [9.5, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-1.0, 0.5, 0.0, 0.0, -50.0, -50.0, -50.0, -50.0],
            [0.3, -0.2, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-20.0, 20.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float64,
    )
    mask = torch.tensor([1, 1, 1, 0], dtype=torch.bool)

    got = exact_fp64_kld(ref, cand, mask=mask, row_chunk=2)
    p_r = torch.softmax(ref[:3], dim=-1)
    lp_r = torch.log_softmax(ref[:3], dim=-1)
    lp_c = torch.log_softmax(cand[:3], dim=-1)
    kl_r = (p_r * (lp_r - lp_c)).sum(dim=-1)
    h_r = -(p_r * lp_r).sum(dim=-1)
    top1_r = (ref[:3].argmax(-1) == cand[:3].argmax(-1)).to(torch.float64)
    high = h_r >= 1.0
    assert high.tolist() == [False, True, True]

    expected_mean_h = float(h_r.mean().item())
    expected_kld = float(kl_r.mean().item())
    expected_q = torch.quantile(kl_r, torch.tensor([0.90, 0.99, 0.999], dtype=torch.float64))

    assert abs(got["mean_entropy"] - expected_mean_h) < 1e-12
    assert abs(got["nkl"] - expected_kld / expected_mean_h) < 1e-12
    assert got["high_h_tokens"] == 2.0
    assert abs(got["high_h_frac"] - (2.0 / 3.0)) < 1e-12
    assert abs(got["high_h_kld"] - float(kl_r[high].mean().item())) < 1e-12
    assert abs(got["high_h_top1"] - float(top1_r[high].mean().item())) < 1e-12
    assert abs(got["p90"] - float(expected_q[0].item())) < 1e-12
    assert abs(got["p99"] - float(expected_q[1].item())) < 1e-12
    assert abs(got["p99_9"] - float(expected_q[2].item())) < 1e-12

    # Degenerate zero-entropy one-hot teacher and all-zero mask.
    one_hot = torch.tensor([[0.0, float("-inf"), float("-inf")]], dtype=torch.float64)
    deg = exact_fp64_kld(one_hot, torch.zeros(1, 3, dtype=torch.float64))
    assert deg["mean_entropy"] == 0.0
    assert deg["nkl"] == 0.0
    assert deg["high_h_tokens"] == 0.0
    assert deg["high_h_kld"] == 0.0

    empty = exact_fp64_kld(ref, cand, mask=torch.zeros(4, dtype=torch.bool))
    assert empty["kld"] == 0.0
    assert empty["mean_entropy"] == 0.0
    assert empty["nkl"] == 0.0
    assert empty["high_h_tokens"] == 0.0
    assert empty["p99_9"] == 0.0


def test_exact_quantiles_fp64_sort_branch_matches_torch_quantile():
    torch.manual_seed(21)
    qs = (0.0, 0.25, 0.5, 0.90, 0.99, 0.999, 1.0)
    q_t = torch.tensor(qs, dtype=torch.float64)
    for n in (1, 2, 17, 1000):
        vals = torch.randn(n, dtype=torch.float64).exp()
        ref = [float(x) for x in torch.quantile(vals, q_t).tolist()]
        got_default = _exact_quantiles_fp64(vals, qs)
        got_sorted = _exact_quantiles_fp64(vals, qs, quantile_threshold=0)
        for a, b, c in zip(ref, got_default, got_sorted, strict=True):
            assert abs(a - b) < 1e-15
            assert abs(a - c) < 1e-12


def test_smooth_nucleus_tv_loss_includes_boundary_token() -> None:
    """Fixed (cum - p_t) < p_nuc must include the token that crosses p_nucleus=0.95."""
    s_logits = torch.tensor([[[0.0, 0.0]]], dtype=torch.float32)  # p_s = [0.5, 0.5]
    t_idx = torch.tensor([[[0, 1]]], dtype=torch.long)
    t_prob = torch.tensor([[[0.60, 0.40]]], dtype=torch.float32)
    tv = SmoothNucleusTVLoss(p_nucleus=0.95, eps=1e-7)(s_logits, t_idx, t_prob).item()
    assert abs(tv - 0.10) < 1e-4, f"expected 0.10, got {tv}"


@pytest.mark.parametrize("tau", [1.0, 0.7])
@pytest.mark.parametrize("explicit_tail", [True, False])
def test_exact_chunked_sparse_kl_parity_linear_and_raw_weight(
    tau: float, explicit_tail: bool
) -> None:
    torch.manual_seed(42)
    B, T, H, V, K = 2, 7, 16, 48, 8
    h0 = torch.randn(B, T, H, dtype=torch.float32)
    head = torch.nn.Linear(H, V, bias=True)

    t_logits = torch.randn(B, T, V, dtype=torch.float32) * 1.3
    top_p, top_i = torch.topk(torch.softmax(t_logits, dim=-1), k=K, dim=-1)
    tail_m = (1.0 - top_p.sum(dim=-1)).clamp_min(0.0)
    mask = torch.ones((B, T), dtype=torch.float32)
    mask[0, -2:] = 0.0

    # Reference via TopKKLDistillLoss
    h_ref = h0.clone().requires_grad_(True)
    loss_ref = TopKKLDistillLoss(tau=tau, vocab_chunk=11)(
        head(h_ref),
        top_i,
        top_p,
        mask=mask,
        teacher_tail_mass=tail_m if explicit_tail else None,
    )
    loss_ref.backward()

    # Exact chunked KL directly from hidden states via nn.Linear
    h_stu = h0.clone().requires_grad_(True)
    loss_stu = exact_chunked_sparse_kl(
        h_stu,
        head,
        top_i.to(torch.int32),
        top_p,
        tail_m if explicit_tail else None,
        mask=mask,
        chunk_tokens=3,
        tau=tau,
    )
    loss_stu.backward()

    assert abs(loss_stu.item() - loss_ref.item()) < 1e-5
    assert (h_stu.grad - h_ref.grad).abs().max().item() < 1e-5
    assert torch.all(h_stu.grad[0, -2:] == 0.0)

    # Raw weight tensor parity (bias-free)
    h_raw_ref = h0.clone().requires_grad_(True)
    loss_raw_ref = TopKKLDistillLoss(tau=tau, vocab_chunk=11)(
        torch.nn.functional.linear(h_raw_ref, head.weight),
        top_i,
        top_p,
        mask=mask,
        teacher_tail_mass=tail_m if explicit_tail else None,
    )
    loss_raw_ref.backward()

    h_raw_stu = h0.clone().requires_grad_(True)
    loss_raw_stu = exact_chunked_sparse_kl(
        h_raw_stu,
        head.weight,
        top_i,
        top_p,
        tail_m if explicit_tail else None,
        mask=mask,
        chunk_tokens=4,
        tau=tau,
    )
    loss_raw_stu.backward()
    assert abs(loss_raw_stu.item() - loss_raw_ref.item()) < 1e-5
    assert (h_raw_stu.grad - h_raw_ref.grad).abs().max().item() < 1e-5


def test_exact_chunked_sparse_kl_parity_exl3_scale_linear_and_k_eq_v() -> None:
    torch.manual_seed(91)
    B, T, H, V, K = 2, 5, 16, 32, 6
    decoder = MockTrellisDecoder()
    w_inner = torch.randn(H, V, dtype=torch.float32) * 0.2
    head = EXL3ScaleLinear(
        H,
        V,
        decoder.encode(w_inner),
        decoder=decoder,
        had_k=16,
        had_n=16,
        bias=True,
        compute_dtype=torch.float32,
    )
    with torch.no_grad():
        head.suh.copy_(1.0 + 0.1 * torch.randn(H))
        head.svh.copy_(1.0 + 0.1 * torch.randn(V))
        head.bias.copy_(0.05 * torch.randn(V))

    h0 = torch.randn(B, T, H, dtype=torch.float32)
    t_probs_full = torch.softmax(torch.randn(B, T, V, dtype=torch.float32), dim=-1)
    top_p, top_i = torch.topk(t_probs_full, k=K, dim=-1)
    tail_m = (1.0 - top_p.sum(dim=-1)).clamp_min(0.0)
    mask = torch.ones((B, T), dtype=torch.bool)
    mask[1, 0] = False

    h_ref = h0.clone().requires_grad_(True)
    loss_ref = TopKKLDistillLoss(tau=0.8, vocab_chunk=9)(
        head(h_ref), top_i, top_p, mask=mask, teacher_tail_mass=tail_m
    )
    loss_ref.backward()

    h_stu = h0.clone().requires_grad_(True)
    loss_stu = exact_chunked_sparse_kl(
        h_stu,
        head,
        top_i,
        top_p,
        tail_m,
        mask=mask,
        chunk_tokens=3,
        tau=0.8,
    )
    loss_stu.backward()

    assert abs(loss_stu.item() - loss_ref.item()) < 1e-5
    assert (h_stu.grad - h_ref.grad).abs().max().item() < 1e-5
    assert torch.all(h_stu.grad[1, 0] == 0.0)

    # K == V edge case: no NaNs even with tail_mass > 0.
    all_p, all_i = torch.topk(t_probs_full, k=V, dim=-1)
    h_kv = h0.clone().requires_grad_(True)
    loss_kv = exact_chunked_sparse_kl(
        h_kv,
        head,
        all_i,
        all_p,
        torch.full((B, T), 0.05, dtype=torch.float32),
        chunk_tokens=4,
    )
    loss_kv.backward()
    assert torch.isfinite(loss_kv) and torch.isfinite(h_kv.grad).all()


def test_compute_router_margin_kl_identity_stride_lists_and_mask() -> None:
    torch.manual_seed(7)
    # 1. Zero-loss identity check
    logits = torch.randn(2, 4, 32, requires_grad=True)
    top_p, top_i = torch.topk(torch.softmax(logits.detach(), dim=-1), k=8, dim=-1)
    kl_match = compute_router_margin_kl(logits, top_i, top_p, tau=0.25)
    assert kl_match.item() < 1e-6

    # 2. Strided single tensor with padded row (all-zero prob and -1 id) and full-length mask
    s_full = torch.randn(2, 17, 16, requires_grad=True)
    t_full_p = torch.softmax(s_full.detach()[:, ::8, :] + 0.5 * torch.randn(2, 3, 16), dim=-1)
    t_p, t_i = torch.topk(t_full_p, k=4, dim=-1)
    t_p = t_p.clone()
    t_i = t_i.clone()
    t_p[1, 2] = 0.0
    t_i[1, 2] = -1  # padded expert index
    mask = torch.ones((2, 17), dtype=torch.bool)
    mask[0, 8] = False  # masks strided index 1 of batch 0

    kl_strided = compute_router_margin_kl(s_full, t_i, t_p, tau=0.25, stride=8, mask=mask)
    assert torch.isfinite(kl_strided) and kl_strided.item() > 0.01
    kl_strided.backward()
    assert s_full.grad is not None and torch.isfinite(s_full.grad).all()
    assert torch.all(s_full.grad[1, 16] == 0.0)
    assert torch.all(s_full.grad[0, 8] == 0.0)
    assert torch.all(s_full.grad[:, 1::8, :] == 0.0)

    # 3. Per-layer list equals mean of single-layer losses
    s_l0 = torch.randn(2, 17, 16, requires_grad=True)
    s_l1 = torch.randn(2, 17, 16, requires_grad=True)
    kl_list = compute_router_margin_kl(
        [s_l0, s_l1], [t_i, t_i], [t_p, t_p], tau=0.25, stride=8, mask=mask[:, ::8]
    )
    kl_avg = 0.5 * (
        compute_router_margin_kl(s_l0, t_i, t_p, tau=0.25, stride=8, mask=mask[:, ::8])
        + compute_router_margin_kl(s_l1, t_i, t_p, tau=0.25, stride=8, mask=mask[:, ::8])
    )
    assert abs(kl_list.item() - kl_avg.item()) < 1e-6

    # 4. All-masked input yields exact zero without NaN
    kl_zero = compute_router_margin_kl(
        s_l0, t_i, torch.zeros_like(t_p), tau=0.25, stride=8
    )
    assert kl_zero.item() == 0.0 and torch.isfinite(kl_zero)
