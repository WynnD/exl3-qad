import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from exl3_qad._synthetic import (
    SyntheticNemoChonk,
    build_synthetic_pair,
    write_synthetic_teacher_cache,
)
from exl3_qad.checkpoint_io import export_exl3_checkpoint
from exl3_qad.losses import exact_fp64_kld
from exl3_qad.trainer import EXL3QADTrainer, QADConfig


def _write_source_checkpoint(model: SyntheticNemoChonk, src_dir: Path) -> None:
    src_dir.mkdir(parents=True)
    full = model.full_tensors()
    keys = sorted(full)
    midpoint = len(keys) // 2
    shard0 = {k: full[k].contiguous() for k in keys[:midpoint]}
    shard1 = {k: full[k].contiguous() for k in keys[midpoint:]}
    save_file(shard0, src_dir / "model-00001-of-00002.safetensors")
    save_file(shard1, src_dir / "model-00002-of-00002.safetensors")
    weight_map = {k: "model-00001-of-00002.safetensors" for k in shard0}
    weight_map.update({k: "model-00002-of-00002.safetensors" for k in shard1})
    index = {"metadata": {"total_size": 0}, "weight_map": weight_map}
    (src_dir / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    (src_dir / "config.json").write_text('{"model_type": "synthetic_nemochonk"}\n')


def test_two_wave_qad_reduces_kld_and_roundtrips_export(tmp_path):
    teacher, student, _ = build_synthetic_pair(seed=7, noise=0.12)
    generator = torch.Generator().manual_seed(1234)
    train_ids = torch.randint(0, teacher.vocab_size, (24, 8), generator=generator)
    eval_ids = torch.randint(0, teacher.vocab_size, (8, 8), generator=generator)

    cache_dir = tmp_path / "teacher_cache"
    cache = write_synthetic_teacher_cache(
        teacher, train_ids, cache_dir, top_k=teacher.vocab_size, shard_size=8
    )
    assert cache.num_samples() == 24
    assert cache.top_k == teacher.vocab_size
    assert len(list(cache.iter_batches(8, shuffle=False))) == 3
    shuffled = list(cache.iter_batches(5, shuffle=True, seed=3))
    assert sum(b["input_ids"].shape[0] for b in shuffled) == 24
    assert all(b["input_ids"].dtype == torch.int32 for b in shuffled)

    eval_loader = [
        {
            "input_ids": eval_ids,
            "attention_mask": torch.ones_like(eval_ids, dtype=torch.uint8),
        }
    ]

    src_ckpt = tmp_path / "src_ckpt"
    _write_source_checkpoint(student, src_ckpt)

    save_dir = tmp_path / "train_out"
    config = QADConfig(
        wave1_steps=24,
        wave2_steps=16,
        batch_size=4,
        grad_accum=1,
        suh_svh_lr=1e-2,
        carrier_lr=5e-3,
        router_lr=5e-3,
        weight_decay=0.0,
        max_grad_norm=1.0,
        warmup_ratio=0.1,
        eval_every=8,
        save_dir=save_dir,
        w_kl=1.0,
        w_tv=0.15,
        w_hmse=0.0,
        w_router=0.0,
        w_idx=0.0,
        vocab_chunk=8192,
        seed=42,
        eval_batches=1,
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

    assert result["steps_completed"] == 40
    assert result["tokens_seen"] == 40 * 4 * 8
    assert result["best_step"] > 0
    assert result["best_kld"] < result["pre_kld"] * 0.8
    assert result["best_top1"] >= result["pre_top1"]

    metrics_path = save_dir / "metrics.jsonl"
    assert metrics_path.exists()
    records = [json.loads(line) for line in metrics_path.read_text().splitlines()]
    assert len(records) > 0
    assert any(r.get("type") == "eval" and r.get("phase") == "periodic" for r in records)
    assert any(r.get("type") == "train" and r.get("wave") == 2 for r in records)
    assert (save_dir / "best_checkpoint.pt").exists()

    updated = student.updated_tensors()
    dst_ckpt = tmp_path / "dst_ckpt"
    summary = export_exl3_checkpoint(
        src_ckpt,
        dst_ckpt,
        updated,
        qad_manifest={
            "best_kld": result["best_kld"],
            "best_step": result["best_step"],
            "pre_kld": result["pre_kld"],
        },
    )
    assert summary["shards_written"] == 2
    assert summary["tensors_updated"] == len(updated)

    merged = {}
    for shard in sorted(dst_ckpt.glob("*.safetensors")):
        merged.update(load_file(str(shard)))

    fresh = SyntheticNemoChonk(seed=999, decoder=teacher.decoder)
    fresh.load_tensors(merged)
    fresh.eval()
    student.eval()
    with torch.no_grad():
        ref_logits = teacher(eval_ids)
        reloaded_logits = fresh(eval_ids)
        student_logits = student(eval_ids)
    reloaded_kld = exact_fp64_kld(ref_logits, reloaded_logits)["kld"]
    student_kld = exact_fp64_kld(ref_logits, student_logits)["kld"]
    assert abs(reloaded_kld - student_kld) < 1e-3
    assert abs(reloaded_kld - result["best_kld"]) < 1e-3


def test_smoke_cli_entrypoint(tmp_path):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    exe = Path(sys.executable).parent / "exl3-qad"
    if exe.exists():
        cmd = [str(exe), "smoke"]
    else:
        cmd = [sys.executable, "-m", "exl3_qad.cli", "smoke"]
    proc = subprocess.run(
        cmd,
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "pre_kld" in proc.stdout
    assert "->" in proc.stdout
    assert "KLD reduction" in proc.stdout


def test_param_role_does_not_misclassify_o_gate_proj_and_offline_teacher_eval(tmp_path):
    from exl3_qad.trainer import _param_role

    assert _param_role("model.language_model.layers.0.mixer.o_gate_proj.weight") == "dense"
    assert _param_role("model.language_model.layers.0.mixer.o_gate_proj.suh") == "suh"
    assert _param_role("model.language_model.layers.0.mixer.o_gate_proj.svh") == "svh"
    assert _param_role("model.language_model.layers.0.ffn.gate.weight") == "routers"
    assert _param_role("model.language_model.layers.0.ffn.router_biases") == "routers"
    assert _param_role("lm_head.weight") == "lm_head"
    assert _param_role("lm_head.suh") == "lm_head"
    assert _param_role("model.language_model.layers.1.mixer.indexer_wq_b.weight") == "indexers"
    assert _param_role("model.language_model.layers.0.mixer.A_log") == "gdn_decay"
    assert _param_role("model.language_model.layers.0.mixer.dt_bias") == "gdn_decay"
    assert _param_role("model.language_model.layers.0.mixer.decay_proj.weight") == "gdn_decay"
    assert _param_role("model.language_model.layers.0.mixer.beta_proj.weight") == "gdn_decay"
    assert _param_role("model.language_model.layers.0.attention_norm.weight") == "carriers"
    assert _param_role("model.language_model.layers.0.attention_connection.weight") == "carriers"

    teacher, student, _ = build_synthetic_pair(seed=17, noise=0.12)
    train_ids = torch.randint(0, teacher.vocab_size, (8, 8), dtype=torch.int32)
    eval_ids = torch.randint(0, teacher.vocab_size, (4, 8), dtype=torch.int32)
    cache = write_synthetic_teacher_cache(
        teacher, train_ids, tmp_path / "offline_cache", top_k=teacher.vocab_size, shard_size=4
    )
    with torch.no_grad():
        ref_logits = teacher(eval_ids)
    eval_batch = {"input_ids": eval_ids, "full_logits": ref_logits}

    cfg = QADConfig(
        wave1_steps=8,
        wave2_steps=4,
        batch_size=4,
        eval_every=4,
        save_dir=tmp_path / "offline_run",
    )
    trainer = EXL3QADTrainer(
        student=student,
        teacher=None,
        cache=cache,
        config=cfg,
        eval_loader=eval_batch,
    )
    res = trainer.run()
    assert res["steps_completed"] == 12
    assert res["best_kld"] < res["pre_kld"]


def test_equal_domain_eval_weighting_and_per_domain_metrics_logging(tmp_path):
    teacher, student, _ = build_synthetic_pair(seed=21, noise=0.15)
    generator = torch.Generator().manual_seed(321)
    domain_a_ids = torch.randint(0, teacher.vocab_size, (2, 8), generator=generator)
    domain_b_ids = torch.randint(0, teacher.vocab_size, (1, 8), generator=generator)
    domain_b_mask = torch.zeros((1, 8), dtype=torch.uint8)
    domain_b_mask[:, :2] = 1
    eval_loader = [
        {
            "domain": "domain_a",
            "input_ids": domain_a_ids,
            "attention_mask": torch.ones_like(domain_a_ids, dtype=torch.uint8),
        },
        {
            "domain": "domain_b",
            "input_ids": domain_b_ids,
            "attention_mask": domain_b_mask,
        },
    ]
    train_ids = torch.randint(0, teacher.vocab_size, (8, 8), generator=generator)
    cache = write_synthetic_teacher_cache(
        teacher, train_ids, tmp_path / "cache", top_k=teacher.vocab_size, shard_size=4
    )

    common = {
        "wave1_steps": 0,
        "wave2_steps": 0,
        "batch_size": 4,
        "eval_every": 1,
        "eval_batches": 2,
        "eval_micro_batch_size": 1,
        "save_dir": tmp_path / "direct_eval",
    }
    equal_trainer = EXL3QADTrainer(
        student,
        teacher,
        cache,
        QADConfig(**common, eval_weighting="equal_domain"),
        device="cpu",
        eval_loader=eval_loader,
    )
    items = equal_trainer._prepare_eval()
    equal_metrics = equal_trainer._evaluate(items)

    token_trainer = EXL3QADTrainer(
        student,
        teacher,
        cache,
        QADConfig(**common, eval_weighting="token"),
        device="cpu",
        eval_loader=eval_loader,
    )
    token_metrics = token_trainer._evaluate(items)

    assert set(equal_metrics["per_domain"]) == {"domain_a", "domain_b"}
    kld_a = equal_metrics["per_domain"]["domain_a"]["kld"]
    kld_b = equal_metrics["per_domain"]["domain_b"]["kld"]
    tokens_a = equal_metrics["per_domain"]["domain_a"]["tokens"]
    tokens_b = equal_metrics["per_domain"]["domain_b"]["tokens"]
    assert tokens_a == 16.0
    assert tokens_b == 2.0
    assert equal_metrics["kld"] == pytest.approx((kld_a + kld_b) / 2.0, abs=1e-12)
    expected_token = (kld_a * tokens_a + kld_b * tokens_b) / (tokens_a + tokens_b)
    assert token_metrics["kld"] == pytest.approx(expected_token, abs=1e-12)
    assert abs(equal_metrics["kld"] - token_metrics["kld"]) > 1e-6

    log_config = QADConfig(
        wave1_steps=2,
        wave2_steps=0,
        batch_size=4,
        grad_accum=1,
        eval_every=1,
        eval_batches=2,
        eval_micro_batch_size=1,
        eval_weighting="equal_domain",
        save_dir=tmp_path / "run_log",
        seed=42,
    )
    trainer = EXL3QADTrainer(
        student, teacher, cache, log_config, device="cpu", eval_loader=eval_loader
    )
    trainer.run()
    metrics_path = tmp_path / "run_log" / "metrics.jsonl"
    records = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
    ]
    eval_records = [record for record in records if record.get("type") == "eval"]
    assert eval_records
    for record in eval_records:
        assert set(record["per_domain"]) == {"domain_a", "domain_b"}

    with pytest.raises(ValueError):
        EXL3QADTrainer(
            student,
            teacher,
            cache,
            QADConfig(**common, eval_weighting="bogus"),
            device="cpu",
            eval_loader=eval_loader,
        )


def test_collect_eval_batches_keeps_logits_on_cpu(tmp_path, monkeypatch):
    teacher, student, _ = build_synthetic_pair(seed=23, noise=0.12)
    ids = torch.randint(0, teacher.vocab_size, (2, 8), dtype=torch.int32)
    with torch.no_grad():
        ref_logits = teacher(ids)
    train_ids = torch.randint(0, teacher.vocab_size, (4, 8), dtype=torch.int32)
    cache = write_synthetic_teacher_cache(
        teacher,
        train_ids,
        tmp_path / "cpu_eval_cache",
        top_k=teacher.vocab_size,
        shard_size=2,
    )
    cfg = QADConfig(wave1_steps=0, wave2_steps=0, save_dir=tmp_path / "cpu_eval")
    eval_batch = {
        "domain": "code",
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids, dtype=torch.uint8),
        "full_logits": ref_logits,
    }
    trainer = EXL3QADTrainer(
        student,
        teacher=None,
        cache=cache,
        config=cfg,
        device="cpu",
        eval_loader=eval_batch,
    )

    def _forbid_move(batch):
        raise AssertionError(f"eval batches must stay on CPU: {batch.keys()}")

    monkeypatch.setattr(trainer, "_move_batch", _forbid_move)
    batches = trainer._collect_eval_batches()
    assert len(batches) == 1
    assert batches[0]["full_logits"].device.type == "cpu"
    items = trainer._prepare_eval()
    assert items[0]["ref_logits"].device.type == "cpu"
    assert items[0]["input_ids"].device.type == "cpu"
    assert items[0]["attention_mask"].device.type == "cpu"

    recorded_device: dict[str, object] = {}
    original_iter = cache.iter_batches

    def _spy_iter(*args, **kwargs):
        recorded_device["device"] = kwargs.get("device")
        return original_iter(*args, **kwargs)

    monkeypatch.setattr(cache, "iter_batches", _spy_iter)
    trainer.eval_loader = None
    cached_batches = trainer._collect_eval_batches()
    assert cached_batches
    assert torch.device(str(recorded_device["device"])).type == "cpu"


def test_apply_wave_preserves_unbound_param_ids(tmp_path):
    teacher, student, _ = build_synthetic_pair(seed=29, noise=0.12)
    del teacher
    cfg = QADConfig(wave1_steps=0, wave2_steps=0, save_dir=tmp_path / "wave")
    trainer = EXL3QADTrainer(
        student, teacher=None, cache=None, config=cfg, device="cpu"
    )
    params = dict(student.named_parameters())
    unbound_name = "blocks.0.norm1.weight"
    comparable_name = "blocks.0.norm2.weight"
    router_name = "blocks.0.moe.gate.weight"
    student._unbound_param_ids = {id(params[unbound_name])}

    for wave in (1, 2):
        trainer._apply_wave(wave)
        assert params[unbound_name].requires_grad is False
        assert params[comparable_name].requires_grad is True
        assert params[router_name].requires_grad is (wave >= 2)


def test_return_aux_false_when_aux_weights_zero_and_during_eval(tmp_path):
    teacher, student, _ = build_synthetic_pair(seed=31, noise=0.12)

    class _RecordingModel(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner
            self.return_aux_calls = []

        def forward(self, input_ids, attention_mask=None, return_aux=True):
            self.return_aux_calls.append(return_aux)
            return self.inner(input_ids, attention_mask=attention_mask)

    model = _RecordingModel(student)
    ids = torch.randint(0, teacher.vocab_size, (2, 8), dtype=torch.int32)
    cfg_zero_aux = QADConfig(
        wave1_steps=0,
        wave2_steps=0,
        w_hmse=0.0,
        w_router=0.0,
        w_idx=0.0,
        save_dir=tmp_path / "aux_zero",
    )
    trainer_zero = EXL3QADTrainer(
        model, teacher=None, cache=None, config=cfg_zero_aux, device="cpu"
    )
    trainer_zero._call_model(model, ids)
    assert model.return_aux_calls[-1] is False

    cfg_aux = QADConfig(
        wave1_steps=0,
        wave2_steps=0,
        w_hmse=1.0,
        w_router=0.1,
        w_idx=0.1,
        save_dir=tmp_path / "aux_on",
    )
    trainer_aux = EXL3QADTrainer(
        model, teacher=None, cache=None, config=cfg_aux, device="cpu"
    )
    trainer_aux._call_model(model, ids)
    assert model.return_aux_calls[-1] is True

    with torch.no_grad():
        ref_logits = student(ids)
    items = [
        {
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids, dtype=torch.uint8),
            "ref_logits": ref_logits,
            "domain": "code",
        }
    ]
    model.return_aux_calls.clear()
    trainer_aux._evaluate(items)
    assert model.return_aux_calls
    assert all(value is False for value in model.return_aux_calls)


def test_tokens_seen_counts_non_pad_tokens(tmp_path):
    from exl3_qad.teacher_cache import TeacherTopKCache

    teacher, student, _ = build_synthetic_pair(seed=37, noise=0.12)
    ids = torch.randint(0, teacher.vocab_size, (2, 6), generator=torch.Generator().manual_seed(1))
    masks = torch.tensor(
        [[1, 1, 1, 1, 0, 0], [1, 1, 1, 0, 0, 0]], dtype=torch.uint8
    )
    cache = TeacherTopKCache(tmp_path / "masked_cache")
    with torch.no_grad():
        logits = teacher(ids.long())
        probs = torch.softmax(logits.float(), dim=-1)
        topk_probs, topk_indices = torch.topk(
            probs, k=teacher.vocab_size, dim=-1
        )
    cache.write_shard(
        input_ids=ids.to(torch.int64),
        topk_indices=topk_indices,
        topk_probs=topk_probs,
        attention_mask=masks,
    )

    eval_ids = torch.randint(0, teacher.vocab_size, (2, 6), dtype=torch.int32)
    with torch.no_grad():
        eval_logits = teacher(eval_ids)
    eval_batch = {
        "domain": "code",
        "input_ids": eval_ids,
        "attention_mask": torch.ones_like(eval_ids, dtype=torch.uint8),
        "full_logits": eval_logits,
    }
    cfg = QADConfig(
        wave1_steps=1,
        wave2_steps=0,
        batch_size=2,
        grad_accum=1,
        eval_batches=1,
        eval_every=10,
        save_dir=tmp_path / "tokens_seen",
    )
    trainer = EXL3QADTrainer(
        student,
        teacher=None,
        cache=cache,
        config=cfg,
        device="cpu",
        eval_loader=eval_batch,
    )
    result = trainer.run()
    assert result["steps_completed"] == 1
    assert result["tokens_seen"] == 7


def test_wave2_router_warmup_scales_routers_indexers_lr(tmp_path, monkeypatch):
    teacher, student, _ = build_synthetic_pair(seed=41, noise=0.12)
    train_ids = torch.randint(
        0, teacher.vocab_size, (8, 4), generator=torch.Generator().manual_seed(2)
    )
    cache = write_synthetic_teacher_cache(
        teacher,
        train_ids,
        tmp_path / "router_cache",
        top_k=teacher.vocab_size,
        shard_size=4,
    )
    eval_ids = torch.randint(
        0, teacher.vocab_size, (2, 4), generator=torch.Generator().manual_seed(3)
    )
    with torch.no_grad():
        eval_logits = teacher(eval_ids)
    eval_batch = {
        "domain": "code",
        "input_ids": eval_ids,
        "attention_mask": torch.ones_like(eval_ids, dtype=torch.uint8),
        "full_logits": eval_logits,
    }
    router_lr = 1e-3
    cfg = QADConfig(
        wave1_steps=2,
        wave2_steps=20,
        batch_size=2,
        grad_accum=1,
        router_lr=router_lr,
        eval_batches=1,
        eval_every=100,
        save_dir=tmp_path / "router_lr",
    )
    recorded_lrs: dict[str, list[float]] = {}
    original_make_optimizer = EXL3QADTrainer._make_optimizer

    def _recording_make_optimizer(self):
        optimizer = original_make_optimizer(self)
        original_step = optimizer.step

        def _recorded_step(*args, **kwargs):
            for group in optimizer.param_groups:
                recorded_lrs.setdefault(group.get("name", "?"), []).append(
                    float(group["lr"])
                )
            return original_step(*args, **kwargs)

        optimizer.step = _recorded_step
        return optimizer

    monkeypatch.setattr(
        EXL3QADTrainer, "_make_optimizer", _recording_make_optimizer
    )
    trainer = EXL3QADTrainer(
        student,
        teacher=None,
        cache=cache,
        config=cfg,
        device="cpu",
        eval_loader=eval_batch,
    )
    result = trainer.run()
    assert result["steps_completed"] == 22
    router_lrs = recorded_lrs["routers"]
    assert len(router_lrs) == 22
    wave2_lrs = router_lrs[2:]
    assert len(wave2_lrs) == 20
    # w2_warmup = max(min_wu=5, round(0.1 * 20)) = 5: step 0 is 0.2x, step 4 is 1.0x.
    assert wave2_lrs[0] == pytest.approx(router_lr * 0.2, rel=1e-12)
    assert wave2_lrs[1] == pytest.approx(router_lr * 0.4, rel=1e-12)
    assert wave2_lrs[4] == pytest.approx(router_lr, rel=1e-12)
    # Cosine schedule ends at 0.1x base_lr.
    assert wave2_lrs[-1] == pytest.approx(router_lr * 0.1, rel=1e-12)
    assert wave2_lrs[5] > wave2_lrs[-1]

    # Wave-1 and Wave-2 _lr_scale enforce min_wu=5 for >=10 steps and max(1, steps//3) for <10.
    assert EXL3QADTrainer._lr_scale(0, 20, 0.05) == pytest.approx(0.2, rel=1e-12)
    assert EXL3QADTrainer._lr_scale(1, 20, 0.05) == pytest.approx(0.4, rel=1e-12)
    assert EXL3QADTrainer._lr_scale(4, 20, 0.05) == pytest.approx(1.0, rel=1e-12)
    assert EXL3QADTrainer._lr_scale(19, 20, 0.05) == pytest.approx(0.1, rel=1e-12)
    # For 6 steps (<10): min_wu = max(1, 6 // 3) = 2 -> step 0 is 0.5x, step 1 is 1.0x.
    assert EXL3QADTrainer._lr_scale(0, 6, 0.05) == pytest.approx(0.5, rel=1e-12)
    assert EXL3QADTrainer._lr_scale(1, 6, 0.05) == pytest.approx(1.0, rel=1e-12)


def test_fp32_master_and_blockwise_8bit_prevent_bf16_underflow():
    from exl3_qad.optim import Blockwise8BitAdamW, FP32MasterAdamW

    torch.manual_seed(0)
    lr = 1e-6
    steps = 100

    p_vanilla = torch.nn.Parameter(torch.full((64,), 0.03, dtype=torch.bfloat16))
    opt_vanilla = torch.optim.AdamW([p_vanilla], lr=lr, weight_decay=0.0)
    for _ in range(steps):
        p_vanilla.grad = torch.ones_like(p_vanilla)
        opt_vanilla.step()
    assert torch.equal(
        p_vanilla.detach(), torch.full((64,), 0.03, dtype=torch.bfloat16)
    )

    for label, make_opt in (
        ("fp32_master", lambda ps: FP32MasterAdamW(ps, lr=lr, weight_decay=0.0)),
        (
            "blockwise_8bit_auto",
            lambda ps: Blockwise8BitAdamW(ps, lr=lr, weight_decay=0.0, block_size=32),
        ),
        (
            "blockwise_8bit_int8",
            lambda ps: Blockwise8BitAdamW(
                ps, lr=lr, weight_decay=0.0, block_size=32, use_fp8=False
            ),
        ),
    ):
        p_small = torch.nn.Parameter(torch.full((64,), 0.03, dtype=torch.bfloat16))
        p_unit = torch.nn.Parameter(torch.full((64,), 1.0, dtype=torch.bfloat16))
        init_small_f32 = p_small.detach().to(torch.float32).clone()
        init_unit_f32 = p_unit.detach().to(torch.float32).clone()
        opt = make_opt([p_small, p_unit])
        for _ in range(steps):
            p_small.grad = torch.ones_like(p_small)
            p_unit.grad = torch.ones_like(p_unit)
            opt.step()
        st_small = opt.state[p_small]
        st_unit = opt.state[p_unit]
        assert st_small["master"].dtype == torch.float32, label
        assert st_unit["master"].dtype == torch.float32, label
        small_delta = (init_small_f32 - st_small["master"]).mean().item()
        unit_delta = (init_unit_f32 - st_unit["master"]).mean().item()
        assert small_delta == pytest.approx(steps * lr, rel=0.15), label
        assert unit_delta == pytest.approx(steps * lr, rel=0.15), label
        # After 100 steps * 1e-6 = 1e-4 (> BF16 half-ULP 6.1e-5 at 0.03), BF16 param moves.
        assert not torch.equal(
            p_small.detach(), torch.full((64,), 0.03, dtype=torch.bfloat16)
        ), label
        if label != "fp32_master":
            expected_dtypes = (
                (torch.float8_e5m2, torch.int8)
                if label == "blockwise_8bit_auto"
                else (torch.int8,)
            )
            assert st_small["exp_avg"].dtype in expected_dtypes, label
            assert st_small["exp_avg_sq"].dtype in expected_dtypes, label
            assert st_small["exp_avg_scale"].dtype == torch.float32, label
            assert st_small["exp_avg_sq_scale"].dtype == torch.float32, label

    # Verify update_clamp=3.0 bounds extreme normalized Adam steps.
    for opt_cls in (FP32MasterAdamW, Blockwise8BitAdamW):
        p = torch.nn.Parameter(torch.zeros(16, dtype=torch.float32))
        opt = opt_cls([p], lr=1e-3, betas=(0.0, 0.999), eps=0.0, update_clamp=3.0)
        p.grad = torch.full_like(p, 1e-3)
        opt.step()
        prev = opt.state[p]["master"].clone()
        p.grad = torch.full_like(p, 1.0)
        opt.step()
        step_delta = (prev - opt.state[p]["master"]).abs().max().item()
        assert step_delta <= 3.0 * 1e-3 + 1e-9


def test_per_family_gradient_clipping_isolates_families(tmp_path, monkeypatch):
    class _FamilyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            q_proj = torch.nn.Linear(4, 4, bias=False)
            q_proj.register_parameter("suh", torch.nn.Parameter(torch.ones(4, dtype=torch.float32)))
            mixer = torch.nn.Module()
            mixer.q_proj = q_proj
            mixer.register_parameter(
                "A_log", torch.nn.Parameter(torch.zeros(4, dtype=torch.float32))
            )
            ffn = torch.nn.Module()
            ffn.gate = torch.nn.Linear(4, 4, bias=False)
            layer = torch.nn.Module()
            layer.mixer = mixer
            layer.ffn = ffn
            self.layers = torch.nn.ModuleList([layer])

        def forward(self, input_ids, attention_mask=None):
            del attention_mask
            x = input_ids.float()
            layer = self.layers[0]
            return (
                layer.mixer.q_proj.suh.sum() * 0.0
                + layer.mixer.A_log.sum() * 0.0
                + layer.ffn.gate.weight.sum() * 0.0
                + layer.mixer.q_proj.weight.sum() * 0.0
                + x.unsqueeze(-1).expand(*x.shape, 4)
            )

    def _run_case(per_family_clip: bool, name: str):
        model = _FamilyModel()

        ids = torch.randint(0, 4, (2, 4), dtype=torch.int32)
        ref = torch.randn(2, 4, 4)
        probs = torch.softmax(ref, dim=-1)
        topk_p, topk_i = torch.topk(probs, k=4, dim=-1)
        from exl3_qad.teacher_cache import TeacherTopKCache

        cache = TeacherTopKCache(tmp_path / f"cache_{name}")
        cache.write_shard(
            input_ids=ids,
            topk_indices=topk_i,
            topk_probs=topk_p,
            attention_mask=torch.ones_like(ids, dtype=torch.uint8),
        )
        cfg = QADConfig(
            wave1_steps=0,
            wave2_steps=1,
            batch_size=2,
            max_grad_norm=0.5,
            per_family_clip=per_family_clip,
            eval_every=1,
            save_dir=tmp_path / f"run_{name}",
            w_hmse=0.0,
            w_router=0.0,
            w_idx=0.0,
        )
        trainer = EXL3QADTrainer(
            model,
            teacher=None,
            cache=cache,
            config=cfg,
            device="cpu",
            eval_loader={
                "input_ids": ids,
                "attention_mask": torch.ones_like(ids, dtype=torch.uint8),
                "full_logits": ref,
            },
        )

        # Inject controlled gradients right after backward and capture norms before step.
        captured: dict[str, float] = {}
        suh_p = model.layers[0].mixer.q_proj.suh
        a_log_p = model.layers[0].mixer.A_log
        gate_p = model.layers[0].ffn.gate.weight

        def _fake_step_loss(batch):
            del batch
            loss = suh_p.sum() * 0.0 + a_log_p.sum() * 0.0 + gate_p.sum() * 0.0
            suh_p.register_hook(lambda _: torch.full_like(suh_p, 50.0))  # norm = 100.0
            a_log_p.register_hook(lambda _: torch.full_like(a_log_p, 0.05))  # norm = 0.1
            gate_p.register_hook(lambda _: torch.full_like(gate_p, 0.025))  # norm = 0.1
            return loss, {"kl": torch.tensor(0.0)}

        monkeypatch.setattr(trainer, "_training_step_loss", _fake_step_loss)
        orig_make_opt = trainer._make_optimizer

        def _spy_make_opt():
            opt = orig_make_opt()
            orig_step = opt.step

            def _spy_step(*args, **kwargs):
                captured["suh"] = float(suh_p.grad.norm().item())
                captured["a_log"] = float(a_log_p.grad.norm().item())
                captured["gate"] = float(gate_p.grad.norm().item())
                return orig_step(*args, **kwargs)

            opt.step = _spy_step
            return opt

        monkeypatch.setattr(trainer, "_make_optimizer", _spy_make_opt)
        trainer.run()
        records = [
            json.loads(line)
            for line in (tmp_path / f"run_{name}" / "metrics.jsonl").read_text().splitlines()
        ]
        train_rec = next(r for r in records if r.get("type") == "train")
        return captured, train_rec

    cap_pf, rec_pf = _run_case(True, "per_family")
    assert cap_pf["suh"] == pytest.approx(0.5, rel=1e-5)
    assert cap_pf["a_log"] == pytest.approx(0.1, rel=1e-5)
    assert cap_pf["gate"] == pytest.approx(0.1, rel=1e-5)
    assert rec_pf["grad_norm_by_family"]["suh"] == pytest.approx(100.0, rel=1e-4)
    assert rec_pf["grad_norm_by_family"]["gdn_decay"] == pytest.approx(0.1, rel=1e-4)
    assert rec_pf["grad_norm_by_family"]["routers"] == pytest.approx(0.1, rel=1e-4)
    assert rec_pf["grad_norm"] >= 100.0

    cap_gl, _ = _run_case(False, "global")
    assert cap_gl["suh"] == pytest.approx(0.5, rel=1e-3)
    assert cap_gl["a_log"] < 0.001
    assert cap_gl["gate"] < 0.001


def test_freeze_lm_head_and_indexers_have_zero_optimizer_state(tmp_path):
    class _ModelWithHeadAndIndexer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lm_head = torch.nn.Linear(4, 4, bias=False)
            self.indexer_wq_b = torch.nn.Linear(4, 4, bias=False)
            self.q_proj = torch.nn.Linear(4, 4, bias=False)

        def forward(self, input_ids, attention_mask=None):
            del attention_mask
            h = self.q_proj(input_ids.float().unsqueeze(-1).expand(-1, -1, 4))
            idx = self.indexer_wq_b(h)
            return self.lm_head(h + idx * 0.1)

    def _build(w_idx: float, subdir: str):
        model = _ModelWithHeadAndIndexer()
        ids = torch.randint(0, 4, (4, 4), dtype=torch.int32)
        with torch.no_grad():
            ref = model(ids)
        probs = torch.softmax(ref.float(), dim=-1)
        topk_p, topk_i = torch.topk(probs, k=4, dim=-1)
        from exl3_qad.teacher_cache import TeacherTopKCache

        cache = TeacherTopKCache(tmp_path / f"cache_{subdir}")
        cache.write_shard(
            input_ids=ids,
            topk_indices=topk_i,
            topk_probs=topk_p,
            attention_mask=torch.ones_like(ids, dtype=torch.uint8),
        )
        trainer = EXL3QADTrainer(
            model,
            teacher=None,
            cache=cache,
            config=QADConfig(
                wave1_steps=1,
                wave2_steps=1,
                batch_size=2,
                w_idx=w_idx,
                w_hmse=0.0,
                w_router=0.0,
                freeze_lm_head=True,
                freeze_indexers=True,
                save_dir=tmp_path / f"out_{subdir}",
            ),
            device="cpu",
            eval_loader={
                "input_ids": ids[:2],
                "attention_mask": torch.ones_like(ids[:2], dtype=torch.uint8),
                "full_logits": ref[:2],
            },
        )
        return model, trainer

    model_frozen, trainer_frozen = _build(w_idx=0.0, subdir="frozen")
    lm_head_before = model_frozen.lm_head.weight.detach().clone()
    indexer_before = model_frozen.indexer_wq_b.weight.detach().clone()
    trainer_frozen.run()
    opt_params = {
        p for g in trainer_frozen._optimizer.param_groups for p in g["params"]
    }
    assert model_frozen.lm_head.weight not in opt_params
    assert model_frozen.indexer_wq_b.weight not in opt_params
    assert model_frozen.q_proj.weight in opt_params
    assert model_frozen.lm_head.weight not in trainer_frozen._optimizer.state
    assert model_frozen.indexer_wq_b.weight not in trainer_frozen._optimizer.state
    assert torch.equal(model_frozen.lm_head.weight.detach(), lm_head_before)
    assert torch.equal(model_frozen.indexer_wq_b.weight.detach(), indexer_before)

    # When w_idx > 0, freeze_indexers auto-overrides to False.
    model_idx, trainer_idx = _build(w_idx=0.05, subdir="idx_on")
    trainer_idx.run()
    opt_params_idx = {
        p for g in trainer_idx._optimizer.param_groups for p in g["params"]
    }
    assert model_idx.lm_head.weight not in opt_params_idx
    assert model_idx.indexer_wq_b.weight in opt_params_idx


def test_build_loss_mask_per_sequence_normalization(tmp_path):
    from exl3_qad.ood_eval import NEMOCHONK_SPAN_TOKEN_IDS

    tids = NEMOCHONK_SPAN_TOKEN_IDS

    _, student, _ = build_synthetic_pair(seed=5, noise=0.1)
    # Row 0: 0%-assistant prose (10 valid + 10 pad).
    # Row 1: 90%-prompt / 10%-assistant chat (18 prompt tokens incl. [/INST], 2 asst tokens).
    ids = torch.full((2, 20), 100, dtype=torch.long)
    attn = torch.ones((2, 20), dtype=torch.uint8)
    attn[0, 10:] = 0
    ids[1, 17] = tids["inst_end"]
    ids[1, 18] = 200
    ids[1, 19] = 201

    trainer_norm = EXL3QADTrainer(
        student,
        teacher=None,
        cache=None,
        config=QADConfig(
            prompt_loss_weight=0.1,
            normalize_loss_weights_per_seq=True,
            save_dir=tmp_path / "norm_on",
        ),
        device="cpu",
    )
    w_norm = trainer_norm._build_loss_mask(ids, attn, torch.device("cpu"))
    assert w_norm is not None
    assert w_norm[0, :10].mean().item() == pytest.approx(1.0, abs=1e-6)
    assert w_norm[0, 10:].abs().sum().item() == 0.0
    assert w_norm[1].mean().item() == pytest.approx(1.0, abs=1e-6)
    assert w_norm[1, 18].item() == pytest.approx(w_norm[1, 0].item() * 10.0, rel=1e-5)

    trainer_raw = EXL3QADTrainer(
        student,
        teacher=None,
        cache=None,
        config=QADConfig(
            prompt_loss_weight=0.1,
            normalize_loss_weights_per_seq=False,
            save_dir=tmp_path / "norm_off",
        ),
        device="cpu",
    )
    w_raw = trainer_raw._build_loss_mask(ids, attn, torch.device("cpu"))
    assert w_raw is not None
    assert w_raw[0, :10].mean().item() == pytest.approx(1.0, abs=1e-6)
    assert w_raw[1].mean().item() < 0.3


def test_w_rms_scale_dense_lr_and_eval_disable_tf32(tmp_path):
    class _TwoDenseModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.small_proj = torch.nn.Linear(4, 4, bias=False)
            self.large_proj = torch.nn.Linear(4, 4, bias=False)
            with torch.no_grad():
                self.small_proj.weight.fill_(0.01)  # w_rms = 0.01 -> 0.25 * dense_lr
                self.large_proj.weight.fill_(0.20)  # w_rms = 0.20 -> capped at dense_lr

        def forward(self, input_ids, attention_mask=None, return_aux=False):
            del attention_mask, return_aux
            x = input_ids.float().unsqueeze(-1).expand(-1, -1, 4)
            return self.small_proj(x) + self.large_proj(x)

    model = _TwoDenseModel()
    dense_lr = 4e-6
    trainer = EXL3QADTrainer(
        model,
        teacher=None,
        cache=None,
        config=QADConfig(
            dense_lr=dense_lr,
            w_rms_scale_dense_lr=True,
            eval_disable_tf32=True,
            save_dir=tmp_path / "wrms",
        ),
        device="cpu",
    )
    opt = trainer._make_optimizer()
    lr_by_param = {g["params"][0]: g["base_lr"] for g in opt.param_groups}
    assert lr_by_param[model.small_proj.weight] == pytest.approx(dense_lr * 0.25, rel=1e-5)
    assert lr_by_param[model.large_proj.weight] == pytest.approx(dense_lr, rel=1e-5)

    # Verify TF32 is disabled during _evaluate and restored afterward without mixed APIs.
    observed_tf32: list[bool] = []
    observed_prec: list[str] = []
    orig_fwd = model.forward

    def _spy_fwd(*args, **kwargs):
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            observed_tf32.append(bool(torch.backends.cuda.matmul.allow_tf32))
        observed_prec.append(torch.get_float32_matmul_precision())
        return orig_fwd(*args, **kwargs)

    model.forward = _spy_fwd
    prev_prec = torch.get_float32_matmul_precision()
    prev_cudnn = bool(torch.backends.cudnn.allow_tf32)
    try:
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True
        ids = torch.randint(0, 4, (2, 4), dtype=torch.int32)
        trainer._evaluate(
            [
                {
                    "input_ids": ids,
                    "attention_mask": torch.ones_like(ids, dtype=torch.uint8),
                    "ref_logits": torch.zeros(2, 4, 4),
                    "domain": "code",
                }
            ]
        )
        assert observed_prec and all(p == "highest" for p in observed_prec)
        assert observed_tf32 and all(v is False for v in observed_tf32)
        assert torch.get_float32_matmul_precision() == "high"
        assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.backends.cudnn.allow_tf32 is True
    finally:
        torch.set_float32_matmul_precision(prev_prec)
        torch.backends.cudnn.allow_tf32 = prev_cudnn


def test_tail_mass_forwarded_only_when_loss_accepts_it(tmp_path):
    _, student, _ = build_synthetic_pair(seed=9, noise=0.1)
    ids = torch.randint(0, student.vocab_size, (2, 4), dtype=torch.int32)
    batch = {
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids, dtype=torch.uint8),
        "topk_indices": torch.arange(4).view(1, 1, 4).expand(2, 4, 4),
        "topk_probs": torch.full((2, 4, 4), 0.2),
        "tail_mass": torch.full((2, 4), 0.2, dtype=torch.float32),
    }

    class _NoTailLoss(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.seen_kwargs = None

        def forward(
            self,
            student_logits,
            teacher_indices,
            teacher_probs,
            mask=None,
            hidden_student=None,
            hidden_teacher=None,
            router_student=None,
            router_teacher=None,
            idx_student=None,
            idx_teacher=None,
            vocab_chunk=None,
        ):
            del student_logits, teacher_indices, teacher_probs, mask
            del hidden_student, hidden_teacher, router_student, router_teacher
            del idx_student, idx_teacher, vocab_chunk
            self.seen_kwargs = False
            return torch.zeros(()), {}

    class _WithTailLoss(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.seen_tail = None

        def forward(
            self,
            student_logits,
            teacher_indices,
            teacher_probs,
            mask=None,
            hidden_student=None,
            hidden_teacher=None,
            router_student=None,
            router_teacher=None,
            idx_student=None,
            idx_teacher=None,
            vocab_chunk=None,
            teacher_tail_mass=None,
        ):
            del student_logits, teacher_indices, teacher_probs, mask
            del hidden_student, hidden_teacher, router_student, router_teacher
            del idx_student, idx_teacher, vocab_chunk
            self.seen_tail = teacher_tail_mass
            return torch.zeros(()), {}

    loss_no_tail = _NoTailLoss()
    t1 = EXL3QADTrainer(
        student,
        teacher=None,
        cache=None,
        config=QADConfig(save_dir=tmp_path / "no_tail"),
        device="cpu",
        loss_fn=loss_no_tail,
    )
    t1._training_step_loss(batch)
    assert loss_no_tail.seen_kwargs is False

    loss_with_tail = _WithTailLoss()
    t2 = EXL3QADTrainer(
        student,
        teacher=None,
        cache=None,
        config=QADConfig(save_dir=tmp_path / "with_tail"),
        device="cpu",
        loss_fn=loss_with_tail,
    )
    t2._training_step_loss(batch)
    assert loss_with_tail.seen_tail is not None
    assert torch.equal(loss_with_tail.seen_tail, batch["tail_mass"])


def test_freeze_routers_wave2_and_lean_snapshot(tmp_path):
    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lm_head = torch.nn.Linear(4, 4, bias=False)
            self.indexer_wq_b = torch.nn.Linear(4, 4, bias=False)
            self.q_proj = torch.nn.Linear(4, 4, bias=False)
            self.ffn = torch.nn.Module()
            self.ffn.gate = torch.nn.Linear(4, 4, bias=False)

        def forward(self, input_ids, attention_mask=None):
            del attention_mask
            x = input_ids.float().unsqueeze(-1).expand(-1, -1, 4)
            return self.lm_head(self.q_proj(x) + self.indexer_wq_b(x) * 0.1)

    for label, cfg_kwargs in (
        ("explicit_freeze", {"freeze_routers": True, "router_lr": 1e-4}),
        ("zero_router_lr", {"freeze_routers": False, "router_lr": 0.0}),
    ):
        model = _Model()
        model._unbound_param_ids = {id(model.q_proj.weight)}
        trainer = EXL3QADTrainer(
            model,
            teacher=None,
            cache=None,
            config=QADConfig(
                wave1_steps=1,
                wave2_steps=1,
                freeze_lm_head=True,
                freeze_indexers=True,
                w_idx=0.0,
                save_dir=tmp_path / label,
                **cfg_kwargs,
            ),
            device="cpu",
        )
        trainer._apply_wave(2)
        assert model.ffn.gate.weight.requires_grad is False, label
        assert model.lm_head.weight.requires_grad is False, label
        assert model.indexer_wq_b.weight.requires_grad is False, label
        assert model.q_proj.weight.requires_grad is False, label
        with pytest.raises(ValueError, match="no parameters"):
            trainer._make_optimizer()
        assert trainer._snapshot_trainable_state() == {}, label

    # When only lm_head and indexers are frozen (and routers active), snapshot keeps
    # trainable q_proj and gate, and omits frozen lm_head and indexers.
    model = _Model()
    trainer = EXL3QADTrainer(
        model,
        teacher=None,
        cache=None,
        config=QADConfig(
            freeze_lm_head=True,
            freeze_indexers=True,
            freeze_routers=False,
            router_lr=5e-5,
            w_idx=0.0,
            save_dir=tmp_path / "partial_frozen",
        ),
        device="cpu",
    )
    snap = trainer._snapshot_trainable_state()
    assert "q_proj.weight" in snap
    assert "ffn.gate.weight" in snap
    assert "lm_head.weight" not in snap
    assert "indexer_wq_b.weight" not in snap


def test_split_suh_svh_groups_lr_fallback_and_sparse_row_mask(tmp_path):
    class _SuhSvhModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_parameter("w_suh", torch.nn.Parameter(torch.full((4, 4), 0.02)))
            self.register_parameter("w_svh", torch.nn.Parameter(torch.full((4, 4), 1.0)))
            self.q_proj = torch.nn.Linear(4, 4, bias=False)

        def forward(self, input_ids, attention_mask=None):
            del attention_mask
            x = input_ids.float().unsqueeze(-1).expand(-1, -1, 4)
            return self.q_proj(x) + (self.w_suh + self.w_svh).sum() * 0.0

    model = _SuhSvhModel()
    # Fallback to suh_svh_lr when suh_lr / svh_lr are None.
    t_fallback = EXL3QADTrainer(
        model,
        teacher=None,
        cache=None,
        config=QADConfig(suh_svh_lr=3e-4, save_dir=tmp_path / "fb"),
        device="cpu",
    )
    opt_fb = t_fallback._make_optimizer()
    groups_fb = {g["name"]: g for g in opt_fb.param_groups}
    assert {"suh", "svh", "dense"} == set(groups_fb)
    assert groups_fb["suh"]["lr"] == pytest.approx(3e-4)
    assert groups_fb["svh"]["lr"] == pytest.approx(3e-4)
    assert groups_fb["suh"]["sparse_row_mask"] is True
    assert groups_fb["svh"]["sparse_row_mask"] is True
    assert groups_fb["dense"].get("sparse_row_mask", False) is False

    # Explicit suh_lr / svh_lr override independently.
    t_split = EXL3QADTrainer(
        model,
        teacher=None,
        cache=None,
        config=QADConfig(
            suh_svh_lr=3e-4,
            suh_lr=1e-5,
            svh_lr=8e-4,
            save_dir=tmp_path / "split",
        ),
        device="cpu",
    )
    opt_sp = t_split._make_optimizer()
    groups_sp = {g["name"]: g for g in opt_sp.param_groups}
    assert groups_sp["suh"]["lr"] == pytest.approx(1e-5)
    assert groups_sp["svh"]["lr"] == pytest.approx(8e-4)
    assert groups_sp["suh"]["params"] == [model.w_suh]
    assert groups_sp["svh"]["params"] == [model.w_svh]


def test_nonfinite_skip_guard_leaves_weights_untouched_and_logs_flag(
    tmp_path, monkeypatch
):
    from exl3_qad.teacher_cache import TeacherTopKCache

    class _TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(4, 4, bias=False)
            with torch.no_grad():
                self.q_proj.weight.fill_(0.25)

        def forward(self, input_ids, attention_mask=None):
            del attention_mask
            x = input_ids.float().unsqueeze(-1).expand(-1, -1, 4)
            return self.q_proj(x)

    model = _TinyModel()
    init_w = model.q_proj.weight.detach().clone()
    ids = torch.randint(0, 4, (2, 4), dtype=torch.int32)
    ref = torch.randn(2, 4, 4)
    probs = torch.softmax(ref, dim=-1)
    topk_p, topk_i = torch.topk(probs, k=4, dim=-1)
    cache = TeacherTopKCache(tmp_path / "nan_cache")
    cache.write_shard(
        input_ids=ids,
        topk_indices=topk_i,
        topk_probs=topk_p,
        attention_mask=torch.ones_like(ids, dtype=torch.uint8),
    )
    save_dir = tmp_path / "nan_run"
    trainer = EXL3QADTrainer(
        model,
        teacher=None,
        cache=cache,
        config=QADConfig(
            wave1_steps=3,
            wave2_steps=0,
            batch_size=2,
            dense_lr=1e-2,
            eval_every=100,
            save_dir=save_dir,
        ),
        device="cpu",
        eval_loader={
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids, dtype=torch.uint8),
            "full_logits": ref,
        },
    )
    call_count = {"n": 0}
    weight_after_step: list[torch.Tensor] = []

    def _step_loss(batch):
        del batch
        call_count["n"] += 1
        step_i = call_count["n"]
        if step_i == 1:
            # NaN gradient on step 1
            model.q_proj.weight.register_hook(
                lambda g: torch.full_like(g, float("nan"))
            )
            return model.q_proj.weight.sum() * 1.0, {"kl": torch.tensor(0.5)}
        if step_i == 2:
            # Inf loss on step 2 (recreate hook-free loss via direct finite tensor)
            return model.q_proj.weight.sum() * 0.0 + float("inf"), {
                "kl": torch.tensor(float("inf"))
            }
        # Finite step 3
        weight_after_step.append(model.q_proj.weight.detach().clone())
        return model.q_proj.weight.sum(), {"kl": torch.tensor(1.0)}

    # Avoid accumulating the NaN hook onto step 2 & 3 by overriding backward via grad assignment.
    def _step_loss_clean(batch):
        del batch
        call_count["n"] += 1
        step_i = call_count["n"]
        if step_i == 1:
            def _nan_hook(g):
                return torch.full_like(g, float("nan"))

            h = model.q_proj.weight.register_hook(_nan_hook)
            loss = model.q_proj.weight.sum()
            # Remove hook automatically right after backward runs
            loss._rm_hook = h  # type: ignore[attr-defined]
            return loss, {"kl": torch.tensor(0.5)}
        if step_i == 2:
            weight_after_step.append(model.q_proj.weight.detach().clone())
            return model.q_proj.weight.sum() * 0.0 + float("inf"), {
                "kl": torch.tensor(float("inf"))
            }
        weight_after_step.append(model.q_proj.weight.detach().clone())
        return model.q_proj.weight.sum(), {"kl": torch.tensor(1.0)}

    monkeypatch.setattr(trainer, "_training_step_loss", _step_loss_clean)
    orig_opt_cls = EXL3QADTrainer._make_optimizer

    def _spy_opt(self):
        opt = orig_opt_cls(self)
        orig_zero = opt.zero_grad

        def _zero(*args, **kwargs):
            # Clean any one-shot hook attached for step 1
            for h_id in list(model.q_proj.weight._backward_hooks or {}):
                del model.q_proj.weight._backward_hooks[h_id]
            return orig_zero(*args, **kwargs)

        opt.zero_grad = _zero
        return opt

    monkeypatch.setattr(EXL3QADTrainer, "_make_optimizer", _spy_opt)
    res = trainer.run()
    # Steps 1 and 2 skipped, only step 3 executed optimizer.step()
    assert res["steps_completed"] == 1
    assert torch.equal(weight_after_step[0], init_w)
    assert torch.equal(weight_after_step[1], init_w)
    records = [
        json.loads(line)
        for line in (save_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    train_recs = [r for r in records if r.get("type") == "train"]
    assert len(train_recs) == 3
    assert train_recs[0].get("skipped_nonfinite") is True
    assert train_recs[1].get("skipped_nonfinite") is True
    assert "skipped_nonfinite" not in train_recs[2]


def test_build_loss_mask_respects_precomputed_assistant_mask(tmp_path):
    _, student, _ = build_synthetic_pair(seed=13, noise=0.1)
    # Continuation chunk with NO [/INST] token inside it at all.
    ids = torch.full((2, 8), 100, dtype=torch.long)
    attn = torch.ones((2, 8), dtype=torch.uint8)
    # Row 0: entirely inside an assistant span; Row 1: first 4 tokens assistant, last 4 prompt.
    asst = torch.tensor(
        [
            [1, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 0, 0, 0, 0],
        ],
        dtype=torch.uint8,
    )
    trainer = EXL3QADTrainer(
        student,
        teacher=None,
        cache=None,
        config=QADConfig(
            prompt_loss_weight=0.2,
            normalize_loss_weights_per_seq=True,
            save_dir=tmp_path / "pre_asst",
        ),
        device="cpu",
    )
    w = trainer._build_loss_mask(ids, attn, torch.device("cpu"), assistant_mask_cpu=asst)
    assert w is not None
    # Row 0 all assistant -> uniform 1.0
    assert torch.allclose(w[0], torch.ones(8))
    # Row 1: assistant tokens get 5x prompt tokens, mean == 1.0
    assert w[1].mean().item() == pytest.approx(1.0, abs=1e-6)
    assert w[1, 0].item() == pytest.approx(w[1, 4].item() * 5.0, rel=1e-5)


def test_chunked_hidden_kl_fast_path_and_sparse_router_kl(tmp_path):
    class _HiddenStudent(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(4, 4, bias=False)
            self.lm_head = torch.nn.Linear(4, 8, bias=False)
            self.router_head = torch.nn.Linear(4, 8, bias=False)
            self.calls: list[bool] = []

        def forward(self, input_ids, attention_mask=None, return_hidden=False, return_aux=True):
            del attention_mask, return_aux
            self.calls.append(bool(return_hidden))
            h = self.proj(input_ids.float().unsqueeze(-1).expand(-1, -1, 4))
            r_lg = self.router_head(h)
            aux = {"router_logits": [r_lg, r_lg]}
            if return_hidden:
                return h, aux
            return self.lm_head(h), aux

    torch.manual_seed(0)
    model = _HiddenStudent()
    trainer = EXL3QADTrainer(
        model,
        teacher=None,
        cache=None,
        config=QADConfig(
            freeze_lm_head=True,
            w_tv=0.0,
            w_hmse=0.0,
            w_router=0.1,
            router_tau=0.5,
            router_stride=4,
            chunk_tokens=2,
            trim_padding=True,
            trim_multiple=4,
            save_dir=tmp_path / "fast_kl",
        ),
        device="cpu",
    )
    batch = {
        "input_ids": torch.randint(0, 8, (2, 8), dtype=torch.int32),
        "attention_mask": torch.tensor(
            [[1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0, 0, 0]], dtype=torch.uint8
        ),
        "topk_indices": torch.arange(4).view(1, 1, 4).expand(2, 8, 4).to(torch.int32),
        "topk_probs": torch.full((2, 8, 4), 0.2, dtype=torch.float16),
        "tail_mass": torch.full((2, 8), 0.2, dtype=torch.float32),
        "router_topk_ids": torch.arange(4).view(1, 1, 1, 4).expand(2, 2, 2, 4).to(torch.int16),
        "router_topk_probs": torch.full((2, 2, 2, 4), 0.2, dtype=torch.float16),
    }
    trimmed = trainer._trim_right_padding(batch)
    assert trimmed["input_ids"].shape == (2, 4)
    assert trimmed["router_topk_ids"].shape == (2, 2, 1, 4)
    assert trimmed["router_topk_probs"].shape == (2, 2, 1, 4)

    total, metrics = trainer._training_step_loss(batch)
    assert model.calls == [True]
    assert torch.isfinite(total)
    assert metrics["kl"].item() > 0.0
    assert metrics["router_kl"].item() > 0.0
    assert total.item() == pytest.approx(
        metrics["kl"].item() + 0.1 * metrics["router_kl"].item(), rel=1e-5
    )
    total.backward()
    assert model.proj.weight.grad is not None
    assert model.router_head.weight.grad is not None
