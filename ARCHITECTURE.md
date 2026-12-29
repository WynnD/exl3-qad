# Architecture

`exl3-qad` separates **model-agnostic quantization and distillation algorithms** from **model-specific architecture details** so numerical fixes, performance optimizations, and operational guardrails are implemented once and apply uniformly across all supported architectures.

---

## Package Layout

```text
src/exl3_qad/
├── adapters/          # ModelAdapter protocol, registry, auto-detection
│   ├── base.py        # Protocol, ModelArchSummary, shared FP32 lm_head helper
│   ├── mistral5.py    # Mistral5 / NemoChonk-Nano-95B-A7B adapter
│   ├── muse_glimmer.py# Muse Glimmer 1.5 30B dense + softcap adapter
│   └── qwen38.py      # Qwen3.8-Flash-Next (qwen4_exp) MoE + PLE + MTP adapter
├── data/              # Corpus mixing, EidoCal 55/20/25 PTQ pack, license & drift QC
│   ├── sampling.py    # 1.0x per_file_cap, in-stream license filter, routing Gini/p99:p10
│   ├── eidocal.py     # Active-token-budgeted 55/20/25 PTQ calibration pack builder
│   └── corpus.py      # Exact token-quota OPD + canonical + prose mixer
├── teacher/           # Layer-streaming lossless BF16 teacher cache engine
│   ├── slab.py        # 64-byte-aligned reusable pinned host slab (6 GiB default)
│   ├── stats.py       # Atomic per-pass expert_stats_pass_XXXX.safetensors & resume
│   ├── streaming.py   # Shard reader, sorted_orig trimmed batched PLE, stream safety
│   └── launcher.py    # Multi-GPU independent-OS-process launcher & VRAM free guard
├── mckp/              # Global O(N log N) convex-hull per-expert bitrate allocator
│   └── solver.py      # prob^p * ||W||_F^2, min_rate_idx floor, uniform fast path
├── qad/               # BF16-backbone QAD config, split suh/svh LR, per-family clip
│   └── config.py      # BF16BackboneQADConfig, param grouping, per-wave warmup
├── serving/           # Post-QAD Hessian dense requant, dead-pair zeroing, MTP transplant
├── eval/              # IEEE-754 FP64 KLD gates (OOD, GPQA, long-context, high_H)
├── ops/               # GPU proxy fencing (SIGHUP + auto-restore) & telemetry publisher
├── pipeline.py        # CampaignConfig schema, validation, and stage planning
└── cli.py             # Unified CLI entrypoint (`exl3-qad`)
```

Core low-level primitives remain at top-level `exl3_qad` for backward compatibility:
- `exl3_linear.py`: `EXL3ScaleLinear` with FP32 backward accumulation for `suh`/`svh`.
- `exl3_ptq_guards.py`: `refit_scales` rollback guards and pre-Hadamard dead-pair zeroing.
- `losses.py`: Exact cancellation-free chunked sparse KL (`exact_chunked_sparse_kl`), `build_token_loss_weights`, `compute_router_margin_kl`, and `exact_fp64_kld`.
- `optim.py` / `optim_fp8.py`: Blockwise FP8 E5M2 AdamW with FP32 master weights and sparse-MoE row-masked updates.
- `checkpoint_io.py`: Lossless EXL3 safetensors exporter with protected-key invariant checks.

---

## Key Invariants

1. **Zero BF16 optimizer underflow**: BF16 parameters are never stepped directly with standard BF16 AdamW; FP32 master weights are maintained inside `Blockwise8BitAdamW`, and recurrent decay parameters (`A_log`, `dt_bias`) remain FP32 end-to-end.
2. **Split EXL3 scale optimization**: `suh` and `svh` are always placed in distinct optimizer and gradient-clipping groups because EXL3 regularization produces an ~80x magnitude ratio between them.
3. **Independent per-family gradient clipping**: Each parameter family (`exl3_suh`, `exl3_svh`, `dense_bf16`, `norms`, `router`, `decay`) is clipped independently so high-norm scale gradients cannot suppress decay or router updates.
4. **Crash-safe teacher cache commits**: Shards are written via temporary files and atomic `replace()`, and per-pass routing statistics (`expert_stats_pass_XXXX.safetensors`) are committed strictly after all shards of that pass exist on disk.
5. **Cross-stream CUDA memory safety**: Every layer tensor transferred asynchronously on `copy_stream` is registered with `t.record_stream(compute_stream)` before compute begins.
6. **Strict FP64 evaluation**: All KLD gates disable TF32 (`allow_tf32 = False`) and evaluate logits in IEEE-754 FP64, reporting equal-domain KLD, assistant KLD, high-entropy (`H >= 1.0`) KLD, `p90`/`p99`/`p99.9` quantiles, and post-serving quantization delta.
