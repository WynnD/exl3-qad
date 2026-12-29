# exl3-qad

A unified, model-agnostic **EXL3** (ExLlamaV3 trellis quantization) **Post-Training Quantization (PTQ)** and **Quantization-Aware Distillation (QAD)** pipeline for large Mixture-of-Experts (MoE) and dense language models.

`exl3-qad` consolidates data preparation, lossless BF16 (Brain Float 16) teacher logit caching, global per-expert bitrate allocation, BF16-backbone QAD training, post-QAD dense re-quantization, and exact FP64 (IEEE-754 double-precision) **Kullback-Leibler Divergence (KLD)** evaluation behind a single thin `ModelAdapter` interface and declarative YAML campaign configs.

---

## Key Terminology

| Term | Definition |
| --- | --- |
| **EXL3** | ExLlamaV3 trellis weight quantization format storing discrete quantized codes (`trellis`) wrapped by learned input/output channel scales (`suh`, `svh`). |
| **PTQ** | Post-Training Quantization: quantizing model weights from BF16 to low-bit EXL3 using calibration activations before distillation. |
| **QAD** | Quantization-Aware Distillation: freezing discrete EXL3 trellis codes while training continuous EXL3 scales (`suh`, `svh`), BF16 dense projections, norms, and routers to match the original BF16 teacher's output distribution. |
| **KLD** | Kullback-Leibler Divergence (`KL(P_teacher || Q_student)`), measured in nats in IEEE-754 FP64 with TensorFloat-32 (TF32) disabled. |
| **MCKP** | Multiple-Choice Knapsack Problem: global `O(N log N)` convex-hull optimization that allocates per-expert bitrates under an exact average bits-per-weight (`bpw`) budget. |
| **OPD** | On-Policy Distillation: training data generated directly by the target BF16 teacher model rather than an external model. |
| **EidoCal** | Active-token-budgeted PTQ calibration mixing law (`55%` raw text, `20%` assistant responses, `25%` agentic/reasoning traces) designed to balance MoE routing. |
| **PLE** | Per-Layer Embedding (n-gram token embedding tables injected into specific decoder layers, as used in Qwen3.8-Flash-Next). |
| **MTP** | Multi-Token Prediction heads used for speculative decoding during serving. |
| **`suh` / `svh`** | Per-channel EXL3 Hadamard input (`suh`) and output (`svh`) scale vectors around each frozen trellis weight matrix. |
| **BF16-backbone QAD** | QAD mode where MoE expert weights are quantized to low-bit EXL3 while dense attention, shared-expert, and `lm_head` weights remain in full BF16 during distillation, then are Hessian-requantized afterward. |
| **2-Wave QAD** | Two-phase schedule: **Wave 1** trains EXL3 scales (`suh`/`svh`), BF16 dense projections, and norms while keeping MoE routers frozen; **Wave 2** unfreezes routers after `wave2_start_step` with a short warmup. |
| **GPQA Diamond** | Graduate-Level Google-Proof Q&A Diamond benchmark (scientific reasoning across biology, chemistry, and physics); `exl3-qad` evaluates a balanced 24-question subset (8 per subfield) in FP64 KLD. |

---

## Pipeline Architecture

Every campaign runs up to seven declarative stages, each inspectable with `--dry-run` on CPU before touching GPUs:

1. **`data` (`exl3_qad.data`)**: Builds deduplicated, decontaminated QAD corpora (exact token-quota mixing across OPD, canonical multi-domain, and prose sources) and active-token-budgeted EidoCal `55/20/25` PTQ calibration packs. Applies an exact `1.0x` per-file sampling cap, token-boundary license filtering inside the parquet stream, science subfield balance checks, and a MoE routing balance gate (`Gini <= 0.44`, `p99/p10 <= 25x`).
2. **`cache` (`exl3_qad.teacher`)**: Streams a BF16 teacher checkpoint one decoder layer at a time so 100B+ parameter teachers run without FP8/INT4 approximation. Uses a reusable 64-byte-aligned pinned host memory slab (`PinnedSlabAllocator`, default 6 GiB) to fault memory-mapped safetensors pages purely on CPU before asynchronous Host-to-Device (H2D) DMA on a dedicated CUDA `copy_stream`, marks layer tensors with `record_stream(compute_stream)` for cross-stream safety, supports grouped passes (`--pass-group-size`) with atomic per-pass routing statistics (`expert_stats_pass_XXXX.safetensors`) for crash-safe resume, and launches one independent OS process per GPU to eliminate Python GIL contention.
3. **`mckp` (`exl3_qad.mckp`)**: Allocates per-expert bitrates across discrete EXL3 rate tiers using `prob_mass^p * ||W||_F^2` sensitivity, optional minimum rate floors (`min_rate_idx`), boundary layer protection (layer 0 and final layer), and a uniform-bitrate fast path that skips the BF16 Frobenius norm scan when all experts are pinned to one rate.
4. **`ptq` (`exl3_qad.exl3_ptq_guards`)**: Wraps EXL3 quantization with scale-ratio rollback guards (`refit_scales` / `refit_scales_batch`) and optional lossless pre-Hadamard dead-pair zeroing for MoE layers with exact-zero `down_proj` columns.
5. **`qad` (`exl3_qad.qad`)**: Runs BF16-backbone QAD using exact cancellation-free chunked sparse KL (`exact_chunked_sparse_kl` with optional `output_multiplier` and `final_logit_softcapping`), configurable `prompt_loss_weight`, blockwise FP8 E5M2 AdamW with FP32 master weights (`Blockwise8BitAdamW`) to prevent BF16 sub-ULP underflow, split `suh` vs. `svh` learning-rate groups (~80x scale ratio), independent per-family gradient clipping, and margin-sharpened (`tau=0.25`) router distillation.
6. **`serve-bundle` (`exl3_qad.serving`)**: Captures post-QAD input activation Hessians (sharing Hessians across projections with identical inputs such as Q/K/V), re-quantizes BF16 dense projections and `lm_head` to serving bitrates, optionally transplants lossless BF16 MTP weights, and attaches large sidecar files via cross-filesystem-safe symlinks.
7. **`eval` (`exl3_qad.eval`)**: Computes IEEE-754 FP64 KLD gates (TF32 disabled) across 4-domain out-of-distribution (OOD) panels (`code`, `reasoning`, `tool_use`, `prose`), 24-item GPQA Diamond, long-context panels, assistant spans, high-entropy (`H >= 1.0`) fork tokens, `p90`/`p99`/`p99.9` tail quantiles, and pre- vs. post-serving quantization delta (`< 0.01 nats`).

See [ARCHITECTURE.md](ARCHITECTURE.md) for detailed module boundaries and invariants.

---

## Installation

Requires Python 3.12+ and PyTorch 2.4+.

```bash
pip install -e ".[dev]"
# Optional: Hugging Face transformers / datasets support for live tokenization and checkpoints
pip install -e ".[dev,hf]"
```

---

## Built-In Model Adapters & Adding a New Model

Registered adapters in `exl3_qad.adapters`:

| Canonical Name | Aliases | Architecture |
| --- | --- | --- |
| `qwen38` | `qfn`, `qwen3.8`, `qwen4_exp` | Hybrid Gated DeltaNet (GDN) + Qwen Sparse Attention (QSA) + 4-stream hyper-connections + PLE n-gram + 512-expert MoE + MTP |
| `muse_glimmer` | `glimmer`, `glimmer15` | Dense 52-layer transformer with BF16 attention projections (`q/k/v/o` kept in BF16 during QAD), sandwich norms, `output_multiplier`, `final_logit_softcapping`, and MTP |
| `mistral5` | `nemochonk`, `mistral5_moe` | Hybrid Gated Delta Product (GDP) + Sparse Multi-Query Attention (MQA) + 3-stream wide residual + 512-expert MoE + MTP |

Auto-detect an adapter from any Hugging Face checkpoint directory:

```python
from exl3_qad.adapters import auto_detect_adapter

adapter = auto_detect_adapter("/path/to/model")
```

To add a new architecture, implement the `ModelAdapter` protocol in a single file under `src/exl3_qad/adapters/` and register it:

```python
from exl3_qad.adapters import register_adapter
from exl3_qad.adapters.base import ModelArchSummary, default_apply_lm_head_fp32

class MyModelAdapter:
    name = "my_model"
    aliases = ("mymodel",)

    def matches_config(self, raw_config):
        return raw_config.get("model_type") == "my_model"

    # Implement parse_arch_config, arch_summary, resolve_span_token_ids,
    # compute_span_masks, classify_key, is_protected_key,
    # validate_export_invariants, dense_requant_suffixes,
    # shared_hessian_groups, mtp_bf16_prefixes, default_family_lrs,
    # and apply_lm_head_fp32.

register_adapter(MyModelAdapter())
```

---

## Declarative Campaign CLI

Inspect and validate any campaign configuration on CPU using `--dry-run`:

```bash
# Full multi-stage plan
exl3-qad run --config configs/qwen38_2bpw.yaml --dry-run
exl3-qad run --config configs/muse_glimmer_2.6bpw.yaml --dry-run
exl3-qad run --config configs/mistral5_1.5bpw.yaml --dry-run

# Inspect a single stage
exl3-qad mckp --config configs/qwen38_2bpw.yaml --dry-run
exl3-qad cache --config configs/mistral5_1.5bpw.yaml --dry-run

# Low-level utilities
exl3-qad smoke
exl3-qad eval-kld --ref teacher_logits.safetensors --cand student_logits.safetensors
exl3-qad export --src /path/to/ptq --dst /path/to/exported --updated updates.safetensors
```

Example campaign configs live in [`configs/`](configs/):
- [`configs/qwen38_2bpw.yaml`](configs/qwen38_2bpw.yaml)
- [`configs/muse_glimmer_2.6bpw.yaml`](configs/muse_glimmer_2.6bpw.yaml)
- [`configs/mistral5_1.5bpw.yaml`](configs/mistral5_1.5bpw.yaml)

---

## Verified Campaign Results

End-to-end `Qwen3.8-Flash-Next` (512-expert MoE, 48 layers) progression evaluated under identical serving (`flare` SM120 FP8 KV, single RTX PRO 6000) and IEEE-754 FP64 KLD gates:

| Build | GPQA Diamond (198) | Bio / Chem / Phys | GPQA FP64 `asst_kld` | Estonia (30) | LAVD (10) | GPQA `hit max_tokens` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| V1 (`1.28 bpw` MCKP) | `82.32%` (`163/198`) | `78.9%` / `76.3%` / `89.5%` | `0.09914` | `30/30` | `6 exact / 4 near` | `21` |
| V2 (`1.32 bpw` QAD) | `85.86%` (`170/198`) | `68.4%` / `80.6%` / `95.3%` | `0.06320` | `30/30` | `8 exact / 2 near` | `19` |
| **V3 (`2.00 bpw` OPD+QAD)** | **`90.91%` (`180/198`)** | **`78.9%` / `89.2%` / `95.3%`** | **`0.02506`** | **`30/30`** | **`9 exact / 1 near`** | **`1`** |

---

## Operational Utilities (`exl3_qad.ops`)

- **GPU Proxy Fence (`GPUFence`)**: Context manager that backs up a local inference proxy config (such as `llama-swap`), reloads the proxy with an empty config via `SIGHUP`, verifies GPU VRAM is below threshold before running GPU stages, and restores the original config + optional warmup request on normal exit or `SIGINT`/`SIGTERM`.
- **Live Telemetry (`build_dashboard_payload`, `push_dashboard_snapshot`)**: Merges optional per-run `pipeline.json` stage status files (containing a `stages` list of `{id, label, status, pct, metric, detail}` entries) and pushes JSON snapshots using `QAD_INGEST_URL` and `QAD_INGEST_TOKEN` environment variables (see [`.env.example`](.env.example)).

---

## Testing

Run the full CPU-only test suite without requiring GPUs:

```bash
CUDA_VISIBLE_DEVICES="" pytest tests/ -v
```
