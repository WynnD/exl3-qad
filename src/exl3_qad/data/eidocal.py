"""EidoCal 55/20/25 PTQ calibration pack builder (active-token budgeted)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

from .sampling import is_contaminated, normalized_doc_sha256

DEFAULT_EIDOCAL_STYLE_SHARES: dict[str, float] = {
    "raw_text": 0.55,
    "assistant": 0.20,
    "agentic_reasoning": 0.25,
}


@dataclass(frozen=True)
class EidoCalBuildResult:
    """Summary of an active-token-budgeted EidoCal PTQ calibration pack."""

    input_ids: torch.Tensor
    lengths: torch.Tensor
    total_active_tokens: int
    style_tokens: dict[str, int]
    style_shares: dict[str, float]
    num_rows: int
    seq_len: int


def build_eidocal_pack(
    docs_by_style: Mapping[str, Sequence[tuple[str, list[int]]]],
    *,
    target_active_tokens: int,
    seq_len: int = 4096,
    pad_token_id: int = 0,
    bos_token_id: int | None = None,
    style_shares: Mapping[str, float] | None = None,
    eval_shingles: set[tuple[str, ...]] | None = None,
    out_path: Path | None = None,
) -> EidoCalBuildResult:
    """Build an active-token-budgeted 55/20/25 EidoCal PTQ pack.

    - Budgets strictly by **active tokens** (never row count).
    - Deduplicates across styles via normalized whole-document SHA-256.
    - Optionally decontaminates against *eval_shingles*.
    - When *bos_token_id* is provided, strips any mid-sequence BOS tokens,
      guarantees pos-0 BOS on every row, and fails closed if violated.
    - For ``agentic_reasoning``, prefers native ``<= seq_len`` docs first,
      then falls back to token-0 head-truncated long docs.
    """
    shares = dict(style_shares or DEFAULT_EIDOCAL_STYLE_SHARES)
    s_sum = sum(float(v) for v in shares.values())
    if s_sum <= 0.0:
        raise ValueError("style_shares must sum to > 0")
    norm_shares = {k: float(v) / s_sum for k, v in shares.items()}

    seen_sha: set[str] = set()
    rows: list[list[int]] = []
    lengths: list[int] = []
    style_toks: dict[str, int] = {k: 0 for k in norm_shares}

    for style, share in norm_shares.items():
        budget = int(round(target_active_tokens * share))
        candidates = list(docs_by_style.get(style, ()))
        if style == "agentic_reasoning":
            # Native <= seq_len first, then token-0 head-truncated fallback
            candidates.sort(key=lambda item: (len(item[1]) > seq_len, 0))

        for text, tok_ids in candidates:
            if style_toks[style] >= budget:
                break
            if not tok_ids:
                continue
            sha = normalized_doc_sha256(text)
            if sha in seen_sha:
                continue
            if eval_shingles and is_contaminated(text, eval_shingles):
                continue
            seen_sha.add(sha)

            if bos_token_id is not None:
                bos = int(bos_token_id)
                body = [t for t in tok_ids if int(t) != bos]
                trimmed = ([bos] + body)[:seq_len]
                if not trimmed or trimmed[0] != bos:
                    raise RuntimeError("EidoCal pos-0 BOS invariant violated")
            else:
                trimmed = list(tok_ids[:seq_len])
            active = len(trimmed)
            if active < seq_len:
                padded = trimmed + [int(pad_token_id)] * (seq_len - active)
            else:
                padded = trimmed
            rows.append(padded)
            lengths.append(active)
            style_toks[style] += active

    if not rows:
        raise RuntimeError("build_eidocal_pack produced 0 calibration rows")

    ids_t = torch.tensor(rows, dtype=torch.int32)
    len_t = torch.tensor(lengths, dtype=torch.int32)
    total_active = int(sum(lengths))
    actual_shares = {
        k: (float(v) / float(total_active) if total_active > 0 else 0.0)
        for k, v in style_toks.items()
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.parent / f".{out_path.name}.tmp"
        save_file({"input_ids": ids_t, "lengths": len_t}, str(tmp))
        tmp.replace(out_path)

    return EidoCalBuildResult(
        input_ids=ids_t,
        lengths=len_t,
        total_active_tokens=total_active,
        style_tokens=style_toks,
        style_shares=actual_shares,
        num_rows=len(rows),
        seq_len=seq_len,
    )
