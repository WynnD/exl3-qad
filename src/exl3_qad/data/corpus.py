"""Exact token-quota QAD corpus mixer (OPD + canonical-v2 + prose)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .sampling import (
    CorpusQCResult,
    evaluate_corpus_qc,
    is_contaminated,
    is_license_allowed,
    normalized_doc_sha256,
)

DEFAULT_QAD_SOURCE_WEIGHTS: dict[str, float] = {
    "opd": 0.50,
    "canonical": 0.37,
    "prose": 0.13,
}


@dataclass(frozen=True)
class MixedCorpusResult:
    """Output of exact token-quota multi-source QAD corpus mixing."""

    records: list[dict[str, Any]]
    total_tokens: int
    source_tokens: dict[str, int]
    qc: CorpusQCResult


def mix_qad_corpus_exact_tokens(
    sources: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    target_tokens: int,
    source_weights: Mapping[str, float] | None = None,
    eval_shingles: set[tuple[str, ...]] | None = None,
    max_drift: float = 0.03,
    science_subfield_tokens: Mapping[str, int] | None = None,
    out_jsonl: Path | None = None,
) -> MixedCorpusResult:
    """Mix OPD + canonical + prose records to exact token quotas with dedup & QC.

    Each input record must contain ``"text"`` (str) and ``"tokens"`` (int), and
    may optionally include ``"license"`` / ``"source_license"`` and ``"domain"``.
    """
    weights = dict(source_weights or DEFAULT_QAD_SOURCE_WEIGHTS)
    w_sum = sum(float(v) for v in weights.values())
    if w_sum <= 0.0:
        raise ValueError("source_weights must sum to > 0")
    norm_weights = {k: float(v) / w_sum for k, v in weights.items()}

    seen_sha: set[str] = set()
    selected: list[dict[str, Any]] = []
    source_toks: dict[str, int] = {k: 0 for k in norm_weights}

    for src_name, share in norm_weights.items():
        budget = int(round(target_tokens * share))
        for rec in sources.get(src_name, ()):
            if source_toks[src_name] >= budget:
                break
            if not all(
                is_license_allowed(rec.get(k))
                for k in ("license", "source_license")
                if k in rec
            ):
                continue
            text = str(rec.get("text") or "")
            toks = int(rec.get("tokens") or 0)
            if not text.strip() or toks <= 0:
                continue
            sha = normalized_doc_sha256(text)
            if sha in seen_sha:
                continue
            if eval_shingles and is_contaminated(text, eval_shingles):
                continue
            seen_sha.add(sha)
            out_rec = dict(rec)
            out_rec["source"] = src_name
            selected.append(out_rec)
            source_toks[src_name] += toks

    total_toks = sum(source_toks.values())
    qc = evaluate_corpus_qc(
        source_toks,
        norm_weights,
        science_subfield_tokens=science_subfield_tokens,
        max_drift=max_drift,
    )

    if out_jsonl is not None:
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_jsonl.parent / f".{out_jsonl.name}.tmp"
        with tmp.open("w", encoding="utf-8") as fh:
            for rec in selected:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        tmp.replace(out_jsonl)

    return MixedCorpusResult(
        records=selected,
        total_tokens=total_toks,
        source_tokens=source_toks,
        qc=qc,
    )
