"""Unified canonical-qad-v2 + OPD + EidoCal sampling, license filtering, and QC."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

# Permissive cc-by-4.0 Nemotron-SFT-Math-v4 shards (excludes ShareAlike 3..6, 9..11).
PERMISSIVE_NEMOTRON_MATH_SHARDS: tuple[str, ...] = tuple(
    f"data/train-{i:05d}-of-00012.parquet" for i in (0, 1, 2, 7, 8)
)

DISALLOWED_LICENSE_SUBSTRINGS: tuple[str, ...] = (
    "sharealike",
    "share-alike",
    "by-sa",
    "by-nc",
    "by-nd",
    "noncommercial",
    "non-commercial",
    "noderivatives",
    "no-derivatives",
    "research-only",
    "proprietary",
    "all rights reserved",
)

_LICENSE_TOKEN_RE = re.compile(
    r"(?:^|[^a-z0-9])(nc|nd|sa|gpl|agpl|lgpl|odbl|mpl|eupl)(?:$|[^a-z0-9])"
)

_WS_RE = re.compile(r"\s+")

FORBIDDEN_FOREIGN_MARKERS: tuple[str, ...] = (
    "<|begin_of_text|>",
    "<|eot_id|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<｜User｜>",
    "<｜Assistant｜>",
)

CANONICAL_SCIENCE_SUBFIELDS: tuple[str, ...] = (
    "biology",
    "chemistry",
    "physics",
    "earth_science",
    "medicine",
    "computer_science",
)


def is_license_allowed(raw_license: Any) -> bool:
    """Token-boundary license filter (allows MIT/Apache/CC-BY/ODC-BY, rejects NC/ND/SA/copyleft)."""
    if raw_license is None:
        return True
    lic = str(raw_license).strip().lower()
    if not lic:
        return True
    if _LICENSE_TOKEN_RE.search(lic):
        return False
    return not any(phrase in lic for phrase in DISALLOWED_LICENSE_SUBSTRINGS)


def filter_parquet_rows_by_license(
    rows: Iterable[Mapping[str, Any]],
    *,
    license_keys: tuple[str, ...] = ("license", "source_license"),
) -> Iterator[Mapping[str, Any]]:
    """Filter disallowed licenses inside the parquet stream before sampling caps accrue."""
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        allowed = True
        for key in license_keys:
            if key in row and not is_license_allowed(row.get(key)):
                allowed = False
                break
        if allowed:
            yield row


def compute_per_file_cap(domain_target: int, num_expected_files: int) -> int | None:
    """Exact 1.0x per-file sampling cap (fixes canonical-v2 1.15x skew bug)."""
    if domain_target < 0:
        raise ValueError(f"domain_target must be non-negative, got {domain_target}")
    if num_expected_files <= 1:
        return None
    return int(math.ceil(domain_target / num_expected_files))


def normalized_doc_sha256(text: str) -> str:
    """Whole-document normalized SHA-256 for cross-source deduplication."""
    norm = _WS_RE.sub(" ", text.strip().lower())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def normalize_words(text: str) -> list[str]:
    """Lowercase alphanumeric word tokens for n-gram decontamination."""
    return re.findall(r"[a-z0-9]+", text.lower())


def shingle_overlap_stats(
    text: str,
    eval_shingles: set[tuple[str, ...]],
    *,
    ngram: int = 13,
) -> tuple[int, float]:
    """Return ``(hit_count, hit_fraction)`` of word n-grams overlapping eval panels."""
    words = normalize_words(text)
    if len(words) < ngram or not eval_shingles:
        return 0, 0.0
    total = len(words) - ngram + 1
    hits = 0
    for i in range(total):
        if tuple(words[i : i + ngram]) in eval_shingles:
            hits += 1
    return hits, hits / float(total)


def is_contaminated(
    text: str,
    eval_shingles: set[tuple[str, ...]],
    *,
    ngram: int = 13,
    max_abs_hits: int = 5,
    max_overlap: float = 0.005,
) -> bool:
    """Fail-closed decontamination check against eval n-gram shingles."""
    hits, frac = shingle_overlap_stats(text, eval_shingles, ngram=ngram)
    return hits > max_abs_hits or frac > max_overlap


@dataclass(frozen=True)
class CorpusQCResult:
    """Result of token-quota drift and science subfield balance QC."""

    passed: bool
    max_domain_drift: float
    domain_shares: dict[str, float]
    science_subfield_shares: dict[str, float]
    failures: tuple[str, ...] = field(default_factory=tuple)


def evaluate_corpus_qc(
    domain_tokens: Mapping[str, int],
    target_weights: Mapping[str, float],
    *,
    science_subfield_tokens: Mapping[str, int] | None = None,
    max_drift: float = 0.02,
    min_science_subfield_share: float = 0.05,
) -> CorpusQCResult:
    """Evaluate exact token-quota drift and science subfield balance (`qc.passed` gate)."""
    total_tok = sum(max(0, int(v)) for v in domain_tokens.values())
    if total_tok <= 0:
        return CorpusQCResult(
            passed=False,
            max_domain_drift=1.0,
            domain_shares={},
            science_subfield_shares={},
            failures=("empty corpus: total_tokens == 0",),
        )

    w_sum = sum(float(v) for v in target_weights.values())
    if w_sum <= 0.0:
        raise ValueError("target_weights must sum to a positive number")
    norm_targets = {k: float(v) / w_sum for k, v in target_weights.items()}

    actual_shares = {
        k: float(domain_tokens.get(k, 0)) / float(total_tok)
        for k in sorted(set(domain_tokens) | set(norm_targets))
    }
    failures: list[str] = []
    max_seen_drift = 0.0
    for dom, target in sorted(norm_targets.items()):
        actual = actual_shares.get(dom, 0.0)
        drift = abs(actual - target)
        if drift > max_seen_drift:
            max_seen_drift = drift
        if drift > max_drift:
            failures.append(
                f"domain {dom!r} drift {drift:.4f} > max_drift {max_drift:.4f} "
                f"(actual={actual:.4f}, target={target:.4f})"
            )

    sci_shares: dict[str, float] = {}
    if science_subfield_tokens is not None:
        sci_total = sum(max(0, int(v)) for v in science_subfield_tokens.values())
        if sci_total <= 0:
            failures.append("science_subfield_tokens is empty")
        else:
            for sf, cnt in sorted(science_subfield_tokens.items()):
                share = float(cnt) / float(sci_total)
                sci_shares[sf] = share
                if share < min_science_subfield_share:
                    failures.append(
                        f"science subfield {sf!r} share {share:.4f} < "
                        f"min {min_science_subfield_share:.4f}"
                    )

    return CorpusQCResult(
        passed=len(failures) == 0,
        max_domain_drift=max_seen_drift,
        domain_shares=actual_shares,
        science_subfield_shares=sci_shares,
        failures=tuple(failures),
    )


def compute_routing_balance_metrics(
    expert_counts: Sequence[int] | Any,
) -> dict[str, float]:
    """Compute MoE routing Gini and p99:p10 ratio (EidoCal routing QC gate).

    Healthy target: ``Gini <= 0.42``, ``p99/p10 <= 22x``
    (fail closed if ``Gini > 0.44`` or ``p99/p10 > 25x``).
    """
    vals = sorted(max(0.0, float(x)) for x in expert_counts)
    n = len(vals)
    if n == 0:
        return {"gini": 0.0, "p99_p10": 0.0, "passed": 0.0}
    total = sum(vals)
    if total <= 0.0:
        return {"gini": 1.0, "p99_p10": float("inf"), "passed": 0.0}
    num = sum((2 * (i + 1) - n - 1) * v for i, v in enumerate(vals))
    gini = num / (n * total)
    p10 = vals[min(n - 1, int(0.10 * (n - 1)))]
    p99 = vals[min(n - 1, int(0.99 * (n - 1)))]
    ratio = (p99 / p10) if p10 > 0.0 else float("inf")
    passed = 1.0 if (gini <= 0.44 and ratio <= 25.0) else 0.0
    return {"gini": float(gini), "p99_p10": float(ratio), "passed": passed}


def sample_with_per_file_cap(
    file_rows: Mapping[str, Iterable[Mapping[str, Any]]],
    *,
    domain_target: int,
    text_key: str = "text",
) -> list[dict[str, Any]]:
    """Sample up to *domain_target* rows across files with exact 1.0x per-file cap and license filter."""
    files = sorted(file_rows.keys())
    cap = compute_per_file_cap(domain_target, len(files))
    out: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    per_file_counts: Counter[str] = Counter()

    for fname in files:
        for row in filter_parquet_rows_by_license(file_rows[fname]):
            if len(out) >= domain_target:
                return out
            if cap is not None and per_file_counts[fname] >= cap:
                break
            txt = str(row.get(text_key) or "")
            if not txt.strip():
                continue
            h = normalized_doc_sha256(txt)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            per_file_counts[fname] += 1
            item = dict(row)
            item["_source_file"] = fname
            out.append(item)
    return out
