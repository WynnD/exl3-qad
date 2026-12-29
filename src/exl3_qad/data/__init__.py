"""Unified data pipeline: canonical-qad-v2 sampling, OPD mixing, EidoCal 55/20/25 PTQ packs."""

from .corpus import DEFAULT_QAD_SOURCE_WEIGHTS, MixedCorpusResult, mix_qad_corpus_exact_tokens
from .eidocal import DEFAULT_EIDOCAL_STYLE_SHARES, EidoCalBuildResult, build_eidocal_pack
from .sampling import (
    CANONICAL_SCIENCE_SUBFIELDS,
    DISALLOWED_LICENSE_SUBSTRINGS,
    FORBIDDEN_FOREIGN_MARKERS,
    PERMISSIVE_NEMOTRON_MATH_SHARDS,
    CorpusQCResult,
    compute_per_file_cap,
    compute_routing_balance_metrics,
    evaluate_corpus_qc,
    filter_parquet_rows_by_license,
    is_contaminated,
    is_license_allowed,
    normalize_words,
    normalized_doc_sha256,
    sample_with_per_file_cap,
    shingle_overlap_stats,
)

__all__ = [
    "CANONICAL_SCIENCE_SUBFIELDS",
    "CorpusQCResult",
    "DEFAULT_EIDOCAL_STYLE_SHARES",
    "DEFAULT_QAD_SOURCE_WEIGHTS",
    "DISALLOWED_LICENSE_SUBSTRINGS",
    "EidoCalBuildResult",
    "FORBIDDEN_FOREIGN_MARKERS",
    "MixedCorpusResult",
    "PERMISSIVE_NEMOTRON_MATH_SHARDS",
    "build_eidocal_pack",
    "compute_per_file_cap",
    "compute_routing_balance_metrics",
    "evaluate_corpus_qc",
    "filter_parquet_rows_by_license",
    "is_contaminated",
    "is_license_allowed",
    "mix_qad_corpus_exact_tokens",
    "normalize_words",
    "normalized_doc_sha256",
    "sample_with_per_file_cap",
    "shingle_overlap_stats",
]
