"""Utility functions for RareOncoGraph."""

from __future__ import annotations

from rareoncograph.utils.async_utils import (
    async_cache,
    async_retry,
    async_timeout,
    gather_with_errors,
    rate_limited_gather,
    run_concurrent,
)
from rareoncograph.utils.hashing import (
    cache_key,
    content_hash,
    feature_hash,
    lsh_signature,
)
from rareoncograph.utils.io_utils import (
    atomic_write,
    read_json,
    read_yaml,
    write_json,
    write_yaml,
)
from rareoncograph.utils.math_utils import (
    bootstrap_ci,
    cosine_similarity,
    gower_distance,
    jaccard_index,
    moving_average,
    percentile_rank,
    softmax,
    z_score,
)
from rareoncograph.utils.text_utils import (
    clean_disease_name,
    expand_abbreviations,
    fuzzy_entity_match,
    normalize_gene_name,
)
from rareoncograph.utils.validation import (
    validate_gene_symbol,
    validate_hgvs,
    validate_nct_id,
    validate_pmid,
)
from rareoncograph.utils.profiling import (
    timed,
    memory_usage,
    profile_report,
)
from rareoncograph.utils.serialization import (
    model_to_json,
    model_from_json,
    model_to_yaml,
    model_from_yaml,
)

__all__ = [
    # async
    "async_cache",
    "async_retry",
    "async_timeout",
    "gather_with_errors",
    "rate_limited_gather",
    "run_concurrent",
    # hashing
    "cache_key",
    "content_hash",
    "feature_hash",
    "lsh_signature",
    # io
    "atomic_write",
    "read_json",
    "read_yaml",
    "write_json",
    "write_yaml",
    # math
    "bootstrap_ci",
    "cosine_similarity",
    "gower_distance",
    "jaccard_index",
    "moving_average",
    "percentile_rank",
    "softmax",
    "z_score",
    # text
    "clean_disease_name",
    "expand_abbreviations",
    "fuzzy_entity_match",
    "normalize_gene_name",
    # validation
    "validate_gene_symbol",
    "validate_hgvs",
    "validate_nct_id",
    "validate_pmid",
    # profiling
    "timed",
    "memory_usage",
    "profile_report",
    # serialization
    "model_to_json",
    "model_from_json",
    "model_to_yaml",
    "model_from_yaml",
]
