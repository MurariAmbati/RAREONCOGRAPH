"""
Literature adapters package for RareOncoGraph.

Provides adapter integrations for biomedical literature sources:

Subpackages:
    pubmed    – NCBI PubMed via E-utilities API
    europepmc – Europe PMC REST API with text-mining annotations
    litvar    – LitVar 2.0 variant-centric literature search
"""

from rareoncograph.adapters.literature.utils import (
    clean_abstract_text,
    format_citation,
    normalize_doi,
    normalize_pmcid,
    normalize_pmid,
    score_relevance,
)

__all__ = [
    "clean_abstract_text",
    "format_citation",
    "normalize_doi",
    "normalize_pmcid",
    "normalize_pmid",
    "score_relevance",
]
