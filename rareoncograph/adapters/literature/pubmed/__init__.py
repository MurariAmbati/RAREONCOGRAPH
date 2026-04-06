"""
PubMed adapter subpackage.

Provides NCBI PubMed literature search and retrieval via the E-utilities API.
"""

from rareoncograph.adapters.literature.pubmed.adapter import PubMedAdapter
from rareoncograph.adapters.literature.pubmed.eutils_client import EUtilsClient
from rareoncograph.adapters.literature.pubmed.models import (
    PubMedArticle,
    PubMedAuthor,
    PubMedGrant,
    PubMedJournal,
    PubMedMeSHTerm,
    PubMedSearchResult,
)
from rareoncograph.adapters.literature.pubmed.parser import PubMedXMLParser
from rareoncograph.adapters.literature.pubmed.query_builder import PubMedQueryBuilder

__all__ = [
    "EUtilsClient",
    "PubMedAdapter",
    "PubMedArticle",
    "PubMedAuthor",
    "PubMedGrant",
    "PubMedJournal",
    "PubMedMeSHTerm",
    "PubMedQueryBuilder",
    "PubMedSearchResult",
    "PubMedXMLParser",
]
