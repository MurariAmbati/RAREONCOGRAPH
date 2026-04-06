"""
Europe PMC adapter subpackage.

Provides Europe PMC literature search, full-text retrieval, and
text-mined annotation extraction via the Europe PMC REST API.
"""

from rareoncograph.adapters.literature.europepmc.adapter import EuropePMCAdapter
from rareoncograph.adapters.literature.europepmc.client import EuropePMCClient
from rareoncograph.adapters.literature.europepmc.models import (
    EPMCAnnotation,
    EPMCArticle,
    EPMCCitation,
    EPMCFullText,
    EPMCSearchResult,
)

__all__ = [
    "EPMCAnnotation",
    "EPMCArticle",
    "EPMCCitation",
    "EPMCFullText",
    "EPMCSearchResult",
    "EuropePMCAdapter",
    "EuropePMCClient",
]
