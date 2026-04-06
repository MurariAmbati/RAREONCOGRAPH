"""
Evidence retrieval sub-package.

Provides multi-source evidence retrieval orchestrators:

- **EvidenceRetriever**          – parallel multi-source retrieval and dedup
- **GraphEvidenceRetriever**     – knowledge-graph-based evidence traversal
- **LiteratureEvidenceRetriever** – PubMed / Europe PMC literature retrieval
"""

from __future__ import annotations

from rareoncograph.evidence.retrieval.evidence_retriever import EvidenceRetriever
from rareoncograph.evidence.retrieval.graph_evidence import GraphEvidenceRetriever
from rareoncograph.evidence.retrieval.literature_evidence import LiteratureEvidenceRetriever

__all__ = [
    "EvidenceRetriever",
    "GraphEvidenceRetriever",
    "LiteratureEvidenceRetriever",
]
