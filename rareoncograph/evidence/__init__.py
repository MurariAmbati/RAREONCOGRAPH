"""
Evidence engine for RareOncoGraph.

This package implements the full evidence processing pipeline:

- **grounding**: Link raw evidence to structured knowledge (variants,
  pathways, diseases, literature).
- **scoring**: Compute AMP/ASCO/CAP evidence tiers, confidence scores,
  relevance scores, and clinical actionability ratings.
- **retrieval**: Multi-source evidence retrieval from curated databases,
  knowledge graph, and biomedical literature.
- **synthesis**: Synthesize grounded and scored evidence into coherent
  clinical narratives, resolving conflicts and ranking by actionability.

Typical usage::

    from rareoncograph.evidence.grounding import CompositeGrounder
    from rareoncograph.evidence.scoring import TierCalculator, ConfidenceScorer
    from rareoncograph.evidence.retrieval import EvidenceRetriever
    from rareoncograph.evidence.synthesis import EvidenceSynthesizer
"""

from __future__ import annotations

from rareoncograph.evidence.grounding.composite_grounding import CompositeGrounder
from rareoncograph.evidence.scoring.tier_calculator import TierCalculator
from rareoncograph.evidence.scoring.confidence_scorer import ConfidenceScorer
from rareoncograph.evidence.scoring.relevance_scorer import RelevanceScorer
from rareoncograph.evidence.scoring.actionability_scorer import ActionabilityScorer
from rareoncograph.evidence.retrieval.evidence_retriever import EvidenceRetriever
from rareoncograph.evidence.synthesis.evidence_synthesizer import EvidenceSynthesizer

__all__ = [
    "CompositeGrounder",
    "TierCalculator",
    "ConfidenceScorer",
    "RelevanceScorer",
    "ActionabilityScorer",
    "EvidenceRetriever",
    "EvidenceSynthesizer",
]
