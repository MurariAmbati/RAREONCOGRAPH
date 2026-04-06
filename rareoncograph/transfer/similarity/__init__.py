"""
Multi-view similarity computation for transfer reasoning.

Provides molecular, clinical, pathway, and composite similarity
measures used to identify analog cohorts for rare cancers.
"""

from rareoncograph.transfer.similarity.molecular import MolecularSimilarity
from rareoncograph.transfer.similarity.clinical import ClinicalSimilarity
from rareoncograph.transfer.similarity.pathway import PathwaySimilarity
from rareoncograph.transfer.similarity.composite import CompositeSimilarity

__all__ = [
    "MolecularSimilarity",
    "ClinicalSimilarity",
    "PathwaySimilarity",
    "CompositeSimilarity",
]
