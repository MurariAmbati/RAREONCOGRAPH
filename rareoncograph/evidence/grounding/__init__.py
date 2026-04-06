"""
Evidence grounding sub-package.

Grounding maps raw evidence items (CIViC assertions, ClinVar entries,
literature abstracts) onto the structured knowledge graph by matching
variants, pathways, diseases, and literature claims.

Public classes:
    VariantGrounding     – variant-level evidence grounding
    PathwayGrounding     – pathway-level evidence grounding
    DiseaseGrounding     – disease-level evidence via ontology matching
    LiteratureGrounding  – literature-derived evidence grounding
    CompositeGrounder    – orchestrates all grounding strategies
"""

from __future__ import annotations

from rareoncograph.evidence.grounding.variant_grounding import VariantGrounding
from rareoncograph.evidence.grounding.pathway_grounding import PathwayGrounding
from rareoncograph.evidence.grounding.disease_grounding import DiseaseGrounding
from rareoncograph.evidence.grounding.literature_grounding import LiteratureGrounding
from rareoncograph.evidence.grounding.composite_grounding import CompositeGrounder

__all__ = [
    "VariantGrounding",
    "PathwayGrounding",
    "DiseaseGrounding",
    "LiteratureGrounding",
    "CompositeGrounder",
]
