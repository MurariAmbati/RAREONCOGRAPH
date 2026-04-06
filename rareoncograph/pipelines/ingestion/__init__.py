"""Ingestion pipelines sub-package."""

from __future__ import annotations

from rareoncograph.pipelines.ingestion.tcga_pipeline import TCGAIngestionPipeline
from rareoncograph.pipelines.ingestion.evidence_pipeline import EvidenceIngestionPipeline
from rareoncograph.pipelines.ingestion.literature_pipeline import LiteratureIngestionPipeline
from rareoncograph.pipelines.ingestion.ontology_pipeline import OntologyIngestionPipeline

__all__ = [
    "TCGAIngestionPipeline",
    "EvidenceIngestionPipeline",
    "LiteratureIngestionPipeline",
    "OntologyIngestionPipeline",
]
