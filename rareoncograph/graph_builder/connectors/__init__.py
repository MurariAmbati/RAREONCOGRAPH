"""Connectors: wire data from adapters/ontologies into the graph builder."""

from rareoncograph.graph_builder.connectors.disease_connector import DiseaseConnector
from rareoncograph.graph_builder.connectors.evidence_connector import EvidenceConnector
from rareoncograph.graph_builder.connectors.genomic_connector import GenomicConnector
from rareoncograph.graph_builder.connectors.literature_connector import LiteratureConnector
from rareoncograph.graph_builder.connectors.preclinical_connector import PreclinicalConnector
from rareoncograph.graph_builder.connectors.trial_connector import TrialConnector

__all__ = [
    "DiseaseConnector",
    "GenomicConnector",
    "EvidenceConnector",
    "LiteratureConnector",
    "PreclinicalConnector",
    "TrialConnector",
]
