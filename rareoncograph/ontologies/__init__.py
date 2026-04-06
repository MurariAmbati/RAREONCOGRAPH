"""
Ontologies package — the disease identity foundation of RareOncoGraph.

Provides loaders, parsers, and cross-mappers for OncoTree, NCI Thesaurus,
Orphanet/ORPHAcode, and SEER Rare Cancer Classification. The unifier
sub-package resolves identities across all four systems.
"""

from rareoncograph.ontologies.base import OntologyLoader, OntologyRegistry
from rareoncograph.ontologies.unifier.disease_identity import DiseaseIdentityResolver

__all__ = [
    "OntologyLoader",
    "OntologyRegistry",
    "DiseaseIdentityResolver",
]
