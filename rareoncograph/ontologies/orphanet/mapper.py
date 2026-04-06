"""
Orphanet cross-ontology mapper.

Maps ORPHAcodes to ICD-10, OMIM, UMLS, NCIt, OncoTree, and other systems.
Uses both Orphanet's embedded external references and supplementary
curated mapping tables.
"""

from __future__ import annotations

import logging
from typing import Optional

from rareoncograph.constants import OntologySource
from rareoncograph.ontologies.orphanet.models import OrphanetDisease
from rareoncograph.types import OntologyMapping

logger = logging.getLogger(__name__)


class OrphanetMapper:
    """Maps Orphanet diseases to other ontology systems.

    Uses three sources:
    1. Embedded external references in OrphanetDisease objects.
    2. Supplementary mapping tables loaded at init.
    3. Name-based fuzzy matching (lowest confidence).
    """

    def __init__(self) -> None:
        self._supplement_maps: dict[str, dict[str, str]] = {}  # system -> {orphacode: target_code}
        self._reverse_maps: dict[str, dict[str, list[str]]] = {}  # system -> {target_code: [orphacodes]}

    def add_supplement_map(
        self, target_system: str, mappings: dict[str, str]
    ) -> None:
        """Add a supplementary mapping table.

        Args:
            target_system: Target ontology identifier.
            mappings: Dict of orphacode -> target_code.
        """
        self._supplement_maps[target_system] = mappings
        reverse: dict[str, list[str]] = {}
        for orpha, target in mappings.items():
            reverse.setdefault(target, []).append(orpha)
        self._reverse_maps[target_system] = reverse
        logger.info(
            "Added Orphanet supplement map to %s (%d entries)", target_system, len(mappings)
        )

    def map_to_system(
        self,
        disease: OrphanetDisease,
        target_system: OntologySource,
    ) -> list[OntologyMapping]:
        """Map an Orphanet disease to a target ontology system."""
        mappings = []

        # From embedded references
        source_names = self._get_source_names(target_system)
        for ref in disease.external_references:
            if ref.source in source_names:
                mappings.append(OntologyMapping(
                    source_system=OntologySource.ORPHANET,
                    source_code=disease.orphacode,
                    source_label=disease.name,
                    target_system=target_system,
                    target_code=ref.reference,
                    target_label="",
                    confidence=self._mapping_confidence(ref.mapping_relation),
                    mapping_type=self._normalize_relation(ref.mapping_relation),
                    provenance="orphanet_external_ref",
                ))

        # From supplement maps
        supp_key = target_system.value
        if supp_key in self._supplement_maps:
            target_code = self._supplement_maps[supp_key].get(disease.orphacode)
            if target_code and not any(m.target_code == target_code for m in mappings):
                mappings.append(OntologyMapping(
                    source_system=OntologySource.ORPHANET,
                    source_code=disease.orphacode,
                    source_label=disease.name,
                    target_system=target_system,
                    target_code=target_code,
                    target_label="",
                    confidence=0.85,
                    mapping_type="exact",
                    provenance="supplement_map",
                ))

        return mappings

    def reverse_lookup(
        self,
        target_system: OntologySource,
        target_code: str,
        diseases: dict[str, OrphanetDisease],
    ) -> list[OrphanetDisease]:
        """Find Orphanet diseases mapped to a given external code."""
        results = []

        # Check embedded references
        source_names = self._get_source_names(target_system)
        for disease in diseases.values():
            for ref in disease.external_references:
                if ref.source in source_names and ref.reference == target_code:
                    results.append(disease)
                    break

        # Check supplement reverse maps
        supp_key = target_system.value
        if supp_key in self._reverse_maps:
            orphacodes = self._reverse_maps[supp_key].get(target_code, [])
            for oc in orphacodes:
                if oc in diseases and diseases[oc] not in results:
                    results.append(diseases[oc])

        return results

    def get_all_mappings(self, disease: OrphanetDisease) -> list[OntologyMapping]:
        """Get all external mappings for a disease."""
        mappings = []
        for ref in disease.external_references:
            target_system = self._resolve_source(ref.source)
            if target_system:
                mappings.append(OntologyMapping(
                    source_system=OntologySource.ORPHANET,
                    source_code=disease.orphacode,
                    source_label=disease.name,
                    target_system=target_system,
                    target_code=ref.reference,
                    target_label="",
                    confidence=self._mapping_confidence(ref.mapping_relation),
                    mapping_type=self._normalize_relation(ref.mapping_relation),
                    provenance="orphanet_external_ref",
                ))
        return mappings

    def _get_source_names(self, target_system: OntologySource) -> set[str]:
        """Get Orphanet source names that correspond to a target system."""
        _map = {
            OntologySource.ICD_10: {"ICD-10", "ICD10"},
            OntologySource.NCIT: {"NCIt", "NCI"},
            OntologySource.UMLS: {"UMLS"},
            OntologySource.MESH: {"MeSH"},
            OntologySource.SNOMED: {"SNOMED CT"},
            OntologySource.MONDO: {"MONDO"},
        }
        return _map.get(target_system, {target_system.value})

    def _resolve_source(self, source_name: str) -> Optional[OntologySource]:
        """Resolve an Orphanet source name to OntologySource."""
        _map = {
            "ICD-10": OntologySource.ICD_10,
            "ICD10": OntologySource.ICD_10,
            "OMIM": None,  # No OntologySource for OMIM
            "UMLS": OntologySource.UMLS,
            "MeSH": OntologySource.MESH,
            "SNOMED CT": OntologySource.SNOMED,
            "NCIt": OntologySource.NCIT,
            "NCI": OntologySource.NCIT,
            "MONDO": OntologySource.MONDO,
        }
        return _map.get(source_name)

    def _mapping_confidence(self, relation: str) -> float:
        """Convert Orphanet mapping relation to confidence score."""
        _scores = {
            "E": 1.0,       # Exact mapping
            "BTNT": 0.8,    # Broader term, narrower target
            "NTBT": 0.8,    # Narrower term, broader target
            "W": 0.5,       # Wrong/weak mapping
            "ND": 0.6,      # Not decided
        }
        return _scores.get(relation.upper(), 0.7)

    def _normalize_relation(self, relation: str) -> str:
        """Normalize Orphanet mapping relation to standard type."""
        _map = {
            "E": "exact",
            "BTNT": "broad",
            "NTBT": "narrow",
            "W": "related",
            "ND": "related",
        }
        return _map.get(relation.upper(), "related")
