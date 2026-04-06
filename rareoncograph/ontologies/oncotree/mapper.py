"""
OncoTree to other ontology mapper.

Maps OncoTree codes to NCIt, UMLS, ICD-O-3, and other systems using
OncoTree's built-in external references and supplementary mapping tables.
"""

from __future__ import annotations

import logging
from typing import Optional

from rareoncograph.constants import OntologySource
from rareoncograph.ontologies.oncotree.models import OncoTreeNode
from rareoncograph.types import OntologyMapping

logger = logging.getLogger(__name__)


class OncoTreeMapper:
    """Maps between OncoTree codes and external ontology systems.

    Uses the external references embedded in OncoTree nodes to produce
    OntologyMapping objects. Can also apply supplementary mapping tables
    for systems not directly referenced by OncoTree (e.g., Orphanet).
    """

    def __init__(self) -> None:
        self._supplement_maps: dict[str, dict[str, str]] = {}

    def add_supplement_map(
        self, target_system: str, mappings: dict[str, str]
    ) -> None:
        """Add a supplementary mapping table.

        Args:
            target_system: Target ontology identifier.
            mappings: Dict of oncotree_code -> target_code.
        """
        self._supplement_maps[target_system] = mappings
        logger.info(
            "Added supplementary map to %s with %d entries",
            target_system, len(mappings),
        )

    def map_to_ncit(self, node: OncoTreeNode) -> list[OntologyMapping]:
        """Extract NCIt mappings from an OncoTree node."""
        mappings = []
        for ref in node.external_references:
            if ref.source.upper() in ("NCIT", "NCI"):
                mappings.append(OntologyMapping(
                    source_system=OntologySource.ONCOTREE,
                    source_code=node.code,
                    source_label=node.name,
                    target_system=OntologySource.NCIT,
                    target_code=ref.code,
                    target_label=ref.label,
                    confidence=1.0,
                    mapping_type="exact",
                    provenance="oncotree_external_ref",
                ))
        return mappings

    def map_to_umls(self, node: OncoTreeNode) -> list[OntologyMapping]:
        """Extract UMLS mappings from an OncoTree node."""
        mappings = []
        for ref in node.external_references:
            if ref.source.upper() == "UMLS":
                mappings.append(OntologyMapping(
                    source_system=OntologySource.ONCOTREE,
                    source_code=node.code,
                    source_label=node.name,
                    target_system=OntologySource.UMLS,
                    target_code=ref.code,
                    target_label=ref.label,
                    confidence=1.0,
                    mapping_type="exact",
                    provenance="oncotree_external_ref",
                ))
        return mappings

    def map_to_system(
        self,
        node: OncoTreeNode,
        target_system: OntologySource,
    ) -> list[OntologyMapping]:
        """Map an OncoTree node to any registered target system."""
        # Check embedded references
        target_names = {target_system.value.upper()}
        if target_system == OntologySource.NCIT:
            target_names.update({"NCIT", "NCI"})

        mappings = []
        for ref in node.external_references:
            if ref.source.upper() in target_names:
                mappings.append(OntologyMapping(
                    source_system=OntologySource.ONCOTREE,
                    source_code=node.code,
                    source_label=node.name,
                    target_system=target_system,
                    target_code=ref.code,
                    target_label=ref.label,
                    confidence=1.0,
                    mapping_type="exact",
                    provenance="oncotree_external_ref",
                ))

        # Check supplementary maps
        supp_key = target_system.value
        if supp_key in self._supplement_maps:
            target_code = self._supplement_maps[supp_key].get(node.code)
            if target_code:
                mappings.append(OntologyMapping(
                    source_system=OntologySource.ONCOTREE,
                    source_code=node.code,
                    source_label=node.name,
                    target_system=target_system,
                    target_code=target_code,
                    target_label="",
                    confidence=0.9,
                    mapping_type="exact",
                    provenance="supplement_map",
                ))

        return mappings

    def get_all_mappings(self, node: OncoTreeNode) -> list[OntologyMapping]:
        """Get all available mappings from an OncoTree node to any system."""
        mappings = []
        for ref in node.external_references:
            target_source = self._resolve_source(ref.source)
            if target_source:
                mappings.append(OntologyMapping(
                    source_system=OntologySource.ONCOTREE,
                    source_code=node.code,
                    source_label=node.name,
                    target_system=target_source,
                    target_code=ref.code,
                    target_label=ref.label,
                    confidence=1.0,
                    mapping_type="exact",
                    provenance="oncotree_external_ref",
                ))

        for system_key, table in self._supplement_maps.items():
            target_code = table.get(node.code)
            if target_code:
                try:
                    target_source = OntologySource(system_key)
                    mappings.append(OntologyMapping(
                        source_system=OntologySource.ONCOTREE,
                        source_code=node.code,
                        source_label=node.name,
                        target_system=target_source,
                        target_code=target_code,
                        target_label="",
                        confidence=0.9,
                        mapping_type="exact",
                        provenance="supplement_map",
                    ))
                except ValueError:
                    pass

        return mappings

    def _resolve_source(self, source_name: str) -> Optional[OntologySource]:
        """Resolve a free-text source name to an OntologySource enum."""
        _map = {
            "NCIT": OntologySource.NCIT,
            "NCI": OntologySource.NCIT,
            "UMLS": OntologySource.UMLS,
            "SNOMED": OntologySource.SNOMED,
            "MESH": OntologySource.MESH,
            "DOID": OntologySource.DOID,
        }
        return _map.get(source_name.upper())
