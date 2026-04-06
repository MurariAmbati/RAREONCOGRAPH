"""
Cross-ontology mapper — systematic mapping between all ontology systems.

Leverages individual ontology mappers (OncoTree→NCIt, Orphanet→ICD-10, etc.)
and transitive closure to produce the most complete possible inter-system
mapping for any disease identity.
"""

from __future__ import annotations

import logging
from typing import Optional

from rareoncograph.constants import OntologySource
from rareoncograph.ontologies.base import OntologyRegistry
from rareoncograph.types import DiseaseIdentity, OntologyMapping

logger = logging.getLogger(__name__)


class CrossOntologyMapper:
    """Cross-maps between all loaded ontology systems.

    Uses the following mapping strategy:
    1. Extract direct mappings from each ontology's embedded references.
    2. Apply supplementary mapping tables.
    3. Use transitive closure: if A→B and B→C, then A→C (with reduced confidence).
    4. Deduplicate and rank by confidence.
    """

    def __init__(self, registry: OntologyRegistry) -> None:
        self._registry = registry
        self._direct_maps: list[OntologyMapping] = []
        self._transitive_maps: list[OntologyMapping] = []

    def get_all_mappings(self, identity: DiseaseIdentity) -> list[OntologyMapping]:
        """Get all cross-ontology mappings for a disease identity.

        Combines direct embedded mappings with transitive closure.
        """
        mappings: list[OntologyMapping] = []

        # Collect directMappings from each system
        codes_to_check = [
            (OntologySource.ONCOTREE, identity.oncotree_code),
            (OntologySource.NCIT, identity.ncit_code),
            (OntologySource.ORPHANET, identity.orphacode),
        ]

        for source, code in codes_to_check:
            if code:
                direct = self._get_direct_mappings(source, code)
                mappings.extend(direct)

        # Attempt transitive closure
        transitive = self._compute_transitive(mappings)
        mappings.extend(transitive)

        # Deduplicate
        mappings = self._deduplicate_mappings(mappings)

        return mappings

    def map_code(
        self,
        code: str,
        source: OntologySource,
        target: OntologySource,
    ) -> list[OntologyMapping]:
        """Map a single code from one system to another."""
        direct = self._get_direct_mappings(source, code)
        target_mappings = [m for m in direct if m.target_system == target]

        if not target_mappings:
            # Try transitive
            for m in direct:
                transitive = self._get_direct_mappings(m.target_system, m.target_code)
                for t in transitive:
                    if t.target_system == target:
                        target_mappings.append(OntologyMapping(
                            source_system=source,
                            source_code=code,
                            source_label=m.source_label,
                            target_system=target,
                            target_code=t.target_code,
                            target_label=t.target_label,
                            confidence=m.confidence * t.confidence * 0.9,
                            mapping_type="transitive",
                            provenance=f"{m.provenance} -> {t.provenance}",
                        ))

        return target_mappings

    def _get_direct_mappings(
        self, source: OntologySource, code: str
    ) -> list[OntologyMapping]:
        """Get direct mappings embedded in an ontology node."""
        loader = self._registry.get_loader(source)
        if not loader:
            return []

        node = loader.get_node(code)
        if not node:
            return []

        mappings: list[OntologyMapping] = []

        # Use source-specific mappers
        if source == OntologySource.ONCOTREE:
            try:
                from rareoncograph.ontologies.oncotree.mapper import OncoTreeMapper
                mapper = OncoTreeMapper()
                from rareoncograph.ontologies.oncotree.loader import OncoTreeLoader
                ot_loader = loader
                if hasattr(ot_loader, 'get_oncotree_node'):
                    ot_node = ot_loader.get_oncotree_node(code)
                    if ot_node:
                        mappings.extend(mapper.get_all_mappings(ot_node))
            except ImportError:
                pass

        elif source == OntologySource.ORPHANET:
            try:
                from rareoncograph.ontologies.orphanet.mapper import OrphanetMapper
                from rareoncograph.ontologies.orphanet.loader import OrphanetLoader
                mapper = OrphanetMapper()
                if hasattr(loader, 'diseases'):
                    disease = loader.diseases.get(code)
                    if disease:
                        mappings.extend(mapper.get_all_mappings(disease))
            except ImportError:
                pass

        return mappings

    def _compute_transitive(
        self, direct: list[OntologyMapping], max_hops: int = 2
    ) -> list[OntologyMapping]:
        """Compute transitive mappings from direct mappings.

        If A→B and B→C, then A→C with reduced confidence.
        """
        transitive: list[OntologyMapping] = []
        existing_pairs = {
            (m.source_system, m.source_code, m.target_system, m.target_code)
            for m in direct
        }

        for m1 in direct:
            m2_list = [
                m for m in direct
                if m.source_system == m1.target_system
                and m.source_code == m1.target_code
            ]
            for m2 in m2_list:
                pair = (m1.source_system, m1.source_code, m2.target_system, m2.target_code)
                if pair not in existing_pairs and m1.source_code != m2.target_code:
                    transitive.append(OntologyMapping(
                        source_system=m1.source_system,
                        source_code=m1.source_code,
                        source_label=m1.source_label,
                        target_system=m2.target_system,
                        target_code=m2.target_code,
                        target_label=m2.target_label,
                        confidence=m1.confidence * m2.confidence * 0.85,
                        mapping_type="transitive",
                        provenance=f"transitive:{m1.provenance}->{m2.provenance}",
                    ))
                    existing_pairs.add(pair)

        return transitive

    def _deduplicate_mappings(
        self, mappings: list[OntologyMapping]
    ) -> list[OntologyMapping]:
        """Deduplicate mappings, keeping highest confidence for each pair."""
        best: dict[tuple, OntologyMapping] = {}
        for m in mappings:
            key = (m.source_system, m.source_code, m.target_system, m.target_code)
            if key not in best or m.confidence > best[key].confidence:
                best[key] = m
        return sorted(best.values(), key=lambda m: m.confidence, reverse=True)
