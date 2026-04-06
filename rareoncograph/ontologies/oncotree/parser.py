"""
OncoTree API response parser.

Transforms raw OncoTree API JSON into typed OncoTreeNode objects,
building the parent-child hierarchy and extracting external references.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from rareoncograph.ontologies.oncotree.models import (
    OncoTreeExternalReference,
    OncoTreeNode,
    OncoTreeTissue,
)

logger = logging.getLogger(__name__)


class OncoTreeParser:
    """Parses raw OncoTree API responses into structured OncoTree models.

    The OncoTree API returns tumor types in a flat list format (flat=true)
    where each entry contains the tumor code, name, parent, tissue,
    external references, and metadata. This parser:

    1. Parses each entry into an OncoTreeNode
    2. Extracts tissue objects
    3. Extracts external references (NCIt, UMLS, etc.)
    4. Resolves parent-child relationships
    5. Computes tree levels
    """

    def parse_tumor_types(self, raw_data: list[dict[str, Any]]) -> list[OncoTreeNode]:
        """Parse a list of raw tumor type dicts from the OncoTree API.

        Args:
            raw_data: List of dicts from OncoTree /tumorTypes?flat=true endpoint.

        Returns:
            List of parsed OncoTreeNode objects with hierarchy resolved.
        """
        nodes: dict[str, OncoTreeNode] = {}

        # First pass: create nodes
        for entry in raw_data:
            node = self._parse_single_entry(entry)
            if node:
                nodes[node.code] = node

        # Second pass: resolve children
        for code, node in nodes.items():
            if node.parent_code and node.parent_code in nodes:
                parent = nodes[node.parent_code]
                if code not in parent.children_codes:
                    parent.children_codes.append(code)

        # Third pass: compute levels
        for code in nodes:
            nodes[code].level = self._compute_level(code, nodes)

        # Mark leaves
        for code, node in nodes.items():
            # is_leaf is a property, but we can check it

            pass

        logger.info("Parsed %d OncoTree tumor types", len(nodes))
        return list(nodes.values())

    def _parse_single_entry(self, entry: dict[str, Any]) -> Optional[OncoTreeNode]:
        """Parse a single tumor type entry."""
        code = entry.get("code")
        if not code:
            logger.warning("Skipping entry with no code: %s", entry)
            return None

        name = entry.get("name", code)
        main_type = entry.get("mainType", "")
        parent = entry.get("parent")
        color = entry.get("color", "")

        # Parse tissue
        tissue = None
        tissue_data = entry.get("tissue")
        if tissue_data and isinstance(tissue_data, dict):
            tissue = OncoTreeTissue(
                code=tissue_data.get("code", ""),
                name=tissue_data.get("name", ""),
                nci_code=tissue_data.get("nciCode"),
                color=tissue_data.get("color", ""),
            )
        elif isinstance(tissue_data, str):
            tissue = OncoTreeTissue(code=tissue_data, name=tissue_data)

        # Parse external references
        ext_refs = []
        ext_ref_data = entry.get("externalReferences", {})
        if isinstance(ext_ref_data, dict):
            for source, codes in ext_ref_data.items():
                if isinstance(codes, list):
                    for c in codes:
                        ext_refs.append(OncoTreeExternalReference(
                            source=source, code=str(c)
                        ))
                else:
                    ext_refs.append(OncoTreeExternalReference(
                        source=source, code=str(codes)
                    ))

        # Parse history
        history = entry.get("history", [])
        if not isinstance(history, list):
            history = [str(history)] if history else []

        # Parse precursors and revocations
        precursors = entry.get("precursors", [])
        if not isinstance(precursors, list):
            precursors = []
        revocations = entry.get("revocations", [])
        if not isinstance(revocations, list):
            revocations = []

        return OncoTreeNode(
            code=code,
            name=name,
            main_type=main_type if isinstance(main_type, str) else "",
            tissue=tissue,
            parent_code=parent if parent and parent != "TISSUE" else None,
            children_codes=[],
            level=0,
            external_references=ext_refs,
            color=color,
            history=history,
            precursors=precursors,
            revocations=revocations,
        )

    def _compute_level(
        self, code: str, nodes: dict[str, OncoTreeNode], _visited: set[str] | None = None
    ) -> int:
        """Compute tree depth for a node (recursive with cycle detection)."""
        if _visited is None:
            _visited = set()
        if code in _visited:
            return 0  # Cycle detected
        _visited.add(code)

        node = nodes.get(code)
        if not node or not node.parent_code:
            return 0
        parent = nodes.get(node.parent_code)
        if not parent:
            return 0
        return 1 + self._compute_level(node.parent_code, nodes, _visited)

    def parse_versions(self, raw_data: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Parse OncoTree version list."""
        versions = []
        for entry in raw_data:
            versions.append({
                "api_identifier": entry.get("api_identifier", ""),
                "graph_uri": entry.get("graph_uri", ""),
                "description": entry.get("description", ""),
                "visible": entry.get("visible", True),
                "release_date": entry.get("release_date"),
            })
        return versions
