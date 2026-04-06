"""
DiseaseConnector: builds the disease sub-graph from ontology data.
Creates disease nodes, IS_A / SUBTYPE_OF hierarchy edges, cross-ontology
mappings, and Wu-Palmer similarity edges between rare cancers.
"""

from __future__ import annotations

import hashlib
import logging
import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from rareoncograph.constants import DataSource, EdgeType, NodeType
from rareoncograph.types import GraphEdge, GraphNode

logger = logging.getLogger(__name__)


@dataclass
class DiseaseRecord:
    """Normalised disease record from any ontology source."""
    disease_id: str
    label: str
    source: DataSource
    parent_ids: list[str] = field(default_factory=list)
    synonyms: list[str] = field(default_factory=list)
    xrefs: dict[str, str] = field(default_factory=dict)
    properties: dict[str, Any] = field(default_factory=dict)


class DiseaseConnector:
    """
    Builds the disease portion of the knowledge graph by:
      1. Creating Disease nodes from OncoTree, NCIT, Orphanet, and SEER tiers.
      2. Creating IS_A and SUBTYPE_OF hierarchy edges.
      3. Creating cross-ontology MAPPED_TO edges.
      4. Computing Wu-Palmer similarity and adding SIMILAR_TO edges.
    """

    def __init__(self, builder: Any) -> None:
        """
        Parameters
        ----------
        builder : GraphBuilder
            The main graph builder instance to add nodes/edges to.
        """
        self._builder = builder
        self._disease_nodes: dict[str, GraphNode] = {}
        self._parent_map: dict[str, list[str]] = {}
        self._depth_cache: dict[str, int] = {}
        self._roots: set[str] = set()

    # -- Disease node creation -------------------------------------------

    def _make_node_id(self, disease_id: str, source: DataSource) -> str:
        raw = f"{source.value}:{disease_id}"
        h = hashlib.sha256(raw.encode()).hexdigest()[:16]
        return f"DIS_{h}"

    def add_disease(self, record: DiseaseRecord) -> str:
        """Create a disease node from a DiseaseRecord."""
        node_id = self._make_node_id(record.disease_id, record.source)
        if node_id in self._disease_nodes:
            return node_id

        props = dict(record.properties)
        props["original_id"] = record.disease_id
        props["source_ontology"] = record.source.value
        if record.synonyms:
            props["synonyms"] = record.synonyms

        node = GraphNode(
            node_id=node_id,
            node_type=NodeType.DISEASE,
            label=record.label,
            properties=props,
            sources=[record.source],
        )
        self._builder.add_node(node)
        self._disease_nodes[node_id] = node
        self._parent_map[node_id] = [
            self._make_node_id(pid, record.source) for pid in record.parent_ids
        ]
        if not record.parent_ids:
            self._roots.add(node_id)

        return node_id

    def add_diseases_batch(self, records: list[DiseaseRecord]) -> list[str]:
        ids = [self.add_disease(r) for r in records]
        logger.info("Added %d disease nodes to graph", len(ids))
        return ids

    # -- Hierarchy edges -------------------------------------------------

    def build_hierarchy_edges(self) -> int:
        """Create IS_A edges from child → parent for all diseases."""
        count = 0
        for child_id, parent_ids in self._parent_map.items():
            for parent_id in parent_ids:
                if parent_id not in self._disease_nodes:
                    continue
                edge_id = f"isa_{child_id}_{parent_id}"
                edge = GraphEdge(
                    edge_id=edge_id,
                    source_id=child_id,
                    target_id=parent_id,
                    edge_type=EdgeType.IS_A,
                    weight=1.0,
                    properties={"hierarchy": True},
                )
                self._builder.add_edge(edge)
                count += 1
        logger.info("Created %d IS_A hierarchy edges", count)
        return count

    def build_subtype_edges(self) -> int:
        """Create SUBTYPE_OF edges (inverse of IS_A: parent → child)."""
        count = 0
        for child_id, parent_ids in self._parent_map.items():
            for parent_id in parent_ids:
                if parent_id not in self._disease_nodes:
                    continue
                edge_id = f"sub_{parent_id}_{child_id}"
                edge = GraphEdge(
                    edge_id=edge_id,
                    source_id=parent_id,
                    target_id=child_id,
                    edge_type=EdgeType.SUBTYPE_OF,
                    weight=1.0,
                    properties={"hierarchy": True},
                )
                self._builder.add_edge(edge)
                count += 1
        logger.info("Created %d SUBTYPE_OF hierarchy edges", count)
        return count

    # -- Cross-ontology mapping edges ------------------------------------

    def add_cross_mapping(self, source_id: str, target_id: str,
                          source_ontology: DataSource,
                          target_ontology: DataSource,
                          confidence: float = 1.0) -> str | None:
        """Add a MAPPED_TO edge between disease nodes from different ontologies."""
        src_node_id = self._make_node_id(source_id, source_ontology)
        tgt_node_id = self._make_node_id(target_id, target_ontology)
        if src_node_id not in self._disease_nodes or tgt_node_id not in self._disease_nodes:
            return None

        edge_id = f"map_{src_node_id}_{tgt_node_id}"
        edge = GraphEdge(
            edge_id=edge_id,
            source_id=src_node_id,
            target_id=tgt_node_id,
            edge_type=EdgeType.MAPPED_TO,
            weight=confidence,
            properties={
                "source_ontology": source_ontology.value,
                "target_ontology": target_ontology.value,
            },
            sources=[source_ontology, target_ontology],
        )
        self._builder.add_edge(edge)
        return edge_id

    def build_cross_mappings_from_xrefs(self, xref_map: dict[DataSource, dict[str, str]]) -> int:
        """
        Build cross-ontology edges from xref maps.
        xref_map: {source_ontology: {source_id: target_id}} where target
        is assumed to be NCIT.
        """
        count = 0
        for source_onto, mappings in xref_map.items():
            for source_id, target_id in mappings.items():
                eid = self.add_cross_mapping(
                    source_id, target_id, source_onto, DataSource.NCIT,
                )
                if eid:
                    count += 1
        logger.info("Created %d cross-ontology mapping edges", count)
        return count

    # -- Wu-Palmer similarity -------------------------------------------

    def _compute_depth(self, node_id: str) -> int:
        """Compute depth from root for a disease node in the IS_A hierarchy."""
        if node_id in self._depth_cache:
            return self._depth_cache[node_id]
        if node_id in self._roots:
            self._depth_cache[node_id] = 0
            return 0

        parents = self._parent_map.get(node_id, [])
        valid_parents = [p for p in parents if p in self._disease_nodes]
        if not valid_parents:
            self._depth_cache[node_id] = 0
            return 0

        depth = 1 + min(self._compute_depth(p) for p in valid_parents)
        self._depth_cache[node_id] = depth
        return depth

    def _find_ancestors(self, node_id: str) -> set[str]:
        """Find all ancestors of a disease node in the IS_A hierarchy."""
        ancestors: set[str] = set()
        stack = [node_id]
        while stack:
            current = stack.pop()
            for parent_id in self._parent_map.get(current, []):
                if parent_id in self._disease_nodes and parent_id not in ancestors:
                    ancestors.add(parent_id)
                    stack.append(parent_id)
        return ancestors

    def _lowest_common_ancestor_depth(self, a: str, b: str) -> int:
        """Depths of the LCA of two nodes in the IS_A hierarchy."""
        ancestors_a = self._find_ancestors(a) | {a}
        ancestors_b = self._find_ancestors(b) | {b}
        common = ancestors_a & ancestors_b
        if not common:
            return 0
        return max(self._compute_depth(anc) for anc in common)

    def wu_palmer_similarity(self, node_a: str, node_b: str) -> float:
        """
        Compute Wu-Palmer similarity between two disease nodes.
        sim = 2 * depth(LCA) / (depth(a) + depth(b))
        """
        if node_a == node_b:
            return 1.0
        depth_a = self._compute_depth(node_a)
        depth_b = self._compute_depth(node_b)
        denom = depth_a + depth_b
        if denom == 0:
            return 0.0
        lca_depth = self._lowest_common_ancestor_depth(node_a, node_b)
        return (2.0 * lca_depth) / denom

    def build_similarity_edges(self, min_similarity: float = 0.3,
                               max_edges: int = 50000) -> int:
        """
        Compute pairwise Wu-Palmer similarity and create SIMILAR_TO edges
        for pairs above the threshold.
        """
        disease_ids = list(self._disease_nodes.keys())
        n = len(disease_ids)
        count = 0
        pairs: list[tuple[str, str, float]] = []

        for i in range(n):
            for j in range(i + 1, n):
                sim = self.wu_palmer_similarity(disease_ids[i], disease_ids[j])
                if sim >= min_similarity:
                    pairs.append((disease_ids[i], disease_ids[j], sim))

        pairs.sort(key=lambda x: x[2], reverse=True)
        pairs = pairs[:max_edges]

        for src, tgt, sim in pairs:
            edge_id = f"sim_{src}_{tgt}"
            edge = GraphEdge(
                edge_id=edge_id,
                source_id=src,
                target_id=tgt,
                edge_type=EdgeType.SIMILAR_TO,
                weight=round(sim, 4),
                properties={"similarity_method": "wu_palmer", "score": round(sim, 4)},
            )
            self._builder.add_edge(edge)
            count += 1

        logger.info("Created %d Wu-Palmer similarity edges (threshold=%.2f)",
                     count, min_similarity)
        return count

    # -- Alias node creation ---------------------------------------------

    def build_alias_nodes(self) -> int:
        """Create Alias nodes for disease synonyms and link them."""
        count = 0
        for node_id, node in self._disease_nodes.items():
            synonyms = node.properties.get("synonyms", [])
            for syn in synonyms:
                alias_id = f"ALIAS_{hashlib.sha256(syn.encode()).hexdigest()[:12]}"
                alias_node = GraphNode(
                    node_id=alias_id,
                    node_type=NodeType.ALIAS,
                    label=syn,
                    properties={"canonical_id": node_id},
                )
                self._builder.add_node(alias_node)
                alias_edge = GraphEdge(
                    edge_id=f"alias_{alias_id}_{node_id}",
                    source_id=alias_id,
                    target_id=node_id,
                    edge_type=EdgeType.ALIAS_OF,
                    weight=1.0,
                    properties={},
                )
                self._builder.add_edge(alias_edge)
                count += 1
        logger.info("Created %d alias nodes and edges", count)
        return count

    # -- Statistics ------------------------------------------------------

    def statistics(self) -> dict[str, Any]:
        return {
            "disease_nodes": len(self._disease_nodes),
            "roots": len(self._roots),
            "avg_depth": (
                sum(self._compute_depth(nid) for nid in self._disease_nodes)
                / max(len(self._disease_nodes), 1)
            ),
            "max_depth": max(
                (self._compute_depth(nid) for nid in self._disease_nodes),
                default=0,
            ),
        }
