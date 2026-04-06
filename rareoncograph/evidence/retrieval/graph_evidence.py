"""
Graph-based evidence retrieval.

Traverses the heterogeneous knowledge graph to collect evidence
neighborhoods: supporting and conflicting evidence edges, evidence
density, and multi-hop evidence paths.
"""

from __future__ import annotations

import logging
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol, Sequence

from rareoncograph.constants import EdgeType, EvidenceTier, NodeType
from rareoncograph.types import (
    ConfidenceScore,
    EvidenceStatement,
    GeneSymbol,
    GraphEdge,
    GraphNode,
    NodeId,
    VariantName,
)

logger = logging.getLogger(__name__)


# ── Graph accessor protocol ──────────────────────────────────────────────────

class GraphAccessor(Protocol):
    """Protocol for read-only graph access."""

    def get_node(self, node_id: NodeId) -> Optional[GraphNode]: ...

    def get_neighbors(
        self,
        node_id: NodeId,
        edge_types: Optional[Sequence[EdgeType]] = None,
        direction: str = "both",
    ) -> list[tuple[GraphEdge, GraphNode]]: ...

    def get_edges_between(
        self,
        source_id: NodeId,
        target_id: NodeId,
    ) -> list[GraphEdge]: ...


# ── Evidence classification ──────────────────────────────────────────────────

_SUPPORTING_EDGE_TYPES = frozenset({
    EdgeType.SUPPORTS,
    EdgeType.SENSITIVE_TO,
    EdgeType.DIAGNOSTIC_FOR,
    EdgeType.PROGNOSTIC_IN,
    EdgeType.TREATED_WITH,
})

_CONFLICTING_EDGE_TYPES = frozenset({
    EdgeType.CONTRADICTS,
    EdgeType.RESISTANT_TO,
})

_EVIDENCE_NODE_TYPES = frozenset({
    NodeType.EVIDENCE_STATEMENT,
    NodeType.PAPER,
    NodeType.CLINICAL_TRIAL,
})

_TRAVERSAL_EDGE_TYPES = frozenset({
    EdgeType.SUPPORTS,
    EdgeType.CONTRADICTS,
    EdgeType.REPORTED_IN,
    EdgeType.SENSITIVE_TO,
    EdgeType.RESISTANT_TO,
    EdgeType.PROGNOSTIC_IN,
    EdgeType.DIAGNOSTIC_FOR,
    EdgeType.STUDIED_IN,
    EdgeType.HARBORS,
    EdgeType.MEMBER_OF,
    EdgeType.IS_A,
    EdgeType.MAPS_TO,
})


# ── Data structures ──────────────────────────────────────────────────────────

@dataclass
class EvidencePath:
    """A path through the graph connecting a query node to evidence."""
    nodes: list[GraphNode] = field(default_factory=list)
    edges: list[GraphEdge] = field(default_factory=list)
    hops: int = 0
    path_confidence: float = 1.0

    @property
    def end_node(self) -> Optional[GraphNode]:
        return self.nodes[-1] if self.nodes else None

    @property
    def description(self) -> str:
        if not self.nodes:
            return ""
        labels = [n.label for n in self.nodes]
        return " → ".join(labels)


@dataclass
class EvidenceNeighborhood:
    """Complete evidence neighborhood for a query node."""
    center_node: GraphNode
    supporting_edges: list[GraphEdge] = field(default_factory=list)
    conflicting_edges: list[GraphEdge] = field(default_factory=list)
    neutral_edges: list[GraphEdge] = field(default_factory=list)
    evidence_nodes: list[GraphNode] = field(default_factory=list)
    evidence_paths: list[EvidencePath] = field(default_factory=list)
    density: float = 0.0
    support_ratio: float = 0.0
    total_edges: int = 0


@dataclass
class GraphEvidenceResult:
    """Result of graph-based evidence retrieval."""
    neighborhoods: list[EvidenceNeighborhood] = field(default_factory=list)
    all_supporting: list[GraphEdge] = field(default_factory=list)
    all_conflicting: list[GraphEdge] = field(default_factory=list)
    evidence_node_count: int = 0
    total_paths_found: int = 0
    graph_density: float = 0.0


# ── Main class ───────────────────────────────────────────────────────────────

class GraphEvidenceRetriever:
    """Retrieve evidence from the heterogeneous knowledge graph.

    Traverses evidence edges from query nodes (genes, variants, diseases),
    collects supporting and conflicting evidence, and computes evidence
    neighborhoods with density metrics.
    """

    def __init__(
        self,
        graph: GraphAccessor,
        *,
        max_hops: int = 3,
        max_paths: int = 50,
    ) -> None:
        self._graph = graph
        self._max_hops = max_hops
        self._max_paths = max_paths

    def retrieve(
        self,
        query_node_ids: Sequence[NodeId],
        *,
        max_hops: Optional[int] = None,
    ) -> GraphEvidenceResult:
        """Retrieve evidence for a set of query nodes.

        Parameters
        ----------
        query_node_ids:
            Knowledge-graph node IDs (gene, variant, or disease nodes).
        max_hops:
            Override maximum traversal depth.

        Returns
        -------
        GraphEvidenceResult
        """
        hops = max_hops if max_hops is not None else self._max_hops
        neighborhoods: list[EvidenceNeighborhood] = []

        all_supporting: list[GraphEdge] = []
        all_conflicting: list[GraphEdge] = []

        for node_id in query_node_ids:
            center = self._graph.get_node(node_id)
            if center is None:
                logger.warning("Node not found: %s", node_id)
                continue

            neighborhood = self._build_neighborhood(center, hops)
            neighborhoods.append(neighborhood)
            all_supporting.extend(neighborhood.supporting_edges)
            all_conflicting.extend(neighborhood.conflicting_edges)

        evidence_nodes = set()
        total_paths = 0
        for nh in neighborhoods:
            evidence_nodes.update(n.node_id for n in nh.evidence_nodes)
            total_paths += len(nh.evidence_paths)

        total_edges = len(all_supporting) + len(all_conflicting)
        density = total_edges / max(1, len(query_node_ids))

        return GraphEvidenceResult(
            neighborhoods=neighborhoods,
            all_supporting=all_supporting,
            all_conflicting=all_conflicting,
            evidence_node_count=len(evidence_nodes),
            total_paths_found=total_paths,
            graph_density=density,
        )

    def retrieve_for_gene_variant(
        self,
        gene_node_id: NodeId,
        variant_node_id: Optional[NodeId] = None,
    ) -> GraphEvidenceResult:
        """Convenience: retrieve evidence for a gene (and optionally variant)."""
        ids = [gene_node_id]
        if variant_node_id:
            ids.append(variant_node_id)
        return self.retrieve(ids)

    def get_evidence_paths(
        self,
        source_id: NodeId,
        target_type: NodeType = NodeType.EVIDENCE_STATEMENT,
        *,
        max_hops: Optional[int] = None,
    ) -> list[EvidencePath]:
        """Find all paths from source to evidence nodes of given type."""
        hops = max_hops or self._max_hops
        source_node = self._graph.get_node(source_id)
        if source_node is None:
            return []

        paths: list[EvidencePath] = []
        self._bfs_paths(source_node, target_type, hops, paths)
        return paths[: self._max_paths]

    def compute_support_ratio(
        self,
        node_id: NodeId,
    ) -> float:
        """Compute the ratio of supporting vs conflicting evidence.

        Returns a value in [-1, 1]:
        - +1 = all supporting
        - -1 = all conflicting
        -  0 = balanced or no evidence
        """
        node = self._graph.get_node(node_id)
        if node is None:
            return 0.0

        neighbors = self._graph.get_neighbors(node_id)
        supporting = 0
        conflicting = 0
        for edge, _ in neighbors:
            if edge.edge_type in _SUPPORTING_EDGE_TYPES:
                supporting += edge.weight
            elif edge.edge_type in _CONFLICTING_EDGE_TYPES:
                conflicting += edge.weight

        total = supporting + conflicting
        if total == 0:
            return 0.0
        return (supporting - conflicting) / total

    # -- Internal traversal ---------------------------------------------------

    def _build_neighborhood(
        self,
        center: GraphNode,
        max_hops: int,
    ) -> EvidenceNeighborhood:
        """Build the evidence neighborhood around a center node."""
        supporting: list[GraphEdge] = []
        conflicting: list[GraphEdge] = []
        neutral: list[GraphEdge] = []
        evidence_nodes: list[GraphNode] = []
        paths: list[EvidencePath] = []

        visited: set[NodeId] = {center.node_id}
        queue: deque[tuple[GraphNode, int, list[GraphNode], list[GraphEdge]]] = deque()
        queue.append((center, 0, [center], []))

        while queue:
            current, depth, path_nodes, path_edges = queue.popleft()

            if depth > 0 and current.node_type in _EVIDENCE_NODE_TYPES:
                evidence_nodes.append(current)
                path_conf = 1.0
                for e in path_edges:
                    path_conf *= min(1.0, e.weight)
                paths.append(EvidencePath(
                    nodes=list(path_nodes),
                    edges=list(path_edges),
                    hops=depth,
                    path_confidence=path_conf,
                ))

            if depth >= max_hops:
                continue

            neighbors = self._graph.get_neighbors(current.node_id)
            for edge, neighbor in neighbors:
                if neighbor.node_id in visited:
                    continue
                if edge.edge_type not in _TRAVERSAL_EDGE_TYPES:
                    continue

                visited.add(neighbor.node_id)

                if edge.edge_type in _SUPPORTING_EDGE_TYPES:
                    supporting.append(edge)
                elif edge.edge_type in _CONFLICTING_EDGE_TYPES:
                    conflicting.append(edge)
                else:
                    neutral.append(edge)

                new_path_nodes = path_nodes + [neighbor]
                new_path_edges = path_edges + [edge]
                queue.append((neighbor, depth + 1, new_path_nodes, new_path_edges))

        total = len(supporting) + len(conflicting) + len(neutral)
        support_total = len(supporting) + len(conflicting)
        support_ratio = (
            (len(supporting) - len(conflicting)) / support_total
            if support_total > 0 else 0.0
        )

        return EvidenceNeighborhood(
            center_node=center,
            supporting_edges=supporting,
            conflicting_edges=conflicting,
            neutral_edges=neutral,
            evidence_nodes=evidence_nodes,
            evidence_paths=paths[: self._max_paths],
            density=total / max(1, max_hops),
            support_ratio=support_ratio,
            total_edges=total,
        )

    def _bfs_paths(
        self,
        source: GraphNode,
        target_type: NodeType,
        max_hops: int,
        out_paths: list[EvidencePath],
    ) -> None:
        """BFS to find paths from source to nodes of target type."""
        visited: set[NodeId] = {source.node_id}
        queue: deque[tuple[GraphNode, int, list[GraphNode], list[GraphEdge]]] = deque()
        queue.append((source, 0, [source], []))

        while queue and len(out_paths) < self._max_paths:
            current, depth, path_nodes, path_edges = queue.popleft()

            if depth > 0 and current.node_type == target_type:
                conf = 1.0
                for e in path_edges:
                    conf *= min(1.0, e.weight)
                out_paths.append(EvidencePath(
                    nodes=list(path_nodes),
                    edges=list(path_edges),
                    hops=depth,
                    path_confidence=conf,
                ))

            if depth >= max_hops:
                continue

            for edge, neighbor in self._graph.get_neighbors(current.node_id):
                if neighbor.node_id not in visited and edge.edge_type in _TRAVERSAL_EDGE_TYPES:
                    visited.add(neighbor.node_id)
                    queue.append((
                        neighbor,
                        depth + 1,
                        path_nodes + [neighbor],
                        path_edges + [edge],
                    ))
