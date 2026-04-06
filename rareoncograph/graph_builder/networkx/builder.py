"""
NetworkX graph builder: create a heterogeneous MultiDiGraph, add typed
nodes and edges, store properties, and extract typed subgraphs.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any, Optional, Sequence

import networkx as nx

from rareoncograph.constants import DataSource, EdgeType, NodeType
from rareoncograph.types import GraphEdge, GraphNode

logger = logging.getLogger(__name__)


class NetworkXGraphBuilder:
    """
    Builds and manages a NetworkX MultiDiGraph that represents the
    RareOncoGraph heterogeneous knowledge graph, with typed nodes/edges
    and full property storage.
    """

    def __init__(self) -> None:
        self._graph = nx.MultiDiGraph()
        self._node_type_index: dict[NodeType, set[str]] = defaultdict(set)
        self._edge_type_index: dict[EdgeType, set[tuple[str, str, int]]] = defaultdict(set)

    @property
    def graph(self) -> nx.MultiDiGraph:
        return self._graph

    # -- Node operations -----------------------------------------------------

    def add_node(self, node: GraphNode) -> str:
        """Add a GraphNode to the NetworkX graph."""
        attrs = dict(node.properties)
        attrs["node_type"] = node.node_type.value
        attrs["label"] = node.label
        attrs["sources"] = [
            s.value if isinstance(s, DataSource) else str(s)
            for s in (node.sources or [])
        ]
        if node.embedding:
            attrs["embedding"] = node.embedding

        self._graph.add_node(node.node_id, **attrs)
        self._node_type_index[node.node_type].add(node.node_id)
        return node.node_id

    def add_node_raw(
        self,
        node_id: str,
        node_type: NodeType,
        label: str,
        properties: dict[str, Any] | None = None,
    ) -> str:
        """Add a node from raw parameters."""
        attrs = dict(properties or {})
        attrs["node_type"] = node_type.value
        attrs["label"] = label
        self._graph.add_node(node_id, **attrs)
        self._node_type_index[node_type].add(node_id)
        return node_id

    def update_node(self, node_id: str, properties: dict[str, Any]) -> None:
        if node_id not in self._graph:
            raise KeyError(f"Node not found: {node_id}")
        self._graph.nodes[node_id].update(properties)

    def remove_node(self, node_id: str) -> None:
        if node_id in self._graph:
            nt_str = self._graph.nodes[node_id].get("node_type", "")
            self._graph.remove_node(node_id)
            for nt, ids in self._node_type_index.items():
                ids.discard(node_id)

    def get_node_data(self, node_id: str) -> dict[str, Any]:
        if node_id not in self._graph:
            raise KeyError(f"Node not found: {node_id}")
        return dict(self._graph.nodes[node_id])

    # -- Edge operations -----------------------------------------------------

    def add_edge(self, edge: GraphEdge) -> tuple[str, str, int]:
        """Add a GraphEdge. Returns (source, target, key) tuple."""
        attrs = dict(edge.properties)
        attrs["edge_type"] = edge.edge_type.value
        attrs["weight"] = edge.weight
        attrs["evidence_count"] = edge.evidence_count
        attrs["sources"] = [
            s.value if isinstance(s, DataSource) else str(s)
            for s in (edge.sources or [])
        ]

        key = self._graph.add_edge(
            edge.source_id, edge.target_id, **attrs,
        )
        self._edge_type_index[edge.edge_type].add(
            (edge.source_id, edge.target_id, key),
        )
        return edge.source_id, edge.target_id, key

    def add_edge_raw(
        self,
        source_id: str,
        target_id: str,
        edge_type: EdgeType,
        weight: float = 1.0,
        properties: dict[str, Any] | None = None,
    ) -> tuple[str, str, int]:
        """Add an edge from raw parameters."""
        attrs = dict(properties or {})
        attrs["edge_type"] = edge_type.value
        attrs["weight"] = weight
        key = self._graph.add_edge(source_id, target_id, **attrs)
        self._edge_type_index[edge_type].add((source_id, target_id, key))
        return source_id, target_id, key

    # -- Batch operations ----------------------------------------------------

    def add_nodes_batch(self, nodes: list[GraphNode]) -> list[str]:
        ids = []
        for node in nodes:
            ids.append(self.add_node(node))
        logger.info("Batch added %d nodes to NetworkX graph", len(ids))
        return ids

    def add_edges_batch(self, edges: list[GraphEdge]) -> list[tuple[str, str, int]]:
        keys = []
        for edge in edges:
            keys.append(self.add_edge(edge))
        logger.info("Batch added %d edges to NetworkX graph", len(keys))
        return keys

    # -- Query operations ----------------------------------------------------

    def get_nodes_by_type(self, node_type: NodeType) -> list[str]:
        return list(self._node_type_index.get(node_type, set()))

    def get_edges_by_type(self, edge_type: EdgeType) -> list[tuple[str, str, int]]:
        return list(self._edge_type_index.get(edge_type, set()))

    def get_neighbors(
        self,
        node_id: str,
        edge_type: EdgeType | None = None,
        direction: str = "both",
    ) -> list[tuple[str, dict[str, Any]]]:
        """Get neighbors with edge data, optionally filtered by edge type."""
        results = []
        if direction in ("out", "both"):
            for _, target, data in self._graph.out_edges(node_id, data=True):
                if edge_type and data.get("edge_type") != edge_type.value:
                    continue
                results.append((target, data))
        if direction in ("in", "both"):
            for source, _, data in self._graph.in_edges(node_id, data=True):
                if edge_type and data.get("edge_type") != edge_type.value:
                    continue
                results.append((source, data))
        return results

    def find_nodes(self, node_type: NodeType | None = None,
                   **filters: Any) -> list[str]:
        """Find node IDs matching optional type and property filters."""
        candidates = (
            self._node_type_index.get(node_type, set())
            if node_type else set(self._graph.nodes)
        )
        results = []
        for nid in candidates:
            data = self._graph.nodes.get(nid, {})
            if all(data.get(k) == v for k, v in filters.items()):
                results.append(nid)
        return results

    # -- Subgraph extraction -------------------------------------------------

    def extract_subgraph_by_types(
        self,
        node_types: set[NodeType],
    ) -> nx.MultiDiGraph:
        """Extract a subgraph containing only nodes of the specified types."""
        sub_nodes = set()
        for nt in node_types:
            sub_nodes.update(self._node_type_index.get(nt, set()))
        return self._graph.subgraph(sub_nodes).copy()

    def extract_subgraph_by_edge_types(
        self,
        edge_types: set[EdgeType],
    ) -> nx.MultiDiGraph:
        """Extract edges of specified types and their incident nodes."""
        sub = nx.MultiDiGraph()
        for et in edge_types:
            for u, v, k in self._edge_type_index.get(et, set()):
                if u in self._graph and v in self._graph:
                    sub.add_node(u, **self._graph.nodes[u])
                    sub.add_node(v, **self._graph.nodes[v])
                    sub.add_edge(u, v, key=k, **self._graph.edges[u, v, k])
        return sub

    def k_hop_subgraph(self, center_id: str, k: int = 2) -> nx.MultiDiGraph:
        """Extract a k-hop ego subgraph around a center node."""
        if center_id not in self._graph:
            raise KeyError(f"Node not found: {center_id}")
        undirected = self._graph.to_undirected(as_view=True)
        ego_nodes = nx.ego_graph(undirected, center_id, radius=k).nodes
        return self._graph.subgraph(ego_nodes).copy()

    def disease_centered_subgraph(self, disease_id: str, hops: int = 2) -> nx.MultiDiGraph:
        """Extract a subgraph centered on a disease node."""
        return self.k_hop_subgraph(disease_id, k=hops)

    # -- Utility -------------------------------------------------------------

    @property
    def node_count(self) -> int:
        return self._graph.number_of_nodes()

    @property
    def edge_count(self) -> int:
        return self._graph.number_of_edges()

    def node_type_counts(self) -> dict[str, int]:
        return {nt.value: len(ids) for nt, ids in self._node_type_index.items() if ids}

    def edge_type_counts(self) -> dict[str, int]:
        return {et.value: len(keys) for et, keys in self._edge_type_index.items() if keys}

    def clear(self) -> None:
        self._graph.clear()
        self._node_type_index.clear()
        self._edge_type_index.clear()

    def to_undirected(self) -> nx.MultiGraph:
        return self._graph.to_undirected()

    def summary(self) -> dict[str, Any]:
        return {
            "nodes": self.node_count,
            "edges": self.edge_count,
            "node_types": self.node_type_counts(),
            "edge_types": self.edge_type_counts(),
            "is_directed": self._graph.is_directed(),
            "is_multigraph": self._graph.is_multigraph(),
        }
