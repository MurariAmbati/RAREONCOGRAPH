"""
Main GraphBuilder class coordinating between Neo4j, NetworkX, and PyG backends.

Handles node/edge addition, deduplication via content hashing, batch operations,
validation, and graph construction.
"""

from __future__ import annotations

import datetime
import hashlib
import logging
from collections import defaultdict
from typing import Any, Optional, Sequence

from rareoncograph.constants import DataSource, EdgeType, NodeType
from rareoncograph.exceptions import (
    EdgeCreationError,
    GraphError,
    GraphIntegrityError,
    GraphSchemaError,
    NodeNotFoundError,
)
from rareoncograph.types import GraphEdge, GraphNode, GraphStatistics
from rareoncograph.graph_builder.edge_types import EdgeTypeRegistry
from rareoncograph.graph_builder.merger import GraphMerger
from rareoncograph.graph_builder.node_types import NodeTypeRegistry
from rareoncograph.graph_builder.schema import GraphSchema
from rareoncograph.graph_builder.validator import GraphValidator

logger = logging.getLogger(__name__)


class GraphBuilder:
    """
    Builds the heterogeneous rare-cancer knowledge graph.

    Coordinates node/edge creation, deduplication, validation, and export
    to multiple backends (Neo4j, NetworkX, PyG).
    """

    def __init__(
        self,
        schema: GraphSchema | None = None,
        *,
        validate_on_add: bool = True,
        dedup_on_add: bool = True,
    ) -> None:
        self._schema = schema or GraphSchema()
        self._node_registry = NodeTypeRegistry(self._schema)
        self._edge_registry = EdgeTypeRegistry(self._schema)
        self._merger = GraphMerger(self._node_registry, self._edge_registry)
        self._validator = GraphValidator(self._schema)

        # Internal storage
        self._nodes: dict[str, GraphNode] = {}  # node_id -> GraphNode
        self._edges: dict[str, GraphEdge] = {}  # edge_key -> GraphEdge
        self._node_index: dict[NodeType, set[str]] = defaultdict(set)  # type -> set of node_ids
        self._edge_index: dict[EdgeType, set[str]] = defaultdict(set)
        self._content_hashes: dict[str, str] = {}  # content_hash -> node_id

        self._validate_on_add = validate_on_add
        self._dedup_on_add = dedup_on_add
        self._change_log: list[dict[str, Any]] = []

    # -- Node operations -----------------------------------------------------

    def add_node(
        self,
        node_type: NodeType,
        label: str,
        properties: dict[str, Any] | None = None,
        *,
        sources: list[DataSource] | None = None,
        embedding: list[float] | None = None,
    ) -> str:
        """Add a node (or merge if duplicate found). Returns the node ID."""
        props = dict(properties or {})
        props["label"] = label
        if sources:
            props["sources"] = [s.value if isinstance(s, DataSource) else s for s in sources]

        if self._validate_on_add:
            errors = self._node_registry.validate_properties(node_type, props)
            if errors:
                raise GraphSchemaError(
                    f"Validation failed for {node_type.value} node '{label}'",
                    details={"errors": errors},
                )

        node_id = self._node_registry.generate_id(node_type, props)

        if self._dedup_on_add:
            content_hash = self._node_registry.compute_content_hash(node_type, props)
            existing_id = self._content_hashes.get(content_hash)
            if existing_id and existing_id in self._nodes:
                existing_node = self._nodes[existing_id]
                merged_props = self._node_registry.merge_properties(
                    node_type,
                    existing_node.properties,
                    props,
                    existing_source=self._primary_source(existing_node.sources),
                    incoming_source=self._primary_source(
                        [DataSource(s) if s in DataSource._value2member_map_ else s for s in props.get("sources", [])]
                    ),
                )
                existing_node.properties.update(merged_props)
                existing_node.label = merged_props.get("label", existing_node.label)
                if embedding is not None:
                    existing_node.embedding = embedding
                if sources:
                    existing_src = set(s.value if isinstance(s, DataSource) else s for s in existing_node.sources)
                    for s in sources:
                        sv = s.value if isinstance(s, DataSource) else s
                        if sv not in existing_src:
                            existing_node.sources.append(s)
                self._log_change("merge_node", node_id=existing_id, node_type=node_type.value)
                return existing_id
            self._content_hashes[content_hash] = node_id

        node = GraphNode(
            node_id=node_id,
            node_type=node_type,
            label=label,
            properties=props,
            embedding=embedding,
            sources=[s if isinstance(s, DataSource) else DataSource(s) for s in (sources or [])],
        )
        self._nodes[node_id] = node
        self._node_index[node_type].add(node_id)
        self._log_change("add_node", node_id=node_id, node_type=node_type.value, label=label)
        return node_id

    def add_edge(
        self,
        edge_type: EdgeType,
        source_id: str,
        target_id: str,
        properties: dict[str, Any] | None = None,
        *,
        sources: list[DataSource] | None = None,
        weight: float | None = None,
    ) -> str:
        """Add an edge between two existing nodes. Returns edge key."""
        if source_id not in self._nodes:
            raise NodeNotFoundError("unknown", source_id)
        if target_id not in self._nodes:
            raise NodeNotFoundError("unknown", target_id)

        source_node = self._nodes[source_id]
        target_node = self._nodes[target_id]
        source_type = source_node.node_type
        target_type = target_node.node_type

        props = dict(properties or {})
        if sources:
            props["sources"] = [s.value if isinstance(s, DataSource) else s for s in sources]

        if self._validate_on_add:
            errors = self._edge_registry.validate_edge(edge_type, source_type, target_type, props)
            if errors:
                raise EdgeCreationError(
                    f"Edge validation failed: {'; '.join(errors)}",
                    details={"errors": errors},
                )

        if weight is not None:
            props["weight"] = weight
        else:
            props["weight"] = self._edge_registry.compute_weight(edge_type, props)

        edge_key = self._make_edge_key(edge_type, source_id, target_id)

        if edge_key in self._edges:
            existing = self._edges[edge_key]
            merged_props = self._edge_registry.merge_edge_properties(
                edge_type, existing.properties, props,
            )
            existing.properties.update(merged_props)
            existing.weight = merged_props.get("weight", existing.weight)
            existing.evidence_count = merged_props.get("evidence_count", existing.evidence_count)
            self._log_change("merge_edge", edge_key=edge_key)
            return edge_key

        edge = GraphEdge(
            edge_id=edge_key,
            source_id=source_id,
            target_id=target_id,
            edge_type=edge_type,
            weight=props.get("weight", 1.0),
            properties=props,
            sources=[s if isinstance(s, DataSource) else DataSource(s) for s in (sources or [])],
            evidence_count=props.get("evidence_count", 0),
        )
        self._edges[edge_key] = edge
        self._edge_index[edge_type].add(edge_key)
        self._log_change("add_edge", edge_key=edge_key, edge_type=edge_type.value)
        return edge_key

    def merge_nodes(self, node_id_a: str, node_id_b: str) -> str:
        """Merge two nodes, keeping node_id_a as the survivor."""
        if node_id_a not in self._nodes:
            raise NodeNotFoundError("unknown", node_id_a)
        if node_id_b not in self._nodes:
            raise NodeNotFoundError("unknown", node_id_b)

        node_a = self._nodes[node_id_a]
        node_b = self._nodes[node_id_b]

        if node_a.node_type != node_b.node_type:
            raise GraphIntegrityError(
                f"Cannot merge nodes of different types: "
                f"{node_a.node_type.value} vs {node_b.node_type.value}"
            )

        merged_props = self._node_registry.merge_properties(
            node_a.node_type, node_a.properties, node_b.properties,
        )
        node_a.properties.update(merged_props)
        node_a.label = merged_props.get("label", node_a.label)

        src_set = {s.value if isinstance(s, DataSource) else s for s in node_a.sources}
        for s in node_b.sources:
            sv = s.value if isinstance(s, DataSource) else s
            if sv not in src_set:
                node_a.sources.append(s)
                src_set.add(sv)

        if node_b.embedding and not node_a.embedding:
            node_a.embedding = node_b.embedding

        # Redirect edges from node_b to node_a
        edges_to_remove = []
        edges_to_add = []
        for ek, edge in self._edges.items():
            if edge.source_id == node_id_b:
                edges_to_remove.append(ek)
                edges_to_add.append((edge.edge_type, node_id_a, edge.target_id, edge.properties, edge.sources))
            elif edge.target_id == node_id_b:
                edges_to_remove.append(ek)
                edges_to_add.append((edge.edge_type, edge.source_id, node_id_a, edge.properties, edge.sources))

        for ek in edges_to_remove:
            edge = self._edges.pop(ek)
            self._edge_index[edge.edge_type].discard(ek)

        for et, sid, tid, props, srcs in edges_to_add:
            if sid != tid:  # skip self-loops from merge
                self.add_edge(et, sid, tid, props, sources=srcs)

        # Remove node_b
        self._nodes.pop(node_id_b)
        self._node_index[node_b.node_type].discard(node_id_b)
        self._log_change("merge_nodes", survivor=node_id_a, removed=node_id_b)
        return node_id_a

    # -- Batch operations ----------------------------------------------------

    def batch_add_nodes(
        self,
        nodes: Sequence[tuple[NodeType, str, dict[str, Any]]],
        *,
        sources: list[DataSource] | None = None,
    ) -> list[str]:
        """Add multiple nodes in batch. Returns list of node IDs."""
        ids = []
        for node_type, label, props in nodes:
            nid = self.add_node(node_type, label, props, sources=sources)
            ids.append(nid)
        logger.info("Batch added %d nodes", len(ids))
        return ids

    def batch_add_edges(
        self,
        edges: Sequence[tuple[EdgeType, str, str, dict[str, Any]]],
        *,
        sources: list[DataSource] | None = None,
    ) -> list[str]:
        """Add multiple edges in batch. Returns list of edge keys."""
        keys = []
        for edge_type, src, tgt, props in edges:
            ek = self.add_edge(edge_type, src, tgt, props, sources=sources)
            keys.append(ek)
        logger.info("Batch added %d edges", len(keys))
        return keys

    # -- Query operations ----------------------------------------------------

    def get_node(self, node_id: str) -> GraphNode:
        if node_id not in self._nodes:
            raise NodeNotFoundError("unknown", node_id)
        return self._nodes[node_id]

    def get_edge(self, edge_key: str) -> GraphEdge:
        if edge_key not in self._edges:
            raise GraphError(f"Edge not found: {edge_key}")
        return self._edges[edge_key]

    def get_nodes_by_type(self, node_type: NodeType) -> list[GraphNode]:
        return [self._nodes[nid] for nid in self._node_index.get(node_type, set())]

    def get_edges_by_type(self, edge_type: EdgeType) -> list[GraphEdge]:
        return [self._edges[ek] for ek in self._edge_index.get(edge_type, set())]

    def get_neighbors(self, node_id: str, edge_type: EdgeType | None = None,
                      direction: str = "both") -> list[tuple[str, GraphEdge]]:
        """Get neighboring node IDs with their edges."""
        results = []
        for edge in self._edges.values():
            if edge_type and edge.edge_type != edge_type:
                continue
            if direction in ("out", "both") and edge.source_id == node_id:
                results.append((edge.target_id, edge))
            if direction in ("in", "both") and edge.target_id == node_id:
                results.append((edge.source_id, edge))
        return results

    def find_nodes(self, node_type: NodeType | None = None,
                   **property_filters: Any) -> list[GraphNode]:
        """Find nodes matching type and property filters."""
        candidates = (
            self.get_nodes_by_type(node_type) if node_type
            else list(self._nodes.values())
        )
        results = []
        for node in candidates:
            match = True
            for key, val in property_filters.items():
                node_val = node.properties.get(key)
                if node_val != val:
                    match = False
                    break
            if match:
                results.append(node)
        return results

    # -- Validation ----------------------------------------------------------

    def validate(self) -> list[str]:
        """Validate the entire graph. Returns a list of error messages."""
        return self._validator.validate_graph(
            list(self._nodes.values()),
            list(self._edges.values()),
        )

    # -- Build / export ------------------------------------------------------

    def build(self) -> dict[str, Any]:
        """Build and return the graph as a dictionary representation."""
        errors = self.validate()
        if errors:
            logger.warning("Graph has %d validation issues", len(errors))

        return {
            "schema_version": self._schema.version,
            "schema_fingerprint": self._schema.fingerprint(),
            "built_at": datetime.datetime.utcnow().isoformat(),
            "statistics": self.statistics().model_dump(),
            "nodes": {nid: n.model_dump() for nid, n in self._nodes.items()},
            "edges": {ek: e.model_dump() for ek, e in self._edges.items()},
            "validation_errors": errors,
        }

    def to_networkx(self):
        """Convert to a NetworkX MultiDiGraph (requires networkx backend)."""
        from rareoncograph.graph_builder.networkx.builder import NetworkXGraphBuilder
        nx_builder = NetworkXGraphBuilder()
        for node in self._nodes.values():
            nx_builder.add_node(node)
        for edge in self._edges.values():
            nx_builder.add_edge(edge)
        return nx_builder.graph

    def to_pyg(self):
        """Convert to a PyG HeteroData object (requires pyg backend)."""
        from rareoncograph.graph_builder.pyg.converter import PyGConverter
        converter = PyGConverter()
        return converter.convert(
            list(self._nodes.values()),
            list(self._edges.values()),
        )

    def statistics(self) -> GraphStatistics:
        """Compute basic graph statistics."""
        node_counts = {nt.value: len(ids) for nt, ids in self._node_index.items() if ids}
        edge_counts = {et.value: len(keys) for et, keys in self._edge_index.items() if keys}
        total_nodes = len(self._nodes)
        total_edges = len(self._edges)
        avg_degree = (2 * total_edges / total_nodes) if total_nodes > 0 else 0.0
        max_possible = total_nodes * (total_nodes - 1) if total_nodes > 1 else 1
        density = total_edges / max_possible if max_possible > 0 else 0.0

        all_sources = set()
        for n in self._nodes.values():
            for s in n.sources:
                all_sources.add(s.value if isinstance(s, DataSource) else s)

        return GraphStatistics(
            total_nodes=total_nodes,
            total_edges=total_edges,
            node_counts=node_counts,
            edge_counts=edge_counts,
            avg_degree=round(avg_degree, 3),
            density=round(density, 6),
            data_sources=sorted(all_sources),
        )

    # -- Internal helpers ----------------------------------------------------

    @staticmethod
    def _make_edge_key(edge_type: EdgeType, source_id: str, target_id: str) -> str:
        return f"{edge_type.value}|{source_id}|{target_id}"

    @staticmethod
    def _primary_source(sources: list) -> str:
        if not sources:
            return ""
        s = sources[0]
        return s.value if isinstance(s, DataSource) else str(s)

    def _log_change(self, action: str, **kwargs: Any) -> None:
        entry = {"action": action, "timestamp": datetime.datetime.utcnow().isoformat()}
        entry.update(kwargs)
        self._change_log.append(entry)

    @property
    def node_count(self) -> int:
        return len(self._nodes)

    @property
    def edge_count(self) -> int:
        return len(self._edges)

    @property
    def change_log(self) -> list[dict[str, Any]]:
        return list(self._change_log)

    def clear(self) -> None:
        """Clear all nodes, edges, and caches."""
        self._nodes.clear()
        self._edges.clear()
        self._node_index.clear()
        self._edge_index.clear()
        self._content_hashes.clear()
        self._change_log.clear()
        self._node_registry.clear_id_cache()
        logger.info("Graph cleared")
