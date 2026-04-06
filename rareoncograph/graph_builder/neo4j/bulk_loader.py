"""
Neo4j bulk import: batch UNWIND operations, CSV import support,
transaction batching, progress tracking, and error recovery.
"""

from __future__ import annotations

import csv
import io
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

from rareoncograph.constants import EdgeType, NodeType
from rareoncograph.exceptions import BulkLoadError
from rareoncograph.types import GraphEdge, GraphNode
from rareoncograph.graph_builder.neo4j.driver import Neo4jDriver, QueryResult

logger = logging.getLogger(__name__)


@dataclass
class BulkLoadProgress:
    """Progress state for a bulk load operation."""
    total_nodes: int = 0
    loaded_nodes: int = 0
    failed_nodes: int = 0
    total_edges: int = 0
    loaded_edges: int = 0
    failed_edges: int = 0
    elapsed_seconds: float = 0.0
    errors: list[str] = field(default_factory=list)

    @property
    def node_progress(self) -> float:
        return (self.loaded_nodes / self.total_nodes * 100) if self.total_nodes > 0 else 0.0

    @property
    def edge_progress(self) -> float:
        return (self.loaded_edges / self.total_edges * 100) if self.total_edges > 0 else 0.0

    @property
    def is_complete(self) -> bool:
        return (
            self.loaded_nodes + self.failed_nodes >= self.total_nodes
            and self.loaded_edges + self.failed_edges >= self.total_edges
        )


class Neo4jBulkLoader:
    """
    High-performance bulk loader for Neo4j using UNWIND batch operations,
    CSV import, and transaction batching with progress tracking.
    """

    def __init__(
        self,
        driver: Neo4jDriver,
        *,
        batch_size: int = 5000,
        max_retries: int = 3,
    ) -> None:
        self._driver = driver
        self._batch_size = batch_size
        self._max_retries = max_retries
        self._progress = BulkLoadProgress()

    @property
    def progress(self) -> BulkLoadProgress:
        return self._progress

    # -- Node loading --------------------------------------------------------

    def load_nodes(self, nodes: list[GraphNode]) -> BulkLoadProgress:
        """Bulk-load nodes into Neo4j using UNWIND batches."""
        self._progress.total_nodes = len(nodes)
        self._progress.loaded_nodes = 0
        self._progress.failed_nodes = 0
        start = time.monotonic()

        type_groups: dict[NodeType, list[dict[str, Any]]] = {}
        for node in nodes:
            props = dict(node.properties)
            props["node_id"] = node.node_id
            props["node_type"] = node.node_type.value
            props["label"] = node.label
            if node.sources:
                from rareoncograph.constants import DataSource
                props["sources"] = [
                    s.value if isinstance(s, DataSource) else str(s)
                    for s in node.sources
                ]
            type_groups.setdefault(node.node_type, []).append(props)

        for node_type, records in type_groups.items():
            label = node_type.value.title().replace("_", "")
            query = (
                f"UNWIND $batch AS row "
                f"MERGE (n:{label} {{node_id: row.node_id}}) "
                f"SET n += row, n.updated_at = datetime()"
            )
            self._execute_batched(query, records, "node", node_type.value)

        self._progress.elapsed_seconds = round(time.monotonic() - start, 2)
        logger.info(
            "Node loading complete: %d/%d loaded, %d failed in %.1fs",
            self._progress.loaded_nodes, self._progress.total_nodes,
            self._progress.failed_nodes, self._progress.elapsed_seconds,
        )
        return self._progress

    # -- Edge loading --------------------------------------------------------

    def load_edges(self, edges: list[GraphEdge]) -> BulkLoadProgress:
        """Bulk-load edges into Neo4j using UNWIND batches."""
        self._progress.total_edges = len(edges)
        self._progress.loaded_edges = 0
        self._progress.failed_edges = 0
        start = time.monotonic()

        type_groups: dict[EdgeType, list[dict[str, Any]]] = {}
        for edge in edges:
            props = dict(edge.properties)
            props["source_id"] = edge.source_id
            props["target_id"] = edge.target_id
            props["weight"] = edge.weight
            props["evidence_count"] = edge.evidence_count
            if edge.sources:
                from rareoncograph.constants import DataSource
                props["sources"] = [
                    s.value if isinstance(s, DataSource) else str(s)
                    for s in edge.sources
                ]
            type_groups.setdefault(edge.edge_type, []).append(props)

        for edge_type, records in type_groups.items():
            rel = edge_type.value.upper()
            query = (
                f"UNWIND $batch AS row "
                f"MATCH (a {{node_id: row.source_id}}), (b {{node_id: row.target_id}}) "
                f"MERGE (a)-[r:{rel}]->(b) "
                f"SET r += row, r.updated_at = datetime()"
            )
            self._execute_batched(query, records, "edge", edge_type.value)

        self._progress.elapsed_seconds = round(time.monotonic() - start, 2)
        logger.info(
            "Edge loading complete: %d/%d loaded, %d failed in %.1fs",
            self._progress.loaded_edges, self._progress.total_edges,
            self._progress.failed_edges, self._progress.elapsed_seconds,
        )
        return self._progress

    # -- Full load -----------------------------------------------------------

    def load_graph(self, nodes: list[GraphNode], edges: list[GraphEdge]) -> BulkLoadProgress:
        """Bulk-load the entire graph (nodes first, then edges)."""
        self._progress = BulkLoadProgress(
            total_nodes=len(nodes),
            total_edges=len(edges),
        )
        start = time.monotonic()
        self.load_nodes(nodes)
        self.load_edges(edges)
        self._progress.elapsed_seconds = round(time.monotonic() - start, 2)
        return self._progress

    # -- CSV import ----------------------------------------------------------

    def load_nodes_from_csv(self, csv_path: str | Path, node_type: NodeType,
                            id_column: str = "node_id",
                            label_column: str = "label") -> int:
        """
        Load nodes from a CSV file. Returns the number of nodes loaded.
        """
        path = Path(csv_path)
        if not path.exists():
            raise BulkLoadError(f"CSV file not found: {path}")

        records: list[dict[str, Any]] = []
        with open(path, encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                props = dict(row)
                props["node_type"] = node_type.value
                if "node_id" not in props and id_column in props:
                    props["node_id"] = props[id_column]
                records.append(props)

        if not records:
            return 0

        label = node_type.value.title().replace("_", "")
        query = (
            f"UNWIND $batch AS row "
            f"MERGE (n:{label} {{node_id: row.node_id}}) "
            f"SET n += row"
        )
        self._progress.total_nodes = len(records)
        self._execute_batched(query, records, "node", node_type.value)
        return self._progress.loaded_nodes

    def load_edges_from_csv(self, csv_path: str | Path, edge_type: EdgeType,
                            source_column: str = "source_id",
                            target_column: str = "target_id") -> int:
        """Load edges from a CSV file. Returns the number of edges loaded."""
        path = Path(csv_path)
        if not path.exists():
            raise BulkLoadError(f"CSV file not found: {path}")

        records: list[dict[str, Any]] = []
        with open(path, encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                props = dict(row)
                if "source_id" not in props and source_column in props:
                    props["source_id"] = props[source_column]
                if "target_id" not in props and target_column in props:
                    props["target_id"] = props[target_column]
                records.append(props)

        if not records:
            return 0

        rel = edge_type.value.upper()
        query = (
            f"UNWIND $batch AS row "
            f"MATCH (a {{node_id: row.source_id}}), (b {{node_id: row.target_id}}) "
            f"MERGE (a)-[r:{rel}]->(b) "
            f"SET r += row"
        )
        self._progress.total_edges = len(records)
        self._execute_batched(query, records, "edge", edge_type.value)
        return self._progress.loaded_edges

    # -- Internal batching ---------------------------------------------------

    def _execute_batched(self, query: str, records: list[dict[str, Any]],
                         entity_type: str, type_name: str) -> None:
        """Execute a query in batches with retry logic."""
        total = len(records)
        for offset in range(0, total, self._batch_size):
            batch = records[offset:offset + self._batch_size]
            success = False
            for attempt in range(1, self._max_retries + 1):
                try:
                    self._driver.execute_write(query, {"batch": batch})
                    if entity_type == "node":
                        self._progress.loaded_nodes += len(batch)
                    else:
                        self._progress.loaded_edges += len(batch)
                    success = True
                    break
                except Exception as exc:
                    logger.warning(
                        "Batch %s %s attempt %d/%d failed: %s",
                        entity_type, type_name, attempt, self._max_retries, exc,
                    )
                    if attempt == self._max_retries:
                        if entity_type == "node":
                            self._progress.failed_nodes += len(batch)
                        else:
                            self._progress.failed_edges += len(batch)
                        self._progress.errors.append(
                            f"Failed batch ({type_name}): offset={offset}, "
                            f"size={len(batch)}, error={exc}"
                        )

            if success:
                loaded = (
                    self._progress.loaded_nodes if entity_type == "node"
                    else self._progress.loaded_edges
                )
                pct = loaded / total * 100 if total > 0 else 0.0
                logger.debug(
                    "%s %s progress: %d/%d (%.1f%%)",
                    entity_type.title(), type_name, loaded, total, pct,
                )

    def reset_progress(self) -> None:
        """Reset progress tracking."""
        self._progress = BulkLoadProgress()
