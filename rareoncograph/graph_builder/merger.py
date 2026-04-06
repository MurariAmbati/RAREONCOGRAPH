"""
Node and edge merging logic for the RareOncoGraph knowledge graph.

Detects duplicates via fuzzy matching and ID comparison, merges properties
with conflict resolution, priority-based source merging, and tracks an
audit trail of all merge operations.
"""

from __future__ import annotations

import datetime
import difflib
import logging
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Optional

from rareoncograph.constants import DataSource, EdgeType, NodeType
from rareoncograph.exceptions import GraphIntegrityError
from rareoncograph.types import GraphEdge, GraphNode
from rareoncograph.graph_builder.edge_types import EdgeTypeRegistry
from rareoncograph.graph_builder.node_types import NodeTypeRegistry

logger = logging.getLogger(__name__)


@dataclass
class MergeAuditEntry:
    """Record of a single merge operation."""
    timestamp: str
    merge_type: str  # node_merge, edge_merge, duplicate_detected
    survivor_id: str
    removed_id: str
    node_type: str = ""
    edge_type: str = ""
    conflicts: list[dict[str, Any]] = field(default_factory=list)
    resolution: str = ""
    source: str = ""


@dataclass
class DuplicateCandidate:
    """A pair of nodes detected as potential duplicates."""
    node_a_id: str
    node_b_id: str
    node_type: NodeType
    similarity_score: float
    match_method: str  # exact_id, fuzzy_label, content_hash
    matching_fields: list[str] = field(default_factory=list)


class GraphMerger:
    """
    Handles node and edge deduplication and merging for the knowledge graph.

    Supports exact ID matching, content-hash matching, and fuzzy label matching.
    Maintains a full audit trail of all merge operations.
    """

    def __init__(
        self,
        node_registry: NodeTypeRegistry,
        edge_registry: EdgeTypeRegistry,
        *,
        fuzzy_threshold: float = 0.85,
        max_audit_entries: int = 100_000,
    ) -> None:
        self._node_registry = node_registry
        self._edge_registry = edge_registry
        self._fuzzy_threshold = fuzzy_threshold
        self._max_audit = max_audit_entries
        self._audit_trail: list[MergeAuditEntry] = []
        self._merge_count = 0

    # -- Duplicate detection -------------------------------------------------

    def find_duplicates(
        self,
        nodes: list[GraphNode],
        *,
        node_type: NodeType | None = None,
        method: str = "all",
    ) -> list[DuplicateCandidate]:
        """
        Find duplicate node pairs.

        Methods: 'exact_id', 'content_hash', 'fuzzy_label', 'all'
        """
        if node_type:
            nodes = [n for n in nodes if n.node_type == node_type]

        type_buckets: dict[NodeType, list[GraphNode]] = defaultdict(list)
        for n in nodes:
            type_buckets[n.node_type].append(n)

        candidates: list[DuplicateCandidate] = []
        for nt, bucket in type_buckets.items():
            if method in ("exact_id", "all"):
                candidates.extend(self._find_exact_id_duplicates(bucket, nt))
            if method in ("content_hash", "all"):
                candidates.extend(self._find_content_hash_duplicates(bucket, nt))
            if method in ("fuzzy_label", "all"):
                candidates.extend(self._find_fuzzy_label_duplicates(bucket, nt))

        # Deduplicate candidate pairs
        seen_pairs: set[tuple[str, str]] = set()
        unique: list[DuplicateCandidate] = []
        for c in candidates:
            pair = (min(c.node_a_id, c.node_b_id), max(c.node_a_id, c.node_b_id))
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                unique.append(c)

        unique.sort(key=lambda x: x.similarity_score, reverse=True)
        return unique

    def _find_exact_id_duplicates(
        self, nodes: list[GraphNode], node_type: NodeType,
    ) -> list[DuplicateCandidate]:
        """Nodes with the same generated ID are exact duplicates."""
        id_groups: dict[str, list[GraphNode]] = defaultdict(list)
        for n in nodes:
            gen_id = self._node_registry.generate_id(node_type, n.properties)
            id_groups[gen_id].append(n)

        dupes = []
        for gen_id, group in id_groups.items():
            if len(group) < 2:
                continue
            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    dupes.append(DuplicateCandidate(
                        node_a_id=group[i].node_id,
                        node_b_id=group[j].node_id,
                        node_type=node_type,
                        similarity_score=1.0,
                        match_method="exact_id",
                        matching_fields=list(self._node_registry.get_definition(node_type).schema.id_fields),
                    ))
        return dupes

    def _find_content_hash_duplicates(
        self, nodes: list[GraphNode], node_type: NodeType,
    ) -> list[DuplicateCandidate]:
        """Nodes with the same content hash are likely duplicates."""
        hash_groups: dict[str, list[GraphNode]] = defaultdict(list)
        for n in nodes:
            h = self._node_registry.compute_content_hash(node_type, n.properties)
            hash_groups[h].append(n)

        dupes = []
        for h, group in hash_groups.items():
            if len(group) < 2:
                continue
            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    dupes.append(DuplicateCandidate(
                        node_a_id=group[i].node_id,
                        node_b_id=group[j].node_id,
                        node_type=node_type,
                        similarity_score=0.95,
                        match_method="content_hash",
                    ))
        return dupes

    def _find_fuzzy_label_duplicates(
        self, nodes: list[GraphNode], node_type: NodeType,
    ) -> list[DuplicateCandidate]:
        """Find near-duplicate labels via fuzzy string matching."""
        dupes = []
        labels = [(n, self._normalize(n.label)) for n in nodes]
        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                node_a, label_a = labels[i]
                node_b, label_b = labels[j]
                if label_a == label_b:
                    ratio = 1.0
                else:
                    ratio = difflib.SequenceMatcher(None, label_a, label_b).ratio()
                if ratio >= self._fuzzy_threshold:
                    dupes.append(DuplicateCandidate(
                        node_a_id=node_a.node_id,
                        node_b_id=node_b.node_id,
                        node_type=node_type,
                        similarity_score=ratio,
                        match_method="fuzzy_label",
                        matching_fields=["label"],
                    ))
        return dupes

    # -- Merge operations ----------------------------------------------------

    def merge_node_properties(
        self,
        node_type: NodeType,
        existing: dict[str, Any],
        incoming: dict[str, Any],
        *,
        existing_source: str = "",
        incoming_source: str = "",
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """
        Merge two property dicts. Returns (merged_props, conflicts).
        A conflict is reported when both have different non-null values.
        """
        conflicts: list[dict[str, Any]] = []
        merged = self._node_registry.merge_properties(
            node_type, existing, incoming,
            existing_source=existing_source,
            incoming_source=incoming_source,
        )
        # Detect conflicts
        for key in set(existing) & set(incoming):
            if key in ("sources", "embedding", "created_at", "updated_at"):
                continue
            ev, iv = existing[key], incoming[key]
            if ev is not None and iv is not None and ev != iv:
                conflicts.append({
                    "property": key,
                    "existing_value": ev,
                    "incoming_value": iv,
                    "resolved_value": merged.get(key),
                    "existing_source": existing_source,
                    "incoming_source": incoming_source,
                })

        return merged, conflicts

    def merge_nodes(
        self,
        survivor: GraphNode,
        to_remove: GraphNode,
    ) -> tuple[GraphNode, MergeAuditEntry]:
        """
        Merge to_remove into survivor node, returning merged node and audit entry.
        """
        if survivor.node_type != to_remove.node_type:
            raise GraphIntegrityError(
                f"Cannot merge different node types: "
                f"{survivor.node_type.value} != {to_remove.node_type.value}"
            )

        existing_src = self._primary_source(survivor.sources)
        incoming_src = self._primary_source(to_remove.sources)

        merged_props, conflicts = self.merge_node_properties(
            survivor.node_type,
            survivor.properties,
            to_remove.properties,
            existing_source=existing_src,
            incoming_source=incoming_src,
        )

        survivor.properties.update(merged_props)
        survivor.label = merged_props.get("label", survivor.label)

        # Merge sources
        src_set = {self._source_value(s) for s in survivor.sources}
        for s in to_remove.sources:
            sv = self._source_value(s)
            if sv not in src_set:
                survivor.sources.append(s)
                src_set.add(sv)

        # Prefer non-None embedding
        if to_remove.embedding and not survivor.embedding:
            survivor.embedding = to_remove.embedding

        audit = MergeAuditEntry(
            timestamp=datetime.datetime.utcnow().isoformat(),
            merge_type="node_merge",
            survivor_id=survivor.node_id,
            removed_id=to_remove.node_id,
            node_type=survivor.node_type.value,
            conflicts=conflicts,
            resolution=f"Merged {len(merged_props)} properties, {len(conflicts)} conflicts",
            source=f"{existing_src} + {incoming_src}",
        )
        self._record_audit(audit)
        self._merge_count += 1

        return survivor, audit

    def merge_edges(
        self,
        existing: GraphEdge,
        incoming: GraphEdge,
    ) -> tuple[GraphEdge, MergeAuditEntry]:
        """Merge incoming edge into existing edge."""
        merged_props = self._edge_registry.merge_edge_properties(
            existing.edge_type,
            existing.properties,
            incoming.properties,
        )
        existing.properties.update(merged_props)
        existing.weight = merged_props.get("weight", existing.weight)
        existing.evidence_count = merged_props.get("evidence_count", existing.evidence_count)

        src_set = {self._source_value(s) for s in existing.sources}
        for s in incoming.sources:
            sv = self._source_value(s)
            if sv not in src_set:
                existing.sources.append(s)
                src_set.add(sv)

        audit = MergeAuditEntry(
            timestamp=datetime.datetime.utcnow().isoformat(),
            merge_type="edge_merge",
            survivor_id=existing.edge_id or "",
            removed_id=incoming.edge_id or "",
            edge_type=existing.edge_type.value,
            resolution=f"weight={existing.weight:.3f}, evidence_count={existing.evidence_count}",
        )
        self._record_audit(audit)
        return existing, audit

    # -- Batch merge ---------------------------------------------------------

    def auto_merge_duplicates(
        self,
        nodes: dict[str, GraphNode],
        edges: dict[str, GraphEdge],
    ) -> tuple[dict[str, GraphNode], dict[str, GraphEdge], list[MergeAuditEntry]]:
        """
        Detect and automatically merge duplicate nodes, redirecting all edges.
        Returns updated (nodes, edges, audit_entries).
        """
        all_nodes = list(nodes.values())
        duplicates = self.find_duplicates(all_nodes)
        audit_entries: list[MergeAuditEntry] = []
        remap: dict[str, str] = {}  # removed_id -> survivor_id

        for dup in duplicates:
            a_id = self._resolve_remap(dup.node_a_id, remap)
            b_id = self._resolve_remap(dup.node_b_id, remap)
            if a_id == b_id:
                continue
            if a_id not in nodes or b_id not in nodes:
                continue

            survivor, audit = self.merge_nodes(nodes[a_id], nodes[b_id])
            audit_entries.append(audit)
            remap[b_id] = a_id
            del nodes[b_id]

        # Redirect edges
        updated_edges: dict[str, GraphEdge] = {}
        for ek, edge in edges.items():
            src = self._resolve_remap(edge.source_id, remap)
            tgt = self._resolve_remap(edge.target_id, remap)
            if src == tgt:
                continue
            edge.source_id = src
            edge.target_id = tgt
            new_key = f"{edge.edge_type.value}|{src}|{tgt}"
            if new_key in updated_edges:
                merged, audit = self.merge_edges(updated_edges[new_key], edge)
                audit_entries.append(audit)
            else:
                updated_edges[new_key] = edge

        logger.info(
            "Auto-merge complete: %d duplicates detected, %d merges performed",
            len(duplicates), len(audit_entries),
        )
        return nodes, updated_edges, audit_entries

    # -- Audit ---------------------------------------------------------------

    @property
    def audit_trail(self) -> list[MergeAuditEntry]:
        return list(self._audit_trail)

    @property
    def merge_count(self) -> int:
        return self._merge_count

    def clear_audit(self) -> None:
        self._audit_trail.clear()

    # -- Internal helpers ----------------------------------------------------

    def _record_audit(self, entry: MergeAuditEntry) -> None:
        if len(self._audit_trail) >= self._max_audit:
            self._audit_trail = self._audit_trail[-(self._max_audit // 2):]
        self._audit_trail.append(entry)

    @staticmethod
    def _normalize(text: str) -> str:
        text = text.lower().strip()
        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"[^\w\s]", "", text)
        return text

    @staticmethod
    def _primary_source(sources: list) -> str:
        if not sources:
            return ""
        s = sources[0]
        return s.value if isinstance(s, DataSource) else str(s)

    @staticmethod
    def _source_value(s: Any) -> str:
        return s.value if isinstance(s, DataSource) else str(s)

    @staticmethod
    def _resolve_remap(node_id: str, remap: dict[str, str]) -> str:
        visited: set[str] = set()
        current = node_id
        while current in remap:
            if current in visited:
                break
            visited.add(current)
            current = remap[current]
        return current
