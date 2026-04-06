"""
Graph indexing: create indexes on node properties for fast lookup,
full-text search indexes, composite indexes, and index statistics.
"""

from __future__ import annotations

import logging
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from rareoncograph.constants import NodeType
from rareoncograph.types import GraphNode
from rareoncograph.graph_builder.schema import GraphSchema, NodeSchema

logger = logging.getLogger(__name__)


@dataclass
class IndexDefinition:
    """Definition of an index over node properties."""
    name: str
    node_type: NodeType
    properties: list[str]
    index_type: str = "btree"  # btree, fulltext, composite
    unique: bool = False
    created_at: float = 0.0

    @property
    def is_composite(self) -> bool:
        return len(self.properties) > 1


@dataclass
class IndexStats:
    """Runtime statistics for an index."""
    name: str
    entry_count: int = 0
    lookup_count: int = 0
    avg_lookup_time_ms: float = 0.0
    total_lookup_time_ms: float = 0.0
    last_rebuild: float = 0.0


class InMemoryIndex:
    """
    In-memory index over node properties for fast lookup.
    Supports single-property and composite key lookups.
    """

    def __init__(self, definition: IndexDefinition) -> None:
        self.definition = definition
        self._data: dict[Any, set[str]] = defaultdict(set)  # key -> set of node_ids
        self._unique_keys: set[Any] = set()
        self._stats = IndexStats(name=definition.name)

    def add(self, node_id: str, properties: dict[str, Any]) -> bool:
        """Add a node to the index. Returns False if unique constraint violated."""
        key = self._make_key(properties)
        if key is None:
            return True
        if self.definition.unique and key in self._unique_keys and self._data[key]:
            existing = next(iter(self._data[key]))
            if existing != node_id:
                logger.warning(
                    "Unique constraint violation on index '%s': key=%s existing=%s new=%s",
                    self.definition.name, key, existing, node_id,
                )
                return False
        self._data[key].add(node_id)
        self._unique_keys.add(key)
        self._stats.entry_count = sum(len(v) for v in self._data.values())
        return True

    def remove(self, node_id: str, properties: dict[str, Any]) -> None:
        key = self._make_key(properties)
        if key is not None and key in self._data:
            self._data[key].discard(node_id)
            if not self._data[key]:
                del self._data[key]
                self._unique_keys.discard(key)

    def lookup(self, **property_values: Any) -> set[str]:
        """Look up node IDs by property values."""
        start = time.monotonic()
        key = self._make_key(property_values)
        result = set(self._data.get(key, set())) if key is not None else set()
        elapsed = (time.monotonic() - start) * 1000
        self._stats.lookup_count += 1
        self._stats.total_lookup_time_ms += elapsed
        self._stats.avg_lookup_time_ms = (
            self._stats.total_lookup_time_ms / self._stats.lookup_count
        )
        return result

    def lookup_prefix(self, property_name: str, prefix: str) -> set[str]:
        """Prefix-based lookup for single-property BTree indexes."""
        if len(self.definition.properties) != 1:
            return set()
        if self.definition.properties[0] != property_name:
            return set()
        results: set[str] = set()
        lower_prefix = prefix.lower()
        for key, node_ids in self._data.items():
            if isinstance(key, str) and key.lower().startswith(lower_prefix):
                results.update(node_ids)
        return results

    def rebuild(self, nodes: list[GraphNode]) -> None:
        """Rebuild index from scratch."""
        self._data.clear()
        self._unique_keys.clear()
        for node in nodes:
            if node.node_type == self.definition.node_type:
                self.add(node.node_id, node.properties)
        self._stats.last_rebuild = time.monotonic()
        self._stats.entry_count = sum(len(v) for v in self._data.values())

    @property
    def stats(self) -> IndexStats:
        return self._stats

    def _make_key(self, properties: dict[str, Any]) -> Any | None:
        parts = []
        for prop in self.definition.properties:
            val = properties.get(prop)
            if val is None:
                return None
            parts.append(val)
        return parts[0] if len(parts) == 1 else tuple(parts)


class FullTextIndex:
    """
    In-memory full-text search index with simple tokenization and inverted index.
    """

    def __init__(self, definition: IndexDefinition) -> None:
        self.definition = definition
        self._inverted: dict[str, set[str]] = defaultdict(set)  # token -> node_ids
        self._node_tokens: dict[str, set[str]] = defaultdict(set)  # node_id -> tokens
        self._stats = IndexStats(name=definition.name)

    def add(self, node_id: str, properties: dict[str, Any]) -> None:
        tokens = self._tokenize(properties)
        self._node_tokens[node_id] = tokens
        for token in tokens:
            self._inverted[token].add(node_id)
        self._stats.entry_count = len(self._node_tokens)

    def remove(self, node_id: str) -> None:
        tokens = self._node_tokens.pop(node_id, set())
        for token in tokens:
            self._inverted[token].discard(node_id)
            if not self._inverted[token]:
                del self._inverted[token]

    def search(self, query: str, limit: int = 100) -> list[tuple[str, float]]:
        """
        Search the full-text index. Returns (node_id, score) sorted by relevance.
        Score is the fraction of query tokens matched.
        """
        start = time.monotonic()
        query_tokens = self._tokenize_text(query)
        if not query_tokens:
            return []

        scores: dict[str, float] = defaultdict(float)
        for qt in query_tokens:
            for token, node_ids in self._inverted.items():
                if qt in token or token.startswith(qt):
                    for nid in node_ids:
                        scores[nid] += 1.0

        max_score = len(query_tokens)
        results = [
            (nid, score / max_score) for nid, score in scores.items()
        ]
        results.sort(key=lambda x: x[1], reverse=True)

        elapsed = (time.monotonic() - start) * 1000
        self._stats.lookup_count += 1
        self._stats.total_lookup_time_ms += elapsed
        self._stats.avg_lookup_time_ms = (
            self._stats.total_lookup_time_ms / self._stats.lookup_count
        )
        return results[:limit]

    def rebuild(self, nodes: list[GraphNode]) -> None:
        self._inverted.clear()
        self._node_tokens.clear()
        for node in nodes:
            if node.node_type == self.definition.node_type:
                self.add(node.node_id, node.properties)
        self._stats.last_rebuild = time.monotonic()

    @property
    def stats(self) -> IndexStats:
        return self._stats

    def _tokenize(self, properties: dict[str, Any]) -> set[str]:
        tokens: set[str] = set()
        for prop in self.definition.properties:
            val = properties.get(prop, "")
            if isinstance(val, str):
                tokens.update(self._tokenize_text(val))
        return tokens

    @staticmethod
    def _tokenize_text(text: str) -> set[str]:
        text = text.lower()
        words = re.findall(r"\w{2,}", text)
        return set(words)


class GraphIndexer:
    """
    Manages all indexes for the graph, including BTree, full-text,
    and composite indexes. Automatically creates indexes based on schema.
    """

    def __init__(self, schema: GraphSchema) -> None:
        self._schema = schema
        self._btree_indexes: dict[str, InMemoryIndex] = {}
        self._fulltext_indexes: dict[str, FullTextIndex] = {}
        self._definitions: dict[str, IndexDefinition] = {}
        self._auto_create_from_schema()

    def _auto_create_from_schema(self) -> None:
        """Create indexes for all properties marked as indexed in the schema."""
        for node_type in self._schema.node_types:
            ns = self._schema.get_node_schema(node_type)
            for prop_name, prop_def in ns.properties.items():
                if prop_def.indexed:
                    idx_name = f"idx_{node_type.value}_{prop_name}"
                    defn = IndexDefinition(
                        name=idx_name,
                        node_type=node_type,
                        properties=[prop_name],
                        index_type="btree",
                        unique=prop_def.unique,
                        created_at=time.monotonic(),
                    )
                    self._definitions[idx_name] = defn
                    self._btree_indexes[idx_name] = InMemoryIndex(defn)

                if prop_def.full_text:
                    ft_name = f"ft_{node_type.value}_{prop_name}"
                    defn = IndexDefinition(
                        name=ft_name,
                        node_type=node_type,
                        properties=[prop_name],
                        index_type="fulltext",
                        created_at=time.monotonic(),
                    )
                    self._definitions[ft_name] = defn
                    self._fulltext_indexes[ft_name] = FullTextIndex(defn)

    def create_index(self, name: str, node_type: NodeType,
                     properties: list[str], *,
                     index_type: str = "btree",
                     unique: bool = False) -> IndexDefinition:
        """Create a custom index."""
        defn = IndexDefinition(
            name=name,
            node_type=node_type,
            properties=properties,
            index_type=index_type,
            unique=unique,
            created_at=time.monotonic(),
        )
        self._definitions[name] = defn
        if index_type == "fulltext":
            self._fulltext_indexes[name] = FullTextIndex(defn)
        else:
            self._btree_indexes[name] = InMemoryIndex(defn)
        logger.info("Created index '%s' on %s(%s)", name, node_type.value, ", ".join(properties))
        return defn

    def create_composite_index(self, name: str, node_type: NodeType,
                               properties: list[str], *,
                               unique: bool = False) -> IndexDefinition:
        """Create a composite (multi-property) index."""
        return self.create_index(name, node_type, properties, index_type="composite", unique=unique)

    def drop_index(self, name: str) -> bool:
        if name in self._btree_indexes:
            del self._btree_indexes[name]
            del self._definitions[name]
            return True
        if name in self._fulltext_indexes:
            del self._fulltext_indexes[name]
            del self._definitions[name]
            return True
        return False

    def index_node(self, node: GraphNode) -> None:
        """Add a node to all applicable indexes."""
        for idx in self._btree_indexes.values():
            if idx.definition.node_type == node.node_type:
                idx.add(node.node_id, node.properties)
        for ft in self._fulltext_indexes.values():
            if ft.definition.node_type == node.node_type:
                ft.add(node.node_id, node.properties)

    def remove_node(self, node: GraphNode) -> None:
        for idx in self._btree_indexes.values():
            if idx.definition.node_type == node.node_type:
                idx.remove(node.node_id, node.properties)
        for ft in self._fulltext_indexes.values():
            if ft.definition.node_type == node.node_type:
                ft.remove(node.node_id)

    def lookup(self, node_type: NodeType, **property_values: Any) -> set[str]:
        """Look up node IDs by exact property values."""
        results: set[str] | None = None
        for idx in self._btree_indexes.values():
            if idx.definition.node_type != node_type:
                continue
            match_props = {p: property_values[p] for p in idx.definition.properties if p in property_values}
            if len(match_props) == len(idx.definition.properties):
                found = idx.lookup(**match_props)
                results = found if results is None else (results & found)
        return results or set()

    def fulltext_search(self, node_type: NodeType, query: str,
                        limit: int = 100) -> list[tuple[str, float]]:
        """Search across all full-text indexes for the given node type."""
        combined: dict[str, float] = {}
        for ft in self._fulltext_indexes.values():
            if ft.definition.node_type == node_type:
                for nid, score in ft.search(query, limit=limit):
                    combined[nid] = max(combined.get(nid, 0.0), score)
        results = sorted(combined.items(), key=lambda x: x[1], reverse=True)
        return results[:limit]

    def rebuild_all(self, nodes: list[GraphNode]) -> None:
        """Rebuild all indexes from scratch."""
        for idx in self._btree_indexes.values():
            idx.rebuild(nodes)
        for ft in self._fulltext_indexes.values():
            ft.rebuild(nodes)
        logger.info("All indexes rebuilt with %d nodes", len(nodes))

    def get_statistics(self) -> dict[str, Any]:
        """Aggregate statistics across all indexes."""
        stats: dict[str, Any] = {
            "total_indexes": len(self._definitions),
            "btree_indexes": len(self._btree_indexes),
            "fulltext_indexes": len(self._fulltext_indexes),
            "indexes": {},
        }
        for name, idx in self._btree_indexes.items():
            s = idx.stats
            stats["indexes"][name] = {
                "type": idx.definition.index_type,
                "node_type": idx.definition.node_type.value,
                "properties": idx.definition.properties,
                "unique": idx.definition.unique,
                "entries": s.entry_count,
                "lookups": s.lookup_count,
                "avg_lookup_ms": round(s.avg_lookup_time_ms, 3),
            }
        for name, ft in self._fulltext_indexes.items():
            s = ft.stats
            stats["indexes"][name] = {
                "type": "fulltext",
                "node_type": ft.definition.node_type.value,
                "properties": ft.definition.properties,
                "entries": s.entry_count,
                "lookups": s.lookup_count,
                "avg_lookup_ms": round(s.avg_lookup_time_ms, 3),
            }
        return stats

    @property
    def index_names(self) -> list[str]:
        return list(self._definitions.keys())
