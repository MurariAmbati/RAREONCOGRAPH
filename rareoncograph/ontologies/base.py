"""
Base classes and interfaces for all ontology loaders.

Every ontology subsystem (OncoTree, NCIt, Orphanet, SEER) inherits from
OntologyLoader and registers itself in OntologyRegistry so the unifier
can discover and query all loaded ontologies uniformly.
"""

from __future__ import annotations

import abc
import logging
from typing import Any, Optional

from rareoncograph.constants import OntologySource
from rareoncograph.types import OntologyNode, OntologyMapping

logger = logging.getLogger(__name__)


class OntologyLoader(abc.ABC):
    """Abstract base class for all ontology loaders.

    Each ontology system must implement:
      - load(): Fetches and parses the ontology data.
      - get_node(code): Returns a single OntologyNode by its code.
      - get_children(code): Returns child nodes.
      - get_ancestors(code): Returns ancestors up to root.
      - search(query): Free-text search across labels and synonyms.
      - get_all_nodes(): Returns all loaded nodes.
    """

    def __init__(self, source: OntologySource) -> None:
        self._source = source
        self._nodes: dict[str, OntologyNode] = {}
        self._loaded = False

    @property
    def source(self) -> OntologySource:
        return self._source

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def node_count(self) -> int:
        return len(self._nodes)

    @abc.abstractmethod
    async def load(self) -> None:
        """Load the ontology from its source (API, file, or cache)."""

    def get_node(self, code: str) -> Optional[OntologyNode]:
        """Retrieve a single node by code."""
        return self._nodes.get(code)

    def get_children(self, code: str) -> list[OntologyNode]:
        """Return direct children of a node."""
        node = self._nodes.get(code)
        if not node:
            return []
        return [
            self._nodes[c] for c in node.children_codes if c in self._nodes
        ]

    def get_ancestors(self, code: str) -> list[OntologyNode]:
        """Return all ancestors from node to root. Excludes the node itself."""
        ancestors = []
        visited = set()
        current = self._nodes.get(code)
        while current and current.parent_code and current.parent_code not in visited:
            visited.add(current.parent_code)
            parent = self._nodes.get(current.parent_code)
            if parent:
                ancestors.append(parent)
                current = parent
            else:
                break
        return ancestors

    def get_descendants(self, code: str) -> list[OntologyNode]:
        """Return all descendants of a node (BFS)."""
        descendants = []
        queue = list(self.get_children(code))
        visited = {code}
        while queue:
            node = queue.pop(0)
            if node.code in visited:
                continue
            visited.add(node.code)
            descendants.append(node)
            queue.extend(self.get_children(node.code))
        return descendants

    def get_siblings(self, code: str) -> list[OntologyNode]:
        """Return siblings of a node (same parent, excluding self)."""
        node = self._nodes.get(code)
        if not node or not node.parent_code:
            return []
        return [
            child for child in self.get_children(node.parent_code)
            if child.code != code
        ]

    def search(self, query: str, max_results: int = 20) -> list[OntologyNode]:
        """Search nodes by label or synonyms (case-insensitive substring match)."""
        query_lower = query.lower()
        results = []
        for node in self._nodes.values():
            if query_lower in node.label.lower():
                results.append(node)
            elif any(query_lower in syn.lower() for syn in node.synonyms):
                results.append(node)
            if len(results) >= max_results:
                break
        return results

    def get_all_nodes(self) -> list[OntologyNode]:
        """Return all loaded nodes."""
        return list(self._nodes.values())

    def get_leaves(self) -> list[OntologyNode]:
        """Return all leaf nodes (no children)."""
        return [n for n in self._nodes.values() if n.is_leaf]

    def get_root_nodes(self) -> list[OntologyNode]:
        """Return root nodes (no parent)."""
        return [n for n in self._nodes.values() if not n.parent_code]

    def compute_depth(self, code: str) -> int:
        """Compute depth of a node from root."""
        return len(self.get_ancestors(code))

    def lowest_common_ancestor(self, code_a: str, code_b: str) -> Optional[OntologyNode]:
        """Find the lowest common ancestor of two nodes."""
        ancestors_a = {a.code for a in self.get_ancestors(code_a)}
        ancestors_a.add(code_a)
        current = self._nodes.get(code_b)
        while current:
            if current.code in ancestors_a:
                return current
            if current.parent_code:
                current = self._nodes.get(current.parent_code)
            else:
                break
        return None


class OntologyRegistry:
    """Registry for loaded ontology systems.

    Provides unified access to all loaded ontologies and cross-ontology queries.
    """

    def __init__(self) -> None:
        self._loaders: dict[OntologySource, OntologyLoader] = {}

    def register(self, loader: OntologyLoader) -> None:
        """Register an ontology loader."""
        self._loaders[loader.source] = loader
        logger.info(
            "Registered ontology: %s (%d nodes)",
            loader.source.value,
            loader.node_count,
        )

    def get_loader(self, source: OntologySource) -> Optional[OntologyLoader]:
        """Get a registered loader by source."""
        return self._loaders.get(source)

    @property
    def loaded_sources(self) -> list[OntologySource]:
        """Return list of loaded ontology sources."""
        return [s for s, loader in self._loaders.items() if loader.is_loaded]

    async def load_all(self) -> None:
        """Load all registered ontologies."""
        for source, loader in self._loaders.items():
            if not loader.is_loaded:
                logger.info("Loading ontology: %s", source.value)
                await loader.load()
                logger.info(
                    "Loaded %s: %d nodes", source.value, loader.node_count
                )

    def search_all(self, query: str, max_per_source: int = 10) -> dict[OntologySource, list[OntologyNode]]:
        """Search across all loaded ontologies."""
        results = {}
        for source, loader in self._loaders.items():
            if loader.is_loaded:
                hits = loader.search(query, max_results=max_per_source)
                if hits:
                    results[source] = hits
        return results

    def get_total_stats(self) -> dict[str, Any]:
        """Return aggregate statistics across all ontologies."""
        stats = {
            "total_sources": len(self._loaders),
            "loaded_sources": len(self.loaded_sources),
            "total_nodes": sum(l.node_count for l in self._loaders.values()),
            "per_source": {},
        }
        for source, loader in self._loaders.items():
            stats["per_source"][source.value] = {
                "loaded": loader.is_loaded,
                "nodes": loader.node_count,
            }
        return stats
