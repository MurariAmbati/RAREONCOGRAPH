"""
Custom HeteroData wrapper for RareOncoGraph that adds domain-specific
utilities such as metapath extraction, typed subgraph views, train/val/test
masks, and per-relation statistics.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch

from rareoncograph.constants import EdgeType, NodeType

logger = logging.getLogger(__name__)


@dataclass
class RelationStats:
    """Statistics for one relation type in the HeteroData."""
    source_type: str
    relation_type: str
    target_type: str
    num_edges: int
    avg_weight: float = 0.0
    min_weight: float = 0.0
    max_weight: float = 0.0


class HeteroGraphData:
    """
    Wrapper around a PyG HeteroData that adds domain-specific helpers
    for the RareOncoGraph knowledge graph.
    """

    def __init__(self, hetero_data: Any) -> None:
        """
        Parameters
        ----------
        hetero_data : torch_geometric.data.HeteroData
            The underlying PyG heterogeneous data object.
        """
        self._data = hetero_data

    @property
    def data(self) -> Any:
        return self._data

    # -- Node helpers ----------------------------------------------------

    def node_types(self) -> list[str]:
        return list(self._data.node_types) if hasattr(self._data, "node_types") else []

    def edge_types(self) -> list[tuple[str, str, str]]:
        return list(self._data.edge_types) if hasattr(self._data, "edge_types") else []

    def num_nodes(self, node_type: str | None = None) -> int:
        if node_type:
            store = self._data[node_type]
            return store.num_nodes if hasattr(store, "num_nodes") else store.x.shape[0]
        return sum(self.num_nodes(nt) for nt in self.node_types())

    def num_edges(self, edge_type: tuple[str, str, str] | None = None) -> int:
        if edge_type:
            store = self._data[edge_type]
            return store.edge_index.shape[1] if hasattr(store, "edge_index") else 0
        return sum(self.num_edges(et) for et in self.edge_types())

    def feature_dim(self, node_type: str) -> int:
        store = self._data[node_type]
        if hasattr(store, "x") and store.x is not None:
            return store.x.shape[1]
        return 0

    # -- Mask management --------------------------------------------------

    def create_train_val_test_masks(
        self,
        node_type: str,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        seed: int = 42,
    ) -> None:
        """Create boolean train/val/test masks on a node type store."""
        n = self.num_nodes(node_type)
        gen = torch.Generator().manual_seed(seed)
        perm = torch.randperm(n, generator=gen)

        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        train_mask = torch.zeros(n, dtype=torch.bool)
        val_mask = torch.zeros(n, dtype=torch.bool)
        test_mask = torch.zeros(n, dtype=torch.bool)

        train_mask[perm[:n_train]] = True
        val_mask[perm[n_train: n_train + n_val]] = True
        test_mask[perm[n_train + n_val:]] = True

        self._data[node_type].train_mask = train_mask
        self._data[node_type].val_mask = val_mask
        self._data[node_type].test_mask = test_mask

        logger.info(
            "Created masks for %s: train=%d val=%d test=%d",
            node_type, train_mask.sum().item(), val_mask.sum().item(),
            test_mask.sum().item(),
        )

    # -- Typed subgraph extraction ----------------------------------------

    def subgraph_by_node_types(self, node_types: set[str]) -> Any:
        """Extract a HeteroData subgraph containing only certain node types."""
        try:
            from torch_geometric.data import HeteroData
        except ImportError:
            raise ImportError("torch_geometric is required")

        sub = HeteroData()
        for nt in self.node_types():
            if nt in node_types:
                store = self._data[nt]
                if hasattr(store, "x"):
                    sub[nt].x = store.x
                if hasattr(store, "num_nodes"):
                    sub[nt].num_nodes = store.num_nodes

        for (src, rel, tgt) in self.edge_types():
            if src in node_types and tgt in node_types:
                store = self._data[src, rel, tgt]
                if hasattr(store, "edge_index"):
                    sub[src, rel, tgt].edge_index = store.edge_index
                if hasattr(store, "edge_weight"):
                    sub[src, rel, tgt].edge_weight = store.edge_weight

        return sub

    def subgraph_by_edge_types(
        self, edge_types: set[tuple[str, str, str]],
    ) -> Any:
        """Extract a subgraph with only certain edge types."""
        try:
            from torch_geometric.data import HeteroData
        except ImportError:
            raise ImportError("torch_geometric is required")

        needed_node_types: set[str] = set()
        for src, rel, tgt in edge_types:
            needed_node_types.add(src)
            needed_node_types.add(tgt)

        sub = HeteroData()
        for nt in needed_node_types:
            if nt in self.node_types():
                store = self._data[nt]
                if hasattr(store, "x"):
                    sub[nt].x = store.x
                if hasattr(store, "num_nodes"):
                    sub[nt].num_nodes = store.num_nodes

        for et in edge_types:
            if et in self.edge_types():
                store = self._data[et]
                if hasattr(store, "edge_index"):
                    sub[et].edge_index = store.edge_index
                if hasattr(store, "edge_weight"):
                    sub[et].edge_weight = store.edge_weight

        return sub

    # -- Metapath extraction ---------------------------------------------

    def extract_metapath_edges(
        self,
        metapath: Sequence[tuple[str, str, str]],
    ) -> torch.Tensor | None:
        """
        Extract composite edges along a metapath.
        E.g. (disease, harbors, gene) -> (gene, activates, pathway) yields
        disease->pathway edges.
        """
        if not metapath:
            return None

        # Start with the first relation
        first_rel = metapath[0]
        if first_rel not in self.edge_types():
            return None
        current_edges = self._data[first_rel].edge_index  # [2, E]

        for rel in metapath[1:]:
            if rel not in self.edge_types():
                return None
            next_edge_index = self._data[rel].edge_index

            src_from_current = current_edges[0]  # original sources
            tgt_from_current = current_edges[1]  # intermediate targets
            src_from_next = next_edge_index[0]    # intermediate sources
            tgt_from_next = next_edge_index[1]    # final targets

            # Match intermediate: tgt_from_current == src_from_next
            # Build sparse adjacency for efficient join
            new_src = []
            new_tgt = []

            next_adj: dict[int, list[int]] = defaultdict(list)
            for i in range(src_from_next.shape[0]):
                next_adj[src_from_next[i].item()].append(tgt_from_next[i].item())

            for i in range(tgt_from_current.shape[0]):
                mid = tgt_from_current[i].item()
                if mid in next_adj:
                    for final_tgt in next_adj[mid]:
                        new_src.append(src_from_current[i].item())
                        new_tgt.append(final_tgt)

            if not new_src:
                return None
            current_edges = torch.tensor([new_src, new_tgt], dtype=torch.long)

        return current_edges

    # -- Relation statistics ---------------------------------------------

    def relation_stats(self) -> list[RelationStats]:
        """Compute statistics for each relation type."""
        results = []
        for (src, rel, tgt) in self.edge_types():
            store = self._data[src, rel, tgt]
            n_edges = store.edge_index.shape[1] if hasattr(store, "edge_index") else 0

            avg_w = min_w = max_w = 0.0
            if hasattr(store, "edge_weight") and store.edge_weight is not None:
                w = store.edge_weight
                avg_w = w.mean().item()
                min_w = w.min().item()
                max_w = w.max().item()

            results.append(RelationStats(
                source_type=src, relation_type=rel, target_type=tgt,
                num_edges=n_edges, avg_weight=round(avg_w, 4),
                min_weight=round(min_w, 4), max_weight=round(max_w, 4),
            ))
        return results

    # -- Device management -----------------------------------------------

    def to(self, device: str) -> "HeteroGraphData":
        new_data = self._data.to(torch.device(device))
        return HeteroGraphData(new_data)

    # -- Summary ---------------------------------------------------------

    def summary(self) -> dict[str, Any]:
        return {
            "node_types": {nt: self.num_nodes(nt) for nt in self.node_types()},
            "edge_types": {
                f"({s},{r},{t})": self.num_edges((s, r, t))
                for (s, r, t) in self.edge_types()
            },
            "total_nodes": self.num_nodes(),
            "total_edges": self.num_edges(),
            "feature_dims": {nt: self.feature_dim(nt) for nt in self.node_types()},
        }
