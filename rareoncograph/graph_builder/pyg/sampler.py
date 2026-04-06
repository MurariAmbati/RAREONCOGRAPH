"""
Graph sampling strategies for the RareOncoGraph PyG backend:
neighbor sampling, random-walk sampling, importance sampling,
and metapath-based sampling for heterogeneous message-passing.
"""

from __future__ import annotations

import logging
import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch

from rareoncograph.constants import EdgeType, NodeType

logger = logging.getLogger(__name__)


@dataclass
class SamplingConfig:
    """Configuration for graph sampling."""
    num_neighbors: list[int] = field(default_factory=lambda: [10, 5])
    batch_size: int = 128
    replace: bool = False
    directed: bool = True
    seed: int = 42
    walk_length: int = 10
    context_size: int = 5
    walks_per_node: int = 3
    p: float = 1.0  # Node2Vec return parameter
    q: float = 1.0  # Node2Vec in-out parameter


class GraphSampler:
    """
    Sampling utilities for the heterogeneous knowledge graph stored as
    PyG HeteroData. Supports mini-batch neighbor sampling, random-walk,
    importance-biased sampling, and metapath-based sampling.
    """

    def __init__(self, hetero_data: Any,
                 config: SamplingConfig | None = None) -> None:
        self._data = hetero_data
        self._config = config or SamplingConfig()
        self._rng = random.Random(self._config.seed)

    # -- Neighbor sampling (manual, no PyG loader dependency) ---------------

    def neighbor_sample(
        self,
        seed_nodes: dict[str, torch.Tensor],
        num_neighbors: list[int] | None = None,
    ) -> dict[str, Any]:
        """
        Multi-hop neighbor sampling from seed nodes.

        Parameters
        ----------
        seed_nodes : dict mapping node_type -> tensor of seed indices
        num_neighbors : number of neighbors to sample per hop

        Returns
        -------
        dict with 'node_indices' (per-type tensors) and 'edge_indices' (per-relation tensors)
        """
        hops = num_neighbors or self._config.num_neighbors
        sampled_nodes: dict[str, set[int]] = defaultdict(set)

        # Initialize with seed nodes
        for nt, indices in seed_nodes.items():
            for idx in indices.tolist():
                sampled_nodes[nt].add(idx)

        # Adjacency cache per relation
        adj_cache: dict[tuple[str, str, str], dict[int, list[int]]] = {}

        for rel in self._data.edge_types:
            store = self._data[rel]
            if not hasattr(store, "edge_index"):
                continue
            ei = store.edge_index
            adj: dict[int, list[int]] = defaultdict(list)
            for col in range(ei.shape[1]):
                src = ei[0, col].item()
                tgt = ei[1, col].item()
                adj[src].append(tgt)
            adj_cache[rel] = adj

        sampled_edges: dict[tuple, list[tuple[int, int]]] = defaultdict(list)

        for hop_idx, fan_out in enumerate(hops):
            new_sampled: dict[str, set[int]] = defaultdict(set)

            for rel in self._data.edge_types:
                src_type, _, tgt_type = rel
                adj = adj_cache.get(rel, {})
                current_sources = sampled_nodes.get(src_type, set())

                for src in current_sources:
                    neighbors = adj.get(src, [])
                    if not neighbors:
                        continue
                    if len(neighbors) > fan_out:
                        chosen = self._rng.sample(neighbors, fan_out)
                    else:
                        chosen = neighbors
                    for tgt in chosen:
                        new_sampled[tgt_type].add(tgt)
                        sampled_edges[rel].append((src, tgt))

            # Merge newly sampled nodes
            for nt, ids in new_sampled.items():
                sampled_nodes[nt].update(ids)

        # Build output
        node_indices = {
            nt: torch.tensor(sorted(ids), dtype=torch.long)
            for nt, ids in sampled_nodes.items()
            if ids
        }
        edge_indices = {
            rel: torch.tensor(pairs, dtype=torch.long).t().contiguous()
            for rel, pairs in sampled_edges.items()
            if pairs
        }

        return {"node_indices": node_indices, "edge_indices": edge_indices}

    # -- Random-walk sampling (heterogeneous) ----------------------------

    def random_walk(
        self,
        start_nodes: dict[str, list[int]],
        walk_length: int | None = None,
        walks_per_node: int | None = None,
    ) -> list[list[tuple[str, int]]]:
        """
        Heterogeneous random walks. Returns walks as lists of
        (node_type, node_idx) tuples.
        """
        wl = walk_length or self._config.walk_length
        wpn = walks_per_node or self._config.walks_per_node

        # Build combined adjacency: (type, idx) -> [(type, idx, rel)]
        full_adj: dict[tuple[str, int], list[tuple[str, int]]] = defaultdict(list)
        for rel in self._data.edge_types:
            src_t, _, tgt_t = rel
            store = self._data[rel]
            if not hasattr(store, "edge_index"):
                continue
            ei = store.edge_index
            for col in range(ei.shape[1]):
                s = ei[0, col].item()
                t = ei[1, col].item()
                full_adj[(src_t, s)].append((tgt_t, t))

        walks: list[list[tuple[str, int]]] = []

        for nt, indices in start_nodes.items():
            for idx in indices:
                for _ in range(wpn):
                    walk: list[tuple[str, int]] = [(nt, idx)]
                    current = (nt, idx)
                    for _ in range(wl):
                        neighbors = full_adj.get(current, [])
                        if not neighbors:
                            break
                        nxt = self._rng.choice(neighbors)
                        walk.append(nxt)
                        current = nxt
                    walks.append(walk)

        logger.debug("Generated %d random walks of max length %d", len(walks), wl)
        return walks

    # -- Importance sampling ---------------------------------------------

    def importance_sample(
        self,
        node_type: str,
        k: int,
        importance_attr: str = "importance_score",
    ) -> torch.Tensor:
        """
        Sample k nodes of a given type weighted by an importance attribute.
        Falls back to degree-based importance if attribute is missing.
        """
        store = self._data.get(node_type) if hasattr(self._data, "get") else getattr(self._data, node_type, None)
        if store is None:
            return torch.empty(0, dtype=torch.long)

        n = store.num_nodes if hasattr(store, "num_nodes") else store.x.shape[0]
        k = min(k, n)

        # Try to use a stored importance score
        if hasattr(store, importance_attr):
            scores = getattr(store, importance_attr)
            if isinstance(scores, torch.Tensor) and scores.shape[0] == n:
                probs = scores.float().clamp(min=1e-8)
                probs = probs / probs.sum()
                indices = torch.multinomial(probs, k, replacement=False)
                return indices

        # Fallback: use in-degree as importance proxy
        degree = torch.zeros(n, dtype=torch.float)
        for rel in self._data.edge_types:
            _, _, tgt_type = rel
            if tgt_type != node_type:
                continue
            ei = self._data[rel].edge_index
            for col in range(ei.shape[1]):
                tgt = ei[1, col].item()
                if tgt < n:
                    degree[tgt] += 1.0

        degree = degree.clamp(min=1.0)
        probs = degree / degree.sum()
        return torch.multinomial(probs, k, replacement=False)

    # -- Metapath-based sampling -----------------------------------------

    def metapath_walk(
        self,
        metapath: list[tuple[str, str, str]],
        start_indices: list[int],
        walks_per_node: int | None = None,
    ) -> list[list[int]]:
        """
        Random walks constrained to follow a repeating metapath schema.
        Returns walks as lists of node indices (within their respective types).
        """
        wpn = walks_per_node or self._config.walks_per_node

        # Build per-relation adjacency
        rel_adj: dict[tuple[str, str, str], dict[int, list[int]]] = {}
        for rel in metapath:
            if rel not in rel_adj:
                store = self._data[rel]
                if not hasattr(store, "edge_index"):
                    rel_adj[rel] = {}
                    continue
                adj: dict[int, list[int]] = defaultdict(list)
                ei = store.edge_index
                for col in range(ei.shape[1]):
                    adj[ei[0, col].item()].append(ei[1, col].item())
                rel_adj[rel] = adj

        walks: list[list[int]] = []
        n_repeats = max(1, self._config.walk_length // len(metapath))

        for start in start_indices:
            for _ in range(wpn):
                walk = [start]
                current = start
                for _ in range(n_repeats):
                    for rel in metapath:
                        adj = rel_adj.get(rel, {})
                        neighbors = adj.get(current, [])
                        if not neighbors:
                            break
                        nxt = self._rng.choice(neighbors)
                        walk.append(nxt)
                        current = nxt
                    else:
                        continue
                    break
                walks.append(walk)

        logger.debug("Generated %d metapath walks", len(walks))
        return walks

    # -- Mini-batch generation -------------------------------------------

    def generate_batches(
        self,
        node_type: str,
        batch_size: int | None = None,
        shuffle: bool = True,
    ) -> list[torch.Tensor]:
        """Split node indices into mini-batches for training."""
        store = getattr(self._data, node_type, None)
        if store is None:
            return []

        n = store.num_nodes if hasattr(store, "num_nodes") else store.x.shape[0]
        bs = batch_size or self._config.batch_size
        indices = list(range(n))

        if shuffle:
            self._rng.shuffle(indices)

        batches = []
        for i in range(0, n, bs):
            batch = torch.tensor(indices[i: i + bs], dtype=torch.long)
            batches.append(batch)

        return batches
