"""
GraphDataLoader — custom data loader for heterogeneous graph batches.

Supports episodic sampling for few-shot, neighbour sampling for
mini-batch training, and balanced sampling across rare / common cancers.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Iterator, Optional, Sequence

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset, Sampler

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Graph sample container
# ---------------------------------------------------------------------------

class GraphSample:
    """Lightweight container for a single graph sample."""

    __slots__ = ("x", "edge_index", "y", "node_types", "edge_types",
                 "disease_label", "is_rare", "batch", "metadata")

    def __init__(
        self,
        x: Tensor,
        edge_index: Tensor,
        y: Tensor,
        node_types: Optional[Tensor] = None,
        edge_types: Optional[Tensor] = None,
        disease_label: Optional[str] = None,
        is_rare: bool = False,
        batch: Optional[Tensor] = None,
        metadata: Optional[dict] = None,
    ) -> None:
        self.x = x
        self.edge_index = edge_index
        self.y = y
        self.node_types = node_types
        self.edge_types = edge_types
        self.disease_label = disease_label
        self.is_rare = is_rare
        self.batch = batch
        self.metadata = metadata or {}


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class GraphDataset(Dataset):
    """In-memory dataset of graph samples."""

    def __init__(self, samples: Sequence[GraphSample]) -> None:
        self._samples = list(samples)

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> GraphSample:
        return self._samples[idx]

    def filter_rare(self) -> "GraphDataset":
        return GraphDataset([s for s in self._samples if s.is_rare])

    def filter_common(self) -> "GraphDataset":
        return GraphDataset([s for s in self._samples if not s.is_rare])


# ---------------------------------------------------------------------------
# Balanced sampler (rare / common)
# ---------------------------------------------------------------------------

class BalancedRareSampler(Sampler):
    """Balanced sampler that draws equal numbers of rare and common samples.

    If one class is smaller, it is oversampled.
    """

    def __init__(self, dataset: GraphDataset, batch_size: int = 32) -> None:
        self.dataset = dataset
        self.batch_size = batch_size
        self._rare_idx = [i for i, s in enumerate(dataset._samples) if s.is_rare]
        self._common_idx = [i for i, s in enumerate(dataset._samples) if not s.is_rare]

    def __iter__(self) -> Iterator[int]:
        half = self.batch_size // 2
        n_batches = max(1, len(self.dataset) // self.batch_size)
        indices: list[int] = []

        rare_arr = np.array(self._rare_idx) if self._rare_idx else np.array([0])
        common_arr = np.array(self._common_idx) if self._common_idx else np.array([0])

        for _ in range(n_batches):
            rare_choice = np.random.choice(rare_arr, size=min(half, len(rare_arr)), replace=True).tolist()
            common_choice = np.random.choice(common_arr, size=min(half, len(common_arr)), replace=True).tolist()
            combined = rare_choice + common_choice
            np.random.shuffle(combined)
            indices.extend(combined)

        return iter(indices)

    def __len__(self) -> int:
        return max(1, len(self.dataset) // self.batch_size) * self.batch_size


# ---------------------------------------------------------------------------
# Episodic sampler (few-shot)
# ---------------------------------------------------------------------------

class EpisodicSampler(Sampler):
    """Sampler for episodic (N-way K-shot) training.

    Each episode yields:
    - ``N * K`` support indices (K per class)
    - ``N * Q`` query indices (Q per class)
    """

    def __init__(
        self,
        dataset: GraphDataset,
        n_way: int = 5,
        k_shot: int = 5,
        q_query: int = 15,
        n_episodes: int = 100,
    ) -> None:
        self.dataset = dataset
        self.n_way = n_way
        self.k_shot = k_shot
        self.q_query = q_query
        self.n_episodes = n_episodes
        self._class_to_idx = self._build_class_index()

    def _build_class_index(self) -> dict[str, list[int]]:
        c2i: dict[str, list[int]] = {}
        for i, s in enumerate(self.dataset._samples):
            label = s.disease_label or "unknown"
            c2i.setdefault(label, []).append(i)
        return c2i

    def __iter__(self) -> Iterator[list[int]]:
        classes = [c for c, idx in self._class_to_idx.items() if len(idx) >= self.k_shot + self.q_query]
        if len(classes) < self.n_way:
            classes = list(self._class_to_idx.keys())

        for _ in range(self.n_episodes):
            chosen = np.random.choice(classes, size=min(self.n_way, len(classes)), replace=False).tolist()
            episode_support: list[int] = []
            episode_query: list[int] = []

            for cls in chosen:
                idx = np.array(self._class_to_idx[cls])
                perm = np.random.permutation(len(idx))
                support = idx[perm[:self.k_shot]].tolist()
                query = idx[perm[self.k_shot:self.k_shot + self.q_query]].tolist()
                episode_support.extend(support)
                episode_query.extend(query)

            yield episode_support + episode_query

    def __len__(self) -> int:
        return self.n_episodes


# ---------------------------------------------------------------------------
# Neighbour sampler for mini-batch
# ---------------------------------------------------------------------------

class NeighborBatchSampler:
    """Sample k-hop neighbourhoods around seed nodes for mini-batch GNN training."""

    def __init__(
        self,
        edge_index: Tensor,
        num_nodes: int,
        batch_size: int = 128,
        n_hops: int = 2,
        max_neighbors: int = 15,
    ) -> None:
        self.edge_index = edge_index
        self.num_nodes = num_nodes
        self.batch_size = batch_size
        self.n_hops = n_hops
        self.max_neighbors = max_neighbors
        self._adj = self._build_adj()

    def _build_adj(self) -> dict[int, list[int]]:
        adj: dict[int, list[int]] = {i: [] for i in range(self.num_nodes)}
        src = self.edge_index[0].tolist()
        dst = self.edge_index[1].tolist()
        for s, d in zip(src, dst):
            adj[s].append(d)
        return adj

    def sample(self, seed_nodes: Optional[Tensor] = None) -> dict[str, Tensor]:
        """Return a subgraph around seed nodes."""
        if seed_nodes is None:
            seed_nodes = torch.randperm(self.num_nodes)[:self.batch_size]

        visited = set(seed_nodes.tolist())
        frontier = list(visited)

        for _ in range(self.n_hops):
            next_frontier: list[int] = []
            for node in frontier:
                neighbors = self._adj.get(node, [])
                if len(neighbors) > self.max_neighbors:
                    indices = np.random.choice(len(neighbors), self.max_neighbors, replace=False)
                    neighbors = [neighbors[i] for i in indices]
                for nb in neighbors:
                    if nb not in visited:
                        visited.add(nb)
                        next_frontier.append(nb)
            frontier = next_frontier

        node_list = sorted(visited)
        node_map = {n: i for i, n in enumerate(node_list)}
        node_tensor = torch.tensor(node_list, dtype=torch.long)

        # Build local edge index
        src_list, dst_list = [], []
        src_all = self.edge_index[0].tolist()
        dst_all = self.edge_index[1].tolist()
        for s, d in zip(src_all, dst_all):
            if s in node_map and d in node_map:
                src_list.append(node_map[s])
                dst_list.append(node_map[d])

        local_ei = torch.tensor([src_list, dst_list], dtype=torch.long)
        return {
            "node_indices": node_tensor,
            "edge_index": local_ei,
            "seed_mask": torch.tensor([n in set(seed_nodes.tolist()) for n in node_list], dtype=torch.bool),
        }


# ---------------------------------------------------------------------------
# Collation
# ---------------------------------------------------------------------------

def collate_graph_samples(samples: Sequence[GraphSample]) -> dict[str, Any]:
    """Collate list of GraphSample into a batched dict."""
    xs, eis, ys = [], [], []
    node_offset = 0
    batch_ids: list[Tensor] = []

    for i, s in enumerate(samples):
        xs.append(s.x)
        eis.append(s.edge_index + node_offset)
        ys.append(s.y)
        batch_ids.append(torch.full((s.x.size(0),), i, dtype=torch.long))
        node_offset += s.x.size(0)

    return {
        "x": torch.cat(xs, dim=0),
        "edge_index": torch.cat(eis, dim=1),
        "labels": torch.cat(ys, dim=0) if all(y.dim() > 0 for y in ys) else torch.stack(ys),
        "batch": torch.cat(batch_ids, dim=0),
    }


# ---------------------------------------------------------------------------
# GraphDataLoader
# ---------------------------------------------------------------------------

class GraphDataLoader:
    """Custom data loader for heterogeneous graph batches.

    Wraps ``GraphDataset`` with support for balanced, episodic, and
    standard batching modes.

    Parameters
    ----------
    dataset : GraphDataset
    batch_size : int
    mode : str
        ``"standard"`` | ``"balanced"`` | ``"episodic"``.
    n_way, k_shot, q_query, n_episodes : int
        Parameters for episodic mode.
    shuffle : bool
    """

    def __init__(
        self,
        dataset: GraphDataset,
        batch_size: int = 32,
        mode: str = "standard",
        n_way: int = 5,
        k_shot: int = 5,
        q_query: int = 15,
        n_episodes: int = 100,
        shuffle: bool = True,
    ) -> None:
        self.dataset = dataset
        self.batch_size = batch_size
        self.mode = mode
        self.shuffle = shuffle

        if mode == "balanced":
            self._sampler: Any = BalancedRareSampler(dataset, batch_size)
        elif mode == "episodic":
            self._sampler = EpisodicSampler(dataset, n_way, k_shot, q_query, n_episodes)
        else:
            self._sampler = None

    def __iter__(self) -> Iterator[dict[str, Any]]:
        if self.mode == "episodic":
            for episode_indices in self._sampler:
                samples = [self.dataset[i] for i in episode_indices]
                yield collate_graph_samples(samples)
        elif self.mode == "balanced":
            indices = list(self._sampler)
            for start in range(0, len(indices), self.batch_size):
                batch_idx = indices[start:start + self.batch_size]
                samples = [self.dataset[i] for i in batch_idx]
                yield collate_graph_samples(samples)
        else:
            n = len(self.dataset)
            order = np.random.permutation(n).tolist() if self.shuffle else list(range(n))
            for start in range(0, n, self.batch_size):
                batch_idx = order[start:start + self.batch_size]
                samples = [self.dataset[i] for i in batch_idx]
                yield collate_graph_samples(samples)

    def __len__(self) -> int:
        if self.mode == "episodic":
            return len(self._sampler)
        return math.ceil(len(self.dataset) / self.batch_size)
