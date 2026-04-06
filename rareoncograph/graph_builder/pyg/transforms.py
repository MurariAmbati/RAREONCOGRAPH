"""
Graph transforms for the RareOncoGraph PyG backend: self-loops, feature
normalisation, edge dropout, metapath-based edge generation, negative
sampling, and feature augmentation.
"""

from __future__ import annotations

import logging
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from rareoncograph.constants import EdgeType, NodeType

logger = logging.getLogger(__name__)


@dataclass
class TransformConfig:
    """Configuration for graph transforms."""
    self_loop_types: list[str] | None = None
    dropout_rate: float = 0.1
    normalize_strategy: str = "z_score"
    negative_ratio: int = 3
    seed: int = 42


class GraphTransforms:
    """
    A collection of in-place and functional transforms applied to
    PyG HeteroData for the RareOncoGraph knowledge graph.
    """

    def __init__(self, config: TransformConfig | None = None) -> None:
        self._config = config or TransformConfig()
        self._rng = random.Random(self._config.seed)

    # -- Self-loop addition -----------------------------------------------

    def add_self_loops(
        self,
        data: Any,
        node_types: list[str] | None = None,
    ) -> Any:
        """
        Add self-loop edges for specified node types. Creates a new
        relation (<type>, self_loop, <type>) for each node type.
        """
        types_to_process = node_types or self._config.self_loop_types
        if not types_to_process:
            types_to_process = list(data.node_types)

        for nt in types_to_process:
            store = getattr(data, nt, None) if isinstance(nt, str) else None
            if store is None:
                store = data[nt]
            n = store.num_nodes if hasattr(store, "num_nodes") else store.x.shape[0]
            idx = torch.arange(n, dtype=torch.long)
            self_loop_idx = torch.stack([idx, idx])
            rel = (nt, "self_loop", nt)
            data[rel].edge_index = self_loop_idx
            logger.debug("Added %d self-loops for type %s", n, nt)

        return data

    # -- Feature normalisation -------------------------------------------

    def normalize_features(
        self,
        data: Any,
        strategy: str | None = None,
        node_types: list[str] | None = None,
    ) -> Any:
        """Normalize node features in-place."""
        strat = strategy or self._config.normalize_strategy
        types_to_process = node_types or list(data.node_types)

        for nt in types_to_process:
            store = data[nt]
            if not hasattr(store, "x") or store.x is None:
                continue

            x = store.x.float()
            if strat == "z_score":
                mean = x.mean(dim=0, keepdim=True)
                std = x.std(dim=0, keepdim=True).clamp(min=1e-8)
                x = (x - mean) / std
            elif strat == "min_max":
                mn = x.min(dim=0, keepdim=True).values
                mx = x.max(dim=0, keepdim=True).values
                rng = (mx - mn).clamp(min=1e-8)
                x = (x - mn) / rng
            elif strat == "l2":
                x = F.normalize(x, p=2, dim=1)
            elif strat == "batch_norm":
                mean = x.mean(dim=0, keepdim=True)
                var = x.var(dim=0, keepdim=True).clamp(min=1e-8)
                x = (x - mean) / torch.sqrt(var)

            store.x = x

        return data

    # -- Edge dropout -----------------------------------------------------

    def edge_dropout(
        self,
        data: Any,
        dropout_rate: float | None = None,
        edge_types: list[tuple[str, str, str]] | None = None,
    ) -> Any:
        """Randomly drop edges for regularisation during training."""
        rate = dropout_rate if dropout_rate is not None else self._config.dropout_rate
        rels = edge_types or list(data.edge_types)

        for rel in rels:
            store = data[rel]
            if not hasattr(store, "edge_index"):
                continue
            ei = store.edge_index
            n_edges = ei.shape[1]
            mask = torch.rand(n_edges) > rate
            store.edge_index = ei[:, mask]

            if hasattr(store, "edge_weight") and store.edge_weight is not None:
                store.edge_weight = store.edge_weight[mask]

            dropped = n_edges - mask.sum().item()
            logger.debug("Dropped %d/%d edges for relation %s", dropped, n_edges, rel)

        return data

    # -- Metapath edge generation ----------------------------------------

    def add_metapath_edges(
        self,
        data: Any,
        metapaths: list[list[tuple[str, str, str]]],
    ) -> Any:
        """
        Generate composite metapath-based edges.
        E.g. Disease->Gene->Pathway creates Disease->Pathway edges.
        """
        for mp_idx, metapath in enumerate(metapaths):
            if len(metapath) < 2:
                continue

            first_src_type = metapath[0][0]
            last_tgt_type = metapath[-1][2]

            # Chain adjacencies
            first_rel = metapath[0]
            if not hasattr(data[first_rel], "edge_index"):
                continue
            current_adj: dict[int, set[int]] = defaultdict(set)
            ei = data[first_rel].edge_index
            for col in range(ei.shape[1]):
                current_adj[ei[0, col].item()].add(ei[1, col].item())

            for rel in metapath[1:]:
                if not hasattr(data[rel], "edge_index"):
                    current_adj = {}
                    break
                next_ei = data[rel].edge_index
                next_adj: dict[int, set[int]] = defaultdict(set)
                for col in range(next_ei.shape[1]):
                    next_adj[next_ei[0, col].item()].add(next_ei[1, col].item())

                composed: dict[int, set[int]] = defaultdict(set)
                for src, mids in current_adj.items():
                    for mid in mids:
                        for tgt in next_adj.get(mid, set()):
                            composed[src].add(tgt)
                current_adj = composed

            if not current_adj:
                continue

            srcs, tgts = [], []
            for src, targets in current_adj.items():
                for tgt in targets:
                    srcs.append(src)
                    tgts.append(tgt)

            if srcs:
                mp_rel = (first_src_type, f"metapath_{mp_idx}", last_tgt_type)
                data[mp_rel].edge_index = torch.tensor(
                    [srcs, tgts], dtype=torch.long,
                )
                logger.info(
                    "Added %d metapath edges for (%s -> %s) via %d hops",
                    len(srcs), first_src_type, last_tgt_type, len(metapath),
                )

        return data

    # -- Negative sampling -----------------------------------------------

    def negative_sampling(
        self,
        data: Any,
        edge_type: tuple[str, str, str],
        negative_ratio: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Generate negative edge samples for link prediction training.

        Returns
        -------
        pos_edge_index : existing edges
        neg_edge_index : sampled non-existing edges
        """
        ratio = negative_ratio or self._config.negative_ratio
        store = data[edge_type]
        pos_ei = store.edge_index
        n_pos = pos_ei.shape[1]
        n_neg = n_pos * ratio

        src_type, _, tgt_type = edge_type
        src_n = data[src_type].num_nodes if hasattr(data[src_type], "num_nodes") else data[src_type].x.shape[0]
        tgt_n = data[tgt_type].num_nodes if hasattr(data[tgt_type], "num_nodes") else data[tgt_type].x.shape[0]

        # Build a set of existing edges for fast lookup
        existing: set[tuple[int, int]] = set()
        for col in range(n_pos):
            existing.add((pos_ei[0, col].item(), pos_ei[1, col].item()))

        neg_srcs, neg_tgts = [], []
        attempts = 0
        max_attempts = n_neg * 10

        while len(neg_srcs) < n_neg and attempts < max_attempts:
            s = self._rng.randint(0, src_n - 1)
            t = self._rng.randint(0, tgt_n - 1)
            if (s, t) not in existing:
                neg_srcs.append(s)
                neg_tgts.append(t)
                existing.add((s, t))
            attempts += 1

        neg_edge_index = torch.tensor([neg_srcs, neg_tgts], dtype=torch.long)
        logger.debug(
            "Generated %d negative samples for %s (ratio=%d)",
            len(neg_srcs), edge_type, ratio,
        )
        return pos_ei, neg_edge_index

    # -- Feature augmentation -------------------------------------------

    def augment_with_degree(self, data: Any) -> Any:
        """Append in-degree and out-degree as extra node features."""
        in_deg: dict[str, torch.Tensor] = {}
        out_deg: dict[str, torch.Tensor] = {}

        for nt in data.node_types:
            n = data[nt].num_nodes if hasattr(data[nt], "num_nodes") else data[nt].x.shape[0]
            in_deg[nt] = torch.zeros(n, dtype=torch.float)
            out_deg[nt] = torch.zeros(n, dtype=torch.float)

        for (src_t, _, tgt_t) in data.edge_types:
            ei = data[src_t, _, tgt_t].edge_index
            for col in range(ei.shape[1]):
                s = ei[0, col].item()
                t = ei[1, col].item()
                out_deg[src_t][s] += 1
                in_deg[tgt_t][t] += 1

        for nt in data.node_types:
            store = data[nt]
            if hasattr(store, "x") and store.x is not None:
                deg_feat = torch.stack([
                    in_deg[nt], out_deg[nt],
                ], dim=1)
                store.x = torch.cat([store.x, deg_feat], dim=1)

        return data

    # -- Random feature masking ------------------------------------------

    def random_feature_mask(
        self,
        data: Any,
        mask_rate: float = 0.15,
        node_types: list[str] | None = None,
    ) -> Any:
        """Randomly zero-out features for self-supervised pre-training."""
        types_to_mask = node_types or list(data.node_types)

        for nt in types_to_mask:
            store = data[nt]
            if not hasattr(store, "x") or store.x is None:
                continue
            mask = torch.rand_like(store.x) > mask_rate
            store.x = store.x * mask.float()

        return data

    # -- Compose transforms ----------------------------------------------

    def compose(
        self,
        data: Any,
        transforms: list[str],
    ) -> Any:
        """Apply a sequence of named transforms."""
        dispatch = {
            "self_loops": lambda d: self.add_self_loops(d),
            "normalize": lambda d: self.normalize_features(d),
            "edge_dropout": lambda d: self.edge_dropout(d),
            "degree_augment": lambda d: self.augment_with_degree(d),
            "feature_mask": lambda d: self.random_feature_mask(d),
        }
        for name in transforms:
            fn = dispatch.get(name)
            if fn:
                data = fn(data)
                logger.debug("Applied transform: %s", name)
            else:
                logger.warning("Unknown transform: %s", name)
        return data
