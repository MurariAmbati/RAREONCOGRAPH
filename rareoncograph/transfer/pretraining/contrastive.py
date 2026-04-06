"""
ContrastiveLearning — graph contrastive learning (GraphCL).

Augmentations: node dropout, edge perturbation, subgraph sampling.
InfoNCE loss for learning invariant graph representations.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Graph augmentations
# ---------------------------------------------------------------------------

class NodeDropout:
    """Randomly drop node features (set to zero)."""

    def __init__(self, drop_ratio: float = 0.1) -> None:
        self.drop_ratio = drop_ratio

    def __call__(self, x: Tensor, edge_index: Tensor) -> tuple[Tensor, Tensor]:
        n = x.size(0)
        mask = torch.bernoulli(torch.full((n, 1), 1 - self.drop_ratio, device=x.device))
        return x * mask, edge_index


class EdgePerturbation:
    """Randomly remove and add edges."""

    def __init__(self, drop_ratio: float = 0.1, add_ratio: float = 0.05) -> None:
        self.drop_ratio = drop_ratio
        self.add_ratio = add_ratio

    def __call__(self, x: Tensor, edge_index: Tensor) -> tuple[Tensor, Tensor]:
        num_edges = edge_index.size(1)
        num_nodes = x.size(0)

        # Drop edges
        keep_mask = torch.rand(num_edges, device=edge_index.device) > self.drop_ratio
        new_edges = edge_index[:, keep_mask]

        # Add random edges
        n_add = max(1, int(num_edges * self.add_ratio))
        src = torch.randint(0, num_nodes, (n_add,), device=edge_index.device)
        dst = torch.randint(0, num_nodes, (n_add,), device=edge_index.device)
        valid = src != dst
        added = torch.stack([src[valid], dst[valid]], dim=0)
        new_edges = torch.cat([new_edges, added], dim=1)

        return x, new_edges


class SubgraphSampling:
    """Sample a connected subgraph around random seed nodes."""

    def __init__(self, ratio: float = 0.7) -> None:
        self.ratio = ratio

    def __call__(self, x: Tensor, edge_index: Tensor) -> tuple[Tensor, Tensor]:
        n = x.size(0)
        n_keep = max(2, int(n * self.ratio))
        perm = torch.randperm(n, device=x.device)[:n_keep]

        # Build node mapping
        node_mask = torch.zeros(n, dtype=torch.bool, device=x.device)
        node_mask[perm] = True

        # Keep only edges within the subgraph
        src_mask = node_mask[edge_index[0]]
        dst_mask = node_mask[edge_index[1]]
        edge_mask = src_mask & dst_mask
        sub_edges = edge_index[:, edge_mask]

        # Re-index
        new_idx = torch.full((n,), -1, dtype=torch.long, device=x.device)
        new_idx[perm] = torch.arange(n_keep, device=x.device)
        sub_edges = new_idx[sub_edges]

        return x[perm], sub_edges


class FeatureMasking:
    """Randomly mask feature dimensions."""

    def __init__(self, mask_ratio: float = 0.15) -> None:
        self.mask_ratio = mask_ratio

    def __call__(self, x: Tensor, edge_index: Tensor) -> tuple[Tensor, Tensor]:
        d = x.size(1)
        mask = torch.bernoulli(torch.full((1, d), 1 - self.mask_ratio, device=x.device))
        return x * mask, edge_index


# ---------------------------------------------------------------------------
# Projection head
# ---------------------------------------------------------------------------

class ProjectionHead(nn.Module):
    """Non-linear projection into contrastive embedding space."""

    def __init__(self, in_dim: int, proj_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.GELU(),
            nn.Linear(in_dim, proj_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# ContrastiveLearning
# ---------------------------------------------------------------------------

class ContrastiveLearning(nn.Module):
    """Graph Contrastive Learning (GraphCL) for self-supervised pretraining.

    Creates two augmented views of each graph, encodes both, and
    pulls same-graph representations together / pushes different-graph
    representations apart using InfoNCE loss.

    Parameters
    ----------
    encoder : nn.Module
        GNN encoder.
    embed_dim : int
        Encoder output dimension.
    proj_dim : int
        Contrastive projection dimension.
    temperature : float
        InfoNCE temperature.
    augmentations : list[str]
        Names of augmentation strategies to randomly apply.
    """

    AUGMENTATION_REGISTRY = {
        "node_dropout": NodeDropout,
        "edge_perturbation": EdgePerturbation,
        "subgraph": SubgraphSampling,
        "feature_mask": FeatureMasking,
    }

    def __init__(
        self,
        encoder: nn.Module,
        embed_dim: int = 128,
        proj_dim: int = 128,
        temperature: float = 0.07,
        augmentations: Optional[list[str]] = None,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.projector = ProjectionHead(embed_dim, proj_dim)
        self.temperature = temperature

        aug_names = augmentations or ["node_dropout", "edge_perturbation"]
        self.augmentations = [self.AUGMENTATION_REGISTRY[a]() for a in aug_names]

    # ------------------------------------------------------------------ #
    # Forward
    # ------------------------------------------------------------------ #

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        batch: Optional[Tensor] = None,
    ) -> dict[str, Tensor]:
        """Compute contrastive loss between two augmented views."""

        x1, ei1 = self._augment(x, edge_index, view=0)
        x2, ei2 = self._augment(x, edge_index, view=1)

        h1 = self._encode_and_pool(x1, ei1, batch)
        h2 = self._encode_and_pool(x2, ei2, batch)

        z1 = self.projector(h1)
        z2 = self.projector(h2)

        loss = self._info_nce_loss(z1, z2)

        return {"loss": loss, "z1": z1, "z2": z2}

    # ------------------------------------------------------------------ #
    # Node-level contrastive
    # ------------------------------------------------------------------ #

    def forward_node_level(
        self,
        x: Tensor,
        edge_index: Tensor,
    ) -> dict[str, Tensor]:
        """Node-level contrastive loss (no graph pooling)."""
        x1, ei1 = self._augment(x, edge_index, view=0)
        x2, ei2 = self._augment(x, edge_index, view=1)

        # Ensure matching node counts
        min_n = min(x1.size(0), x2.size(0))
        h1 = self.encoder(x1[:min_n], ei1)[:min_n]
        h2 = self.encoder(x2[:min_n], ei2)[:min_n]

        z1 = self.projector(h1)
        z2 = self.projector(h2)

        loss = self._info_nce_loss(z1, z2)
        return {"loss": loss, "z1": z1, "z2": z2}

    # ------------------------------------------------------------------ #
    # Augmentation
    # ------------------------------------------------------------------ #

    def _augment(self, x: Tensor, edge_index: Tensor, view: int) -> tuple[Tensor, Tensor]:
        """Apply an augmentation for the given view."""
        idx = view % len(self.augmentations)
        return self.augmentations[idx](x, edge_index)

    # ------------------------------------------------------------------ #
    # Encode + pool
    # ------------------------------------------------------------------ #

    def _encode_and_pool(
        self, x: Tensor, edge_index: Tensor, batch: Optional[Tensor],
    ) -> Tensor:
        """Encode and mean-pool to graph-level."""
        h = self.encoder(x, edge_index)
        if batch is not None:
            from torch_geometric.nn import global_mean_pool
            return global_mean_pool(h, batch)
        return h.mean(dim=0, keepdim=True)

    # ------------------------------------------------------------------ #
    # InfoNCE
    # ------------------------------------------------------------------ #

    def _info_nce_loss(self, z1: Tensor, z2: Tensor) -> Tensor:
        """Symmetric InfoNCE (NT-Xent) loss."""
        z1 = F.normalize(z1, dim=-1)
        z2 = F.normalize(z2, dim=-1)

        batch_size = z1.size(0)
        if batch_size <= 1:
            return F.mse_loss(z1, z2)

        representations = torch.cat([z1, z2], dim=0)  # [2B, D]
        similarity = torch.mm(representations, representations.t()) / self.temperature

        # Mask out self-similarity
        mask = torch.eye(2 * batch_size, device=z1.device).bool()
        similarity.masked_fill_(mask, float("-inf"))

        # Positive pairs: (i, i+B) and (i+B, i)
        labels = torch.cat([
            torch.arange(batch_size, 2 * batch_size, device=z1.device),
            torch.arange(batch_size, device=z1.device),
        ])
        loss = F.cross_entropy(similarity, labels)
        return loss

    # ------------------------------------------------------------------ #
    # Evaluation
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def evaluate_alignment(self, x: Tensor, edge_index: Tensor) -> float:
        """Mean cosine similarity between augmented views (alignment)."""
        self.eval()
        x1, ei1 = self._augment(x, edge_index, view=0)
        x2, ei2 = self._augment(x, edge_index, view=1)
        min_n = min(x1.size(0), x2.size(0))
        h1 = F.normalize(self.encoder(x1[:min_n], ei1)[:min_n], dim=-1)
        h2 = F.normalize(self.encoder(x2[:min_n], ei2)[:min_n], dim=-1)
        return float((h1 * h2).sum(dim=-1).mean().item())
