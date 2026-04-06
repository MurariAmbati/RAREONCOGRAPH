"""
PrototypeNetwork — few-shot learning via prototypical networks.

Computes class prototypes from a support set (common cancers), classifies
a query (rare cancer) by distance to prototypes.  Supports episodic
training with configurable distance metrics.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Distance functions
# ---------------------------------------------------------------------------

def euclidean_distance(a: Tensor, b: Tensor) -> Tensor:
    """Pairwise Euclidean distance [Q, D] × [K, D] → [Q, K]."""
    return torch.cdist(a, b, p=2.0)


def cosine_distance(a: Tensor, b: Tensor) -> Tensor:
    """Pairwise cosine distance [Q, D] × [K, D] → [Q, K]."""
    a_norm = F.normalize(a, p=2, dim=-1)
    b_norm = F.normalize(b, p=2, dim=-1)
    return 1.0 - torch.mm(a_norm, b_norm.t())


def mahalanobis_distance(a: Tensor, b: Tensor, cov_inv: Tensor) -> Tensor:
    """Pairwise Mahalanobis distance with shared inverse covariance."""
    diff = a.unsqueeze(1) - b.unsqueeze(0)  # [Q, K, D]
    left = torch.matmul(diff, cov_inv)       # [Q, K, D]
    dist = (left * diff).sum(dim=-1)          # [Q, K]
    return dist.clamp(min=0).sqrt()


_DISTANCE_FN = {
    "euclidean": euclidean_distance,
    "cosine": cosine_distance,
}


# ---------------------------------------------------------------------------
# Prototype computation
# ---------------------------------------------------------------------------

class PrototypeComputer(nn.Module):
    """Compute class prototypes from support examples.

    Supports simple mean, attention-weighted mean, and ridge-regularised
    prototypes.
    """

    def __init__(self, embed_dim: int, method: str = "mean") -> None:
        super().__init__()
        self.method = method
        if method == "attention":
            self.attn = nn.Sequential(
                nn.Linear(embed_dim, embed_dim),
                nn.Tanh(),
                nn.Linear(embed_dim, 1),
            )

    def forward(self, support: Tensor, n_way: int, k_shot: int) -> Tensor:
        """Compute prototypes from support embeddings [N*K, D] → [N, D]."""
        support = support.view(n_way, k_shot, -1)  # [N, K, D]

        if self.method == "mean":
            return support.mean(dim=1)  # [N, D]

        if self.method == "attention":
            scores = self.attn(support).squeeze(-1)  # [N, K]
            weights = F.softmax(scores, dim=-1).unsqueeze(-1)  # [N, K, 1]
            return (support * weights).sum(dim=1)  # [N, D]

        # Fallback: mean
        return support.mean(dim=1)


# ---------------------------------------------------------------------------
# Prototypical network
# ---------------------------------------------------------------------------

class PrototypeNetwork(nn.Module):
    """Few-shot classification via prototypical networks.

    Parameters
    ----------
    encoder : nn.Module
        Backbone encoder that maps inputs to embeddings.
    embed_dim : int
        Embedding dimension produced by the encoder.
    distance : str
        ``"euclidean"`` | ``"cosine"``.
    temperature : float
        Temperature for softmax over distances.
    prototype_method : str
        ``"mean"`` | ``"attention"``.
    """

    def __init__(
        self,
        encoder: nn.Module,
        embed_dim: int = 128,
        distance: str = "euclidean",
        temperature: float = 1.0,
        prototype_method: str = "mean",
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.embed_dim = embed_dim
        self.distance_fn = _DISTANCE_FN.get(distance, euclidean_distance)
        self.temperature = temperature
        self.proto_computer = PrototypeComputer(embed_dim, method=prototype_method)
        self._cached_prototypes: Optional[Tensor] = None

    # ------------------------------------------------------------------ #
    # Forward
    # ------------------------------------------------------------------ #

    def forward(
        self,
        support_x: Tensor,
        support_edge_index: Tensor,
        query_x: Tensor,
        query_edge_index: Tensor,
        n_way: int,
        k_shot: int,
    ) -> dict[str, Tensor]:
        """Run a single episode.

        Returns dict with keys ``logits``, ``prototypes``, ``query_embeddings``.
        """
        support_emb = self.encoder(support_x, support_edge_index)  # [N*K, D]
        query_emb = self.encoder(query_x, query_edge_index)        # [Q, D]

        prototypes = self.proto_computer(support_emb, n_way, k_shot)  # [N, D]
        self._cached_prototypes = prototypes.detach()

        dists = self.distance_fn(query_emb, prototypes)  # [Q, N]
        logits = -dists / self.temperature                # [Q, N]

        return {
            "logits": logits,
            "prototypes": prototypes,
            "query_embeddings": query_emb,
            "distances": dists,
        }

    def classify(
        self,
        query_x: Tensor,
        query_edge_index: Tensor,
        prototypes: Optional[Tensor] = None,
    ) -> Tensor:
        """Classify query examples using cached or provided prototypes."""
        if prototypes is None:
            prototypes = self._cached_prototypes
        if prototypes is None:
            raise RuntimeError("No prototypes available; run forward first")

        query_emb = self.encoder(query_x, query_edge_index)
        dists = self.distance_fn(query_emb, prototypes)
        return (-dists / self.temperature).argmax(dim=-1)

    # ------------------------------------------------------------------ #
    # Episodic training
    # ------------------------------------------------------------------ #

    def episodic_loss(
        self,
        support_x: Tensor,
        support_edge_index: Tensor,
        query_x: Tensor,
        query_edge_index: Tensor,
        query_labels: Tensor,
        n_way: int,
        k_shot: int,
    ) -> dict[str, Tensor]:
        """Compute cross-entropy loss for one episode."""
        out = self.forward(
            support_x, support_edge_index,
            query_x, query_edge_index,
            n_way, k_shot,
        )
        loss = F.cross_entropy(out["logits"], query_labels)
        preds = out["logits"].argmax(dim=-1)
        accuracy = (preds == query_labels).float().mean()
        return {"loss": loss, "accuracy": accuracy, "logits": out["logits"]}

    # ------------------------------------------------------------------ #
    # Prototype management
    # ------------------------------------------------------------------ #

    def compute_prototypes(
        self,
        support_x: Tensor,
        support_edge_index: Tensor,
        n_way: int,
        k_shot: int,
    ) -> Tensor:
        """Compute and cache prototypes from a support set."""
        with torch.no_grad():
            emb = self.encoder(support_x, support_edge_index)
        prototypes = self.proto_computer(emb, n_way, k_shot)
        self._cached_prototypes = prototypes
        return prototypes

    def update_prototype(
        self,
        class_idx: int,
        new_examples: Tensor,
        edge_index: Tensor,
        momentum: float = 0.9,
    ) -> None:
        """Incrementally update a single prototype with new examples."""
        if self._cached_prototypes is None:
            raise RuntimeError("No cached prototypes to update")
        with torch.no_grad():
            new_emb = self.encoder(new_examples, edge_index)
        new_proto = new_emb.mean(dim=0)
        old_proto = self._cached_prototypes[class_idx]
        self._cached_prototypes[class_idx] = (
            momentum * old_proto + (1 - momentum) * new_proto
        )
