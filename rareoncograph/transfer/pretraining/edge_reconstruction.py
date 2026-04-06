"""
EdgeReconstruction — pretraining by predicting masked edges.

Learns graph structure via link prediction with type-aware negative
sampling and contrastive edge classification.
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
# Edge masker
# ---------------------------------------------------------------------------

class EdgeMasker:
    """Randomly mask edges and generate negative samples."""

    def __init__(
        self,
        mask_ratio: float = 0.15,
        neg_ratio: float = 1.0,
    ) -> None:
        self.mask_ratio = mask_ratio
        self.neg_ratio = neg_ratio

    def apply(
        self,
        edge_index: Tensor,
        num_nodes: int,
        edge_types: Optional[Tensor] = None,
    ) -> dict[str, Tensor]:
        """Mask edges and sample negatives.

        Returns
        -------
        dict
            ``remaining_edges``, ``masked_pos_edges``, ``masked_pos_types``,
            ``neg_edges``, ``neg_types``.
        """
        num_edges = edge_index.size(1)
        n_mask = max(1, int(num_edges * self.mask_ratio))
        perm = torch.randperm(num_edges, device=edge_index.device)
        mask_idx = perm[:n_mask]
        keep_idx = perm[n_mask:]

        remaining = edge_index[:, keep_idx]
        masked_pos = edge_index[:, mask_idx]

        masked_types: Optional[Tensor] = None
        if edge_types is not None:
            masked_types = edge_types[mask_idx]

        # Negative sampling
        n_neg = max(1, int(n_mask * self.neg_ratio))
        neg_src = torch.randint(0, num_nodes, (n_neg,), device=edge_index.device)
        neg_dst = torch.randint(0, num_nodes, (n_neg,), device=edge_index.device)

        # Filter self-loops
        valid = neg_src != neg_dst
        neg_src = neg_src[valid]
        neg_dst = neg_dst[valid]
        neg_edges = torch.stack([neg_src, neg_dst], dim=0)

        neg_types: Optional[Tensor] = None
        if edge_types is not None:
            neg_types = torch.randint(
                0, int(edge_types.max().item()) + 1,
                (neg_edges.size(1),), device=edge_index.device,
            )

        return {
            "remaining_edges": remaining,
            "masked_pos_edges": masked_pos,
            "masked_pos_types": masked_types,
            "neg_edges": neg_edges,
            "neg_types": neg_types,
        }


# ---------------------------------------------------------------------------
# Edge decoder
# ---------------------------------------------------------------------------

class EdgeDecoder(nn.Module):
    """Predicts edge existence from node pair embeddings."""

    def __init__(self, embed_dim: int, hidden_dim: int = 128, num_edge_types: int = 1) -> None:
        super().__init__()
        self.bilinear = nn.Bilinear(embed_dim, embed_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Sequential(
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.type_aware = num_edge_types > 1
        if self.type_aware:
            self.type_embedding = nn.Embedding(num_edge_types, hidden_dim)

    def forward(
        self, h_src: Tensor, h_dst: Tensor, edge_type: Optional[Tensor] = None,
    ) -> Tensor:
        """Return logits for edge existence [E]."""
        combined = self.bilinear(h_src, h_dst)
        combined = self.norm(combined)

        if self.type_aware and edge_type is not None:
            type_emb = self.type_embedding(edge_type)
            combined = combined + type_emb

        return self.classifier(combined).squeeze(-1)


# ---------------------------------------------------------------------------
# EdgeReconstruction module
# ---------------------------------------------------------------------------

class EdgeReconstruction(nn.Module):
    """Self-supervised edge reconstruction pretraining.

    Architecture:
        1. Mask a fraction of edges from the graph.
        2. Encode the remaining graph with a GNN encoder.
        3. Predict existence of masked (positive) and sampled (negative) edges.
        4. Binary cross-entropy loss.

    Parameters
    ----------
    encoder : nn.Module
        GNN encoder.
    embed_dim : int
        Encoder output dimension.
    mask_ratio : float
        Fraction of edges to mask.
    neg_ratio : float
        Ratio of negative to positive samples.
    num_edge_types : int
        Number of relation types (for type-aware scoring).
    """

    def __init__(
        self,
        encoder: nn.Module,
        embed_dim: int = 128,
        mask_ratio: float = 0.15,
        neg_ratio: float = 1.0,
        num_edge_types: int = 1,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.masker = EdgeMasker(mask_ratio, neg_ratio)
        self.decoder = EdgeDecoder(embed_dim, hidden_dim, num_edge_types)

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_types: Optional[Tensor] = None,
    ) -> dict[str, Tensor]:
        """Forward: mask → encode → decode → loss."""
        num_nodes = x.size(0)
        mask_out = self.masker.apply(edge_index, num_nodes, edge_types)

        # Encode with remaining edges
        h = self.encoder(x, mask_out["remaining_edges"])

        # Score positive edges
        pos_edges = mask_out["masked_pos_edges"]
        pos_logits = self.decoder(
            h[pos_edges[0]], h[pos_edges[1]], mask_out["masked_pos_types"],
        )

        # Score negative edges
        neg_edges = mask_out["neg_edges"]
        neg_types = mask_out["neg_types"]
        neg_logits = self.decoder(
            h[neg_edges[0]], h[neg_edges[1]], neg_types,
        )

        # Loss
        pos_labels = torch.ones_like(pos_logits)
        neg_labels = torch.zeros_like(neg_logits)

        logits = torch.cat([pos_logits, neg_logits])
        labels = torch.cat([pos_labels, neg_labels])
        loss = F.binary_cross_entropy_with_logits(logits, labels)

        # Metrics
        with torch.no_grad():
            preds = (logits > 0).float()
            accuracy = (preds == labels).float().mean()

        return {
            "loss": loss,
            "accuracy": accuracy,
            "pos_logits": pos_logits,
            "neg_logits": neg_logits,
        }

    # ------------------------------------------------------------------ #
    # Type-stratified evaluation
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def evaluate_per_type(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_types: Tensor,
        n_types: int,
    ) -> dict[int, dict[str, float]]:
        """Evaluate reconstruction accuracy per edge type."""
        self.eval()
        results: dict[int, dict[str, float]] = {}
        h = self.encoder(x, edge_index)

        for t in range(n_types):
            type_mask = edge_types == t
            if type_mask.sum() == 0:
                continue
            typed_edges = edge_index[:, type_mask]
            typed_types = edge_types[type_mask]
            pos_logits = self.decoder(
                h[typed_edges[0]], h[typed_edges[1]], typed_types,
            )
            acc = (pos_logits > 0).float().mean().item()
            results[t] = {"accuracy": acc, "count": int(type_mask.sum().item())}

        return results

    # ------------------------------------------------------------------ #
    # Link prediction API
    # ------------------------------------------------------------------ #

    def predict_links(
        self,
        x: Tensor,
        edge_index: Tensor,
        candidate_edges: Tensor,
        candidate_types: Optional[Tensor] = None,
    ) -> Tensor:
        """Score candidate edges [2, E] → logits [E]."""
        with torch.no_grad():
            h = self.encoder(x, edge_index)
            logits = self.decoder(
                h[candidate_edges[0]], h[candidate_edges[1]], candidate_types,
            )
        return torch.sigmoid(logits)
