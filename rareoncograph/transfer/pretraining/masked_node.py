"""
MaskedNodePrediction — self-supervised pretraining by masking node features.

Randomly masks a subset of gene/variant node features and reconstructs
them from graph context, learning meaningful node representations.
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
# Feature masker
# ---------------------------------------------------------------------------

class NodeMasker:
    """Applies random masking to node features.

    Supports three masking strategies:
    - **zero**: replace masked features with zeros.
    - **noise**: replace with Gaussian noise.
    - **learnable**: replace with a learnable mask token.
    """

    def __init__(
        self,
        mask_ratio: float = 0.15,
        strategy: str = "zero",
        feature_dim: Optional[int] = None,
    ) -> None:
        self.mask_ratio = mask_ratio
        self.strategy = strategy
        self._mask_token: Optional[nn.Parameter] = None
        if strategy == "learnable" and feature_dim is not None:
            self._mask_token = nn.Parameter(torch.randn(feature_dim) * 0.02)

    @property
    def mask_token(self) -> Optional[nn.Parameter]:
        return self._mask_token

    def apply(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Mask random nodes and return (masked_x, mask_indices).

        Parameters
        ----------
        x : Tensor [N, D]
            Original node features.

        Returns
        -------
        masked_x : Tensor [N, D]
        mask : Tensor [N]  — boolean mask (True = masked).
        """
        n = x.size(0)
        n_mask = max(1, int(n * self.mask_ratio))
        perm = torch.randperm(n, device=x.device)
        mask_idx = perm[:n_mask]

        mask = torch.zeros(n, dtype=torch.bool, device=x.device)
        mask[mask_idx] = True

        masked_x = x.clone()
        if self.strategy == "zero":
            masked_x[mask] = 0.0
        elif self.strategy == "noise":
            masked_x[mask] = torch.randn_like(masked_x[mask])
        elif self.strategy == "learnable" and self._mask_token is not None:
            masked_x[mask] = self._mask_token.to(x.device)

        return masked_x, mask


# ---------------------------------------------------------------------------
# Reconstruction head
# ---------------------------------------------------------------------------

class ReconstructionHead(nn.Module):
    """MLP head that predicts original features from encoder output."""

    def __init__(self, embed_dim: int, feature_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, feature_dim),
        )

    def forward(self, h: Tensor) -> Tensor:
        return self.net(h)


# ---------------------------------------------------------------------------
# MaskedNodePrediction module
# ---------------------------------------------------------------------------

class MaskedNodePrediction(nn.Module):
    """Self-supervised pretraining via masked node feature prediction.

    Architecture:
        1. Mask a random subset of nodes.
        2. Encode the corrupted graph with a GNN encoder.
        3. Predict the original features of masked nodes.
        4. MSE reconstruction loss on the masked positions.

    Parameters
    ----------
    encoder : nn.Module
        GNN encoder (e.g., ``GraphEncoder``).
    feature_dim : int
        Original node feature dimension.
    embed_dim : int
        Encoder output dimension.
    mask_ratio : float
        Fraction of nodes to mask per forward pass.
    mask_strategy : str
        ``"zero"`` | ``"noise"`` | ``"learnable"``.
    loss_fn : str
        ``"mse"`` | ``"cosine"`` | ``"smooth_l1"``.
    """

    def __init__(
        self,
        encoder: nn.Module,
        feature_dim: int = 128,
        embed_dim: int = 128,
        mask_ratio: float = 0.15,
        mask_strategy: str = "zero",
        loss_fn: str = "mse",
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.masker = NodeMasker(mask_ratio, mask_strategy, feature_dim)
        self.recon_head = ReconstructionHead(embed_dim, feature_dim, hidden_dim)
        self.loss_fn_name = loss_fn

        # Expose mask token as parameter if learnable
        if self.masker.mask_token is not None:
            self.mask_token = self.masker.mask_token

    def forward(
        self, x: Tensor, edge_index: Tensor, batch: Optional[Tensor] = None,
    ) -> dict[str, Tensor]:
        """Forward pass: mask → encode → reconstruct → loss.

        Returns dict with ``loss``, ``recon`` (predictions), ``mask``.
        """
        masked_x, mask = self.masker.apply(x)
        h = self.encoder(masked_x, edge_index)
        recon = self.recon_head(h)

        loss = self._compute_loss(recon[mask], x[mask])

        return {"loss": loss, "recon": recon, "mask": mask}

    def _compute_loss(self, pred: Tensor, target: Tensor) -> Tensor:
        if pred.numel() == 0:
            return torch.tensor(0.0, device=pred.device, requires_grad=True)

        if self.loss_fn_name == "mse":
            return F.mse_loss(pred, target)
        if self.loss_fn_name == "smooth_l1":
            return F.smooth_l1_loss(pred, target)
        if self.loss_fn_name == "cosine":
            return 1.0 - F.cosine_similarity(pred, target, dim=-1).mean()
        return F.mse_loss(pred, target)

    # ------------------------------------------------------------------ #
    # Type-specific masking
    # ------------------------------------------------------------------ #

    def forward_typed(
        self,
        x: Tensor,
        edge_index: Tensor,
        node_types: Tensor,
        target_types: Optional[set[int]] = None,
    ) -> dict[str, Tensor]:
        """Mask only specific node types (e.g., gene, variant).

        Parameters
        ----------
        node_types : Tensor [N]
            Integer type id per node.
        target_types : set[int]
            Types eligible for masking.  If None, all types are masked.
        """
        if target_types is None:
            return self.forward(x, edge_index)

        type_mask = torch.zeros(x.size(0), dtype=torch.bool, device=x.device)
        for t in target_types:
            type_mask |= (node_types == t)

        eligible_idx = type_mask.nonzero(as_tuple=False).squeeze(-1)
        if eligible_idx.numel() == 0:
            return {
                "loss": torch.tensor(0.0, device=x.device, requires_grad=True),
                "recon": x,
                "mask": torch.zeros(x.size(0), dtype=torch.bool, device=x.device),
            }

        n_mask = max(1, int(eligible_idx.numel() * self.masker.mask_ratio))
        perm = torch.randperm(eligible_idx.numel(), device=x.device)
        mask_idx = eligible_idx[perm[:n_mask]]

        mask = torch.zeros(x.size(0), dtype=torch.bool, device=x.device)
        mask[mask_idx] = True

        masked_x = x.clone()
        masked_x[mask] = 0.0

        h = self.encoder(masked_x, edge_index)
        recon = self.recon_head(h)
        loss = self._compute_loss(recon[mask], x[mask])

        return {"loss": loss, "recon": recon, "mask": mask}

    # ------------------------------------------------------------------ #
    # Evaluation helper
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def evaluate(
        self, x: Tensor, edge_index: Tensor, n_runs: int = 5,
    ) -> dict[str, float]:
        """Average reconstruction error over multiple random masks."""
        self.eval()
        losses: list[float] = []
        for _ in range(n_runs):
            out = self.forward(x, edge_index)
            losses.append(out["loss"].item())
        return {
            "mean_loss": float(sum(losses) / len(losses)),
            "min_loss": min(losses),
            "max_loss": max(losses),
        }
