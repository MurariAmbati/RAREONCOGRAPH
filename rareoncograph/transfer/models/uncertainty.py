"""
UncertaintyEstimator — epistemic uncertainty via MC Dropout, deep ensembles,
and evidential deep learning.

Produces calibrated confidence intervals on graph-based transfer predictions.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class UncertaintyResult:
    """Holds uncertainty quantification outputs."""
    mean: np.ndarray                          # [C] or [B, C]
    std: np.ndarray                           # [C] or [B, C]
    confidence_lower: np.ndarray              # [C]
    confidence_upper: np.ndarray              # [C]
    epistemic_uncertainty: float = 0.0
    aleatoric_uncertainty: float = 0.0
    total_uncertainty: float = 0.0
    method: str = ""
    n_samples: int = 0


# ---------------------------------------------------------------------------
# MC Dropout head
# ---------------------------------------------------------------------------

class MCDropoutHead(nn.Module):
    """Prediction head with MC Dropout for epistemic uncertainty."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int = 256,
        dropout: float = 0.2,
        n_hidden: int = 2,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout)]
        for _ in range(n_hidden - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout)]
        layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)
        self._dropout = dropout

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)

    def mc_forward(self, x: Tensor, n_samples: int = 30) -> Tensor:
        """Return [S, B, C] predictions with dropout enabled."""
        self.train()  # keep dropout active
        preds = torch.stack([self.net(x) for _ in range(n_samples)])
        return preds


# ---------------------------------------------------------------------------
# Evidential head (Dirichlet)
# ---------------------------------------------------------------------------

class EvidentialHead(nn.Module):
    """Evidential deep learning head for classification.

    Outputs Dirichlet concentration parameters (evidence) from which we
    derive predictive uncertainty and class probabilities.
    """

    def __init__(self, in_dim: int, num_classes: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_classes),
            nn.Softplus(),  # ensure positive evidence
        )

    def forward(self, x: Tensor) -> Tensor:
        """Return evidence α [B, C]."""
        return self.fc(x) + 1.0  # α ≥ 1

    def predict(self, x: Tensor) -> dict[str, Tensor]:
        alpha = self.forward(x)
        S = alpha.sum(dim=-1, keepdim=True)
        probs = alpha / S
        epistemic = alpha.size(-1) / S.squeeze(-1)
        return {"probs": probs, "alpha": alpha, "epistemic": epistemic}

    @staticmethod
    def evidential_loss(
        alpha: Tensor, targets: Tensor, kl_weight: float = 0.1,
    ) -> Tensor:
        """Type-II maximum-likelihood loss + KL divergence regulariser."""
        S = alpha.sum(dim=-1, keepdim=True)
        one_hot = F.one_hot(targets, num_classes=alpha.size(-1)).float()

        # Expected cross-entropy under Dirichlet
        loss_ce = (one_hot * (torch.digamma(S) - torch.digamma(alpha))).sum(dim=-1)

        # KL regularisation (uniform prior)
        alpha_tilde = one_hot + (1 - one_hot) * alpha
        S_tilde = alpha_tilde.sum(dim=-1, keepdim=True)
        K = alpha.size(-1)
        kl = (
            torch.lgamma(S_tilde.squeeze(-1))
            - torch.lgamma(torch.tensor(float(K)))
            - torch.lgamma(alpha_tilde).sum(dim=-1)
            + ((alpha_tilde - 1) * (torch.digamma(alpha_tilde) - torch.digamma(S_tilde))).sum(dim=-1)
        )
        return (loss_ce + kl_weight * kl).mean()


# ---------------------------------------------------------------------------
# UncertaintyEstimator
# ---------------------------------------------------------------------------

class UncertaintyEstimator(nn.Module):
    """Estimates epistemic uncertainty for transfer predictions.

    Supports three modes:

    1. **mc_dropout** — run *T* stochastic forward passes.
    2. **ensemble** — aggregate predictions from *M* models.
    3. **evidential** — use Dirichlet-based evidential head.

    The estimator wraps one or more prediction heads and provides a
    unified interface for uncertainty quantification.
    """

    def __init__(
        self,
        in_dim: int = 128,
        out_dim: int = 2,
        hidden_dim: int = 256,
        method: str = "mc_dropout",
        mc_samples: int = 30,
        ensemble_size: int = 5,
        dropout: float = 0.2,
        confidence_level: float = 0.95,
    ) -> None:
        super().__init__()
        self.method = method
        self.mc_samples = mc_samples
        self.confidence_level = confidence_level

        if method == "mc_dropout":
            self.head = MCDropoutHead(in_dim, out_dim, hidden_dim, dropout)
        elif method == "ensemble":
            self.heads = nn.ModuleList([
                MCDropoutHead(in_dim, out_dim, hidden_dim, dropout=0.0)
                for _ in range(ensemble_size)
            ])
        elif method == "evidential":
            self.head = EvidentialHead(in_dim, out_dim, hidden_dim)
        else:
            raise ValueError(f"Unknown uncertainty method: {method}")

    def forward(self, x: Tensor) -> Tensor:
        """Standard forward (point estimate)."""
        if self.method == "ensemble":
            preds = torch.stack([h(x) for h in self.heads])
            return preds.mean(dim=0)
        return self.head(x)

    def estimate(
        self, x: Tensor, n_samples: Optional[int] = None,
    ) -> UncertaintyResult:
        """Run uncertainty estimation and return structured result."""
        if self.method == "mc_dropout":
            return self._mc_dropout_estimate(x, n_samples or self.mc_samples)
        if self.method == "ensemble":
            return self._ensemble_estimate(x)
        return self._evidential_estimate(x)

    # ------------------------------------------------------------------ #
    # MC Dropout
    # ------------------------------------------------------------------ #

    def _mc_dropout_estimate(self, x: Tensor, n_samples: int) -> UncertaintyResult:
        preds = self.head.mc_forward(x, n_samples)  # [S, B, C]
        probs = F.softmax(preds, dim=-1)

        mean = probs.mean(dim=0).detach().cpu().numpy()       # [B, C]
        std = probs.std(dim=0).detach().cpu().numpy()          # [B, C]

        z = self._z_score()
        lower = np.clip(mean - z * std, 0, 1)
        upper = np.clip(mean + z * std, 0, 1)

        epistemic = float(std.mean())
        return UncertaintyResult(
            mean=mean, std=std,
            confidence_lower=lower, confidence_upper=upper,
            epistemic_uncertainty=epistemic,
            total_uncertainty=epistemic,
            method="mc_dropout", n_samples=n_samples,
        )

    # ------------------------------------------------------------------ #
    # Deep Ensemble
    # ------------------------------------------------------------------ #

    def _ensemble_estimate(self, x: Tensor) -> UncertaintyResult:
        with torch.no_grad():
            all_preds = torch.stack([h(x) for h in self.heads])  # [M, B, C]
        probs = F.softmax(all_preds, dim=-1)

        mean = probs.mean(dim=0).cpu().numpy()
        std = probs.std(dim=0).cpu().numpy()

        z = self._z_score()
        lower = np.clip(mean - z * std, 0, 1)
        upper = np.clip(mean + z * std, 0, 1)

        epistemic = float(std.mean())
        return UncertaintyResult(
            mean=mean, std=std,
            confidence_lower=lower, confidence_upper=upper,
            epistemic_uncertainty=epistemic,
            total_uncertainty=epistemic,
            method="ensemble", n_samples=len(self.heads),
        )

    # ------------------------------------------------------------------ #
    # Evidential
    # ------------------------------------------------------------------ #

    def _evidential_estimate(self, x: Tensor) -> UncertaintyResult:
        out = self.head.predict(x)
        probs = out["probs"].detach().cpu().numpy()
        alpha = out["alpha"].detach().cpu().numpy()
        S = alpha.sum(axis=-1, keepdims=True)
        K = alpha.shape[-1]

        mean = probs
        var = probs * (1 - probs) / (S + 1)
        std = np.sqrt(var)

        epistemic = float((K / S.squeeze(-1)).mean())
        aleatoric = float(std.mean())

        z = self._z_score()
        lower = np.clip(mean - z * std, 0, 1)
        upper = np.clip(mean + z * std, 0, 1)

        return UncertaintyResult(
            mean=mean, std=std,
            confidence_lower=lower, confidence_upper=upper,
            epistemic_uncertainty=epistemic,
            aleatoric_uncertainty=aleatoric,
            total_uncertainty=epistemic + aleatoric,
            method="evidential", n_samples=1,
        )

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    def _z_score(self) -> float:
        """Z-score for the configured confidence level."""
        from scipy.stats import norm  # deferred import
        return float(norm.ppf((1 + self.confidence_level) / 2))
