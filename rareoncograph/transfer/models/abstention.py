"""
AbstentionModule — learned abstention with coverage guarantees.

The model outputs "I don't know" when uncertainty exceeds a threshold,
providing selective prediction and risk-aware decision making suitable
for clinical relevance.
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
class AbstentionResult:
    """Result of an abstention decision."""
    should_abstain: bool
    abstention_score: float        # higher → more likely to abstain
    confidence: float
    uncertainty: float
    reason: str = ""
    risk_level: str = "unknown"    # low, moderate, high, critical
    coverage: float = 0.0          # fraction of samples not abstained


# ---------------------------------------------------------------------------
# Risk assessment
# ---------------------------------------------------------------------------

def _risk_level(confidence: float, uncertainty: float) -> str:
    if confidence >= 0.8 and uncertainty < 0.2:
        return "low"
    if confidence >= 0.5:
        return "moderate"
    if uncertainty < 0.7:
        return "high"
    return "critical"


# ---------------------------------------------------------------------------
# Selective prediction head
# ---------------------------------------------------------------------------

class SelectiveHead(nn.Module):
    """Parameterised abstention head.

    Learns a scalar selection function ``g(x) ∈ [0, 1]`` where
    ``g(x) → 0`` means "abstain" and ``g(x) → 1`` means "predict".
    """

    def __init__(self, in_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Return selection score [B, 1]."""
        return self.net(x)


# ---------------------------------------------------------------------------
# Coverage-constrained loss
# ---------------------------------------------------------------------------

class SelectiveLoss(nn.Module):
    """Loss for selective prediction with target coverage.

    ``L = (1/n) Σ g(x) * ℓ(f(x), y) + λ * max(0, target_coverage − (1/n)Σg(x))``

    where *g* is the selection function, *f* is the predictor, and λ
    penalises under-coverage.
    """

    def __init__(self, target_coverage: float = 0.8, coverage_lambda: float = 32.0) -> None:
        super().__init__()
        self.target_coverage = target_coverage
        self.coverage_lambda = coverage_lambda

    def forward(
        self,
        pred_logits: Tensor,
        targets: Tensor,
        selection_scores: Tensor,
    ) -> dict[str, Tensor]:
        """Compute selective loss.

        Parameters
        ----------
        pred_logits : Tensor [B, C]
        targets : Tensor [B]
        selection_scores : Tensor [B, 1]
        """
        base_loss = F.cross_entropy(pred_logits, targets, reduction="none")  # [B]
        g = selection_scores.squeeze(-1)  # [B]

        selective_risk = (g * base_loss).mean()
        coverage = g.mean()
        coverage_penalty = F.relu(self.target_coverage - coverage)

        total = selective_risk + self.coverage_lambda * coverage_penalty
        return {
            "loss": total,
            "selective_risk": selective_risk,
            "coverage": coverage,
            "coverage_penalty": coverage_penalty,
        }


# ---------------------------------------------------------------------------
# AbstentionModule
# ---------------------------------------------------------------------------

class AbstentionModule(nn.Module):
    """Learned abstention for clinical transfer predictions.

    Combines a selective prediction head with threshold-based rules and
    risk categorisation.

    Parameters
    ----------
    in_dim : int
        Input embedding dimension.
    threshold : float
        Selection score below which the model abstains.
    target_coverage : float
        Desired fraction of samples that should be predicted (not abstained).
    min_confidence : float
        Hard floor: always abstain if confidence < this value.
    max_uncertainty : float
        Hard ceiling: always abstain if uncertainty > this value.
    """

    def __init__(
        self,
        in_dim: int = 128,
        threshold: float = 0.50,
        target_coverage: float = 0.80,
        min_confidence: float = 0.15,
        max_uncertainty: float = 0.90,
    ) -> None:
        super().__init__()
        self.threshold = threshold
        self.target_coverage = target_coverage
        self.min_confidence = min_confidence
        self.max_uncertainty = max_uncertainty

        self.selective_head = SelectiveHead(in_dim)
        self.loss_fn = SelectiveLoss(target_coverage)

    # ------------------------------------------------------------------ #
    # Forward
    # ------------------------------------------------------------------ #

    def forward(self, x: Tensor) -> Tensor:
        """Return selection scores [B, 1]."""
        return self.selective_head(x)

    # ------------------------------------------------------------------ #
    # Decision
    # ------------------------------------------------------------------ #

    def decide(
        self,
        embedding: Tensor,
        confidence: float,
        uncertainty: float,
    ) -> AbstentionResult:
        """Make an abstention decision for a single example."""

        # Hard rules first
        if confidence < self.min_confidence:
            return AbstentionResult(
                should_abstain=True,
                abstention_score=1.0,
                confidence=confidence,
                uncertainty=uncertainty,
                reason=f"Confidence {confidence:.3f} below minimum {self.min_confidence}",
                risk_level="critical",
            )
        if uncertainty > self.max_uncertainty:
            return AbstentionResult(
                should_abstain=True,
                abstention_score=1.0,
                confidence=confidence,
                uncertainty=uncertainty,
                reason=f"Uncertainty {uncertainty:.3f} above maximum {self.max_uncertainty}",
                risk_level="critical",
            )

        # Learned selection
        with torch.no_grad():
            if embedding.dim() == 1:
                embedding = embedding.unsqueeze(0)
            selection = self.selective_head(embedding).item()

        should_abstain = selection < self.threshold
        risk = _risk_level(confidence, uncertainty)

        reason = ""
        if should_abstain:
            reason = (
                f"Selection score {selection:.3f} below threshold {self.threshold:.3f}. "
                f"Risk level: {risk}."
            )

        return AbstentionResult(
            should_abstain=should_abstain,
            abstention_score=1.0 - selection,
            confidence=confidence,
            uncertainty=uncertainty,
            reason=reason,
            risk_level=risk,
        )

    def decide_batch(
        self,
        embeddings: Tensor,
        confidences: Tensor,
        uncertainties: Tensor,
    ) -> list[AbstentionResult]:
        """Batch abstention decisions."""
        results: list[AbstentionResult] = []
        with torch.no_grad():
            selections = self.selective_head(embeddings).squeeze(-1)  # [B]

        for i in range(embeddings.size(0)):
            conf = float(confidences[i])
            unc = float(uncertainties[i])
            sel = float(selections[i])

            if conf < self.min_confidence:
                results.append(AbstentionResult(
                    should_abstain=True, abstention_score=1.0,
                    confidence=conf, uncertainty=unc,
                    reason="Below minimum confidence", risk_level="critical",
                ))
            elif unc > self.max_uncertainty:
                results.append(AbstentionResult(
                    should_abstain=True, abstention_score=1.0,
                    confidence=conf, uncertainty=unc,
                    reason="Above maximum uncertainty", risk_level="critical",
                ))
            else:
                abstain = sel < self.threshold
                results.append(AbstentionResult(
                    should_abstain=abstain,
                    abstention_score=1.0 - sel,
                    confidence=conf, uncertainty=unc,
                    risk_level=_risk_level(conf, unc),
                ))

        return results

    # ------------------------------------------------------------------ #
    # Coverage calibration
    # ------------------------------------------------------------------ #

    def calibrate_threshold(
        self,
        embeddings: Tensor,
        target_coverage: Optional[float] = None,
    ) -> float:
        """Adjust threshold to meet the target coverage on a calibration set."""
        tc = target_coverage or self.target_coverage
        with torch.no_grad():
            scores = self.selective_head(embeddings).squeeze(-1)
        sorted_scores = torch.sort(scores).values
        n = len(sorted_scores)
        idx = max(0, int((1 - tc) * n) - 1)
        new_threshold = float(sorted_scores[idx])
        logger.info(
            "Calibrated threshold: %.4f → %.4f (target coverage %.2f)",
            self.threshold, new_threshold, tc,
        )
        self.threshold = new_threshold
        return new_threshold

    # ------------------------------------------------------------------ #
    # Loss
    # ------------------------------------------------------------------ #

    def compute_loss(
        self,
        pred_logits: Tensor,
        targets: Tensor,
        embeddings: Tensor,
    ) -> dict[str, Tensor]:
        selection_scores = self.selective_head(embeddings)
        return self.loss_fn(pred_logits, targets, selection_scores)
