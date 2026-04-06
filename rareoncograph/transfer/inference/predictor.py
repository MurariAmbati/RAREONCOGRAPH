"""
Predictor — run inference on trained transfer models.

Takes a case, produces transfer predictions with uncertainty.
Supports batch and single-case modes plus model ensemble.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from rareoncograph.types import (
    CaseInput,
    DonorCandidate,
    TransferHypothesis,
)
from rareoncograph.constants import AnalogType, EvidenceTier

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class PredictorConfig:
    """Inference configuration."""
    device: str = "cpu"
    use_amp: bool = False
    mc_samples: int = 20           # Monte-Carlo dropout samples
    ensemble_models: int = 1       # 1 = single model
    confidence_threshold: float = 0.5
    batch_size: int = 64


@dataclass
class Prediction:
    """A single transfer prediction."""
    donor_id: str = ""
    disease_name: str = ""
    analog_type: AnalogType = AnalogType.NONE
    score: float = 0.0
    confidence: float = 0.0
    uncertainty: float = 0.0
    evidence_tier: EvidenceTier = EvidenceTier.INSUFFICIENT
    hypothesis: Optional[TransferHypothesis] = None
    embedding: Optional[Tensor] = None


@dataclass
class PredictionResult:
    """Collection of predictions for a case."""
    case_id: str = ""
    predictions: list[Prediction] = field(default_factory=list)
    raw_logits: Optional[Tensor] = None
    raw_embeddings: Optional[Tensor] = None
    ensemble_variance: float = 0.0


# ---------------------------------------------------------------------------
# Predictor
# ---------------------------------------------------------------------------

class Predictor:
    """Run inference on trained transfer models.

    Parameters
    ----------
    model : nn.Module
        Trained model (or list of models for ensemble).
    config : PredictorConfig
        Inference settings.
    """

    def __init__(
        self,
        model: nn.Module | Sequence[nn.Module],
        config: Optional[PredictorConfig] = None,
    ) -> None:
        self.config = config or PredictorConfig()
        self.device = torch.device(self.config.device)

        if isinstance(model, nn.Module):
            self.models = [model]
        else:
            self.models = list(model)

        for m in self.models:
            m.to(self.device)
            m.eval()

    # ------------------------------------------------------------------ #
    # Single-case prediction
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def predict(
        self,
        x: Tensor,
        edge_index: Tensor,
        donor_candidates: Optional[Sequence[DonorCandidate]] = None,
    ) -> PredictionResult:
        """Predict for a single case graph."""
        x = x.to(self.device)
        edge_index = edge_index.to(self.device)

        # Ensemble forward
        all_logits: list[Tensor] = []
        all_embs: list[Tensor] = []

        for model in self.models:
            logits, emb = self._forward_model(model, x, edge_index)
            all_logits.append(logits)
            if emb is not None:
                all_embs.append(emb)

        # Aggregate ensemble
        stacked_logits = torch.stack(all_logits, dim=0)   # (E, N, C)
        mean_logits = stacked_logits.mean(dim=0)           # (N, C)
        ensemble_var = stacked_logits.var(dim=0).mean().item() if len(all_logits) > 1 else 0.0

        probs = torch.softmax(mean_logits, dim=-1)
        mean_emb = torch.stack(all_embs).mean(dim=0) if all_embs else None

        # MC dropout uncertainty (first model)
        mc_uncertainty = self._mc_dropout_uncertainty(self.models[0], x, edge_index)

        # Build predictions
        predictions = self._build_predictions(probs, mc_uncertainty, donor_candidates)

        return PredictionResult(
            predictions=predictions,
            raw_logits=mean_logits.cpu(),
            raw_embeddings=mean_emb.cpu() if mean_emb is not None else None,
            ensemble_variance=ensemble_var,
        )

    # ------------------------------------------------------------------ #
    # Batch prediction
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def predict_batch(
        self,
        batch_x: list[Tensor],
        batch_edge_index: list[Tensor],
        batch_donors: Optional[list[Sequence[DonorCandidate]]] = None,
    ) -> list[PredictionResult]:
        """Predict for multiple case graphs."""
        results: list[PredictionResult] = []
        for i in range(0, len(batch_x), self.config.batch_size):
            end = min(i + self.config.batch_size, len(batch_x))
            for j in range(i, end):
                donors = batch_donors[j] if batch_donors else None
                result = self.predict(batch_x[j], batch_edge_index[j], donors)
                result.case_id = f"case_{j}"
                results.append(result)
        return results

    # ------------------------------------------------------------------ #
    # Forward helpers
    # ------------------------------------------------------------------ #

    def _forward_model(
        self, model: nn.Module, x: Tensor, edge_index: Tensor,
    ) -> tuple[Tensor, Optional[Tensor]]:
        """Run forward pass, returning logits and optional embeddings."""
        with torch.amp.autocast("cuda", enabled=self.config.use_amp and self.device.type == "cuda"):
            out = model(x, edge_index)

        if isinstance(out, tuple):
            logits, emb = out[0], out[1]
        else:
            logits = out
            emb = None

        return logits, emb

    def _mc_dropout_uncertainty(
        self, model: nn.Module, x: Tensor, edge_index: Tensor,
    ) -> Tensor:
        """Compute uncertainty via MC dropout."""
        model.train()  # enable dropout
        preds: list[Tensor] = []
        try:
            with torch.amp.autocast("cuda", enabled=self.config.use_amp and self.device.type == "cuda"):
                for _ in range(self.config.mc_samples):
                    logits, _ = self._forward_model(model, x, edge_index)
                    preds.append(torch.softmax(logits, dim=-1))
        finally:
            model.eval()

        stacked = torch.stack(preds, dim=0)        # (T, N, C)
        variance = stacked.var(dim=0).mean(dim=-1)  # (N,)
        return variance

    # ------------------------------------------------------------------ #
    # Build predictions
    # ------------------------------------------------------------------ #

    def _build_predictions(
        self,
        probs: Tensor,
        uncertainty: Tensor,
        donors: Optional[Sequence[DonorCandidate]],
    ) -> list[Prediction]:
        """Convert probability tensor to Prediction objects."""
        predictions: list[Prediction] = []
        confidence_vals = probs.max(dim=-1).values.cpu().numpy()
        pred_classes = probs.argmax(dim=-1).cpu().numpy()
        unc_vals = uncertainty.cpu().numpy()

        n = min(probs.size(0), len(donors)) if donors else probs.size(0)

        for i in range(n):
            pred = Prediction(
                score=float(confidence_vals[i]),
                confidence=float(confidence_vals[i]),
                uncertainty=float(unc_vals[i]) if i < len(unc_vals) else 0.0,
            )
            if donors and i < len(donors):
                d = donors[i]
                pred.donor_id = str(getattr(d, "disease_id", f"donor_{i}"))
                pred.disease_name = getattr(d, "disease_name", "")
                pred.analog_type = getattr(d, "analog_type", AnalogType.NONE)

            predictions.append(pred)

        # Sort by score descending
        predictions.sort(key=lambda p: p.score, reverse=True)
        return predictions

    # ------------------------------------------------------------------ #
    # Embedding extraction
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def extract_embeddings(
        self, x: Tensor, edge_index: Tensor,
    ) -> Tensor:
        """Extract node embeddings from the encoder."""
        x = x.to(self.device)
        edge_index = edge_index.to(self.device)

        embeddings: list[Tensor] = []
        for model in self.models:
            if hasattr(model, "encoder"):
                emb = model.encoder(x, edge_index)
            elif hasattr(model, "encode"):
                emb = model.encode(x, edge_index)
            else:
                _, emb = self._forward_model(model, x, edge_index)
                if emb is None:
                    emb = model(x, edge_index)
            embeddings.append(emb)

        return torch.stack(embeddings).mean(dim=0).cpu()
