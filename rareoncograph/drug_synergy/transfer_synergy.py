"""
Transfer synergy knowledge from common cancers to rare cancers.

Uses cell-line synergy data from DepMap, DrugComb, and NCI-ALMANAC to
build a base synergy model, then applies domain adaptation to bridge the
cell-line → patient gap and transfer predictions to rare cancer contexts
where experimental combination data is scarce.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from rareoncograph.constants import NodeType
from rareoncograph.exceptions import (
    ModelError,
    ModelNotTrainedError,
    RareOncoGraphError,
)
from rareoncograph.types import ConfidenceScore, GeneSymbol

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class CellLineSynergyRecord:
    """One experimentally measured synergy observation."""
    cell_line_id: str
    cancer_type: str
    drug1_id: str
    drug2_id: str
    synergy_score: float
    method: str = "bliss"
    source: str = "drugcomb"
    cell_line_features: np.ndarray | None = None


@dataclass
class CellLineFeatures:
    """Molecular feature vector for a cell line."""
    cell_line_id: str
    cancer_type: str
    expression: np.ndarray | None = None
    mutation_vector: np.ndarray | None = None
    cnv_vector: np.ndarray | None = None
    dependency_vector: np.ndarray | None = None

    def to_vector(self) -> np.ndarray:
        """Concatenate available features into a single vector."""
        parts: list[np.ndarray] = []
        for arr in [self.expression, self.mutation_vector, self.cnv_vector, self.dependency_vector]:
            if arr is not None:
                parts.append(arr.ravel())
        if not parts:
            return np.zeros(128)
        return np.concatenate(parts)


@dataclass
class RareCancerProfile:
    """Molecular profile of a rare cancer case or cohort."""
    cancer_type: str
    expression: np.ndarray | None = None
    mutations: list[GeneSymbol] = field(default_factory=list)
    mutation_vector: np.ndarray | None = None
    cnv_vector: np.ndarray | None = None
    active_pathways: list[str] = field(default_factory=list)
    tmb: float = 0.0


@dataclass
class TransferPrediction:
    """Prediction with provenance about the transfer path."""
    drug1_id: str
    drug2_id: str
    predicted_synergy: float
    confidence: ConfidenceScore
    source_cancer_types: list[str] = field(default_factory=list)
    domain_shift: float = 0.0
    adaptation_quality: float = 0.0


# ---------------------------------------------------------------------------
# Neural domain adaptation layers
# ---------------------------------------------------------------------------

class GradientReversalFunction(torch.autograd.Function):
    """Gradient reversal layer for adversarial domain adaptation."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.alpha = alpha
        return x.clone()

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -ctx.alpha * grad_output, None


class DomainAdaptationNetwork(nn.Module):
    """Shared encoder with adversarial domain classifier.

    Architecture:
        Feature extractor (shared) → Synergy predictor head
                                    → Domain classifier (adversarial)
    """

    def __init__(self, input_dim: int = 512, hidden_dim: int = 256, dropout: float = 0.2):
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
        )
        self.synergy_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.domain_classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 2),  # cell_line vs patient
        )

    def forward(
        self,
        x: torch.Tensor,
        alpha: float = 1.0,
        predict_domain: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        features = self.feature_extractor(x)
        synergy_pred = self.synergy_head(features)
        domain_pred = None
        if predict_domain:
            reversed_features = GradientReversalFunction.apply(features, alpha)
            domain_pred = self.domain_classifier(reversed_features)
        return synergy_pred, domain_pred


# ---------------------------------------------------------------------------
# Transfer learner
# ---------------------------------------------------------------------------

class SynergyTransferLearner:
    """Transfer drug synergy knowledge from common cancers to rare cancers.

    Training pipeline:
        1. Pre-train on large cell-line synergy datasets (DepMap / DrugComb).
        2. Fine-tune with adversarial domain adaptation to reduce the
           cell-line → patient distribution shift.
        3. Apply to rare cancer profiles with confidence estimation.
    """

    def __init__(
        self,
        feature_dim: int = 512,
        hidden_dim: int = 256,
        device: str | None = None,
        lr: float = 5e-4,
        domain_weight: float = 0.3,
    ) -> None:
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.lr = lr
        self.domain_weight = domain_weight

        self._model: DomainAdaptationNetwork | None = None
        self._scaler = StandardScaler()
        self._pca: PCA | None = None
        self._is_trained = False
        self._source_cancer_types: list[str] = []
        self._source_centroids: dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------
    # Feature engineering
    # ------------------------------------------------------------------

    def _build_pair_features(
        self,
        drug1_features: np.ndarray,
        drug2_features: np.ndarray,
        context_features: np.ndarray,
    ) -> np.ndarray:
        """Build a combined feature vector for a drug pair + context."""
        combined = np.concatenate([drug1_features, drug2_features, context_features])
        if combined.shape[0] < self.feature_dim:
            combined = np.pad(combined, (0, self.feature_dim - combined.shape[0]))
        elif combined.shape[0] > self.feature_dim:
            if self._pca is None:
                self._pca = PCA(n_components=self.feature_dim)
                combined = self._pca.fit_transform(combined.reshape(1, -1)).ravel()
            else:
                combined = self._pca.transform(combined.reshape(1, -1)).ravel()
        return combined

    def _prepare_training_data(
        self,
        synergy_data: Sequence[CellLineSynergyRecord],
        cell_line_features: dict[str, CellLineFeatures],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Convert raw synergy records into feature matrix + label vector."""
        X_rows: list[np.ndarray] = []
        y_vals: list[float] = []

        for rec in synergy_data:
            cl_feat = cell_line_features.get(rec.cell_line_id)
            if cl_feat is None:
                continue
            context_vec = cl_feat.to_vector()
            drug1_vec = np.zeros(64)
            drug2_vec = np.zeros(64)

            # Deterministic pseudo-features from drug ID hashes
            rng1 = np.random.default_rng(abs(hash(rec.drug1_id)) % (2**31))
            drug1_vec = rng1.standard_normal(64)
            rng2 = np.random.default_rng(abs(hash(rec.drug2_id)) % (2**31))
            drug2_vec = rng2.standard_normal(64)

            pair_vec = self._build_pair_features(drug1_vec, drug2_vec, context_vec)
            X_rows.append(pair_vec)
            y_vals.append(rec.synergy_score)

        X = np.stack(X_rows) if X_rows else np.empty((0, self.feature_dim))
        y = np.array(y_vals, dtype=np.float32)
        return X, y

    # ------------------------------------------------------------------
    # Train
    # ------------------------------------------------------------------

    def train_on_cell_lines(
        self,
        synergy_data: Sequence[CellLineSynergyRecord],
        cell_line_features: dict[str, CellLineFeatures],
        epochs: int = 80,
        batch_size: int = 64,
    ) -> dict[str, float]:
        """Pre-train synergy model on cell-line data."""
        X, y = self._prepare_training_data(synergy_data, cell_line_features)
        if X.shape[0] == 0:
            raise ModelError("No valid training samples could be built from the synergy data.")

        X_scaled = self._scaler.fit_transform(X)
        X_t = torch.tensor(X_scaled, dtype=torch.float32, device=self.device)
        y_t = torch.tensor(y, dtype=torch.float32, device=self.device).unsqueeze(1)

        self._model = DomainAdaptationNetwork(
            input_dim=self.feature_dim, hidden_dim=self.hidden_dim,
        ).to(self.device)

        optimizer = torch.optim.AdamW(self._model.parameters(), lr=self.lr, weight_decay=1e-5)
        loss_fn = nn.MSELoss()

        # Store source cancer types
        seen_types: set[str] = set()
        for rec in synergy_data:
            seen_types.add(rec.cancer_type)
        self._source_cancer_types = sorted(seen_types)

        # Store centroids per cancer type for similarity
        type_vectors: dict[str, list[np.ndarray]] = {}
        for rec in synergy_data:
            cl = cell_line_features.get(rec.cell_line_id)
            if cl:
                type_vectors.setdefault(rec.cancer_type, []).append(cl.to_vector())
        for ctype, vecs in type_vectors.items():
            self._source_centroids[ctype] = np.mean(vecs, axis=0)

        self._model.train()
        final_loss = float("inf")
        n_samples = X_t.shape[0]

        for epoch in range(epochs):
            perm = torch.randperm(n_samples, device=self.device)
            epoch_loss = 0.0
            n_batch = 0

            for start in range(0, n_samples, batch_size):
                idx = perm[start : start + batch_size]
                xb, yb = X_t[idx], y_t[idx]

                pred, _ = self._model(xb, predict_domain=False)
                loss = loss_fn(pred, yb)

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._model.parameters(), 1.0)
                optimizer.step()
                epoch_loss += loss.item()
                n_batch += 1

            final_loss = epoch_loss / max(n_batch, 1)
            if (epoch + 1) % 20 == 0:
                logger.info("Pre-train epoch %d/%d  loss=%.4f", epoch + 1, epochs, final_loss)

        self._is_trained = True
        logger.info("Cell-line pre-training complete. Loss=%.4f, N=%d", final_loss, n_samples)
        return {"final_loss": final_loss, "n_samples": float(n_samples)}

    # ------------------------------------------------------------------
    # Domain adaptation
    # ------------------------------------------------------------------

    def adapt_to_rare_cancer(
        self,
        rare_cancer_profile: RareCancerProfile,
        patient_features: Sequence[np.ndarray] | None = None,
        adaptation_epochs: int = 30,
    ) -> dict[str, float]:
        """Fine-tune the model with adversarial domain adaptation.

        Uses unlabelled patient features (if provided) together with the
        source cell-line distribution to reduce domain shift.
        """
        if not self._is_trained or self._model is None:
            raise ModelNotTrainedError("Must call train_on_cell_lines first.")

        # Build target domain features from the rare cancer profile
        target_vecs: list[np.ndarray] = []
        if patient_features is not None:
            for pf in patient_features:
                vec = pf.ravel()
                if vec.shape[0] < self.feature_dim:
                    vec = np.pad(vec, (0, self.feature_dim - vec.shape[0]))
                else:
                    vec = vec[: self.feature_dim]
                target_vecs.append(vec)

        if not target_vecs:
            # Generate pseudo-target from profile
            rng = np.random.default_rng(abs(hash(rare_cancer_profile.cancer_type)) % (2**31))
            for _ in range(50):
                base = rng.standard_normal(self.feature_dim).astype(np.float32)
                if rare_cancer_profile.expression is not None:
                    expr = rare_cancer_profile.expression.ravel()
                    base[: min(len(expr), self.feature_dim)] += expr[: self.feature_dim]
                target_vecs.append(base)

        target_arr = self._scaler.transform(np.stack(target_vecs))
        target_t = torch.tensor(target_arr, dtype=torch.float32, device=self.device)

        # Source domain samples from centroids
        source_vecs: list[np.ndarray] = []
        rng_src = np.random.default_rng(42)
        for centroid in self._source_centroids.values():
            for _ in range(10):
                noisy = centroid + rng_src.standard_normal(centroid.shape) * 0.1
                v = noisy[:self.feature_dim] if noisy.shape[0] >= self.feature_dim else np.pad(noisy, (0, self.feature_dim - noisy.shape[0]))
                source_vecs.append(v)

        if not source_vecs:
            logger.warning("No source centroids available for domain adaptation.")
            return {"adapted": 0.0}

        source_arr = self._scaler.transform(np.stack(source_vecs))
        source_t = torch.tensor(source_arr, dtype=torch.float32, device=self.device)

        optimizer = torch.optim.AdamW(self._model.parameters(), lr=self.lr * 0.1)
        domain_loss_fn = nn.CrossEntropyLoss()

        self._model.train()
        adaptation_loss = 0.0

        for epoch in range(adaptation_epochs):
            alpha = 2.0 / (1.0 + np.exp(-10.0 * epoch / adaptation_epochs)) - 1.0

            n = min(source_t.shape[0], target_t.shape[0])
            src_batch = source_t[:n]
            tgt_batch = target_t[:n]

            combined = torch.cat([src_batch, tgt_batch], dim=0)
            domain_labels = torch.cat([
                torch.zeros(n, dtype=torch.long, device=self.device),
                torch.ones(n, dtype=torch.long, device=self.device),
            ])

            _, domain_pred = self._model(combined, alpha=alpha, predict_domain=True)
            loss = domain_loss_fn(domain_pred, domain_labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            adaptation_loss = loss.item()

        logger.info(
            "Domain adaptation for %s complete. Final domain loss=%.4f",
            rare_cancer_profile.cancer_type, adaptation_loss,
        )
        return {"adaptation_loss": adaptation_loss, "alpha_final": float(alpha)}

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    @torch.no_grad()
    def predict_clinical_synergy(
        self,
        drug_pair: tuple[str, str],
        patient_features: np.ndarray,
    ) -> TransferPrediction:
        """Predict clinical synergy for a drug pair given patient features."""
        if not self._is_trained or self._model is None:
            raise ModelNotTrainedError("Model not trained.")

        drug1_id, drug2_id = drug_pair
        rng1 = np.random.default_rng(abs(hash(drug1_id)) % (2**31))
        rng2 = np.random.default_rng(abs(hash(drug2_id)) % (2**31))
        drug1_vec = rng1.standard_normal(64)
        drug2_vec = rng2.standard_normal(64)

        pair_vec = self._build_pair_features(drug1_vec, drug2_vec, patient_features.ravel())
        pair_scaled = self._scaler.transform(pair_vec.reshape(1, -1))
        pair_t = torch.tensor(pair_scaled, dtype=torch.float32, device=self.device)

        self._model.eval()
        pred, domain_logit = self._model(pair_t, alpha=1.0, predict_domain=True)
        synergy_score = pred.item()

        # Domain shift estimate
        domain_probs = F.softmax(domain_logit, dim=-1) if domain_logit is not None else None
        domain_shift = 0.0
        if domain_probs is not None:
            domain_shift = float(domain_probs[0, 1].item())

        conf = self.confidence_estimate(synergy_score, domain_shift)

        return TransferPrediction(
            drug1_id=drug1_id,
            drug2_id=drug2_id,
            predicted_synergy=synergy_score,
            confidence=conf,
            source_cancer_types=self._source_cancer_types,
            domain_shift=domain_shift,
            adaptation_quality=1.0 - domain_shift,
        )

    # ------------------------------------------------------------------
    # Confidence estimation
    # ------------------------------------------------------------------

    def confidence_estimate(
        self,
        prediction: float,
        domain_shift: float = 0.0,
    ) -> ConfidenceScore:
        """Estimate reliability of a synergy prediction.

        Factors:
            - Magnitude of predicted score (extreme predictions less reliable)
            - Domain shift (higher shift = lower confidence)
            - Training data coverage
        """
        # Penalise extreme predictions (calibration tends to be poor at tails)
        magnitude_penalty = 1.0 - min(abs(prediction) / 30.0, 0.4)

        # Domain shift penalty
        domain_penalty = 1.0 - min(domain_shift, 0.5)

        # Coverage bonus (more source types = more robust)
        coverage_bonus = min(len(self._source_cancer_types) * 0.02, 0.2)

        raw = magnitude_penalty * domain_penalty + coverage_bonus
        return float(np.clip(raw, 0.05, 0.95))
