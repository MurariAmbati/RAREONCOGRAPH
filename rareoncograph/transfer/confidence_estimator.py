"""
ConfidenceEstimator — estimate confidence in transfer hypotheses.

Uses multiple signals: evidence tier, sample size, molecular similarity
strength, pathway conservation, literature support count, and clinical
trial existence to produce calibrated confidence scores.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
import torch

from rareoncograph.constants import AnalogType, EvidenceTier
from rareoncograph.types import (
    ConfidenceScore,
    DonorCandidate,
    TransferHypothesis,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Signal extractors
# ---------------------------------------------------------------------------

@dataclass
class ConfidenceSignals:
    """Raw signals used to estimate confidence for one hypothesis."""

    evidence_tier_score: float = 0.0
    evidence_count: int = 0
    sample_size_score: float = 0.0
    mol_similarity: float = 0.0
    pathway_conservation: float = 0.0
    literature_count: int = 0
    trial_exists: bool = False
    analog_strength: float = 0.0
    donor_count: int = 0
    embedding_distance: Optional[float] = None


@dataclass
class CalibrationParams:
    """Platt-scaling calibration parameters (logistic)."""

    a: float = 1.0
    b: float = 0.0

    def calibrate(self, raw: float) -> float:
        logit = self.a * raw + self.b
        return 1.0 / (1.0 + math.exp(-logit))


# ---------------------------------------------------------------------------
# Signal weights (learnable or manual)
# ---------------------------------------------------------------------------

@dataclass
class SignalWeights:
    """Weights for combining confidence signals."""

    evidence_tier: float = 0.20
    evidence_count: float = 0.10
    sample_size: float = 0.10
    mol_similarity: float = 0.15
    pathway_conservation: float = 0.10
    literature_count: float = 0.10
    trial_exists: float = 0.10
    analog_strength: float = 0.10
    embedding_distance: float = 0.05

    def as_array(self) -> np.ndarray:
        return np.array([
            self.evidence_tier, self.evidence_count, self.sample_size,
            self.mol_similarity, self.pathway_conservation,
            self.literature_count, self.trial_exists, self.analog_strength,
            self.embedding_distance,
        ], dtype=np.float64)


# ---------------------------------------------------------------------------
# Estimator
# ---------------------------------------------------------------------------

class ConfidenceEstimator:
    """Multi-signal confidence estimation for transfer hypotheses.

    The estimator extracts nine distinct signals from each hypothesis and
    its supporting donors / embeddings, combines them via weighted sum,
    and optionally applies Platt-scaling calibration.
    """

    TIER_SCORES: dict[EvidenceTier, float] = {
        EvidenceTier.CURATED_DIRECT: 1.00,
        EvidenceTier.CURATED_TRANSFERRED: 0.85,
        EvidenceTier.LITERATURE_DIRECT: 0.70,
        EvidenceTier.LITERATURE_DONOR: 0.55,
        EvidenceTier.MECHANISTIC: 0.40,
        EvidenceTier.PRECLINICAL_DIRECT: 0.30,
        EvidenceTier.PRECLINICAL_ANALOG: 0.20,
        EvidenceTier.COMPUTATIONAL: 0.10,
        EvidenceTier.INSUFFICIENT: 0.00,
    }

    ANALOG_SCORES: dict[AnalogType, float] = {
        AnalogType.DIRECT: 1.0,
        AnalogType.LINEAGE: 0.80,
        AnalogType.PATHWAY: 0.60,
        AnalogType.SITE: 0.40,
        AnalogType.PRECLINICAL: 0.30,
        AnalogType.WEAK: 0.15,
        AnalogType.NONE: 0.00,
    }

    def __init__(
        self,
        weights: Optional[SignalWeights] = None,
        calibration: Optional[CalibrationParams] = None,
        sample_size_max: int = 500,
        literature_count_max: int = 50,
    ) -> None:
        self.weights = weights or SignalWeights()
        self.calibration = calibration or CalibrationParams()
        self.sample_size_max = sample_size_max
        self.literature_count_max = literature_count_max

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def score(
        self,
        hypotheses: list[TransferHypothesis],
        donors: list[DonorCandidate],
        embeddings: Optional[dict[str, torch.Tensor]] = None,
    ) -> list[TransferHypothesis]:
        """Score a list of hypotheses in-place and return them."""

        donor_map = self._build_donor_map(donors)

        for hyp in hypotheses:
            signals = self._extract_signals(hyp, donor_map, embeddings)
            raw = self._combine_signals(signals)
            calibrated = self.calibration.calibrate(raw)
            hyp.confidence = float(np.clip(calibrated, 0.0, 1.0))
            hyp.uncertainty = 1.0 - hyp.confidence

        return hypotheses

    def score_single(
        self,
        hypothesis: TransferHypothesis,
        donors: list[DonorCandidate],
        embeddings: Optional[dict[str, torch.Tensor]] = None,
    ) -> ConfidenceScore:
        """Return the calibrated confidence for a single hypothesis."""
        donor_map = self._build_donor_map(donors)
        signals = self._extract_signals(hypothesis, donor_map, embeddings)
        raw = self._combine_signals(signals)
        return float(np.clip(self.calibration.calibrate(raw), 0.0, 1.0))

    def extract_signals(
        self,
        hypothesis: TransferHypothesis,
        donors: list[DonorCandidate],
        embeddings: Optional[dict[str, torch.Tensor]] = None,
    ) -> ConfidenceSignals:
        """Return raw signals without combining (for inspection)."""
        return self._extract_signals(hypothesis, self._build_donor_map(donors), embeddings)

    # ------------------------------------------------------------------ #
    # Calibration
    # ------------------------------------------------------------------ #

    def fit_calibration(
        self,
        raw_scores: np.ndarray,
        true_labels: np.ndarray,
        lr: float = 0.01,
        n_iter: int = 200,
    ) -> CalibrationParams:
        """Fit Platt-scaling parameters via gradient descent."""

        a, b = 1.0, 0.0
        for _ in range(n_iter):
            logits = a * raw_scores + b
            probs = 1.0 / (1.0 + np.exp(-logits))
            probs = np.clip(probs, 1e-7, 1.0 - 1e-7)
            grad_a = float(np.mean((probs - true_labels) * raw_scores))
            grad_b = float(np.mean(probs - true_labels))
            a -= lr * grad_a
            b -= lr * grad_b

        self.calibration = CalibrationParams(a=a, b=b)
        logger.info("Calibration fitted: a=%.4f  b=%.4f", a, b)
        return self.calibration

    # ------------------------------------------------------------------ #
    # Bulk scoring for evaluation
    # ------------------------------------------------------------------ #

    def score_batch(
        self,
        hypotheses: list[TransferHypothesis],
        donors: list[DonorCandidate],
    ) -> np.ndarray:
        """Return an array of raw (uncalibrated) scores for evaluation."""
        donor_map = self._build_donor_map(donors)
        scores: list[float] = []
        for hyp in hypotheses:
            signals = self._extract_signals(hyp, donor_map, None)
            scores.append(self._combine_signals(signals))
        return np.array(scores, dtype=np.float64)

    # ------------------------------------------------------------------ #
    # Internal extraction
    # ------------------------------------------------------------------ #

    @staticmethod
    def _build_donor_map(donors: list[DonorCandidate]) -> dict[str, DonorCandidate]:
        dm: dict[str, DonorCandidate] = {}
        for d in donors:
            dm[d.disease.primary_name.lower()] = d
        return dm

    def _extract_signals(
        self,
        hyp: TransferHypothesis,
        donor_map: dict[str, DonorCandidate],
        embeddings: Optional[dict[str, torch.Tensor]],
    ) -> ConfidenceSignals:
        # Evidence tier
        tier_score = self.TIER_SCORES.get(hyp.evidence_tier, 0.0)

        # Evidence count
        ev_count = len(hyp.supporting_evidence)

        # Sample size (aggregate from donors)
        sample_total = 0
        analog_scores: list[float] = []
        mol_sims: list[float] = []
        pw_cons: list[float] = []
        for dn in hyp.donor_diseases:
            donor = donor_map.get(dn.lower())
            if donor:
                analog_scores.append(self.ANALOG_SCORES.get(donor.analog_type, 0.0))
                mol_sims.append(donor.similarity_scores.get("molecular", 0.0))
                pw_cons.append(donor.similarity_scores.get("pathway", 0.0))

        sample_score = min(1.0, sample_total / self.sample_size_max)

        mol_similarity = float(np.mean(mol_sims)) if mol_sims else 0.0
        pathway_conservation = float(np.mean(pw_cons)) if pw_cons else 0.0
        analog_strength = float(np.mean(analog_scores)) if analog_scores else 0.0
        literature_count = len(hyp.supporting_papers)

        trial_exists = any(
            p.title and "trial" in p.title.lower() for p in hyp.supporting_papers
        )

        emb_dist: Optional[float] = None
        if embeddings is not None and "node_embeddings" in embeddings:
            emb = embeddings["node_embeddings"]
            if emb.dim() >= 2 and emb.size(0) >= 2:
                emb_dist = float(torch.cdist(
                    emb[:1].float(), emb[1:2].float(), p=2,
                ).item())
                emb_dist = 1.0 / (1.0 + emb_dist)

        return ConfidenceSignals(
            evidence_tier_score=tier_score,
            evidence_count=ev_count,
            sample_size_score=sample_score,
            mol_similarity=mol_similarity,
            pathway_conservation=pathway_conservation,
            literature_count=literature_count,
            trial_exists=trial_exists,
            analog_strength=analog_strength,
            donor_count=len(hyp.donor_diseases),
            embedding_distance=emb_dist,
        )

    def _combine_signals(self, sig: ConfidenceSignals) -> float:
        values = np.array([
            sig.evidence_tier_score,
            min(1.0, math.log1p(sig.evidence_count) / math.log1p(20)),
            sig.sample_size_score,
            sig.mol_similarity,
            sig.pathway_conservation,
            min(1.0, math.log1p(sig.literature_count) / math.log1p(self.literature_count_max)),
            1.0 if sig.trial_exists else 0.0,
            sig.analog_strength,
            sig.embedding_distance if sig.embedding_distance is not None else 0.0,
        ], dtype=np.float64)
        w = self.weights.as_array()
        return float(np.dot(w, values))
