"""
RecommendationRanker — rank transfer hypotheses by clinical utility.

Considers evidence strength, uncertainty, actionability, clinical trial
availability, and patient eligibility.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np

from rareoncograph.types import TransferHypothesis
from rareoncograph.constants import AnalogType, EvidenceTier

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class RankerConfig:
    """Configuration for hypothesis ranking."""
    # Weight for each ranking dimension (sum to 1.0 internally)
    w_evidence: float = 0.25
    w_confidence: float = 0.20
    w_actionability: float = 0.20
    w_trial: float = 0.15
    w_safety: float = 0.10
    w_uncertainty_penalty: float = 0.10

    # Thresholds
    min_evidence_tier: int = 5          # ordinal cutoff (lower = better)
    max_uncertainty: float = 0.5
    min_confidence: float = 0.3
    top_k: int = 10

    # Diversity penalty: reduce score for redundant hypotheses
    diversity_penalty: float = 0.1


# ---------------------------------------------------------------------------
# Scored hypothesis wrapper
# ---------------------------------------------------------------------------

@dataclass
class RankedHypothesis:
    """A hypothesis with its ranking score and component breakdown."""
    hypothesis: TransferHypothesis
    rank: int = 0
    total_score: float = 0.0
    evidence_score: float = 0.0
    confidence_score: float = 0.0
    actionability_score: float = 0.0
    trial_score: float = 0.0
    safety_score: float = 0.0
    uncertainty_penalty: float = 0.0
    diversity_penalty: float = 0.0
    flags: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Evidence tier scoring
# ---------------------------------------------------------------------------

_EVIDENCE_TIER_SCORE: dict[EvidenceTier, float] = {
    EvidenceTier.CURATED_DIRECT: 1.0,
    EvidenceTier.CURATED_ANALOG: 0.85,
    EvidenceTier.CLINICAL_GUIDELINE: 0.90,
    EvidenceTier.CLINICAL_STUDY: 0.75,
    EvidenceTier.PRECLINICAL_STRONG: 0.60,
    EvidenceTier.PRECLINICAL_MODERATE: 0.45,
    EvidenceTier.CASE_REPORT: 0.35,
    EvidenceTier.COMPUTATIONAL: 0.20,
    EvidenceTier.INSUFFICIENT: 0.05,
}

_ANALOG_STRENGTH: dict[AnalogType, float] = {
    AnalogType.DIRECT: 1.0,
    AnalogType.LINEAGE: 0.8,
    AnalogType.PATHWAY: 0.6,
    AnalogType.SITE: 0.4,
    AnalogType.PRECLINICAL: 0.3,
    AnalogType.WEAK: 0.15,
    AnalogType.NONE: 0.0,
}

# Actionable hypothesis types (drug targets, biomarkers with therapies)
_ACTIONABLE_TYPES: set[str] = {
    "drug_repurposing",
    "biomarker_predictive",
    "resistance_mechanism",
}


# ---------------------------------------------------------------------------
# RecommendationRanker
# ---------------------------------------------------------------------------

class RecommendationRanker:
    """Rank transfer hypotheses by clinical utility.

    Each hypothesis receives a composite score based on evidence strength,
    model confidence, actionability, clinical trial availability, safety
    considerations, and uncertainty.  Redundant hypotheses are penalised
    to promote diversity.

    Parameters
    ----------
    config : RankerConfig
        Ranking weights and thresholds.
    """

    def __init__(self, config: Optional[RankerConfig] = None) -> None:
        self.config = config or RankerConfig()
        self._normalize_weights()

    def _normalize_weights(self) -> None:
        total = (
            self.config.w_evidence
            + self.config.w_confidence
            + self.config.w_actionability
            + self.config.w_trial
            + self.config.w_safety
            + self.config.w_uncertainty_penalty
        )
        if total > 0:
            self.config.w_evidence /= total
            self.config.w_confidence /= total
            self.config.w_actionability /= total
            self.config.w_trial /= total
            self.config.w_safety /= total
            self.config.w_uncertainty_penalty /= total

    # ------------------------------------------------------------------ #
    # Main ranking
    # ------------------------------------------------------------------ #

    def rank(
        self,
        hypotheses: Sequence[TransferHypothesis],
        confidences: Optional[Sequence[float]] = None,
        uncertainties: Optional[Sequence[float]] = None,
        trial_available: Optional[Sequence[bool]] = None,
    ) -> list[RankedHypothesis]:
        """Rank hypotheses by composite clinical utility score."""
        n = len(hypotheses)
        if confidences is None:
            confidences = [getattr(h, "confidence", 0.5) for h in hypotheses]
        if uncertainties is None:
            uncertainties = [0.0] * n
        if trial_available is None:
            trial_available = [False] * n

        scored: list[RankedHypothesis] = []
        for i, h in enumerate(hypotheses):
            rh = self._score_hypothesis(h, confidences[i], uncertainties[i], trial_available[i])
            scored.append(rh)

        # Diversity penalty
        self._apply_diversity_penalty(scored)

        # Compute final score
        for rh in scored:
            rh.total_score = (
                self.config.w_evidence * rh.evidence_score
                + self.config.w_confidence * rh.confidence_score
                + self.config.w_actionability * rh.actionability_score
                + self.config.w_trial * rh.trial_score
                + self.config.w_safety * rh.safety_score
                - self.config.w_uncertainty_penalty * rh.uncertainty_penalty
                - rh.diversity_penalty
            )

        scored.sort(key=lambda r: r.total_score, reverse=True)

        # Assign ranks and filter
        for rank, rh in enumerate(scored, 1):
            rh.rank = rank

        return scored[:self.config.top_k]

    # ------------------------------------------------------------------ #
    # Individual scoring
    # ------------------------------------------------------------------ #

    def _score_hypothesis(
        self,
        h: TransferHypothesis,
        confidence: float,
        uncertainty: float,
        has_trial: bool,
    ) -> RankedHypothesis:
        rh = RankedHypothesis(hypothesis=h)

        # Evidence score
        tier = getattr(h, "evidence_tier", EvidenceTier.INSUFFICIENT)
        if isinstance(tier, str):
            try:
                tier = EvidenceTier(tier)
            except ValueError:
                tier = EvidenceTier.INSUFFICIENT
        rh.evidence_score = _EVIDENCE_TIER_SCORE.get(tier, 0.05)

        # Analog strength bonus
        analog = getattr(h, "analog_type", AnalogType.NONE)
        if isinstance(analog, str):
            try:
                analog = AnalogType(analog)
            except ValueError:
                analog = AnalogType.NONE
        analog_bonus = _ANALOG_STRENGTH.get(analog, 0.0) * 0.2
        rh.evidence_score = min(1.0, rh.evidence_score + analog_bonus)

        # Evidence count bonus
        chain = getattr(h, "evidence_chain", [])
        if chain:
            count_bonus = min(len(chain) * 0.05, 0.2)
            rh.evidence_score = min(1.0, rh.evidence_score + count_bonus)

        # Confidence score
        rh.confidence_score = float(np.clip(confidence, 0, 1))

        # Actionability score
        h_type = getattr(h, "hypothesis_type", "")
        rh.actionability_score = 0.8 if h_type in _ACTIONABLE_TYPES else 0.3

        # Trial score
        rh.trial_score = 1.0 if has_trial else 0.0

        # Safety score (based on caveats)
        caveats = getattr(h, "caveats", [])
        safety_penalties = sum(
            0.15 for c in caveats
            if any(kw in str(c).lower() for kw in ("toxicity", "adverse", "contraindicated", "safety"))
        )
        rh.safety_score = max(0.0, 1.0 - safety_penalties)

        # Uncertainty penalty
        rh.uncertainty_penalty = float(np.clip(uncertainty, 0, 1))

        # Flags
        if confidence < self.config.min_confidence:
            rh.flags.append("low_confidence")
        if uncertainty > self.config.max_uncertainty:
            rh.flags.append("high_uncertainty")
        if tier == EvidenceTier.INSUFFICIENT:
            rh.flags.append("insufficient_evidence")
        if caveats:
            rh.flags.append(f"{len(caveats)}_caveats")

        return rh

    # ------------------------------------------------------------------ #
    # Diversity
    # ------------------------------------------------------------------ #

    def _apply_diversity_penalty(self, scored: list[RankedHypothesis]) -> None:
        """Penalise hypotheses that are redundant with higher-scored ones."""
        # Sort provisionally by evidence + confidence
        scored.sort(key=lambda r: r.evidence_score + r.confidence_score, reverse=True)

        seen_drugs: set[str] = set()
        seen_genes: set[str] = set()

        for rh in scored:
            h = rh.hypothesis
            drug = getattr(h, "drug", None) or ""
            gene = getattr(h, "gene", None) or ""

            penalty = 0.0
            if drug and drug in seen_drugs:
                penalty += self.config.diversity_penalty
            if gene and gene in seen_genes:
                penalty += self.config.diversity_penalty * 0.5

            rh.diversity_penalty = penalty
            if drug:
                seen_drugs.add(drug)
            if gene:
                seen_genes.add(gene)

    # ------------------------------------------------------------------ #
    # Explain ranking
    # ------------------------------------------------------------------ #

    def explain_ranking(self, ranked: list[RankedHypothesis]) -> list[dict[str, Any]]:
        """Generate human-readable explanations for each ranked hypothesis."""
        explanations: list[dict[str, Any]] = []
        for rh in ranked:
            parts: list[str] = []
            if rh.evidence_score >= 0.7:
                parts.append("strong evidence support")
            elif rh.evidence_score >= 0.4:
                parts.append("moderate evidence support")
            else:
                parts.append("limited evidence support")

            if rh.trial_score > 0:
                parts.append("clinical trial available")

            if rh.actionability_score >= 0.7:
                parts.append("clinically actionable")

            if rh.flags:
                parts.append(f"flags: {', '.join(rh.flags)}")

            explanations.append({
                "rank": rh.rank,
                "total_score": round(rh.total_score, 4),
                "components": {
                    "evidence": round(rh.evidence_score, 3),
                    "confidence": round(rh.confidence_score, 3),
                    "actionability": round(rh.actionability_score, 3),
                    "trial": round(rh.trial_score, 3),
                    "safety": round(rh.safety_score, 3),
                    "uncertainty_penalty": round(rh.uncertainty_penalty, 3),
                    "diversity_penalty": round(rh.diversity_penalty, 3),
                },
                "rationale": "; ".join(parts),
            })

        return explanations

    # ------------------------------------------------------------------ #
    # Filtering utilities
    # ------------------------------------------------------------------ #

    def filter_by_evidence(
        self, ranked: list[RankedHypothesis], min_tier: EvidenceTier = EvidenceTier.PRECLINICAL_MODERATE,
    ) -> list[RankedHypothesis]:
        """Keep only hypotheses meeting minimum evidence tier."""
        threshold = _EVIDENCE_TIER_SCORE.get(min_tier, 0.0)
        return [rh for rh in ranked if rh.evidence_score >= threshold]

    def filter_actionable(self, ranked: list[RankedHypothesis]) -> list[RankedHypothesis]:
        """Keep only clinically actionable hypotheses."""
        return [rh for rh in ranked if rh.actionability_score >= 0.7]

    def filter_safe(self, ranked: list[RankedHypothesis]) -> list[RankedHypothesis]:
        """Remove hypotheses with safety flags."""
        return [rh for rh in ranked if rh.safety_score >= 0.7]
