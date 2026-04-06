"""
ClinGen Somatic Working Group classification parser.

Handles somatic clinical actionability tiers, scoring rubrics,
and evidence interpretation per the ClinGen Somatic Cancer Working
Group framework.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum, unique
from typing import Optional, Sequence

from rareoncograph.adapters.evidence.clingen.models import (
    ClinGenSomaticActionability,
    SomaticActionabilityTier,
)
from rareoncograph.constants import AMPTier, EvidenceTier

logger = logging.getLogger(__name__)


# ── Scoring rubric thresholds ────────────────────────────────────────────────

_EFFICACY_WEIGHT = 0.3
_STRENGTH_WEIGHT = 0.3
_LIKELIHOOD_WEIGHT = 0.2
_SAFETY_WEIGHT = 0.1
_FEASIBILITY_WEIGHT = 0.1


@unique
class ActionabilityCategory(str, Enum):
    """Categories used in the ClinGen somatic scoring rubric."""
    TIER_1_STRONG = "Tier 1 - Strong Actionability"
    TIER_2_POTENTIAL = "Tier 2 - Potential Actionability"
    TIER_3_UNKNOWN = "Tier 3 - Unknown Actionability"
    NOT_ACTIONABLE = "Not Actionable"


@dataclass
class SomaticScoringResult:
    """Result of the somatic actionability scoring rubric."""
    gene_symbol: str
    disease_name: str
    tier: SomaticActionabilityTier
    category: ActionabilityCategory
    composite_score: float = 0.0
    efficacy_score: float = 0.0
    strength_of_evidence: float = 0.0
    likelihood_actionability: float = 0.0
    safety_tolerability: float = 0.0
    feasibility: float = 0.0
    therapies: list[str] = field(default_factory=list)
    amp_tier: Optional[AMPTier] = None
    evidence_tier: EvidenceTier = EvidenceTier.INSUFFICIENT
    notes: str = ""


# ── Tier → AMP/EvidenceTier mapping ─────────────────────────────────────────

_SOMATIC_TIER_TO_AMP: dict[SomaticActionabilityTier, AMPTier] = {
    SomaticActionabilityTier.TIER_1: AMPTier.TIER_IA,
    SomaticActionabilityTier.TIER_2: AMPTier.TIER_IIC,
    SomaticActionabilityTier.TIER_3: AMPTier.TIER_III,
}

_SOMATIC_TIER_TO_EVIDENCE: dict[SomaticActionabilityTier, EvidenceTier] = {
    SomaticActionabilityTier.TIER_1: EvidenceTier.CURATED_DIRECT,
    SomaticActionabilityTier.TIER_2: EvidenceTier.LITERATURE_DIRECT,
    SomaticActionabilityTier.TIER_3: EvidenceTier.INSUFFICIENT,
}

_TIER_TO_CATEGORY: dict[SomaticActionabilityTier, ActionabilityCategory] = {
    SomaticActionabilityTier.TIER_1: ActionabilityCategory.TIER_1_STRONG,
    SomaticActionabilityTier.TIER_2: ActionabilityCategory.TIER_2_POTENTIAL,
    SomaticActionabilityTier.TIER_3: ActionabilityCategory.TIER_3_UNKNOWN,
    SomaticActionabilityTier.NA: ActionabilityCategory.NOT_ACTIONABLE,
}


class ClinGenSomaticParser:
    """Parses ClinGen somatic actionability data into scored results."""

    def score_actionability(
        self,
        entry: ClinGenSomaticActionability,
    ) -> SomaticScoringResult:
        """Score a single somatic actionability entry.

        Computes a composite score from the sub-scores (efficacy, strength,
        likelihood, safety, feasibility) when available, or infers from the
        assigned tier.
        """
        efficacy = entry.efficacy_score or 0.0
        strength = entry.strength_of_evidence or 0.0
        likelihood = entry.likelihood_actionability or 0.0
        safety = entry.safety_tolerability or 0.0
        feasibility = entry.feasibility or 0.0

        has_subscores = any([efficacy, strength, likelihood, safety, feasibility])

        if has_subscores:
            composite = (
                efficacy * _EFFICACY_WEIGHT
                + strength * _STRENGTH_WEIGHT
                + likelihood * _LIKELIHOOD_WEIGHT
                + safety * _SAFETY_WEIGHT
                + feasibility * _FEASIBILITY_WEIGHT
            )
        else:
            # Infer composite from tier alone
            composite = {
                SomaticActionabilityTier.TIER_1: 0.9,
                SomaticActionabilityTier.TIER_2: 0.6,
                SomaticActionabilityTier.TIER_3: 0.3,
                SomaticActionabilityTier.NA: 0.0,
            }.get(entry.tier, 0.0)

        amp_tier = _SOMATIC_TIER_TO_AMP.get(entry.tier)
        evidence_tier = _SOMATIC_TIER_TO_EVIDENCE.get(entry.tier, EvidenceTier.INSUFFICIENT)
        category = _TIER_TO_CATEGORY.get(entry.tier, ActionabilityCategory.NOT_ACTIONABLE)

        return SomaticScoringResult(
            gene_symbol=entry.gene_symbol,
            disease_name=entry.disease_name,
            tier=entry.tier,
            category=category,
            composite_score=round(composite, 4),
            efficacy_score=efficacy,
            strength_of_evidence=strength,
            likelihood_actionability=likelihood,
            safety_tolerability=safety,
            feasibility=feasibility,
            therapies=list(entry.therapies),
            amp_tier=amp_tier,
            evidence_tier=evidence_tier,
            notes=entry.evidence_summary,
        )

    def score_batch(
        self,
        entries: Sequence[ClinGenSomaticActionability],
    ) -> list[SomaticScoringResult]:
        """Score a batch of somatic actionability entries."""
        results: list[SomaticScoringResult] = []
        for entry in entries:
            try:
                results.append(self.score_actionability(entry))
            except Exception:
                logger.warning(
                    "Failed to score somatic actionability for %s / %s",
                    entry.gene_symbol, entry.disease_name, exc_info=True,
                )
        return results

    def classify_tier(self, composite_score: float) -> SomaticActionabilityTier:
        """Classify a composite score into an actionability tier."""
        if composite_score >= 0.75:
            return SomaticActionabilityTier.TIER_1
        if composite_score >= 0.45:
            return SomaticActionabilityTier.TIER_2
        if composite_score > 0:
            return SomaticActionabilityTier.TIER_3
        return SomaticActionabilityTier.NA

    def rank_by_actionability(
        self,
        results: Sequence[SomaticScoringResult],
    ) -> list[SomaticScoringResult]:
        """Rank scored results by composite score, descending."""
        return sorted(results, key=lambda r: r.composite_score, reverse=True)

    def filter_actionable(
        self,
        results: Sequence[SomaticScoringResult],
        min_tier: SomaticActionabilityTier = SomaticActionabilityTier.TIER_2,
    ) -> list[SomaticScoringResult]:
        """Filter to results meeting minimum tier threshold."""
        tier_order = {
            SomaticActionabilityTier.TIER_1: 1,
            SomaticActionabilityTier.TIER_2: 2,
            SomaticActionabilityTier.TIER_3: 3,
            SomaticActionabilityTier.NA: 4,
        }
        cutoff = tier_order.get(min_tier, 4)
        return [r for r in results if tier_order.get(r.tier, 4) <= cutoff]

    def has_therapy_options(self, result: SomaticScoringResult) -> bool:
        """Return whether the scored result has any associated therapies."""
        return len(result.therapies) > 0
