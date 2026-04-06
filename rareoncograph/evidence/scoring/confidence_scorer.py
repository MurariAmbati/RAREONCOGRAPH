"""
Bayesian confidence scorer for evidence statements.

Computes a posterior confidence score from multiple evidence sources using
Bayesian updating, source-reliability weighting, recency decay, and
sample-size adjustment. Designed for the rare-oncology domain where
evidence is sparse and heterogeneous.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional, Sequence

from rareoncograph.constants import DataSource, EvidenceDirection, EvidenceTier
from rareoncograph.types import ConfidenceScore, EvidenceStatement

logger = logging.getLogger(__name__)


# ── Source reliability priors ────────────────────────────────────────────────

_SOURCE_RELIABILITY: dict[DataSource, float] = {
    DataSource.CIVIC: 0.90,
    DataSource.CLINGEN: 0.92,
    DataSource.CLINVAR: 0.85,
    DataSource.METAKB: 0.80,
    DataSource.PUBMED: 0.65,
    DataSource.EUROPEPMC: 0.60,
    DataSource.GDC: 0.70,
    DataSource.GENIE: 0.75,
    DataSource.DEPMAP: 0.60,
    DataSource.CCLE: 0.55,
}
_DEFAULT_RELIABILITY = 0.50

# ── Recency decay parameters ────────────────────────────────────────────────

# Half-life in years: evidence older than this is worth half
_RECENCY_HALF_LIFE_YEARS = 4.0
_CURRENT_YEAR = 2026  # updated annually


# ── Data structures ──────────────────────────────────────────────────────────

@dataclass
class SourceContribution:
    """How much a single source contributed to the posterior."""
    source: DataSource
    prior_reliability: float
    likelihood: float
    recency_factor: float
    sample_size_factor: float
    effective_weight: float


@dataclass
class ConfidenceResult:
    """Output of confidence scoring."""
    prior: float
    posterior: float
    n_sources: int
    n_agreeing: int
    n_conflicting: int
    source_contributions: list[SourceContribution] = field(default_factory=list)
    recency_adjusted: float = 0.0
    sample_size_adjusted: float = 0.0
    explanation: str = ""


# ── Bayesian engine ─────────────────────────────────────────────────────────

class BayesianUpdater:
    """Perform sequential Bayesian updates from evidence observations."""

    def __init__(self, prior: float = 0.5) -> None:
        self._prior = max(0.01, min(0.99, prior))

    def update(
        self,
        observations: Sequence[tuple[float, float]],
    ) -> float:
        """Update prior with (likelihood_positive, likelihood_negative) pairs.

        For each observation (lp, ln):
            posterior ∝ prior * lp  vs  (1-prior) * ln

        Returns final posterior probability.
        """
        p = self._prior
        for lp, ln in observations:
            lp = max(1e-6, lp)
            ln = max(1e-6, ln)
            numerator = p * lp
            denominator = numerator + (1.0 - p) * ln
            p = numerator / denominator
            p = max(0.01, min(0.99, p))
        return p


# ── Helper functions ─────────────────────────────────────────────────────────

def _recency_decay(year: Optional[int]) -> float:
    """Compute recency factor: 1.0 for current year, decaying exponentially."""
    if not year:
        return 0.5
    age = max(0, _CURRENT_YEAR - year)
    return math.exp(-0.693 * age / _RECENCY_HALF_LIFE_YEARS)


def _sample_size_factor(statement: EvidenceStatement) -> float:
    """Estimate sample-size contribution from statement metadata.

    Heuristic: clinical significance text often hints at study size.
    Curated databases with ratings give an indirect signal.
    """
    # Use rating as proxy (CIViC uses 1-5 stars)
    if statement.rating:
        return min(1.0, statement.rating / 5.0)

    # Tier-based proxy
    tier_factors: dict[EvidenceTier, float] = {
        EvidenceTier.CURATED_DIRECT: 0.9,
        EvidenceTier.CURATED_TRANSFERRED: 0.75,
        EvidenceTier.LITERATURE_DIRECT: 0.6,
        EvidenceTier.LITERATURE_DONOR: 0.5,
        EvidenceTier.MECHANISTIC: 0.4,
        EvidenceTier.PRECLINICAL_DIRECT: 0.45,
        EvidenceTier.PRECLINICAL_ANALOG: 0.35,
        EvidenceTier.COMPUTATIONAL: 0.2,
        EvidenceTier.INSUFFICIENT: 0.1,
    }
    return tier_factors.get(statement.tier, 0.3)


def _direction_agreement(
    stmts: Sequence[EvidenceStatement],
    primary_direction: Optional[EvidenceDirection],
) -> tuple[int, int]:
    """Count agreeing and conflicting statements relative to a direction."""
    if primary_direction is None:
        return len(stmts), 0

    opposing = {
        EvidenceDirection.SUPPORTS_SENSITIVITY: EvidenceDirection.SUPPORTS_RESISTANCE,
        EvidenceDirection.SUPPORTS_RESISTANCE: EvidenceDirection.SUPPORTS_SENSITIVITY,
        EvidenceDirection.PROGNOSTIC_GOOD: EvidenceDirection.PROGNOSTIC_POOR,
        EvidenceDirection.PROGNOSTIC_POOR: EvidenceDirection.PROGNOSTIC_GOOD,
    }
    opposite = opposing.get(primary_direction)

    agree = 0
    conflict = 0
    for s in stmts:
        if s.evidence_direction == primary_direction:
            agree += 1
        elif s.evidence_direction == opposite:
            conflict += 1
        else:
            agree += 1  # neutral counts as non-conflicting
    return agree, conflict


def _estimate_year(stmt: EvidenceStatement) -> Optional[int]:
    """Try to infer publication year from statement."""
    if stmt.pubmed_ids:
        # heuristic: newer PubMed IDs → newer publications
        # IDs are sequential; rough mapping
        try:
            max_id = max(int(pid) for pid in stmt.pubmed_ids if pid.isdigit())
            if max_id > 38_000_000:
                return 2025
            if max_id > 36_000_000:
                return 2023
            if max_id > 33_000_000:
                return 2021
            if max_id > 30_000_000:
                return 2019
            if max_id > 27_000_000:
                return 2017
            return 2015
        except (ValueError, TypeError):
            pass
    return None


# ── Main class ───────────────────────────────────────────────────────────────

class ConfidenceScorer:
    """Compute confidence scores for evidence using Bayesian updating.

    Workflow:
    1. Establish a prior based on the evidence tier.
    2. For each source, compute a likelihood from reliability, recency,
       and sample-size factors.
    3. Perform sequential Bayesian updates.
    4. Apply agreement/conflict adjustments.
    5. Return the posterior confidence with full breakdown.
    """

    # Priors by evidence tier
    _TIER_PRIORS: dict[EvidenceTier, float] = {
        EvidenceTier.CURATED_DIRECT: 0.80,
        EvidenceTier.CURATED_TRANSFERRED: 0.60,
        EvidenceTier.LITERATURE_DIRECT: 0.50,
        EvidenceTier.LITERATURE_DONOR: 0.40,
        EvidenceTier.MECHANISTIC: 0.35,
        EvidenceTier.PRECLINICAL_DIRECT: 0.35,
        EvidenceTier.PRECLINICAL_ANALOG: 0.25,
        EvidenceTier.COMPUTATIONAL: 0.20,
        EvidenceTier.INSUFFICIENT: 0.10,
    }

    def __init__(
        self,
        *,
        default_prior: float = 0.5,
        conflict_penalty: float = 0.15,
        agreement_bonus: float = 0.05,
    ) -> None:
        self._default_prior = default_prior
        self._conflict_penalty = conflict_penalty
        self._agreement_bonus = agreement_bonus

    def score(
        self,
        statements: Sequence[EvidenceStatement],
        *,
        primary_direction: Optional[EvidenceDirection] = None,
        prior_override: Optional[float] = None,
    ) -> ConfidenceResult:
        """Compute confidence for a group of evidence statements.

        Parameters
        ----------
        statements:
            Evidence statements (potentially from multiple sources).
        primary_direction:
            Expected evidence direction (for agreement counting).
        prior_override:
            Override the tier-based prior.

        Returns
        -------
        ConfidenceResult
        """
        if not statements:
            return ConfidenceResult(
                prior=self._default_prior,
                posterior=0.0,
                n_sources=0,
                n_agreeing=0,
                n_conflicting=0,
                explanation="No evidence statements provided.",
            )

        # Determine prior
        best_tier = min(
            (s.tier for s in statements),
            key=lambda t: list(self._TIER_PRIORS.keys()).index(t)
            if t in self._TIER_PRIORS else 99,
        )
        prior = prior_override if prior_override is not None else self._TIER_PRIORS.get(
            best_tier, self._default_prior
        )

        # Build observations
        contributions: list[SourceContribution] = []
        observations: list[tuple[float, float]] = []

        for stmt in statements:
            reliability = _SOURCE_RELIABILITY.get(stmt.source, _DEFAULT_RELIABILITY)
            year = _estimate_year(stmt)
            recency = _recency_decay(year)
            sample_factor = _sample_size_factor(stmt)

            # Likelihood for positive hypothesis
            lp = reliability * recency * sample_factor
            # Likelihood for negative hypothesis (complement-based)
            ln = (1.0 - reliability) * 0.5 + 0.1

            lp = max(0.01, min(0.99, lp))
            ln = max(0.01, min(0.99, ln))

            effective_weight = lp / (lp + ln)

            contributions.append(SourceContribution(
                source=stmt.source,
                prior_reliability=reliability,
                likelihood=lp,
                recency_factor=recency,
                sample_size_factor=sample_factor,
                effective_weight=effective_weight,
            ))
            observations.append((lp, ln))

        # Bayesian update
        updater = BayesianUpdater(prior=prior)
        posterior = updater.update(observations)

        # Agreement / conflict adjustment
        if not primary_direction:
            # Infer primary direction from majority
            dir_counts: dict[Optional[EvidenceDirection], int] = defaultdict(int)
            for s in statements:
                dir_counts[s.evidence_direction] += 1
            primary_direction = max(
                (d for d in dir_counts if d is not None),
                key=lambda d: dir_counts[d],
                default=None,
            )

        n_agree, n_conflict = _direction_agreement(statements, primary_direction)

        # Bonus for agreement, penalty for conflict
        if n_conflict > 0:
            posterior -= self._conflict_penalty * (n_conflict / len(statements))
        if n_agree > 1:
            posterior += self._agreement_bonus * min(1.0, (n_agree - 1) / 3.0)

        posterior = max(0.01, min(0.99, posterior))

        # Compute sub-scores for explanation
        recency_adj = sum(c.recency_factor for c in contributions) / len(contributions)
        sample_adj = sum(c.sample_size_factor for c in contributions) / len(contributions)

        explanation_parts = [
            f"Prior={prior:.2f} (tier={best_tier.value})",
            f"posterior={posterior:.3f}",
            f"{len(statements)} source(s)",
            f"{n_agree} agreeing, {n_conflict} conflicting",
            f"avg recency={recency_adj:.2f}",
            f"avg sample factor={sample_adj:.2f}",
        ]

        return ConfidenceResult(
            prior=prior,
            posterior=posterior,
            n_sources=len(set(s.source for s in statements)),
            n_agreeing=n_agree,
            n_conflicting=n_conflict,
            source_contributions=contributions,
            recency_adjusted=recency_adj,
            sample_size_adjusted=sample_adj,
            explanation="; ".join(explanation_parts),
        )

    def score_single(self, statement: EvidenceStatement) -> float:
        """Quick confidence score for a single statement."""
        result = self.score([statement])
        return result.posterior

    def score_with_decay(
        self,
        statements: Sequence[EvidenceStatement],
        *,
        half_life_years: float = 4.0,
    ) -> ConfidenceResult:
        """Score with custom recency half-life."""
        # Temporarily adjust global half-life via local binding
        global _RECENCY_HALF_LIFE_YEARS
        original = _RECENCY_HALF_LIFE_YEARS
        try:
            _RECENCY_HALF_LIFE_YEARS = half_life_years
            return self.score(statements)
        finally:
            _RECENCY_HALF_LIFE_YEARS = original
