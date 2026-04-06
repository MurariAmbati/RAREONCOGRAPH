"""
Evidence hierarchy manager.

Resolves conflicts between evidence sources, implements AMP/ASCO/CAP
tier classification, and combines multi-source evidence into a unified
tier assignment. This is the single authoritative module for determining
the final evidence tier for a gene-variant-disease triplet.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional, Sequence

from rareoncograph.constants import (
    AMPTier,
    DataSource,
    EvidenceDirection,
    EvidenceTier,
)
from rareoncograph.types import EvidenceStatement

logger = logging.getLogger(__name__)


# ── Tier ordering (lower is stronger) ────────────────────────────────────────

_TIER_ORDER: dict[EvidenceTier, int] = {
    EvidenceTier.CURATED_DIRECT: 0,
    EvidenceTier.CURATED_TRANSFERRED: 1,
    EvidenceTier.LITERATURE_DIRECT: 2,
    EvidenceTier.LITERATURE_DONOR: 3,
    EvidenceTier.MECHANISTIC: 4,
    EvidenceTier.PRECLINICAL_DIRECT: 5,
    EvidenceTier.PRECLINICAL_ANALOG: 6,
    EvidenceTier.COMPUTATIONAL: 7,
    EvidenceTier.INSUFFICIENT: 8,
}

_AMP_ORDER: dict[AMPTier, int] = {
    AMPTier.TIER_IA: 0,
    AMPTier.TIER_IB: 1,
    AMPTier.TIER_IIC: 2,
    AMPTier.TIER_IID: 3,
    AMPTier.TIER_III: 4,
    AMPTier.TIER_IV: 5,
}

_SOURCE_AUTHORITY: dict[DataSource, float] = {
    DataSource.CIVIC: 1.0,
    DataSource.CLINGEN: 1.0,
    DataSource.CLINVAR: 0.9,
    DataSource.METAKB: 0.85,
}

_DEFAULT_SOURCE_AUTHORITY = 0.5


# ── Data structures ──────────────────────────────────────────────────────────

@dataclass
class EvidenceConflict:
    """A detected conflict between two evidence statements."""
    statement_a: EvidenceStatement
    statement_b: EvidenceStatement
    conflict_type: str  # direction_conflict, tier_conflict, significance_conflict
    description: str = ""
    resolution: str = ""
    resolved_direction: Optional[EvidenceDirection] = None


@dataclass
class UnifiedEvidenceResult:
    """Final unified evidence assignment for a gene-variant-disease triplet."""
    gene: str
    variant: str
    disease: str
    unified_tier: EvidenceTier
    unified_amp_tier: Optional[AMPTier] = None
    unified_direction: Optional[EvidenceDirection] = None
    confidence: float = 0.0
    statements: list[EvidenceStatement] = field(default_factory=list)
    conflicts: list[EvidenceConflict] = field(default_factory=list)
    sources: list[DataSource] = field(default_factory=list)
    explanation: str = ""


# ── Grouping key ─────────────────────────────────────────────────────────────

def _triplet_key(stmt: EvidenceStatement) -> str:
    return f"{stmt.gene.upper()}|{stmt.variant.upper()}|{stmt.disease.upper()}"


# ── Manager ──────────────────────────────────────────────────────────────────

class EvidenceHierarchyManager:
    """Resolves evidence conflicts and assigns unified AMP/ASCO/CAP tiers.

    The workflow:
    1. Group evidence by gene-variant-disease triplet.
    2. For each group: detect conflicts, apply resolution rules.
    3. Compute the unified tier (promotes the strongest source,
       penalises on conflict).
    4. Return :class:`UnifiedEvidenceResult` objects.
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def unify(
        self,
        statements: Sequence[EvidenceStatement],
    ) -> list[UnifiedEvidenceResult]:
        """Combine multi-source evidence into unified tier assignments.

        Parameters
        ----------
        statements:
            Evidence statements from any combination of adapters
            (CIViC, ClinGen, ClinVar, MetaKB, …).

        Returns
        -------
        list[UnifiedEvidenceResult]
            One result per unique gene-variant-disease triplet,
            ordered by tier strength (strongest first).
        """
        groups: dict[str, list[EvidenceStatement]] = defaultdict(list)
        for stmt in statements:
            groups[_triplet_key(stmt)].append(stmt)

        results: list[UnifiedEvidenceResult] = []
        for key, group in groups.items():
            results.append(self._unify_group(group))

        results.sort(key=lambda r: _TIER_ORDER.get(r.unified_tier, 99))
        return results

    def classify_amp_tier(
        self,
        statements: Sequence[EvidenceStatement],
    ) -> Optional[AMPTier]:
        """Determine the AMP/ASCO/CAP tier from a group of evidence.

        Follows the joint AMP/ASCO/CAP consensus:
        - Tier I: Variants with strong clinical significance (FDA-approved
          therapies, professional guidelines).
        - Tier II: Variants with potential clinical significance.
        - Tier III: Variants of unknown clinical significance.
        - Tier IV: Benign or likely benign variants.
        """
        amp_tiers = [s.amp_tier for s in statements if s.amp_tier is not None]
        if not amp_tiers:
            return self._infer_amp_from_evidence_tiers(statements)
        return min(amp_tiers, key=lambda t: _AMP_ORDER.get(t, 99))

    def resolve_direction_conflict(
        self,
        statements: Sequence[EvidenceStatement],
    ) -> Optional[EvidenceDirection]:
        """Resolve conflicting evidence directions using authority weighting.

        When sources disagree (e.g. one says sensitivity, another resistance),
        the direction from the highest-authority source at the strongest tier
        wins.
        """
        if not statements:
            return None

        direction_scores: dict[EvidenceDirection, float] = defaultdict(float)
        for stmt in statements:
            if stmt.evidence_direction is None:
                continue
            tier_weight = 1.0 / (1 + _TIER_ORDER.get(stmt.tier, 8))
            source_weight = _SOURCE_AUTHORITY.get(stmt.source, _DEFAULT_SOURCE_AUTHORITY)
            rating_weight = (stmt.rating / 5.0) if stmt.rating else 0.5
            score = tier_weight * source_weight * rating_weight
            direction_scores[stmt.evidence_direction] += score

        if not direction_scores:
            return EvidenceDirection.UNCERTAIN

        return max(direction_scores, key=direction_scores.get)  # type: ignore[arg-type]

    def detect_conflicts(
        self,
        statements: Sequence[EvidenceStatement],
    ) -> list[EvidenceConflict]:
        """Detect all pairwise conflicts in a statement group."""
        conflicts: list[EvidenceConflict] = []
        stmts = list(statements)
        for i in range(len(stmts)):
            for j in range(i + 1, len(stmts)):
                conflict = self._check_conflict(stmts[i], stmts[j])
                if conflict:
                    conflicts.append(conflict)
        return conflicts

    def best_tier(
        self,
        statements: Sequence[EvidenceStatement],
    ) -> EvidenceTier:
        """Return the strongest (lowest-order) tier from a set of statements."""
        if not statements:
            return EvidenceTier.INSUFFICIENT
        return min(
            (s.tier for s in statements),
            key=lambda t: _TIER_ORDER.get(t, 99),
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _unify_group(self, group: list[EvidenceStatement]) -> UnifiedEvidenceResult:
        """Produce a unified result for a single gene-variant-disease group."""
        first = group[0]
        conflicts = self.detect_conflicts(group)
        direction = self.resolve_direction_conflict(group)
        unified_tier = self.best_tier(group)
        amp = self.classify_amp_tier(group)
        sources = list({s.source for s in group})
        confidence = self._compute_confidence(group, conflicts)

        # Penalise tier if there are unresolved severe conflicts
        if conflicts and confidence < 0.4:
            fallback_idx = min(_TIER_ORDER.get(unified_tier, 8) + 1, 8)
            for t, idx in _TIER_ORDER.items():
                if idx == fallback_idx:
                    unified_tier = t
                    break

        explanation = self._build_explanation(group, conflicts, direction, unified_tier, amp)

        return UnifiedEvidenceResult(
            gene=first.gene,
            variant=first.variant,
            disease=first.disease,
            unified_tier=unified_tier,
            unified_amp_tier=amp,
            unified_direction=direction,
            confidence=confidence,
            statements=group,
            conflicts=conflicts,
            sources=sources,
            explanation=explanation,
        )

    def _check_conflict(
        self,
        a: EvidenceStatement,
        b: EvidenceStatement,
    ) -> Optional[EvidenceConflict]:
        """Check whether two statements conflict on direction or significance."""
        if (
            a.evidence_direction is not None
            and b.evidence_direction is not None
            and a.evidence_direction != b.evidence_direction
            and a.evidence_direction != EvidenceDirection.UNCERTAIN
            and b.evidence_direction != EvidenceDirection.UNCERTAIN
        ):
            return EvidenceConflict(
                statement_a=a,
                statement_b=b,
                conflict_type="direction_conflict",
                description=(
                    f"{a.source.value} says {a.evidence_direction.value} "
                    f"but {b.source.value} says {b.evidence_direction.value}"
                ),
            )

        if (
            a.clinical_significance
            and b.clinical_significance
            and a.clinical_significance.lower() != b.clinical_significance.lower()
            and a.source != b.source
        ):
            # Only flag if the significances are truly opposing
            opposing_pairs = {
                frozenset({"pathogenic", "benign"}),
                frozenset({"pathogenic", "likely benign"}),
                frozenset({"likely pathogenic", "benign"}),
                frozenset({"sensitivity/response", "resistance"}),
            }
            sig_pair = frozenset({
                a.clinical_significance.lower(),
                b.clinical_significance.lower(),
            })
            if sig_pair in opposing_pairs:
                return EvidenceConflict(
                    statement_a=a,
                    statement_b=b,
                    conflict_type="significance_conflict",
                    description=(
                        f"{a.source.value}: {a.clinical_significance} "
                        f"vs {b.source.value}: {b.clinical_significance}"
                    ),
                )
        return None

    def _compute_confidence(
        self,
        group: list[EvidenceStatement],
        conflicts: list[EvidenceConflict],
    ) -> float:
        """Compute a confidence score (0–1) for the unified result."""
        if not group:
            return 0.0

        # Source diversity bonus
        unique_sources = len({s.source for s in group})
        diversity = min(unique_sources / 4.0, 1.0)  # max 4 evidence sources

        # Tier quality
        best = self.best_tier(group)
        tier_quality = 1.0 - (_TIER_ORDER.get(best, 8) / 8.0)

        # Volume
        volume = min(len(group) / 10.0, 1.0)

        # Conflict penalty
        conflict_penalty = min(len(conflicts) * 0.15, 0.6)

        raw = 0.35 * tier_quality + 0.30 * diversity + 0.20 * volume - conflict_penalty
        # Bonus for consistency: all agree on direction
        directions = {s.evidence_direction for s in group if s.evidence_direction and s.evidence_direction != EvidenceDirection.UNCERTAIN}
        if len(directions) == 1:
            raw += 0.15

        return round(max(0.0, min(1.0, raw)), 4)

    def _infer_amp_from_evidence_tiers(
        self,
        statements: Sequence[EvidenceStatement],
    ) -> Optional[AMPTier]:
        """Fallback: infer AMP tier from evidence tier when no amp_tier is set."""
        tier = self.best_tier(statements)
        mapping: dict[EvidenceTier, AMPTier] = {
            EvidenceTier.CURATED_DIRECT: AMPTier.TIER_IA,
            EvidenceTier.CURATED_TRANSFERRED: AMPTier.TIER_IB,
            EvidenceTier.LITERATURE_DIRECT: AMPTier.TIER_IIC,
            EvidenceTier.LITERATURE_DONOR: AMPTier.TIER_IID,
            EvidenceTier.MECHANISTIC: AMPTier.TIER_IID,
            EvidenceTier.PRECLINICAL_DIRECT: AMPTier.TIER_IID,
        }
        return mapping.get(tier)

    def _build_explanation(
        self,
        group: list[EvidenceStatement],
        conflicts: list[EvidenceConflict],
        direction: Optional[EvidenceDirection],
        tier: EvidenceTier,
        amp: Optional[AMPTier],
    ) -> str:
        """Build a human-readable explanation of the unification decision."""
        sources = sorted({s.source.value for s in group})
        parts = [
            f"Unified from {len(group)} evidence statements "
            f"across {', '.join(sources)}.",
            f"Assigned tier: {tier.value}.",
        ]
        if amp:
            parts.append(f"AMP/ASCO/CAP classification: {amp.value}.")
        if direction:
            parts.append(f"Resolved direction: {direction.value}.")
        if conflicts:
            parts.append(
                f"WARNING: {len(conflicts)} conflict(s) detected: "
                + "; ".join(c.description for c in conflicts[:3])
                + ("…" if len(conflicts) > 3 else "")
            )
        return " ".join(parts)
