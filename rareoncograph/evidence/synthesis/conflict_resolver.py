"""
Evidence conflict detection and resolution.

Identifies contradictory evidence claims across sources, applies an
authority hierarchy to resolve conflicts where possible, flags
unresolved conflicts for human review, and suggests resolution
strategies.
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
from rareoncograph.types import ConfidenceScore, EvidenceStatement

logger = logging.getLogger(__name__)


# ── Authority hierarchy ──────────────────────────────────────────────────────

_SOURCE_AUTHORITY: dict[DataSource, float] = {
    DataSource.CIVIC: 1.00,
    DataSource.CLINGEN: 1.00,
    DataSource.CLINVAR: 0.90,
    DataSource.METAKB: 0.85,
    DataSource.PUBMED: 0.65,
    DataSource.EUROPEPMC: 0.60,
    DataSource.GDC: 0.55,
    DataSource.GENIE: 0.55,
    DataSource.DEPMAP: 0.50,
    DataSource.CCLE: 0.45,
}
_DEFAULT_AUTHORITY = 0.40

_TIER_AUTHORITY: dict[EvidenceTier, float] = {
    EvidenceTier.CURATED_DIRECT: 1.0,
    EvidenceTier.CURATED_TRANSFERRED: 0.85,
    EvidenceTier.LITERATURE_DIRECT: 0.70,
    EvidenceTier.LITERATURE_DONOR: 0.55,
    EvidenceTier.MECHANISTIC: 0.45,
    EvidenceTier.PRECLINICAL_DIRECT: 0.40,
    EvidenceTier.PRECLINICAL_ANALOG: 0.30,
    EvidenceTier.COMPUTATIONAL: 0.20,
    EvidenceTier.INSUFFICIENT: 0.05,
}

_OPPOSING_DIRECTIONS: dict[EvidenceDirection, EvidenceDirection] = {
    EvidenceDirection.SUPPORTS_SENSITIVITY: EvidenceDirection.SUPPORTS_RESISTANCE,
    EvidenceDirection.SUPPORTS_RESISTANCE: EvidenceDirection.SUPPORTS_SENSITIVITY,
    EvidenceDirection.PROGNOSTIC_GOOD: EvidenceDirection.PROGNOSTIC_POOR,
    EvidenceDirection.PROGNOSTIC_POOR: EvidenceDirection.PROGNOSTIC_GOOD,
}


# ── Conflict types ───────────────────────────────────────────────────────────

class ConflictType:
    DIRECTION = "direction_conflict"        # sensitivity vs resistance
    SIGNIFICANCE = "significance_conflict"  # pathogenic vs benign
    TIER = "tier_conflict"                  # e.g. Tier I vs Tier III
    DOSAGE = "dosage_conflict"              # conflicting efficacy data


# ── Data structures ──────────────────────────────────────────────────────────

@dataclass
class EvidenceConflict:
    """A detected conflict between two evidence statements."""
    statement_a_id: str
    statement_b_id: str
    conflict_type: str
    severity: str = "moderate"        # low | moderate | high | critical
    description: str = ""
    statement_a_direction: Optional[EvidenceDirection] = None
    statement_b_direction: Optional[EvidenceDirection] = None
    statement_a_source: Optional[DataSource] = None
    statement_b_source: Optional[DataSource] = None


@dataclass
class ConflictResolution:
    """Resolution of a detected conflict."""
    conflict: EvidenceConflict
    resolved: bool = False
    winning_direction: Optional[EvidenceDirection] = None
    winning_source: Optional[DataSource] = None
    resolution_method: str = ""       # authority | recency | consensus | manual
    confidence: float = 0.0
    explanation: str = ""
    requires_human_review: bool = False


@dataclass
class ResolutionStrategy:
    """A suggested strategy for resolving an unresolved conflict."""
    strategy_type: str
    description: str
    expected_confidence: float = 0.0
    effort_level: str = "low"        # low | medium | high


@dataclass
class ConflictReport:
    """Complete conflict analysis for a set of evidence statements."""
    conflicts: list[EvidenceConflict] = field(default_factory=list)
    resolutions: list[ConflictResolution] = field(default_factory=list)
    unresolved: list[EvidenceConflict] = field(default_factory=list)
    suggested_strategies: list[ResolutionStrategy] = field(default_factory=list)
    supporting_count: int = 0
    conflicting_count: int = 0
    resolution_summary: str = ""

    @property
    def has_conflicts(self) -> bool:
        return len(self.conflicts) > 0

    @property
    def all_resolved(self) -> bool:
        return len(self.unresolved) == 0

    @property
    def conflict_severity(self) -> str:
        if not self.conflicts:
            return "none"
        severities = [c.severity for c in self.conflicts]
        if "critical" in severities:
            return "critical"
        if "high" in severities:
            return "high"
        if "moderate" in severities:
            return "moderate"
        return "low"


# ── Conflict detector ────────────────────────────────────────────────────────

class ConflictDetector:
    """Detect pairwise conflicts among evidence statements."""

    def detect(
        self,
        statements: Sequence[EvidenceStatement],
    ) -> list[EvidenceConflict]:
        """Find all pairwise conflicts."""
        conflicts: list[EvidenceConflict] = []
        stmts = list(statements)

        for i in range(len(stmts)):
            for j in range(i + 1, len(stmts)):
                conflict = self._check_pair(stmts[i], stmts[j])
                if conflict:
                    conflicts.append(conflict)

        return conflicts

    def _check_pair(
        self,
        a: EvidenceStatement,
        b: EvidenceStatement,
    ) -> Optional[EvidenceConflict]:
        """Check if two statements conflict."""
        # Direction conflict
        if self._directions_oppose(a.evidence_direction, b.evidence_direction):
            severity = self._assess_severity(a, b)
            return EvidenceConflict(
                statement_a_id=str(a.id),
                statement_b_id=str(b.id),
                conflict_type=ConflictType.DIRECTION,
                severity=severity,
                description=(
                    f"Direction conflict: {a.source.value} says "
                    f"{a.evidence_direction.value if a.evidence_direction else '?'}, "
                    f"{b.source.value} says "
                    f"{b.evidence_direction.value if b.evidence_direction else '?'}"
                ),
                statement_a_direction=a.evidence_direction,
                statement_b_direction=b.evidence_direction,
                statement_a_source=a.source,
                statement_b_source=b.source,
            )

        # Significance conflict (pathogenic vs benign in same gene/variant)
        if self._significance_conflict(a, b):
            return EvidenceConflict(
                statement_a_id=str(a.id),
                statement_b_id=str(b.id),
                conflict_type=ConflictType.SIGNIFICANCE,
                severity="high",
                description=(
                    f"Significance conflict: {a.source.value} classifies as "
                    f"'{a.clinical_significance}', {b.source.value} as "
                    f"'{b.clinical_significance}'"
                ),
                statement_a_source=a.source,
                statement_b_source=b.source,
            )

        return None

    @staticmethod
    def _directions_oppose(
        a: Optional[EvidenceDirection],
        b: Optional[EvidenceDirection],
    ) -> bool:
        if a is None or b is None:
            return False
        return _OPPOSING_DIRECTIONS.get(a) == b

    @staticmethod
    def _significance_conflict(a: EvidenceStatement, b: EvidenceStatement) -> bool:
        sig_a = a.clinical_significance.lower()
        sig_b = b.clinical_significance.lower()
        a_pathogenic = "pathogenic" in sig_a and "benign" not in sig_a
        a_benign = "benign" in sig_a and "pathogenic" not in sig_a
        b_pathogenic = "pathogenic" in sig_b and "benign" not in sig_b
        b_benign = "benign" in sig_b and "pathogenic" not in sig_b
        return (a_pathogenic and b_benign) or (a_benign and b_pathogenic)

    @staticmethod
    def _assess_severity(a: EvidenceStatement, b: EvidenceStatement) -> str:
        """Higher-tier conflicts are more severe."""
        tier_ranks = {
            EvidenceTier.CURATED_DIRECT: 0,
            EvidenceTier.CURATED_TRANSFERRED: 1,
            EvidenceTier.LITERATURE_DIRECT: 2,
        }
        a_rank = tier_ranks.get(a.tier, 5)
        b_rank = tier_ranks.get(b.tier, 5)
        best = min(a_rank, b_rank)
        if best <= 1:
            return "critical"
        if best <= 2:
            return "high"
        return "moderate"


# ── Authority resolver ───────────────────────────────────────────────────────

class AuthorityResolver:
    """Resolve conflicts using source and tier authority hierarchy."""

    def resolve(
        self,
        conflict: EvidenceConflict,
        statements: Sequence[EvidenceStatement],
    ) -> ConflictResolution:
        """Attempt to resolve a conflict via authority hierarchy."""
        stmt_map = {str(s.id): s for s in statements}
        a = stmt_map.get(conflict.statement_a_id)
        b = stmt_map.get(conflict.statement_b_id)

        if a is None or b is None:
            return ConflictResolution(
                conflict=conflict,
                resolved=False,
                requires_human_review=True,
                explanation="Could not find one or both statements for resolution.",
            )

        score_a = self._authority_score(a)
        score_b = self._authority_score(b)

        # Require a meaningful gap to call it resolved
        gap = abs(score_a - score_b)
        if gap < 0.15:
            return ConflictResolution(
                conflict=conflict,
                resolved=False,
                requires_human_review=True,
                resolution_method="authority",
                confidence=0.0,
                explanation=(
                    f"Authority scores too close ({score_a:.2f} vs {score_b:.2f}). "
                    "Human review recommended."
                ),
            )

        if score_a > score_b:
            winner = a
        else:
            winner = b

        return ConflictResolution(
            conflict=conflict,
            resolved=True,
            winning_direction=winner.evidence_direction,
            winning_source=winner.source,
            resolution_method="authority",
            confidence=gap,
            explanation=(
                f"Resolved by authority hierarchy: {winner.source.value} "
                f"(score={max(score_a, score_b):.2f}) overrides "
                f"(score={min(score_a, score_b):.2f})."
            ),
        )

    @staticmethod
    def _authority_score(stmt: EvidenceStatement) -> float:
        source_w = _SOURCE_AUTHORITY.get(stmt.source, _DEFAULT_AUTHORITY)
        tier_w = _TIER_AUTHORITY.get(stmt.tier, 0.1)
        rating_w = (stmt.rating / 5.0) if stmt.rating else 0.5
        return source_w * 0.4 + tier_w * 0.4 + rating_w * 0.2


# ── Consensus resolver ───────────────────────────────────────────────────────

class ConsensusResolver:
    """Resolve conflicts via majority-vote consensus."""

    def resolve(
        self,
        conflict: EvidenceConflict,
        all_statements: Sequence[EvidenceStatement],
    ) -> ConflictResolution:
        """Use majority direction among all statements as tie-breaker."""
        dir_counts: dict[Optional[EvidenceDirection], int] = defaultdict(int)
        for s in all_statements:
            dir_counts[s.evidence_direction] += 1

        dir_a = conflict.statement_a_direction
        dir_b = conflict.statement_b_direction

        count_a = dir_counts.get(dir_a, 0)
        count_b = dir_counts.get(dir_b, 0)
        total = count_a + count_b

        if total == 0 or count_a == count_b:
            return ConflictResolution(
                conflict=conflict,
                resolved=False,
                requires_human_review=True,
                resolution_method="consensus",
                explanation="No majority consensus; tied or insufficient votes.",
            )

        winning = dir_a if count_a > count_b else dir_b
        confidence = abs(count_a - count_b) / total

        return ConflictResolution(
            conflict=conflict,
            resolved=True,
            winning_direction=winning,
            resolution_method="consensus",
            confidence=confidence,
            explanation=(
                f"Consensus resolution: {count_a} vs {count_b} statements "
                f"favor {winning.value if winning else '?'}."
            ),
        )


# ── Strategy suggester ───────────────────────────────────────────────────────

class StrategySuggester:
    """Suggest strategies for unresolved conflicts."""

    def suggest(self, conflict: EvidenceConflict) -> list[ResolutionStrategy]:
        strategies: list[ResolutionStrategy] = []

        if conflict.conflict_type == ConflictType.DIRECTION:
            strategies.append(ResolutionStrategy(
                strategy_type="literature_review",
                description=(
                    "Conduct a targeted literature review focusing on "
                    f"{conflict.description}. Prioritize recent clinical data "
                    "and meta-analyses."
                ),
                expected_confidence=0.7,
                effort_level="medium",
            ))
            strategies.append(ResolutionStrategy(
                strategy_type="expert_consultation",
                description=(
                    "Consult a domain expert (molecular tumor board) to "
                    "adjudicate the conflicting evidence."
                ),
                expected_confidence=0.85,
                effort_level="high",
            ))
            strategies.append(ResolutionStrategy(
                strategy_type="functional_validation",
                description=(
                    "Consider functional studies or preclinical testing "
                    "to validate the biomarker prediction."
                ),
                expected_confidence=0.80,
                effort_level="high",
            ))

        if conflict.conflict_type == ConflictType.SIGNIFICANCE:
            strategies.append(ResolutionStrategy(
                strategy_type="reclassification_review",
                description=(
                    "Review ClinGen/ClinVar variant classification history. "
                    "Check if recent reclassification has occurred."
                ),
                expected_confidence=0.75,
                effort_level="low",
            ))
            strategies.append(ResolutionStrategy(
                strategy_type="functional_assay",
                description="Perform functional assay to clarify variant impact.",
                expected_confidence=0.85,
                effort_level="high",
            ))

        if not strategies:
            strategies.append(ResolutionStrategy(
                strategy_type="human_review",
                description="Flag for human review by the molecular tumor board.",
                expected_confidence=0.80,
                effort_level="medium",
            ))

        return strategies


# ── Main class ───────────────────────────────────────────────────────────────

class ConflictResolver:
    """Detect, resolve, and report on evidence conflicts.

    Resolution pipeline:
    1. Detect all pairwise conflicts.
    2. Attempt authority-based resolution.
    3. Fall back to consensus resolution.
    4. For remaining conflicts, suggest strategies.
    5. Produce a comprehensive conflict report.
    """

    def __init__(self) -> None:
        self._detector = ConflictDetector()
        self._authority = AuthorityResolver()
        self._consensus = ConsensusResolver()
        self._suggester = StrategySuggester()

    def analyze(
        self,
        statements: Sequence[EvidenceStatement],
    ) -> ConflictReport:
        """Full conflict analysis on a set of evidence statements."""
        if not statements:
            return ConflictReport(resolution_summary="No evidence to analyze.")

        # 1. Detect
        conflicts = self._detector.detect(statements)
        if not conflicts:
            support, conflict_count = self._count_directions(statements)
            return ConflictReport(
                supporting_count=support,
                conflicting_count=conflict_count,
                resolution_summary="No conflicts detected among evidence statements.",
            )

        # 2. Resolve
        resolutions: list[ConflictResolution] = []
        unresolved: list[EvidenceConflict] = []

        for conflict in conflicts:
            # Try authority first
            resolution = self._authority.resolve(conflict, statements)
            if resolution.resolved:
                resolutions.append(resolution)
                continue

            # Try consensus
            resolution = self._consensus.resolve(conflict, statements)
            if resolution.resolved:
                resolutions.append(resolution)
                continue

            # Unresolved
            unresolved.append(conflict)
            resolutions.append(resolution)

        # 3. Suggest strategies for unresolved
        strategies: list[ResolutionStrategy] = []
        for uc in unresolved:
            strategies.extend(self._suggester.suggest(uc))

        # 4. Report
        support, conflicting = self._count_directions(statements)
        summary = self._build_summary(conflicts, resolutions, unresolved)

        return ConflictReport(
            conflicts=conflicts,
            resolutions=resolutions,
            unresolved=unresolved,
            suggested_strategies=strategies,
            supporting_count=support,
            conflicting_count=conflicting,
            resolution_summary=summary,
        )

    def detect_only(
        self,
        statements: Sequence[EvidenceStatement],
    ) -> list[EvidenceConflict]:
        """Only detect conflicts without attempting resolution."""
        return self._detector.detect(statements)

    @staticmethod
    def _count_directions(
        statements: Sequence[EvidenceStatement],
    ) -> tuple[int, int]:
        """Count statements supporting vs opposing the majority direction."""
        dir_counts: dict[Optional[EvidenceDirection], int] = defaultdict(int)
        for s in statements:
            dir_counts[s.evidence_direction] += 1

        if not dir_counts:
            return 0, 0

        majority = max(
            (d for d in dir_counts if d is not None),
            key=lambda d: dir_counts[d],
            default=None,
        )
        if majority is None:
            return len(statements), 0

        opposite = _OPPOSING_DIRECTIONS.get(majority)
        supporting = dir_counts.get(majority, 0)
        conflicting = dir_counts.get(opposite, 0) if opposite else 0

        return supporting, conflicting

    @staticmethod
    def _build_summary(
        conflicts: list[EvidenceConflict],
        resolutions: list[ConflictResolution],
        unresolved: list[EvidenceConflict],
    ) -> str:
        total = len(conflicts)
        resolved_count = sum(1 for r in resolutions if r.resolved)
        parts = [f"{total} conflict(s) detected."]
        if resolved_count > 0:
            parts.append(f"{resolved_count} resolved via authority/consensus.")
        if unresolved:
            parts.append(
                f"{len(unresolved)} unresolved — flagged for human review."
            )
        return " ".join(parts)
