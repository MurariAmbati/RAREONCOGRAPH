"""
AMP/ASCO/CAP evidence tier calculator.

Implements the joint consensus four-tier system (I–IV with sub-tiers)
for somatic variant interpretation. Considers evidence level (A–D),
clinical significance, variant classification, and disease-match quality
to assign a definitive tier.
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


# ── Evidence-level mapping (source-specific) ─────────────────────────────────

# CIViC evidence levels → generic A-D
_CIVIC_LEVEL_MAP: dict[str, str] = {
    "A": "A",
    "B": "B",
    "C": "C",
    "D": "D",
    "E": "D",
}

# ClinGen classification → generic A-D
_CLINGEN_MAP: dict[str, str] = {
    "Definitive": "A",
    "Strong": "A",
    "Moderate": "B",
    "Limited": "C",
    "No Known": "D",
    "Refuted": "D",
    "Disputed": "D",
}

# AMP tier mapping from evidence level + clinical significance
_TIER_MATRIX: dict[tuple[str, str], AMPTier] = {
    # (evidence_level, significance_category) -> AMPTier
    ("A", "therapeutic_fda"):       AMPTier.TIER_IA,
    ("A", "therapeutic_guideline"): AMPTier.TIER_IA,
    ("A", "therapeutic_standard"):  AMPTier.TIER_IB,
    ("B", "therapeutic_fda"):       AMPTier.TIER_IB,
    ("B", "therapeutic_guideline"): AMPTier.TIER_IB,
    ("B", "therapeutic_standard"):  AMPTier.TIER_IB,
    ("A", "therapeutic_offlabel"):  AMPTier.TIER_IIC,
    ("B", "therapeutic_offlabel"):  AMPTier.TIER_IIC,
    ("C", "therapeutic_fda"):       AMPTier.TIER_IIC,
    ("C", "therapeutic_guideline"): AMPTier.TIER_IIC,
    ("C", "therapeutic_standard"):  AMPTier.TIER_IIC,
    ("C", "therapeutic_offlabel"):  AMPTier.TIER_IID,
    ("D", "therapeutic_fda"):       AMPTier.TIER_IID,
    ("D", "therapeutic_guideline"): AMPTier.TIER_IID,
    ("D", "therapeutic_standard"):  AMPTier.TIER_IID,
    ("D", "therapeutic_offlabel"):  AMPTier.TIER_IID,
    ("A", "prognostic"):            AMPTier.TIER_IB,
    ("B", "prognostic"):            AMPTier.TIER_IIC,
    ("C", "prognostic"):            AMPTier.TIER_IID,
    ("D", "prognostic"):            AMPTier.TIER_III,
    ("A", "diagnostic"):            AMPTier.TIER_IB,
    ("B", "diagnostic"):            AMPTier.TIER_IIC,
    ("C", "diagnostic"):            AMPTier.TIER_IID,
    ("D", "diagnostic"):            AMPTier.TIER_III,
}

_AMP_ORDER: dict[AMPTier, int] = {
    AMPTier.TIER_IA: 0,
    AMPTier.TIER_IB: 1,
    AMPTier.TIER_IIC: 2,
    AMPTier.TIER_IID: 3,
    AMPTier.TIER_III: 4,
    AMPTier.TIER_IV: 5,
}


# ── Clinical significance categories ─────────────────────────────────────────

_SIGNIFICANCE_KEYWORDS: dict[str, list[str]] = {
    "therapeutic_fda": ["fda-approved", "fda approved", "approved therapy"],
    "therapeutic_guideline": ["nccn", "guideline", "standard of care", "category 1"],
    "therapeutic_standard": ["well-powered", "phase iii", "phase 3", "randomized"],
    "therapeutic_offlabel": ["off-label", "case study", "case report", "phase i",
                             "phase ii", "phase 1", "phase 2", "preclinical"],
    "prognostic": ["prognostic", "prognosis", "survival", "outcome"],
    "diagnostic": ["diagnostic", "pathognomonic", "biomarker"],
}


def _classify_significance(stmt: EvidenceStatement) -> str:
    """Classify clinical significance into a category for tier assignment."""
    text = (
        f"{stmt.clinical_significance} {stmt.evidence_type} {stmt.description}"
    ).lower()

    # Check from most specific to least
    for category, keywords in _SIGNIFICANCE_KEYWORDS.items():
        for kw in keywords:
            if kw in text:
                return category

    # Fall back to evidence_type
    etype = stmt.evidence_type.lower()
    if "predictive" in etype or "therapeutic" in etype:
        return "therapeutic_offlabel"
    if "prognostic" in etype:
        return "prognostic"
    if "diagnostic" in etype:
        return "diagnostic"

    return "therapeutic_offlabel"


def _normalize_evidence_level(stmt: EvidenceStatement) -> str:
    """Normalize source-specific evidence level to A–D."""
    level = (stmt.evidence_level or "").strip()

    if stmt.source == DataSource.CIVIC:
        return _CIVIC_LEVEL_MAP.get(level, "D")
    if stmt.source == DataSource.CLINGEN:
        return _CLINGEN_MAP.get(level, "D")

    # Generic mapping
    level_upper = level.upper()
    if level_upper in ("A", "1", "LEVEL_1"):
        return "A"
    if level_upper in ("B", "2", "LEVEL_2"):
        return "B"
    if level_upper in ("C", "3", "LEVEL_3"):
        return "C"
    return "D"


# ── Data structures ──────────────────────────────────────────────────────────

@dataclass
class TierAssignment:
    """Result of tier calculation for one evidence group."""
    gene: str
    variant: str
    disease: str
    amp_tier: AMPTier
    evidence_level: str           # A-D
    significance_category: str
    contributing_statements: int
    strongest_source: DataSource
    confidence: float
    sub_tier_detail: str = ""    # e.g. "IA" "IB" "IIC" "IID"
    rationale: str = ""


@dataclass
class TierCalculationResult:
    """Aggregate tier calculation for multiple variants."""
    assignments: list[TierAssignment] = field(default_factory=list)
    tier_distribution: dict[str, int] = field(default_factory=dict)
    actionable_count: int = 0     # Tier I + II
    uncertain_count: int = 0      # Tier III
    benign_count: int = 0         # Tier IV


# ── Disease match quality adjustment ─────────────────────────────────────────

_DISEASE_MATCH_ADJUSTMENTS: dict[str, int] = {
    "exact": 0,       # no penalty
    "parent": 1,      # demote by 1 sub-tier
    "sibling": 1,
    "tissue": 2,      # demote by 2 sub-tiers
    "broad": 2,
    "none": 3,
}


def _demote_tier(tier: AMPTier, steps: int) -> AMPTier:
    """Demote an AMP tier by N steps."""
    order = sorted(_AMP_ORDER.items(), key=lambda x: x[1])
    current_idx = _AMP_ORDER.get(tier, 5)
    new_idx = min(current_idx + steps, len(order) - 1)
    for t, i in order:
        if i == new_idx:
            return t
    return AMPTier.TIER_IV


# ── Main class ───────────────────────────────────────────────────────────────

class TierCalculator:
    """Compute AMP/ASCO/CAP evidence tiers for somatic variant interpretation.

    The calculator implements the four-tier framework:
    - **Tier I (Strong clinical significance)**: IA = FDA-approved
      companion diagnostics; IB = well-powered studies, standard of care.
    - **Tier II (Potential clinical significance)**: IIC = FDA-approved,
      off-label; IID = preclinical or case studies.
    - **Tier III**: Variants of unknown clinical significance.
    - **Tier IV**: Benign or likely benign.

    Disease-match quality and variant classification further refine tiers.
    """

    def __init__(
        self,
        *,
        disease_match_type: str = "exact",
        variant_classification: Optional[str] = None,
    ) -> None:
        self._disease_match_type = disease_match_type
        self._variant_classification = variant_classification

    def calculate(
        self,
        statements: Sequence[EvidenceStatement],
        *,
        disease_match_type: Optional[str] = None,
    ) -> TierCalculationResult:
        """Calculate AMP tiers for a set of evidence statements.

        Groups by gene-variant-disease triplet, assigns tiers per group,
        and returns aggregated results.
        """
        match_type = disease_match_type or self._disease_match_type
        groups: dict[str, list[EvidenceStatement]] = defaultdict(list)
        for stmt in statements:
            key = f"{stmt.gene.upper()}|{stmt.variant.upper()}|{stmt.disease.upper()}"
            groups[key].append(stmt)

        assignments: list[TierAssignment] = []
        for key, group in groups.items():
            assignment = self._calculate_group(group, match_type)
            assignments.append(assignment)

        assignments.sort(key=lambda a: _AMP_ORDER.get(a.amp_tier, 99))

        dist: dict[str, int] = defaultdict(int)
        actionable = 0
        uncertain = 0
        benign = 0
        for a in assignments:
            dist[a.amp_tier.value] += 1
            rank = _AMP_ORDER[a.amp_tier]
            if rank <= 3:  # Tier I or II
                actionable += 1
            elif rank == 4:  # Tier III
                uncertain += 1
            else:
                benign += 1

        return TierCalculationResult(
            assignments=assignments,
            tier_distribution=dict(dist),
            actionable_count=actionable,
            uncertain_count=uncertain,
            benign_count=benign,
        )

    def calculate_single(
        self,
        statement: EvidenceStatement,
        *,
        disease_match_type: Optional[str] = None,
    ) -> TierAssignment:
        """Calculate tier for a single evidence statement."""
        result = self.calculate([statement], disease_match_type=disease_match_type)
        return result.assignments[0]

    def _calculate_group(
        self,
        group: list[EvidenceStatement],
        match_type: str,
    ) -> TierAssignment:
        """Assign an AMP tier to a group of statements for one triplet."""
        # Use the strongest evidence level and best significance
        best_level = "D"
        best_sig = "therapeutic_offlabel"
        best_source = group[0].source

        level_rank = {"A": 0, "B": 1, "C": 2, "D": 3}

        for stmt in group:
            level = _normalize_evidence_level(stmt)
            sig = _classify_significance(stmt)
            if level_rank.get(level, 3) < level_rank.get(best_level, 3):
                best_level = level
                best_source = stmt.source
            # Prefer therapeutic over prognostic over diagnostic
            if "fda" in sig and "fda" not in best_sig:
                best_sig = sig
            elif "guideline" in sig and "fda" not in best_sig:
                best_sig = sig
            elif "standard" in sig and "fda" not in best_sig and "guideline" not in best_sig:
                best_sig = sig

        # Look up base tier
        base_tier = _TIER_MATRIX.get(
            (best_level, best_sig), AMPTier.TIER_III
        )

        # Check for explicit "benign" or "likely benign" classification
        if self._variant_classification:
            cls_lower = self._variant_classification.lower()
            if "benign" in cls_lower:
                base_tier = AMPTier.TIER_IV

        for stmt in group:
            cls_sig = stmt.clinical_significance.lower()
            if "benign" in cls_sig and "pathogenic" not in cls_sig:
                base_tier = AMPTier.TIER_IV
                break

        # Apply disease-match demotion
        demotion = _DISEASE_MATCH_ADJUSTMENTS.get(match_type, 0)
        final_tier = _demote_tier(base_tier, demotion)

        # Confidence based on number of supporting statements and their ratings
        ratings = [s.rating for s in group if s.rating]
        avg_rating = sum(ratings) / len(ratings) if ratings else 2.5
        confidence = min(1.0, (avg_rating / 5.0) * (1.0 - demotion * 0.1) * min(1.0, len(group) * 0.3))

        gene = group[0].gene
        variant = group[0].variant
        disease = group[0].disease

        sub_tier = final_tier.value.replace("tier_", "").upper()

        rationale_parts = [
            f"Evidence level {best_level}",
            f"significance: {best_sig}",
            f"disease match: {match_type}",
            f"from {len(group)} statement(s)",
        ]
        if demotion > 0:
            rationale_parts.append(f"demoted {demotion} step(s) for disease mismatch")

        return TierAssignment(
            gene=gene,
            variant=variant,
            disease=disease,
            amp_tier=final_tier,
            evidence_level=best_level,
            significance_category=best_sig,
            contributing_statements=len(group),
            strongest_source=best_source,
            confidence=confidence,
            sub_tier_detail=sub_tier,
            rationale="; ".join(rationale_parts),
        )

    # -- Convenience predicates -----------------------------------------------

    @staticmethod
    def is_actionable(tier: AMPTier) -> bool:
        """Tier I or II = clinically actionable."""
        return _AMP_ORDER.get(tier, 99) <= 3

    @staticmethod
    def is_uncertain(tier: AMPTier) -> bool:
        return tier == AMPTier.TIER_III

    @staticmethod
    def is_benign(tier: AMPTier) -> bool:
        return tier == AMPTier.TIER_IV

    @staticmethod
    def tier_label(tier: AMPTier) -> str:
        """Human-readable tier label."""
        labels = {
            AMPTier.TIER_IA: "Tier IA – Strong Clinical Significance (FDA-approved)",
            AMPTier.TIER_IB: "Tier IB – Strong Clinical Significance (Standard of care)",
            AMPTier.TIER_IIC: "Tier IIC – Potential Clinical Significance (FDA off-label)",
            AMPTier.TIER_IID: "Tier IID – Potential Clinical Significance (Preclinical/Case)",
            AMPTier.TIER_III: "Tier III – Unknown Clinical Significance",
            AMPTier.TIER_IV: "Tier IV – Benign / Likely Benign",
        }
        return labels.get(tier, tier.value)
