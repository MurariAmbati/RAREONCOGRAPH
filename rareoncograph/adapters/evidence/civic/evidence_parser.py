"""
CIViC evidence parser.

Parses raw CIViC evidence items into structured evidence statements,
handling evidence levels (A–E), types (Predictive, Diagnostic, …),
directions (Supports / Does Not Support), and significance values.
Produces intermediate parsed representations used by transformers.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum, unique
from typing import Optional, Sequence

from rareoncograph.adapters.evidence.civic.models import (
    CIViCAssertion,
    CIViCEvidenceDirection,
    CIViCEvidenceItem,
    CIViCEvidenceLevel,
    CIViCEvidenceSignificance,
    CIViCEvidenceType,
)

logger = logging.getLogger(__name__)


# ── Parsed output structures ────────────────────────────────────────────────

@unique
class ParsedClinicalAction(str, Enum):
    """Inferred clinical action from evidence."""
    SENSITIVE = "sensitive"
    RESISTANT = "resistant"
    ADVERSE = "adverse"
    PROGNOSTIC_GOOD = "prognostic_good"
    PROGNOSTIC_POOR = "prognostic_poor"
    DIAGNOSTIC = "diagnostic"
    PREDISPOSING = "predisposing"
    ONCOGENIC = "oncogenic"
    FUNCTIONAL = "functional"
    UNCERTAIN = "uncertain"


@dataclass
class ParsedEvidenceStatement:
    """Intermediate representation of a parsed CIViC evidence item."""
    civic_id: int
    gene: str
    variant: str
    disease: str
    disease_doid: Optional[str] = None
    evidence_type: str = ""
    evidence_level: str = ""
    evidence_direction: str = ""
    significance: str = ""
    clinical_action: ParsedClinicalAction = ParsedClinicalAction.UNCERTAIN
    drugs: list[str] = field(default_factory=list)
    drug_interaction_type: Optional[str] = None
    pubmed_id: Optional[str] = None
    source_title: str = ""
    rating: Optional[int] = None
    status: str = ""
    is_negative: bool = False
    confidence_weight: float = 0.0


# ── Level → weight mapping ──────────────────────────────────────────────────

_LEVEL_WEIGHTS: dict[str, float] = {
    CIViCEvidenceLevel.A.value: 1.0,
    CIViCEvidenceLevel.B.value: 0.8,
    CIViCEvidenceLevel.C.value: 0.5,
    CIViCEvidenceLevel.D.value: 0.3,
    CIViCEvidenceLevel.E.value: 0.1,
}

# ── Significance → action mapping ───────────────────────────────────────────

_PREDICTIVE_ACTION_MAP: dict[str, ParsedClinicalAction] = {
    CIViCEvidenceSignificance.SENSITIVITY_RESPONSE.value: ParsedClinicalAction.SENSITIVE,
    CIViCEvidenceSignificance.RESISTANCE.value: ParsedClinicalAction.RESISTANT,
    CIViCEvidenceSignificance.ADVERSE_RESPONSE.value: ParsedClinicalAction.ADVERSE,
    CIViCEvidenceSignificance.REDUCED_SENSITIVITY.value: ParsedClinicalAction.RESISTANT,
}

_PROGNOSTIC_ACTION_MAP: dict[str, ParsedClinicalAction] = {
    CIViCEvidenceSignificance.BETTER_OUTCOME.value: ParsedClinicalAction.PROGNOSTIC_GOOD,
    CIViCEvidenceSignificance.POOR_OUTCOME.value: ParsedClinicalAction.PROGNOSTIC_POOR,
}


def _infer_clinical_action(
    evidence_type: str,
    significance: str,
    direction: str,
) -> ParsedClinicalAction:
    """Derive the clinical action implied by evidence type + significance."""
    is_opposing = direction == CIViCEvidenceDirection.DOES_NOT_SUPPORT.value

    if evidence_type == CIViCEvidenceType.PREDICTIVE.value:
        action = _PREDICTIVE_ACTION_MAP.get(significance, ParsedClinicalAction.UNCERTAIN)
        if is_opposing and action == ParsedClinicalAction.SENSITIVE:
            return ParsedClinicalAction.RESISTANT
        if is_opposing and action == ParsedClinicalAction.RESISTANT:
            return ParsedClinicalAction.SENSITIVE
        return action

    if evidence_type == CIViCEvidenceType.PROGNOSTIC.value:
        action = _PROGNOSTIC_ACTION_MAP.get(significance, ParsedClinicalAction.UNCERTAIN)
        if is_opposing and action == ParsedClinicalAction.PROGNOSTIC_GOOD:
            return ParsedClinicalAction.PROGNOSTIC_POOR
        if is_opposing and action == ParsedClinicalAction.PROGNOSTIC_POOR:
            return ParsedClinicalAction.PROGNOSTIC_GOOD
        return action

    if evidence_type == CIViCEvidenceType.DIAGNOSTIC.value:
        return ParsedClinicalAction.DIAGNOSTIC

    if evidence_type == CIViCEvidenceType.PREDISPOSING.value:
        return ParsedClinicalAction.PREDISPOSING

    if evidence_type == CIViCEvidenceType.ONCOGENIC.value:
        return ParsedClinicalAction.ONCOGENIC

    if evidence_type == CIViCEvidenceType.FUNCTIONAL.value:
        return ParsedClinicalAction.FUNCTIONAL

    return ParsedClinicalAction.UNCERTAIN


def _compute_confidence_weight(
    level: str,
    rating: Optional[int],
    direction: str,
) -> float:
    """Compute a confidence weight from evidence level and community rating."""
    base = _LEVEL_WEIGHTS.get(level, 0.1)
    if rating is not None and 1 <= rating <= 5:
        base *= rating / 5.0
    if direction == CIViCEvidenceDirection.DOES_NOT_SUPPORT.value:
        base *= 0.7  # negative evidence down-weighted
    return round(base, 4)


# ── Public API ───────────────────────────────────────────────────────────────

class CIViCEvidenceParser:
    """Parse CIViC evidence items into structured statements."""

    def parse_evidence_item(
        self,
        item: CIViCEvidenceItem,
        gene_name: str = "",
        variant_name: str = "",
    ) -> ParsedEvidenceStatement:
        """Parse a single evidence item into a structured statement."""
        disease_name = item.disease.name if item.disease else ""
        disease_doid = item.disease.doid if item.disease else None
        ev_type = item.evidence_type.value if isinstance(item.evidence_type, Enum) else str(item.evidence_type)
        ev_level = item.evidence_level.value if isinstance(item.evidence_level, Enum) else str(item.evidence_level)
        ev_dir = item.evidence_direction.value if isinstance(item.evidence_direction, Enum) else str(item.evidence_direction)
        sig = item.significance.value if isinstance(item.significance, Enum) else str(item.significance)

        drugs = [t.name for t in item.therapies]
        pubmed_id = item.source.pubmed_id if item.source else None
        source_title = item.source.title if item.source else ""
        is_negative = ev_dir == CIViCEvidenceDirection.DOES_NOT_SUPPORT.value

        clinical_action = _infer_clinical_action(ev_type, sig, ev_dir)
        confidence = _compute_confidence_weight(ev_level, item.rating, ev_dir)

        mp_name = item.molecular_profile.name if item.molecular_profile else ""
        resolved_variant = variant_name or mp_name

        return ParsedEvidenceStatement(
            civic_id=item.id,
            gene=gene_name,
            variant=resolved_variant,
            disease=disease_name,
            disease_doid=disease_doid,
            evidence_type=ev_type,
            evidence_level=ev_level,
            evidence_direction=ev_dir,
            significance=sig,
            clinical_action=clinical_action,
            drugs=drugs,
            drug_interaction_type=item.therapy_interaction_type,
            pubmed_id=pubmed_id,
            source_title=source_title,
            rating=item.rating,
            status=item.status.value if isinstance(item.status, Enum) else str(item.status),
            is_negative=is_negative,
            confidence_weight=confidence,
        )

    def parse_evidence_items(
        self,
        items: Sequence[CIViCEvidenceItem],
        gene_name: str = "",
        variant_name: str = "",
    ) -> list[ParsedEvidenceStatement]:
        """Parse a batch of evidence items."""
        parsed: list[ParsedEvidenceStatement] = []
        for item in items:
            try:
                parsed.append(self.parse_evidence_item(item, gene_name, variant_name))
            except Exception:
                logger.warning("Failed to parse CIViC evidence item %d", item.id, exc_info=True)
        return parsed

    def filter_by_level(
        self,
        statements: Sequence[ParsedEvidenceStatement],
        min_level: str = "E",
    ) -> list[ParsedEvidenceStatement]:
        """Filter parsed statements by minimum evidence level (A is strongest)."""
        ordered = ["A", "B", "C", "D", "E"]
        try:
            cutoff = ordered.index(min_level.upper())
        except ValueError:
            cutoff = len(ordered) - 1
        allowed = set(ordered[: cutoff + 1])
        return [s for s in statements if s.evidence_level in allowed]

    def filter_by_type(
        self,
        statements: Sequence[ParsedEvidenceStatement],
        evidence_types: Sequence[str],
    ) -> list[ParsedEvidenceStatement]:
        """Filter parsed statements by evidence-type names."""
        type_set = {t.lower() for t in evidence_types}
        return [s for s in statements if s.evidence_type.lower() in type_set]

    def filter_accepted(
        self,
        statements: Sequence[ParsedEvidenceStatement],
    ) -> list[ParsedEvidenceStatement]:
        """Keep only statements with accepted curation status."""
        return [s for s in statements if s.status == "accepted"]

    def group_by_action(
        self,
        statements: Sequence[ParsedEvidenceStatement],
    ) -> dict[ParsedClinicalAction, list[ParsedEvidenceStatement]]:
        """Group parsed statements by their inferred clinical action."""
        groups: dict[ParsedClinicalAction, list[ParsedEvidenceStatement]] = {}
        for s in statements:
            groups.setdefault(s.clinical_action, []).append(s)
        return groups

    def parse_assertion(
        self,
        assertion: CIViCAssertion,
    ) -> ParsedEvidenceStatement:
        """Parse a CIViC assertion into a high-level evidence statement."""
        disease_name = assertion.disease.name if assertion.disease else ""
        disease_doid = assertion.disease.doid if assertion.disease else None
        drugs = [t.name for t in assertion.therapies]
        mp_name = assertion.molecular_profile.name if assertion.molecular_profile else ""

        return ParsedEvidenceStatement(
            civic_id=assertion.id,
            gene="",
            variant=mp_name,
            disease=disease_name,
            disease_doid=disease_doid,
            evidence_type=assertion.assertion_type,
            evidence_level="A",  # assertions are curated aggregations
            evidence_direction=assertion.assertion_direction,
            significance=assertion.significance,
            clinical_action=_infer_clinical_action(
                assertion.assertion_type, assertion.significance, assertion.assertion_direction,
            ),
            drugs=drugs,
            rating=None,
            status=assertion.status,
            is_negative=False,
            confidence_weight=1.0,
        )
