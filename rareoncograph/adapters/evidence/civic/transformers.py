"""
CIViC → RareOncoGraph type transformers.

Transforms CIViC evidence items and assertions into the canonical
:class:`EvidenceStatement` and :class:`PaperReference` types defined
in ``rareoncograph.types``. Maps CIViC evidence levels to the
:class:`EvidenceTier` enum.
"""

from __future__ import annotations

import logging
from typing import Optional, Sequence

from rareoncograph.adapters.evidence.civic.evidence_parser import (
    ParsedClinicalAction,
    ParsedEvidenceStatement,
)
from rareoncograph.adapters.evidence.civic.models import (
    CIViCAssertion,
    CIViCEvidenceItem,
    CIViCEvidenceLevel,
    CIViCSource,
)
from rareoncograph.constants import (
    AMPTier,
    DataSource,
    EvidenceDirection,
    EvidenceTier,
)
from rareoncograph.types import EvidenceStatement, PaperReference

logger = logging.getLogger(__name__)


# ── Evidence level → EvidenceTier mapping ────────────────────────────────────

_LEVEL_TO_TIER: dict[str, EvidenceTier] = {
    CIViCEvidenceLevel.A.value: EvidenceTier.CURATED_DIRECT,
    CIViCEvidenceLevel.B.value: EvidenceTier.CURATED_DIRECT,
    CIViCEvidenceLevel.C.value: EvidenceTier.LITERATURE_DIRECT,
    CIViCEvidenceLevel.D.value: EvidenceTier.PRECLINICAL_DIRECT,
    CIViCEvidenceLevel.E.value: EvidenceTier.COMPUTATIONAL,
}


# ── Clinical action → EvidenceDirection mapping ─────────────────────────────

_ACTION_TO_DIRECTION: dict[ParsedClinicalAction, EvidenceDirection] = {
    ParsedClinicalAction.SENSITIVE: EvidenceDirection.SUPPORTS_SENSITIVITY,
    ParsedClinicalAction.RESISTANT: EvidenceDirection.SUPPORTS_RESISTANCE,
    ParsedClinicalAction.ADVERSE: EvidenceDirection.SUPPORTS_RESISTANCE,
    ParsedClinicalAction.PROGNOSTIC_GOOD: EvidenceDirection.PROGNOSTIC_GOOD,
    ParsedClinicalAction.PROGNOSTIC_POOR: EvidenceDirection.PROGNOSTIC_POOR,
    ParsedClinicalAction.DIAGNOSTIC: EvidenceDirection.DIAGNOSTIC,
    ParsedClinicalAction.PREDISPOSING: EvidenceDirection.PREDISPOSING,
    ParsedClinicalAction.ONCOGENIC: EvidenceDirection.ONCOGENIC,
    ParsedClinicalAction.FUNCTIONAL: EvidenceDirection.ONCOGENIC,
    ParsedClinicalAction.UNCERTAIN: EvidenceDirection.UNCERTAIN,
}


# ── AMP level string → AMPTier mapping ──────────────────────────────────────

_AMP_LEVEL_MAP: dict[str, AMPTier] = {
    "Tier I - Level A": AMPTier.TIER_IA,
    "Tier I - Level B": AMPTier.TIER_IB,
    "Tier II - Level C": AMPTier.TIER_IIC,
    "Tier II - Level D": AMPTier.TIER_IID,
    "Tier III": AMPTier.TIER_III,
    "Tier IV": AMPTier.TIER_IV,
}


def map_evidence_level_to_tier(level: str) -> EvidenceTier:
    """Map a CIViC evidence level string (A–E) to an EvidenceTier."""
    return _LEVEL_TO_TIER.get(level, EvidenceTier.INSUFFICIENT)


def map_amp_level(amp_level: Optional[str]) -> Optional[AMPTier]:
    """Map a CIViC AMP level string to an AMPTier enum member."""
    if not amp_level:
        return None
    return _AMP_LEVEL_MAP.get(amp_level)


def transform_source_to_paper(source: CIViCSource) -> PaperReference:
    """Transform a CIViC source into a PaperReference."""
    authors = [a.strip() for a in source.author_string.split(",") if a.strip()] if source.author_string else []
    return PaperReference(
        pubmed_id=source.pubmed_id,
        pmc_id=source.pmc_id,
        title=source.title,
        authors=authors[:20],  # cap for sanity
        journal=source.full_journal_title or source.journal,
        year=source.publication_year,
        abstract=source.abstract,
    )


def transform_parsed_to_evidence(
    parsed: ParsedEvidenceStatement,
) -> EvidenceStatement:
    """Transform a parsed CIViC evidence statement into an EvidenceStatement."""
    tier = map_evidence_level_to_tier(parsed.evidence_level)
    direction = _ACTION_TO_DIRECTION.get(parsed.clinical_action, EvidenceDirection.UNCERTAIN)

    pubmed_ids = [parsed.pubmed_id] if parsed.pubmed_id else []

    return EvidenceStatement(
        source=DataSource.CIVIC,
        source_id=str(parsed.civic_id),
        disease=parsed.disease,
        disease_code=parsed.disease_doid,
        gene=parsed.gene,
        variant=parsed.variant,
        evidence_type=parsed.evidence_type.lower(),
        evidence_direction=direction,
        evidence_level=parsed.evidence_level,
        tier=tier,
        drugs=parsed.drugs,
        clinical_significance=parsed.significance,
        description=parsed.source_title,
        pubmed_ids=pubmed_ids,
        rating=parsed.rating,
        status=parsed.status,
    )


def transform_evidence_item(
    item: CIViCEvidenceItem,
    gene_name: str = "",
    variant_name: str = "",
) -> EvidenceStatement:
    """One-shot transform from a CIViCEvidenceItem to an EvidenceStatement."""
    from rareoncograph.adapters.evidence.civic.evidence_parser import CIViCEvidenceParser

    parser = CIViCEvidenceParser()
    parsed = parser.parse_evidence_item(item, gene_name, variant_name)
    return transform_parsed_to_evidence(parsed)


def transform_assertion(assertion: CIViCAssertion) -> EvidenceStatement:
    """Transform a CIViC assertion into an EvidenceStatement."""
    disease_name = assertion.disease.name if assertion.disease else ""
    disease_doid = assertion.disease.doid if assertion.disease else None
    drugs = [t.name for t in assertion.therapies]
    mp_name = assertion.molecular_profile.name if assertion.molecular_profile else ""

    amp = map_amp_level(assertion.amp_level)
    tier = EvidenceTier.CURATED_DIRECT

    return EvidenceStatement(
        source=DataSource.CIVIC,
        source_id=f"assertion:{assertion.id}",
        disease=disease_name,
        disease_code=disease_doid,
        gene="",
        variant=mp_name,
        evidence_type=assertion.assertion_type.lower(),
        evidence_direction=EvidenceDirection.UNCERTAIN,
        evidence_level="A",
        amp_tier=amp,
        tier=tier,
        drugs=drugs,
        clinical_significance=assertion.significance,
        description=assertion.description,
        status=assertion.status,
    )


def batch_transform_evidence_items(
    items: Sequence[CIViCEvidenceItem],
    gene_name: str = "",
    variant_name: str = "",
) -> list[EvidenceStatement]:
    """Transform a batch of CIViC evidence items."""
    results: list[EvidenceStatement] = []
    for item in items:
        try:
            results.append(transform_evidence_item(item, gene_name, variant_name))
        except Exception:
            logger.warning("Failed to transform CIViC evidence item %d", item.id, exc_info=True)
    return results


def batch_transform_assertions(
    assertions: Sequence[CIViCAssertion],
) -> list[EvidenceStatement]:
    """Transform a batch of CIViC assertions."""
    results: list[EvidenceStatement] = []
    for a in assertions:
        try:
            results.append(transform_assertion(a))
        except Exception:
            logger.warning("Failed to transform CIViC assertion %d", a.id, exc_info=True)
    return results
