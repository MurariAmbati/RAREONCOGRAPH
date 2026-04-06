"""
Human-readable clinical narrative generator.

Uses template-based text generation to produce structured clinical
narratives covering drug sensitivity, resistance, biomarker significance,
prognosis, and clinical trial recommendations.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional, Sequence

from rareoncograph.constants import AMPTier, EvidenceDirection, EvidenceTier

if TYPE_CHECKING:
    from rareoncograph.evidence.synthesis.evidence_synthesizer import TherapeuticImplication

logger = logging.getLogger(__name__)


# ── Narrative data structures ────────────────────────────────────────────────

@dataclass
class NarrativeSection:
    """One section of a clinical narrative."""
    heading: str
    body: str
    evidence_tier: str = ""
    confidence_label: str = ""
    priority: int = 0         # lower = higher priority


@dataclass
class ClinicalNarrative:
    """Complete clinical narrative for an evidence implication."""
    title: str
    sections: list[NarrativeSection] = field(default_factory=list)
    one_liner: str = ""
    full_text: str = ""


# ── Template fragments ───────────────────────────────────────────────────────

_SENSITIVITY_TEMPLATES: dict[str, str] = {
    "fda_approved": (
        "{gene} {variant} in {disease} is associated with sensitivity to {drug}. "
        "This is an FDA-approved indication ({indication}). "
        "Evidence tier: {tier}. Confidence: {confidence}."
    ),
    "guideline": (
        "{gene} {variant} in {disease} may respond to {drug} based on "
        "professional guideline recommendations (NCCN category {nccn_category}). "
        "Evidence tier: {tier}. Confidence: {confidence}."
    ),
    "clinical_evidence": (
        "Clinical evidence suggests that {gene} {variant} in {disease} "
        "may predict sensitivity to {drug}. {n_sources} source(s) support "
        "this association. Evidence tier: {tier}. Confidence: {confidence}."
    ),
    "preclinical": (
        "Preclinical data suggest that {gene} {variant}-altered tumors may "
        "respond to {drug}. Clinical validation is needed. "
        "Evidence tier: {tier}. Confidence: {confidence}."
    ),
    "pathway_inferred": (
        "{gene} {variant} activates the {pathway} pathway, which may confer "
        "sensitivity to {drug}. This is a mechanistic inference; prospective "
        "clinical data are limited. Evidence tier: {tier}. Confidence: {confidence}."
    ),
}

_RESISTANCE_TEMPLATES: dict[str, str] = {
    "established": (
        "{gene} {variant} is associated with resistance to {drug} in {disease}. "
        "{n_sources} source(s) report this resistance mechanism. "
        "Evidence tier: {tier}. Confidence: {confidence}."
    ),
    "acquired": (
        "{gene} {variant} has been reported as an acquired resistance mechanism "
        "to {drug} in {disease}. Consider alternative therapeutic strategies. "
        "Evidence tier: {tier}."
    ),
    "predicted": (
        "Based on pathway analysis, {gene} {variant} may reduce sensitivity "
        "to {drug}. This is a computational prediction requiring clinical validation."
    ),
}

_PROGNOSTIC_TEMPLATES: dict[str, str] = {
    "poor": (
        "{gene} {variant} is associated with poor prognosis in {disease}. "
        "{detail}. Evidence tier: {tier}. Confidence: {confidence}."
    ),
    "good": (
        "{gene} {variant} is associated with favorable prognosis in {disease}. "
        "{detail}. Evidence tier: {tier}. Confidence: {confidence}."
    ),
}

_BIOMARKER_TEMPLATE = (
    "{gene} {variant} is a {significance} biomarker in {disease}. "
    "{detail}. Evidence tier: {tier}."
)

_TRIAL_TEMPLATE = (
    "Clinical trial available: {trial_id} ({phase}). "
    "This trial targets {biomarker} with {drug} in {disease}. "
    "Status: {status}."
)

_CONFLICT_TEMPLATE = (
    "NOTE: Conflicting evidence exists for {gene} {variant} and {drug}. "
    "{n_supporting} source(s) support sensitivity, while {n_conflicting} "
    "source(s) suggest resistance. {resolution}"
)


# ── Confidence labels ────────────────────────────────────────────────────────

def _confidence_label(score: float) -> str:
    if score >= 0.80:
        return "high"
    if score >= 0.60:
        return "moderate"
    if score >= 0.35:
        return "low"
    return "very low"


def _tier_label(tier: Optional[AMPTier]) -> str:
    if tier is None:
        return "unclassified"
    labels = {
        AMPTier.TIER_IA: "Tier IA",
        AMPTier.TIER_IB: "Tier IB",
        AMPTier.TIER_IIC: "Tier IIC",
        AMPTier.TIER_IID: "Tier IID",
        AMPTier.TIER_III: "Tier III",
        AMPTier.TIER_IV: "Tier IV",
    }
    return labels.get(tier, tier.value)


# ── Main class ───────────────────────────────────────────────────────────────

class NarrativeGenerator:
    """Generate human-readable clinical narratives from evidence.

    Template-based generation for:
    - Drug sensitivity / response predictions
    - Drug resistance mechanisms
    - Biomarker significance
    - Prognostic implications
    - Clinical trial recommendations
    """

    def generate_implication_narrative(
        self,
        implication: TherapeuticImplication,
    ) -> ClinicalNarrative:
        """Generate a narrative for one therapeutic implication."""
        sections: list[NarrativeSection] = []
        gene = implication.gene
        variant = implication.variant or "alteration"
        disease = implication.disease or "this cancer type"
        drug = ", ".join(implication.drugs) if implication.drugs else "targeted therapy"

        tier = _tier_label(
            implication.tier_assignment.amp_tier if implication.tier_assignment else None
        )
        conf_score = (
            implication.confidence.posterior if implication.confidence else 0.0
        )
        confidence = _confidence_label(conf_score)

        n_sources = len(implication.statements)
        direction = implication.direction

        # Main therapeutic section
        if direction == EvidenceDirection.SUPPORTS_SENSITIVITY:
            section = self._sensitivity_section(
                gene, variant, disease, drug, tier, confidence,
                n_sources, implication,
            )
            sections.append(section)

        elif direction == EvidenceDirection.SUPPORTS_RESISTANCE:
            section = self._resistance_section(
                gene, variant, disease, drug, tier, confidence,
                n_sources, implication,
            )
            sections.append(section)

        elif direction in (EvidenceDirection.PROGNOSTIC_GOOD, EvidenceDirection.PROGNOSTIC_POOR):
            section = self._prognostic_section(
                gene, variant, disease, tier, confidence, direction,
            )
            sections.append(section)

        elif direction == EvidenceDirection.DIAGNOSTIC:
            body = _BIOMARKER_TEMPLATE.format(
                gene=gene, variant=variant, disease=disease,
                significance="diagnostic", detail="", tier=tier,
            )
            sections.append(NarrativeSection(
                heading="Diagnostic Biomarker",
                body=body,
                evidence_tier=tier,
                confidence_label=confidence,
                priority=2,
            ))

        else:
            # Generic biomarker
            body = _BIOMARKER_TEMPLATE.format(
                gene=gene, variant=variant, disease=disease,
                significance="clinically relevant",
                detail=f"{n_sources} evidence source(s)",
                tier=tier,
            )
            sections.append(NarrativeSection(
                heading="Biomarker Significance",
                body=body,
                evidence_tier=tier,
                confidence_label=confidence,
                priority=3,
            ))

        # Conflict section
        if implication.conflict_report and implication.conflict_report.has_conflicts:
            cr = implication.conflict_report
            body = _CONFLICT_TEMPLATE.format(
                gene=gene, variant=variant, drug=drug,
                n_supporting=cr.supporting_count,
                n_conflicting=cr.conflicting_count,
                resolution=cr.resolution_summary,
            )
            sections.append(NarrativeSection(
                heading="Conflicting Evidence",
                body=body,
                priority=5,
            ))

        # Actionability section
        if implication.actionability:
            act = implication.actionability
            sections.append(NarrativeSection(
                heading="Clinical Actionability",
                body=act.recommendation,
                priority=1 if act.actionability_category == "high" else 4,
            ))

        sections.sort(key=lambda s: s.priority)

        title = f"{gene} {variant} — {drug}" if implication.drugs else f"{gene} {variant}"
        one_liner = sections[0].body[:200] if sections else ""
        full_text = "\n\n".join(
            f"### {s.heading}\n{s.body}" for s in sections
        )

        return ClinicalNarrative(
            title=title,
            sections=sections,
            one_liner=one_liner,
            full_text=full_text,
        )

    def generate_summary(
        self,
        disease: str,
        implications: Sequence[TherapeuticImplication],
        actionable_count: int,
        conflict_count: int,
    ) -> str:
        """Generate an overall summary narrative."""
        parts: list[str] = []

        parts.append(f"## Evidence Summary for {disease or 'Unknown Disease'}")
        parts.append("")
        parts.append(
            f"**{len(implications)} therapeutic implication(s)** identified from "
            f"multi-source evidence analysis."
        )

        if actionable_count > 0:
            parts.append(
                f"**{actionable_count} actionable finding(s)** with FDA-approved "
                "therapies or strong guideline support."
            )

        if conflict_count > 0:
            parts.append(
                f"**{conflict_count} evidence conflict(s)** detected and analyzed."
            )

        # Top implications
        for impl in implications[:5]:
            drug_str = ", ".join(impl.drugs) if impl.drugs else "N/A"
            tier = "N/A"
            if impl.tier_assignment:
                tier = _tier_label(impl.tier_assignment.amp_tier)
            category = "N/A"
            if impl.actionability:
                category = impl.actionability.actionability_category

            parts.append(
                f"- **{impl.gene} {impl.variant}** → {drug_str} "
                f"({tier}, actionability: {category})"
            )

        if len(implications) > 5:
            parts.append(f"- ... and {len(implications) - 5} more implication(s)")

        return "\n".join(parts)

    # -- Section generators ---------------------------------------------------

    def _sensitivity_section(
        self,
        gene: str,
        variant: str,
        disease: str,
        drug: str,
        tier: str,
        confidence: str,
        n_sources: int,
        impl: TherapeuticImplication,
    ) -> NarrativeSection:
        """Generate sensitivity narrative section."""
        # Choose template based on actionability
        template_key = "clinical_evidence"
        indication = ""
        nccn_category = ""

        if impl.actionability:
            if impl.actionability.fda_approval.is_approved:
                template_key = "fda_approved"
                indication = impl.actionability.fda_approval.indication
            elif impl.actionability.guideline.in_nccn:
                template_key = "guideline"
                nccn_category = impl.actionability.guideline.nccn_category

        if impl.tier_assignment and impl.tier_assignment.amp_tier in (
            AMPTier.TIER_IID,
        ):
            template_key = "preclinical"

        template = _SENSITIVITY_TEMPLATES[template_key]
        body = template.format(
            gene=gene,
            variant=variant,
            disease=disease,
            drug=drug,
            tier=tier,
            confidence=confidence,
            n_sources=n_sources,
            indication=indication,
            nccn_category=nccn_category,
            pathway="",
        )

        return NarrativeSection(
            heading="Drug Sensitivity",
            body=body,
            evidence_tier=tier,
            confidence_label=confidence,
            priority=0,
        )

    @staticmethod
    def _resistance_section(
        gene: str,
        variant: str,
        disease: str,
        drug: str,
        tier: str,
        confidence: str,
        n_sources: int,
        impl: TherapeuticImplication,
    ) -> NarrativeSection:
        """Generate resistance narrative section."""
        template = _RESISTANCE_TEMPLATES["established"]
        body = template.format(
            gene=gene,
            variant=variant,
            disease=disease,
            drug=drug,
            tier=tier,
            confidence=confidence,
            n_sources=n_sources,
        )

        return NarrativeSection(
            heading="Drug Resistance",
            body=body,
            evidence_tier=tier,
            confidence_label=confidence,
            priority=1,
        )

    @staticmethod
    def _prognostic_section(
        gene: str,
        variant: str,
        disease: str,
        tier: str,
        confidence: str,
        direction: EvidenceDirection,
    ) -> NarrativeSection:
        """Generate prognostic narrative section."""
        if direction == EvidenceDirection.PROGNOSTIC_POOR:
            template = _PROGNOSTIC_TEMPLATES["poor"]
            detail = "Consider more aggressive therapeutic strategies"
        else:
            template = _PROGNOSTIC_TEMPLATES["good"]
            detail = "May indicate favorable treatment response"

        body = template.format(
            gene=gene,
            variant=variant,
            disease=disease,
            tier=tier,
            confidence=confidence,
            detail=detail,
        )

        return NarrativeSection(
            heading="Prognostic Significance",
            body=body,
            evidence_tier=tier,
            confidence_label=confidence,
            priority=2,
        )
