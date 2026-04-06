"""
Clinical actionability scorer.

Rates how actionable a piece of evidence is for clinical decision-making.
Considers FDA approval status, NCCN guideline inclusion, clinical trial
availability, off-label evidence strength, and drug accessibility.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional, Sequence

from rareoncograph.constants import AMPTier, DataSource, EvidenceDirection, EvidenceTier
from rareoncograph.types import (
    ClinicalTrialInfo,
    ConfidenceScore,
    EvidenceStatement,
    GeneSymbol,
)

logger = logging.getLogger(__name__)


# ── Actionability dimension scores ───────────────────────────────────────────

@dataclass
class FDAApprovalScore:
    """FDA approval status for a drug-biomarker pair."""
    score: float = 0.0
    is_approved: bool = False
    is_companion_dx: bool = False
    indication: str = ""
    detail: str = ""


@dataclass
class GuidelineScore:
    """NCCN / professional guideline inclusion."""
    score: float = 0.0
    in_nccn: bool = False
    nccn_category: str = ""       # 1, 2A, 2B, 3
    other_guidelines: list[str] = field(default_factory=list)
    detail: str = ""


@dataclass
class TrialAvailabilityScore:
    """Clinical trial availability for the biomarker/drug."""
    score: float = 0.0
    matching_trials: int = 0
    phases: list[str] = field(default_factory=list)
    nearest_trial_id: str = ""
    detail: str = ""


@dataclass
class OffLabelScore:
    """Off-label evidence strength."""
    score: float = 0.0
    evidence_count: int = 0
    best_tier: Optional[AMPTier] = None
    detail: str = ""


@dataclass
class DrugAccessScore:
    """Drug accessibility considerations."""
    score: float = 0.0
    is_commercially_available: bool = True
    is_oral: bool = False
    has_expanded_access: bool = False
    detail: str = ""


@dataclass
class ActionabilityResult:
    """Complete actionability assessment."""
    composite_score: float
    fda_approval: FDAApprovalScore
    guideline: GuidelineScore
    trial_availability: TrialAvailabilityScore
    off_label: OffLabelScore
    drug_access: DrugAccessScore
    actionability_category: str     # high | moderate | low | none
    recommendation: str = ""
    caveats: list[str] = field(default_factory=list)


@dataclass
class BatchActionabilityResult:
    """Actionability results for multiple evidence items."""
    results: list[ActionabilityResult] = field(default_factory=list)
    max_score: float = 0.0
    actionable_count: int = 0
    top_recommendation: str = ""


# ── Known FDA approvals (partial, representative) ────────────────────────────

_FDA_APPROVED_PAIRS: dict[tuple[str, str], str] = {
    # (gene_or_biomarker, drug) -> indication
    ("BRAF V600E", "vemurafenib"): "Melanoma",
    ("BRAF V600E", "dabrafenib"): "Melanoma, NSCLC, ATC",
    ("BRAF V600E", "encorafenib"): "Melanoma, CRC",
    ("BRAF V600", "trametinib"): "Melanoma",
    ("ALK fusion", "crizotinib"): "NSCLC",
    ("ALK fusion", "alectinib"): "NSCLC",
    ("NTRK fusion", "larotrectinib"): "Tumor-agnostic",
    ("NTRK fusion", "entrectinib"): "Tumor-agnostic",
    ("RET fusion", "selpercatinib"): "NSCLC, MTC, Thyroid",
    ("RET fusion", "pralsetinib"): "NSCLC, MTC",
    ("BRCA1/2 mutation", "olaparib"): "Ovarian, Breast, Pancreatic, Prostate",
    ("BRCA1/2 mutation", "rucaparib"): "Ovarian, Prostate",
    ("BRCA1/2 mutation", "niraparib"): "Ovarian",
    ("BRCA1/2 mutation", "talazoparib"): "Breast",
    ("HER2+", "trastuzumab"): "Breast, Gastric",
    ("HER2+", "pertuzumab"): "Breast",
    ("ERBB2 amplification", "trastuzumab"): "Breast, Gastric",
    ("PIK3CA mutation", "alpelisib"): "Breast",
    ("MSI-H", "pembrolizumab"): "Tumor-agnostic",
    ("TMB-H", "pembrolizumab"): "Tumor-agnostic",
    ("EGFR mutation", "osimertinib"): "NSCLC",
    ("EGFR mutation", "erlotinib"): "NSCLC",
    ("CDK4 amplification", "palbociclib"): "Breast",
    ("FGFR2 fusion", "pemigatinib"): "Cholangiocarcinoma",
    ("FGFR2 fusion", "futibatinib"): "Cholangiocarcinoma",
    ("IDH1 R132H", "ivosidenib"): "AML, Cholangiocarcinoma",
    ("KIT mutation", "imatinib"): "GIST",
    ("BCR-ABL fusion", "imatinib"): "CML",
    ("EZH2 mutation", "tazemetostat"): "Follicular lymphoma",
    ("SMARCB1 loss", "tazemetostat"): "Epithelioid sarcoma",
}

# NCCN biomarker-drug pairs (representative)
_NCCN_PAIRS: dict[tuple[str, str], str] = {
    ("BRAF V600E", "dabrafenib+trametinib"): "1",
    ("NTRK fusion", "larotrectinib"): "2A",
    ("NTRK fusion", "entrectinib"): "2A",
    ("MSI-H", "pembrolizumab"): "2A",
    ("BRCA1/2 mutation", "olaparib"): "1",
    ("RET fusion", "selpercatinib"): "2A",
    ("EGFR mutation", "osimertinib"): "1",
    ("ALK fusion", "alectinib"): "1",
}


# ── Dimension weights ────────────────────────────────────────────────────────

_DIM_WEIGHTS = {
    "fda": 0.30,
    "guideline": 0.25,
    "trial": 0.20,
    "off_label": 0.15,
    "access": 0.10,
}


# ── Main class ───────────────────────────────────────────────────────────────

class ActionabilityScorer:
    """Score clinical actionability of evidence for treatment decisions.

    Five dimensions are scored and combined:
    1. FDA approval status
    2. NCCN professional guideline inclusion
    3. Clinical trial availability
    4. Off-label evidence strength
    5. Drug accessibility

    The composite score (0–1) yields an actionability category:
    - ≥0.70: **high** — directly actionable
    - ≥0.40: **moderate** — potentially actionable
    - ≥0.15: **low** — weak evidence, further investigation needed
    - <0.15: **none** — not actionable
    """

    def __init__(
        self,
        *,
        clinical_trials: Optional[Sequence[ClinicalTrialInfo]] = None,
    ) -> None:
        self._trials: list[ClinicalTrialInfo] = list(clinical_trials or [])

    def register_trials(self, trials: Sequence[ClinicalTrialInfo]) -> int:
        self._trials.extend(trials)
        return len(trials)

    def score(
        self,
        evidence: EvidenceStatement,
        *,
        case_disease: str = "",
    ) -> ActionabilityResult:
        """Score actionability of one evidence statement."""
        fda = self._score_fda(evidence)
        guide = self._score_guideline(evidence)
        trial = self._score_trial(evidence, case_disease)
        offlabel = self._score_off_label(evidence)
        access = self._score_access(evidence)

        composite = (
            _DIM_WEIGHTS["fda"] * fda.score
            + _DIM_WEIGHTS["guideline"] * guide.score
            + _DIM_WEIGHTS["trial"] * trial.score
            + _DIM_WEIGHTS["off_label"] * offlabel.score
            + _DIM_WEIGHTS["access"] * access.score
        )

        category = self._categorize(composite)
        recommendation = self._generate_recommendation(
            evidence, fda, guide, trial, category
        )
        caveats = self._identify_caveats(evidence, fda, guide, trial, case_disease)

        return ActionabilityResult(
            composite_score=composite,
            fda_approval=fda,
            guideline=guide,
            trial_availability=trial,
            off_label=offlabel,
            drug_access=access,
            actionability_category=category,
            recommendation=recommendation,
            caveats=caveats,
        )

    def score_batch(
        self,
        evidence_list: Sequence[EvidenceStatement],
        *,
        case_disease: str = "",
    ) -> BatchActionabilityResult:
        """Score actionability for multiple evidence items."""
        results: list[ActionabilityResult] = []
        for ev in evidence_list:
            results.append(self.score(ev, case_disease=case_disease))

        results.sort(key=lambda r: r.composite_score, reverse=True)
        max_score = results[0].composite_score if results else 0.0
        actionable = sum(1 for r in results if r.actionability_category in ("high", "moderate"))
        top_rec = results[0].recommendation if results else ""

        return BatchActionabilityResult(
            results=results,
            max_score=max_score,
            actionable_count=actionable,
            top_recommendation=top_rec,
        )

    # -- Dimension scorers ----------------------------------------------------

    def _score_fda(self, evidence: EvidenceStatement) -> FDAApprovalScore:
        """Check FDA approval for gene/variant + drug combinations."""
        gene = evidence.gene.upper()
        variant = evidence.variant.upper()

        for drug in evidence.drugs:
            drug_lower = drug.lower().strip()
            # Try (gene variant, drug) and (gene, drug)
            for biomarker_key in [
                f"{gene} {variant}",
                f"{gene} mutation",
                f"{gene} fusion",
                f"{gene} amplification",
                f"{gene}",
            ]:
                indication = _FDA_APPROVED_PAIRS.get((biomarker_key, drug_lower))
                if indication:
                    return FDAApprovalScore(
                        score=1.0,
                        is_approved=True,
                        is_companion_dx=True,
                        indication=indication,
                        detail=f"FDA-approved: {drug} for {biomarker_key} in {indication}",
                    )

        # Check clinical significance text for FDA keywords
        sig_lower = (evidence.clinical_significance + " " + evidence.description).lower()
        if "fda" in sig_lower and "approved" in sig_lower:
            return FDAApprovalScore(
                score=0.8, is_approved=True,
                detail="FDA approval mentioned in evidence text",
            )

        return FDAApprovalScore(score=0.0, detail="No FDA approval found")

    def _score_guideline(self, evidence: EvidenceStatement) -> GuidelineScore:
        """Check NCCN/professional guideline inclusion."""
        gene = evidence.gene.upper()
        variant = evidence.variant.upper()

        for drug in evidence.drugs:
            drug_lower = drug.lower().strip()
            for biomarker_key in [
                f"{gene} {variant}",
                f"{gene} mutation",
                f"{gene} fusion",
            ]:
                category = _NCCN_PAIRS.get((biomarker_key, drug_lower))
                if category:
                    score = {"1": 1.0, "2A": 0.85, "2B": 0.60, "3": 0.40}.get(category, 0.5)
                    return GuidelineScore(
                        score=score,
                        in_nccn=True,
                        nccn_category=category,
                        detail=f"NCCN category {category}: {drug} for {biomarker_key}",
                    )

        sig_lower = (evidence.clinical_significance + " " + evidence.description).lower()
        if "nccn" in sig_lower or "guideline" in sig_lower:
            return GuidelineScore(
                score=0.6, in_nccn=True,
                detail="Guideline mention in evidence text",
            )
        if "standard of care" in sig_lower:
            return GuidelineScore(
                score=0.5, in_nccn=False,
                detail="Standard of care mentioned",
            )

        return GuidelineScore(score=0.0, detail="No guideline inclusion found")

    def _score_trial(
        self,
        evidence: EvidenceStatement,
        case_disease: str,
    ) -> TrialAvailabilityScore:
        """Check for matching clinical trials."""
        gene = evidence.gene.upper()
        drugs = {d.lower().strip() for d in evidence.drugs}
        disease_lower = case_disease.lower()

        matching: list[ClinicalTrialInfo] = []
        for trial in self._trials:
            # Match by biomarker or intervention
            biomarker_match = any(gene in b.upper() for b in trial.biomarkers)
            drug_match = any(
                d in interv.lower() for d in drugs for interv in trial.interventions
            )
            disease_match = disease_lower and any(
                disease_lower in c.lower() for c in trial.conditions
            )
            status_ok = trial.status.lower() in (
                "recruiting", "active, not recruiting",
                "enrolling by invitation", "not yet recruiting",
            )
            if status_ok and (biomarker_match or drug_match) and (disease_match or not disease_lower):
                matching.append(trial)

        if not matching:
            return TrialAvailabilityScore(score=0.0, detail="No matching trials found")

        phases = sorted({t.phase for t in matching if t.phase})
        phase_score = 0.0
        for p in phases:
            p_lower = p.lower()
            if "3" in p_lower or "iii" in p_lower:
                phase_score = max(phase_score, 0.9)
            elif "2" in p_lower or "ii" in p_lower:
                phase_score = max(phase_score, 0.7)
            elif "1" in p_lower or "i" in p_lower:
                phase_score = max(phase_score, 0.5)

        return TrialAvailabilityScore(
            score=phase_score,
            matching_trials=len(matching),
            phases=phases,
            nearest_trial_id=matching[0].nct_id,
            detail=f"{len(matching)} trial(s): {', '.join(phases)}",
        )

    @staticmethod
    def _score_off_label(evidence: EvidenceStatement) -> OffLabelScore:
        """Score off-label evidence strength."""
        if not evidence.drugs:
            return OffLabelScore(score=0.0, detail="No drug associated")

        amp = evidence.amp_tier
        if amp is None:
            # Infer from tier
            tier_scores = {
                EvidenceTier.CURATED_DIRECT: 0.7,
                EvidenceTier.CURATED_TRANSFERRED: 0.5,
                EvidenceTier.LITERATURE_DIRECT: 0.4,
                EvidenceTier.LITERATURE_DONOR: 0.3,
                EvidenceTier.MECHANISTIC: 0.25,
                EvidenceTier.PRECLINICAL_DIRECT: 0.2,
            }
            score = tier_scores.get(evidence.tier, 0.1)
            return OffLabelScore(score=score, evidence_count=1, detail=f"Tier-inferred: {evidence.tier.value}")

        amp_scores = {
            AMPTier.TIER_IA: 0.9,
            AMPTier.TIER_IB: 0.8,
            AMPTier.TIER_IIC: 0.6,
            AMPTier.TIER_IID: 0.4,
            AMPTier.TIER_III: 0.15,
            AMPTier.TIER_IV: 0.0,
        }
        score = amp_scores.get(amp, 0.1)
        return OffLabelScore(
            score=score,
            evidence_count=1,
            best_tier=amp,
            detail=f"AMP tier {amp.value}",
        )

    @staticmethod
    def _score_access(evidence: EvidenceStatement) -> DrugAccessScore:
        """Score drug accessibility."""
        if not evidence.drugs:
            return DrugAccessScore(score=0.0, detail="No drug")

        # All drugs in our knowledge base are commercially available
        return DrugAccessScore(
            score=0.7,
            is_commercially_available=True,
            detail=f"Drug(s): {', '.join(evidence.drugs)}",
        )

    # -- Categorization and recommendation ------------------------------------

    @staticmethod
    def _categorize(score: float) -> str:
        if score >= 0.70:
            return "high"
        if score >= 0.40:
            return "moderate"
        if score >= 0.15:
            return "low"
        return "none"

    @staticmethod
    def _generate_recommendation(
        ev: EvidenceStatement,
        fda: FDAApprovalScore,
        guide: GuidelineScore,
        trial: TrialAvailabilityScore,
        category: str,
    ) -> str:
        parts: list[str] = []
        if category == "high":
            parts.append(f"{ev.gene} {ev.variant}: strongly actionable.")
            if fda.is_approved:
                parts.append(f"FDA-approved: {fda.indication}.")
            if guide.in_nccn:
                parts.append(f"NCCN category {guide.nccn_category}.")
        elif category == "moderate":
            parts.append(f"{ev.gene} {ev.variant}: potentially actionable.")
            if trial.matching_trials > 0:
                parts.append(f"Consider clinical trial ({trial.nearest_trial_id}).")
        elif category == "low":
            parts.append(f"{ev.gene} {ev.variant}: limited actionability.")
            parts.append("Further investigation recommended.")
        else:
            parts.append(f"{ev.gene} {ev.variant}: not currently actionable.")

        return " ".join(parts)

    @staticmethod
    def _identify_caveats(
        ev: EvidenceStatement,
        fda: FDAApprovalScore,
        guide: GuidelineScore,
        trial: TrialAvailabilityScore,
        case_disease: str,
    ) -> list[str]:
        caveats: list[str] = []
        if fda.is_approved and fda.indication:
            if case_disease and case_disease.lower() not in fda.indication.lower():
                caveats.append(
                    f"FDA approval is for {fda.indication}, not {case_disease}. "
                    "Off-label use considerations apply."
                )
        if ev.tier in (EvidenceTier.PRECLINICAL_DIRECT, EvidenceTier.PRECLINICAL_ANALOG):
            caveats.append("Evidence is preclinical only; clinical validation needed.")
        if ev.tier == EvidenceTier.COMPUTATIONAL:
            caveats.append("Evidence is computational/predicted; experimental validation required.")
        if not ev.drugs:
            caveats.append("No specific drug or therapy associated with this biomarker.")
        return caveats
