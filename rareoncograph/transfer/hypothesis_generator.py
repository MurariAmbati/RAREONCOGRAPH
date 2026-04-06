"""
HypothesisGenerator — generate transfer hypotheses from donor–recipient pairs.

Types of hypothesis:
- Drug repurposing
- Biomarker transfer (predictive, prognostic, diagnostic)
- Pathway activation transfer
- Resistance mechanism transfer

Each hypothesis includes confidence, an evidence chain, and caveats.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence
from uuid import uuid4

import numpy as np
import torch

from rareoncograph.constants import AnalogType, EvidenceTier
from rareoncograph.types import (
    CaseInput,
    ConfidenceScore,
    DiseaseIdentity,
    DonorCandidate,
    EvidenceStatement,
    PaperReference,
    TransferHypothesis,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Hypothesis types
# ---------------------------------------------------------------------------

HYPOTHESIS_TYPES = {
    "drug_repurposing": "Transfer a drug indication from donor disease",
    "biomarker_predictive": "Transfer a predictive biomarker interpretation",
    "biomarker_prognostic": "Transfer a prognostic biomarker interpretation",
    "biomarker_diagnostic": "Transfer a diagnostic biomarker interpretation",
    "pathway_activation": "Transfer a pathway activation profile",
    "resistance_mechanism": "Transfer a known resistance mechanism",
}


@dataclass
class EvidenceChainLink:
    """A single link in an evidence chain connecting donor → recipient."""
    step: int
    description: str
    evidence_tier: EvidenceTier
    source_ids: list[str] = field(default_factory=list)
    confidence: float = 0.0


@dataclass
class HypothesisCaveat:
    """A caveat or limitation attached to a hypothesis."""
    category: str  # sample_size, model_only, off_label, age_mismatch, etc.
    description: str
    severity: str = "moderate"  # low, moderate, high, critical


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

class HypothesisGenerator:
    """Generate typed transfer hypotheses from donor–recipient pairs.

    For every (case, donor) pair the generator evaluates which hypothesis
    types apply, constructs evidence chains, attaches caveats, and returns
    a list of :class:`TransferHypothesis` objects ready for confidence
    estimation and ranking.
    """

    def __init__(
        self,
        min_evidence_for_drug: int = 2,
        min_evidence_for_biomarker: int = 1,
        min_pathway_overlap: int = 2,
        max_hypotheses_per_donor: int = 5,
        caveat_sample_size_threshold: int = 30,
    ) -> None:
        self.min_evidence_for_drug = min_evidence_for_drug
        self.min_evidence_for_biomarker = min_evidence_for_biomarker
        self.min_pathway_overlap = min_pathway_overlap
        self.max_hypotheses_per_donor = max_hypotheses_per_donor
        self.caveat_sample_threshold = caveat_sample_size_threshold

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def generate(
        self,
        case: CaseInput,
        disease: Optional[DiseaseIdentity],
        donors: Sequence[DonorCandidate],
        embeddings: Optional[dict[str, torch.Tensor]] = None,
        evidence_store: Optional[dict[str, list[EvidenceStatement]]] = None,
        paper_store: Optional[dict[str, list[PaperReference]]] = None,
    ) -> list[TransferHypothesis]:
        """Generate hypotheses across all donors for the given case."""

        all_hypotheses: list[TransferHypothesis] = []
        ev_store = evidence_store or {}
        p_store = paper_store or {}

        for donor in donors:
            donor_key = donor.disease.primary_name.lower()
            evidence = ev_store.get(donor_key, [])
            papers = p_store.get(donor_key, [])

            donor_hyps = self._generate_for_donor(
                case, disease, donor, evidence, papers, embeddings,
            )
            all_hypotheses.extend(donor_hyps[:self.max_hypotheses_per_donor])

        all_hypotheses = self._deduplicate(all_hypotheses)
        logger.info(
            "Generated %d hypotheses for case %s from %d donors",
            len(all_hypotheses), case.case_id, len(donors),
        )
        return all_hypotheses

    # ------------------------------------------------------------------ #
    # Per-donor generation
    # ------------------------------------------------------------------ #

    def _generate_for_donor(
        self,
        case: CaseInput,
        disease: Optional[DiseaseIdentity],
        donor: DonorCandidate,
        evidence: list[EvidenceStatement],
        papers: list[PaperReference],
        embeddings: Optional[dict[str, torch.Tensor]],
    ) -> list[TransferHypothesis]:
        hyps: list[TransferHypothesis] = []

        # Drug repurposing
        drug_hyps = self._drug_repurposing(case, disease, donor, evidence, papers)
        hyps.extend(drug_hyps)

        # Biomarker transfer (predictive)
        bio_pred = self._biomarker_transfer(
            case, disease, donor, evidence, papers, "biomarker_predictive",
        )
        hyps.extend(bio_pred)

        # Biomarker transfer (prognostic)
        bio_prog = self._biomarker_transfer(
            case, disease, donor, evidence, papers, "biomarker_prognostic",
        )
        hyps.extend(bio_prog)

        # Pathway activation
        pw_hyps = self._pathway_activation(case, disease, donor, evidence, papers)
        hyps.extend(pw_hyps)

        # Resistance mechanism
        res_hyps = self._resistance_mechanism(case, disease, donor, evidence, papers)
        hyps.extend(res_hyps)

        return hyps

    # ------------------------------------------------------------------ #
    # Hypothesis type generators
    # ------------------------------------------------------------------ #

    def _drug_repurposing(
        self,
        case: CaseInput,
        disease: Optional[DiseaseIdentity],
        donor: DonorCandidate,
        evidence: list[EvidenceStatement],
        papers: list[PaperReference],
    ) -> list[TransferHypothesis]:
        drug_evidence = [e for e in evidence if e.drugs]
        if len(drug_evidence) < self.min_evidence_for_drug:
            return []

        drugs_seen: set[str] = set()
        hyps: list[TransferHypothesis] = []

        for ev in drug_evidence:
            for drug in ev.drugs:
                drug_lower = drug.lower()
                if drug_lower in drugs_seen:
                    continue
                drugs_seen.add(drug_lower)

                chain = self._build_evidence_chain(
                    donor, ev, "drug_repurposing", drug,
                )
                caveats = self._assess_caveats(
                    case, donor, ev, "drug_repurposing",
                )
                supporting = [e for e in drug_evidence if drug_lower in {d.lower() for d in e.drugs}]
                supporting_papers = [p for p in papers if drug_lower in p.title.lower()]
                confidence = self._initial_confidence(
                    donor, supporting, chain, "drug_repurposing",
                )

                hyps.append(TransferHypothesis(
                    case_id=case.case_id,
                    hypothesis_type="drug_repurposing",
                    description=(
                        f"Drug {drug} may be effective in "
                        f"{disease.primary_name if disease else 'this rare cancer'} "
                        f"based on evidence from {donor.disease.primary_name} "
                        f"(analog type: {donor.analog_type.value})"
                    ),
                    evidence_tier=self._best_tier(supporting),
                    analog_type=donor.analog_type,
                    donor_diseases=[donor.disease.primary_name],
                    supporting_evidence=supporting,
                    supporting_papers=supporting_papers,
                    confidence=confidence,
                    uncertainty=1.0 - confidence,
                    evidence_density=len(supporting) / max(len(evidence), 1),
                ))

        return hyps

    def _biomarker_transfer(
        self,
        case: CaseInput,
        disease: Optional[DiseaseIdentity],
        donor: DonorCandidate,
        evidence: list[EvidenceStatement],
        papers: list[PaperReference],
        hyp_type: str,
    ) -> list[TransferHypothesis]:
        ev_type_filter = "predictive" if hyp_type == "biomarker_predictive" else "prognostic"
        relevant = [e for e in evidence if e.evidence_type == ev_type_filter]
        if len(relevant) < self.min_evidence_for_biomarker:
            return []

        case_genes = {v.gene.upper() for v in case.mutations}
        matching = [e for e in relevant if e.gene.upper() in case_genes]
        if not matching:
            matching = relevant[:3]

        hyps: list[TransferHypothesis] = []
        for ev in matching:
            chain = self._build_evidence_chain(donor, ev, hyp_type, ev.gene)
            caveats = self._assess_caveats(case, donor, ev, hyp_type)
            confidence = self._initial_confidence(donor, [ev], chain, hyp_type)

            hyps.append(TransferHypothesis(
                case_id=case.case_id,
                hypothesis_type=hyp_type,
                description=(
                    f"{ev.gene} {ev.variant} is {ev_type_filter} in "
                    f"{disease.primary_name if disease else 'this rare cancer'}: "
                    f"transferred from {donor.disease.primary_name} "
                    f"({ev.clinical_significance})"
                ),
                evidence_tier=ev.tier,
                analog_type=donor.analog_type,
                donor_diseases=[donor.disease.primary_name],
                supporting_evidence=[ev],
                confidence=confidence,
                uncertainty=1.0 - confidence,
                evidence_density=1.0 / max(len(evidence), 1),
            ))

        return hyps

    def _pathway_activation(
        self,
        case: CaseInput,
        disease: Optional[DiseaseIdentity],
        donor: DonorCandidate,
        evidence: list[EvidenceStatement],
        papers: list[PaperReference],
    ) -> list[TransferHypothesis]:
        shared_pathways = donor.shared_pathways or []
        if len(shared_pathways) < self.min_pathway_overlap:
            return []

        pathway_str = ", ".join(shared_pathways[:5])
        pw_papers = [
            p for p in papers
            if any(pw.lower() in p.title.lower() for pw in shared_pathways)
        ]
        confidence = min(
            1.0,
            donor.composite_score * 0.6
            + len(shared_pathways) * 0.05
            + len(pw_papers) * 0.03,
        )

        return [TransferHypothesis(
            case_id=case.case_id,
            hypothesis_type="pathway_activation",
            description=(
                f"Shared pathway activation ({pathway_str}) between "
                f"{disease.primary_name if disease else 'rare cancer'} and "
                f"{donor.disease.primary_name} suggests common therapeutic vulnerability"
            ),
            evidence_tier=EvidenceTier.MECHANISTIC,
            analog_type=donor.analog_type,
            donor_diseases=[donor.disease.primary_name],
            supporting_papers=pw_papers,
            confidence=confidence,
            uncertainty=1.0 - confidence,
            evidence_density=len(pw_papers) / max(len(papers), 1),
        )]

    def _resistance_mechanism(
        self,
        case: CaseInput,
        disease: Optional[DiseaseIdentity],
        donor: DonorCandidate,
        evidence: list[EvidenceStatement],
        papers: list[PaperReference],
    ) -> list[TransferHypothesis]:
        resistance_ev = [
            e for e in evidence
            if e.evidence_direction and "resistance" in e.evidence_direction.value
        ]
        if not resistance_ev:
            return []

        hyps: list[TransferHypothesis] = []
        for ev in resistance_ev:
            drugs_str = ", ".join(ev.drugs) if ev.drugs else "targeted therapy"
            confidence = self._initial_confidence(
                donor, [ev], [], "resistance_mechanism",
            )
            hyps.append(TransferHypothesis(
                case_id=case.case_id,
                hypothesis_type="resistance_mechanism",
                description=(
                    f"Resistance to {drugs_str} via {ev.gene} {ev.variant} "
                    f"observed in {donor.disease.primary_name} may apply to "
                    f"{disease.primary_name if disease else 'this rare cancer'}"
                ),
                evidence_tier=ev.tier,
                analog_type=donor.analog_type,
                donor_diseases=[donor.disease.primary_name],
                supporting_evidence=[ev],
                confidence=confidence,
                uncertainty=1.0 - confidence,
            ))
        return hyps

    # ------------------------------------------------------------------ #
    # Evidence chain & caveats
    # ------------------------------------------------------------------ #

    def _build_evidence_chain(
        self,
        donor: DonorCandidate,
        ev: EvidenceStatement,
        hyp_type: str,
        target: str,
    ) -> list[EvidenceChainLink]:
        chain: list[EvidenceChainLink] = []
        chain.append(EvidenceChainLink(
            step=1,
            description=f"Evidence in {donor.disease.primary_name}: {ev.description[:120]}",
            evidence_tier=ev.tier,
            source_ids=[ev.source_id],
            confidence=donor.composite_score,
        ))
        chain.append(EvidenceChainLink(
            step=2,
            description=(
                f"Analog type {donor.analog_type.value} links donor to recipient "
                f"(composite similarity {donor.composite_score:.2f})"
            ),
            evidence_tier=EvidenceTier.COMPUTATIONAL,
            confidence=donor.confidence,
        ))
        chain.append(EvidenceChainLink(
            step=3,
            description=f"Hypothesis: {hyp_type} of {target} may transfer across diseases",
            evidence_tier=EvidenceTier.COMPUTATIONAL,
            confidence=donor.confidence * 0.8,
        ))
        return chain

    def _assess_caveats(
        self,
        case: CaseInput,
        donor: DonorCandidate,
        ev: EvidenceStatement,
        hyp_type: str,
    ) -> list[HypothesisCaveat]:
        caveats: list[HypothesisCaveat] = []

        if donor.analog_type in (AnalogType.WEAK, AnalogType.NONE):
            caveats.append(HypothesisCaveat(
                category="weak_analog",
                description="Donor–recipient analogy is weak; interpret with caution",
                severity="high",
            ))

        if ev.tier in (EvidenceTier.COMPUTATIONAL, EvidenceTier.INSUFFICIENT):
            caveats.append(HypothesisCaveat(
                category="low_evidence",
                description="Evidence tier is computational or insufficient",
                severity="high",
            ))

        if case.is_pediatric and not donor.disease.is_pediatric:
            caveats.append(HypothesisCaveat(
                category="age_mismatch",
                description="Transfer from adult to pediatric context",
                severity="moderate",
            ))

        if donor.analog_type == AnalogType.PRECLINICAL:
            caveats.append(HypothesisCaveat(
                category="model_only",
                description="Evidence is from preclinical models only",
                severity="moderate",
            ))

        return caveats

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _initial_confidence(
        donor: DonorCandidate,
        supporting: list[EvidenceStatement],
        chain: Any,
        hyp_type: str,
    ) -> ConfidenceScore:
        tier_weight = {
            EvidenceTier.CURATED_DIRECT: 1.0,
            EvidenceTier.CURATED_TRANSFERRED: 0.85,
            EvidenceTier.LITERATURE_DIRECT: 0.7,
            EvidenceTier.LITERATURE_DONOR: 0.55,
            EvidenceTier.MECHANISTIC: 0.4,
            EvidenceTier.PRECLINICAL_DIRECT: 0.35,
            EvidenceTier.PRECLINICAL_ANALOG: 0.25,
            EvidenceTier.COMPUTATIONAL: 0.15,
            EvidenceTier.INSUFFICIENT: 0.0,
        }
        if not supporting:
            return donor.confidence * 0.5

        avg_tier = float(np.mean([
            tier_weight.get(e.tier, 0.0) for e in supporting
        ]))
        return float(np.clip(
            0.4 * donor.confidence + 0.4 * avg_tier + 0.2 * min(1.0, len(supporting) * 0.1),
            0.0, 1.0,
        ))

    @staticmethod
    def _best_tier(evidence: list[EvidenceStatement]) -> EvidenceTier:
        tier_rank = list(EvidenceTier)
        best = EvidenceTier.INSUFFICIENT
        for e in evidence:
            if tier_rank.index(e.tier) < tier_rank.index(best):
                best = e.tier
        return best

    @staticmethod
    def _deduplicate(hyps: list[TransferHypothesis]) -> list[TransferHypothesis]:
        seen: set[str] = set()
        unique: list[TransferHypothesis] = []
        for h in hyps:
            key = f"{h.hypothesis_type}|{h.description[:80]}"
            if key not in seen:
                seen.add(key)
                unique.append(h)
        return unique
