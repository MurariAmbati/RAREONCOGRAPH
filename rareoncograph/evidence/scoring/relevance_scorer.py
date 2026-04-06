"""
Relevance scorer for evidence-to-case matching.

Scores how relevant a piece of evidence is to a specific patient case
along four dimensions: variant match quality, disease match quality,
drug/treatment match quality, and biomarker match quality.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Optional, Sequence

from rareoncograph.constants import DataSource, EvidenceDirection, EvidenceTier
from rareoncograph.types import (
    CaseInput,
    ConfidenceScore,
    DiseaseIdentity,
    EvidenceStatement,
    GeneSymbol,
    VariantInfo,
    VariantName,
)

logger = logging.getLogger(__name__)


# ── Dimension weights ────────────────────────────────────────────────────────

@dataclass
class RelevanceWeights:
    """Configurable weights for relevance dimensions."""
    variant_weight: float = 0.35
    disease_weight: float = 0.30
    drug_weight: float = 0.20
    biomarker_weight: float = 0.15


# ── Match quality constants ──────────────────────────────────────────────────

_VARIANT_MATCH_SCORES: dict[str, float] = {
    "exact_hgvs": 1.0,
    "protein_change": 0.90,
    "same_codon": 0.80,
    "same_domain": 0.60,
    "same_gene": 0.40,
    "same_gene_family": 0.25,
    "none": 0.0,
}

_DISEASE_MATCH_SCORES: dict[str, float] = {
    "exact": 1.0,
    "subtype": 0.85,
    "parent": 0.65,
    "sibling": 0.55,
    "tissue": 0.35,
    "broad": 0.20,
    "none": 0.0,
}

_DRUG_MATCH_SCORES: dict[str, float] = {
    "exact": 1.0,
    "same_class": 0.70,
    "same_target": 0.60,
    "same_pathway": 0.40,
    "none": 0.0,
}


# ── Data structures ──────────────────────────────────────────────────────────

@dataclass
class DimensionScore:
    """Score for one relevance dimension."""
    dimension: str
    score: float
    match_type: str
    detail: str = ""


@dataclass
class RelevanceResult:
    """Complete relevance scoring result."""
    composite_score: float
    variant_score: DimensionScore
    disease_score: DimensionScore
    drug_score: DimensionScore
    biomarker_score: DimensionScore
    evidence_statement_id: str = ""
    explanation: str = ""


@dataclass
class BatchRelevanceResult:
    """Relevance scoring for multiple evidence items."""
    results: list[RelevanceResult] = field(default_factory=list)
    mean_relevance: float = 0.0
    max_relevance: float = 0.0
    above_threshold: int = 0


# ── Drug class/target knowledge ──────────────────────────────────────────────

_DRUG_CLASSES: dict[str, str] = {
    "trametinib": "MEK_inhibitor",
    "binimetinib": "MEK_inhibitor",
    "cobimetinib": "MEK_inhibitor",
    "selumetinib": "MEK_inhibitor",
    "vemurafenib": "BRAF_inhibitor",
    "dabrafenib": "BRAF_inhibitor",
    "encorafenib": "BRAF_inhibitor",
    "olaparib": "PARP_inhibitor",
    "rucaparib": "PARP_inhibitor",
    "niraparib": "PARP_inhibitor",
    "talazoparib": "PARP_inhibitor",
    "palbociclib": "CDK4_6_inhibitor",
    "ribociclib": "CDK4_6_inhibitor",
    "abemaciclib": "CDK4_6_inhibitor",
    "alpelisib": "PI3K_inhibitor",
    "everolimus": "mTOR_inhibitor",
    "temsirolimus": "mTOR_inhibitor",
    "larotrectinib": "TRK_inhibitor",
    "entrectinib": "TRK_inhibitor",
    "crizotinib": "ALK_MET_ROS1_inhibitor",
    "selpercatinib": "RET_inhibitor",
    "pralsetinib": "RET_inhibitor",
    "pembrolizumab": "PD1_inhibitor",
    "nivolumab": "PD1_inhibitor",
    "atezolizumab": "PDL1_inhibitor",
    "durvalumab": "PDL1_inhibitor",
    "ipilimumab": "CTLA4_inhibitor",
    "trastuzumab": "HER2_antibody",
    "pertuzumab": "HER2_antibody",
    "vismodegib": "SMO_inhibitor",
    "sonidegib": "SMO_inhibitor",
    "tazemetostat": "EZH2_inhibitor",
    "imatinib": "BCR_ABL_KIT_inhibitor",
    "dasatinib": "BCR_ABL_SRC_inhibitor",
    "nilotinib": "BCR_ABL_inhibitor",
    "osimertinib": "EGFR_inhibitor",
    "erlotinib": "EGFR_inhibitor",
    "gefitinib": "EGFR_inhibitor",
}

_GENE_FAMILIES: dict[str, str] = {
    "KRAS": "RAS", "NRAS": "RAS", "HRAS": "RAS",
    "BRAF": "RAF", "ARAF": "RAF", "CRAF": "RAF",
    "FGFR1": "FGFR", "FGFR2": "FGFR", "FGFR3": "FGFR", "FGFR4": "FGFR",
    "NTRK1": "NTRK", "NTRK2": "NTRK", "NTRK3": "NTRK",
    "PIK3CA": "PI3K", "PIK3CB": "PI3K", "PIK3CD": "PI3K",
    "AKT1": "AKT", "AKT2": "AKT", "AKT3": "AKT",
    "ERBB2": "ERBB", "ERBB3": "ERBB", "EGFR": "ERBB",
    "BRCA1": "BRCA", "BRCA2": "BRCA",
    "CDK4": "CDK4_6", "CDK6": "CDK4_6",
}


# ── Main class ───────────────────────────────────────────────────────────────

class RelevanceScorer:
    """Score relevance of evidence to a specific patient case.

    Considers four dimensions:
    - Variant: exact match vs same gene vs same gene family
    - Disease: exact disease vs related via ontology hierarchy
    - Drug: exact drug vs same class vs same target
    - Biomarker: overall biomarker profile match quality

    The composite score is a weighted combination of all dimensions.
    """

    def __init__(self, weights: Optional[RelevanceWeights] = None) -> None:
        self._weights = weights or RelevanceWeights()

    def score(
        self,
        evidence: EvidenceStatement,
        case: CaseInput,
        *,
        disease_identity: Optional[DiseaseIdentity] = None,
        disease_match_type: str = "none",
        variant_match_type: str = "none",
    ) -> RelevanceResult:
        """Score relevance of one evidence statement to a case."""
        vs = self._score_variant(evidence, case, variant_match_type)
        ds = self._score_disease(evidence, case, disease_identity, disease_match_type)
        drs = self._score_drug(evidence, case)
        bs = self._score_biomarker(evidence, case)

        w = self._weights
        composite = (
            w.variant_weight * vs.score
            + w.disease_weight * ds.score
            + w.drug_weight * drs.score
            + w.biomarker_weight * bs.score
        )

        explanation = (
            f"variant={vs.score:.2f}({vs.match_type}), "
            f"disease={ds.score:.2f}({ds.match_type}), "
            f"drug={drs.score:.2f}({drs.match_type}), "
            f"biomarker={bs.score:.2f}({bs.match_type}) → {composite:.3f}"
        )

        return RelevanceResult(
            composite_score=composite,
            variant_score=vs,
            disease_score=ds,
            drug_score=drs,
            biomarker_score=bs,
            evidence_statement_id=str(evidence.id),
            explanation=explanation,
        )

    def score_batch(
        self,
        evidence_list: Sequence[EvidenceStatement],
        case: CaseInput,
        *,
        disease_identity: Optional[DiseaseIdentity] = None,
        threshold: float = 0.3,
    ) -> BatchRelevanceResult:
        """Score and rank multiple evidence items against a case."""
        results: list[RelevanceResult] = []
        for ev in evidence_list:
            r = self.score(ev, case, disease_identity=disease_identity)
            results.append(r)

        results.sort(key=lambda r: r.composite_score, reverse=True)

        scores = [r.composite_score for r in results]
        above = sum(1 for s in scores if s >= threshold)

        return BatchRelevanceResult(
            results=results,
            mean_relevance=sum(scores) / len(scores) if scores else 0.0,
            max_relevance=max(scores) if scores else 0.0,
            above_threshold=above,
        )

    # -- Dimension scorers ----------------------------------------------------

    def _score_variant(
        self,
        evidence: EvidenceStatement,
        case: CaseInput,
        match_type: str,
    ) -> DimensionScore:
        """Score variant match quality."""
        if match_type != "none":
            score = _VARIANT_MATCH_SCORES.get(match_type, 0.0)
            return DimensionScore("variant", score, match_type)

        # Auto-detect match type
        ev_gene = evidence.gene.upper()
        ev_variant = evidence.variant.upper()

        case_genes = {v.gene.upper() for v in case.mutations}
        case_variants = {v.name.upper() for v in case.mutations if v.name}

        if ev_variant and ev_variant in case_variants:
            return DimensionScore("variant", 0.90, "protein_change",
                                  f"Variant {ev_variant} matches case")

        if ev_gene in case_genes:
            # Check if same gene but different variant
            return DimensionScore("variant", 0.40, "same_gene",
                                  f"Gene {ev_gene} matches but variant differs")

        # Gene family match
        ev_family = _GENE_FAMILIES.get(ev_gene)
        if ev_family:
            for cg in case_genes:
                if _GENE_FAMILIES.get(cg) == ev_family:
                    return DimensionScore("variant", 0.25, "same_gene_family",
                                          f"{ev_gene} and {cg} in same family ({ev_family})")

        return DimensionScore("variant", 0.0, "none")

    def _score_disease(
        self,
        evidence: EvidenceStatement,
        case: CaseInput,
        disease_id: Optional[DiseaseIdentity],
        match_type: str,
    ) -> DimensionScore:
        """Score disease match quality."""
        if match_type != "none":
            score = _DISEASE_MATCH_SCORES.get(match_type, 0.0)
            return DimensionScore("disease", score, match_type)

        # Auto-detect from string comparison
        ev_disease = evidence.disease.lower().strip()
        case_diag = (case.diagnosis or "").lower().strip()

        if not ev_disease or not case_diag:
            return DimensionScore("disease", 0.0, "none")

        if ev_disease == case_diag:
            return DimensionScore("disease", 1.0, "exact")

        ratio = SequenceMatcher(None, ev_disease, case_diag).ratio()
        if ratio > 0.85:
            return DimensionScore("disease", 0.85, "subtype", f"fuzzy={ratio:.2f}")
        if ratio > 0.6:
            return DimensionScore("disease", 0.45, "broad", f"fuzzy={ratio:.2f}")

        return DimensionScore("disease", 0.0, "none")

    def _score_drug(
        self,
        evidence: EvidenceStatement,
        case: CaseInput,
    ) -> DimensionScore:
        """Score drug/treatment relevance."""
        ev_drugs = {d.lower().strip() for d in evidence.drugs if d}
        if not ev_drugs:
            return DimensionScore("drug", 0.0, "none", "No drugs in evidence")

        case_treatments = {t.lower().strip() for t in case.prior_treatments}
        if case.current_treatment:
            case_treatments.add(case.current_treatment.lower().strip())

        # Exact drug match
        overlap = ev_drugs & case_treatments
        if overlap:
            return DimensionScore("drug", 1.0, "exact",
                                  f"Drug(s) {overlap} match case treatments")

        # Same drug class
        ev_classes = {_DRUG_CLASSES.get(d, "") for d in ev_drugs}
        case_classes = {_DRUG_CLASSES.get(t, "") for t in case_treatments}
        ev_classes.discard("")
        case_classes.discard("")

        class_overlap = ev_classes & case_classes
        if class_overlap:
            return DimensionScore("drug", 0.70, "same_class",
                                  f"Drug class match: {class_overlap}")

        # If case has no treatments, drug relevance is about potential
        if not case_treatments:
            return DimensionScore("drug", 0.50, "same_pathway",
                                  "No case treatments; drugs are potential options")

        return DimensionScore("drug", 0.0, "none")

    def _score_biomarker(
        self,
        evidence: EvidenceStatement,
        case: CaseInput,
    ) -> DimensionScore:
        """Score overall biomarker match quality."""
        score = 0.0
        details: list[str] = []

        ev_gene = evidence.gene.upper()
        case_genes = {v.gene.upper() for v in case.mutations}

        # Gene match
        if ev_gene in case_genes:
            score += 0.4
            details.append(f"gene {ev_gene}")

        # MSI status match
        ev_text = (evidence.clinical_significance + " " + evidence.description).lower()
        if case.msi_status and case.msi_status.lower() in ev_text:
            score += 0.3
            details.append("MSI status")

        # TMB match
        if case.tmb is not None and "tmb" in ev_text:
            score += 0.2
            details.append("TMB")

        # Fusion match
        case_fusion_genes = set()
        for f in case.fusions:
            case_fusion_genes.add(f.gene_5prime.upper())
            case_fusion_genes.add(f.gene_3prime.upper())
        if ev_gene in case_fusion_genes:
            score += 0.3
            details.append(f"fusion gene {ev_gene}")

        score = min(1.0, score)
        match_type = "biomarker_partial" if score > 0 else "none"

        return DimensionScore(
            "biomarker", score, match_type,
            "; ".join(details) if details else "No biomarker overlap",
        )
