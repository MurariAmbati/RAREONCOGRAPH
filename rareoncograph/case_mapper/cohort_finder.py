"""
CohortFinder — find analogous cohorts for a rare cancer case.

Searches by molecular similarity, histological similarity, and pathway overlap.
Ranks "donor" cohorts by transfer potential and handles the "no exact match"
scenario via multi-axis fallback.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np

from rareoncograph.constants import AnalogType, DataSource, EdgeType, NodeType
from rareoncograph.exceptions import CaseMapperError
from rareoncograph.types import (
    ConfidenceScore,
    DiseaseIdentity,
    DonorCandidate,
    GeneSymbol,
)
from rareoncograph.case_mapper.case_model import CaseModel
from rareoncograph.case_mapper.biomarker_extractor import BiomarkerExtractor
from rareoncograph.case_mapper.similarity_scorer import (
    CaseSimilarityScorer,
    jaccard_similarity,
)
from rareoncograph.case_mapper.utils import normalize_gene_symbol

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Cohort representation
# ---------------------------------------------------------------------------

@dataclass
class CohortProfile:
    """Summary of a known cohort (e.g. a TCGA study, GENIE cohort, trial arm)."""
    cohort_id: str
    name: str
    disease: Optional[DiseaseIdentity] = None
    n_cases: int = 0
    sources: list[DataSource] = field(default_factory=list)
    top_mutated_genes: list[str] = field(default_factory=list)
    top_fusions: list[str] = field(default_factory=list)
    top_cnv_genes: list[str] = field(default_factory=list)
    pathway_labels: list[str] = field(default_factory=list)
    histology: Optional[str] = None
    anatomical_site: Optional[str] = None
    median_age: Optional[float] = None
    median_tmb: Optional[float] = None
    msi_high_fraction: float = 0.0
    is_pediatric: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CohortMatch:
    """A single cohort matched to a query case, with scoring breakdown."""
    cohort: CohortProfile
    analog_type: AnalogType
    molecular_score: float = 0.0
    histological_score: float = 0.0
    pathway_score: float = 0.0
    clinical_score: float = 0.0
    composite_score: float = 0.0
    shared_genes: list[str] = field(default_factory=list)
    shared_pathways: list[str] = field(default_factory=list)
    explanation: str = ""
    confidence: ConfidenceScore = 0.0


# ---------------------------------------------------------------------------
# Fallback axis priorities
# ---------------------------------------------------------------------------

class MatchAxis:
    """Axes used for multi-axis fallback matching."""
    HISTOLOGY = "histology"
    MOLECULAR = "molecular"
    PATHWAY = "pathway"
    SITE = "site"
    AGE_GROUP = "age_group"
    LINEAGE = "lineage"

    # Ordered by transfer reliability
    PRIORITY = [HISTOLOGY, MOLECULAR, PATHWAY, SITE, LINEAGE, AGE_GROUP]


# ---------------------------------------------------------------------------
# CohortFinder
# ---------------------------------------------------------------------------

class CohortFinder:
    """Find analogous cohorts for a rare-cancer case.

    Strategy:
    1. **Exact match**: same disease identity in a known cohort.
    2. **Molecular match**: Jaccard on gene alterations.
    3. **Histological match**: same histological type across sites.
    4. **Pathway match**: shared oncogenic pathway activation.
    5. **Multi-axis fallback**: combine weak signals across axes.

    The finder ranks candidate cohorts by *transfer potential* — how likely
    evidence from that cohort is to generalise to the query case.
    """

    def __init__(
        self,
        cohorts: Sequence[CohortProfile],
        *,
        biomarker_extractor: Optional[BiomarkerExtractor] = None,
        molecular_weight: float = 0.35,
        histological_weight: float = 0.25,
        pathway_weight: float = 0.25,
        clinical_weight: float = 0.15,
        min_cohort_size: int = 5,
        min_composite_score: float = 0.05,
        top_k: int = 20,
    ) -> None:
        self._cohorts = list(cohorts)
        self._bm_extractor = biomarker_extractor or BiomarkerExtractor()
        self._mol_w = molecular_weight
        self._hist_w = histological_weight
        self._pw_w = pathway_weight
        self._clin_w = clinical_weight
        self._min_cohort_size = min_cohort_size
        self._min_composite = min_composite_score
        self._top_k = top_k

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def find(self, case: CaseModel) -> list[CohortMatch]:
        """Find and rank cohorts for the given case.

        Returns a list of CohortMatch sorted by composite_score descending,
        limited to top_k.
        """
        query_genes = self._get_altered_genes(case)
        query_pathways = self._get_pathway_set(case)
        query_histology = (case.clinical.histology or "").lower().strip()
        query_site = (case.clinical.anatomical_site or "").lower().strip()
        query_disease_name = ""
        if case.resolved_disease:
            query_disease_name = case.resolved_disease.primary_name.lower().strip()

        matches: list[CohortMatch] = []
        for cohort in self._cohorts:
            if cohort.n_cases < self._min_cohort_size:
                continue

            mol_score = self._molecular_similarity(query_genes, cohort)
            hist_score = self._histological_similarity(query_histology, cohort)
            pw_score = self._pathway_similarity(query_pathways, cohort)
            clin_score = self._clinical_similarity(case, cohort)

            composite = (
                self._mol_w * mol_score
                + self._hist_w * hist_score
                + self._pw_w * pw_score
                + self._clin_w * clin_score
            )

            if composite < self._min_composite:
                continue

            analog_type = self._classify_analog_type(
                mol_score, hist_score, pw_score, query_disease_name, cohort,
            )

            shared_genes = sorted(
                query_genes & set(normalize_gene_symbol(g) for g in cohort.top_mutated_genes)
            )
            shared_pws = sorted(set(query_pathways) & set(cohort.pathway_labels))

            explanation = self._build_explanation(
                cohort, analog_type, mol_score, hist_score, pw_score,
                shared_genes, shared_pws,
            )

            confidence = min(1.0, composite * self._confidence_boost(cohort))

            matches.append(CohortMatch(
                cohort=cohort,
                analog_type=analog_type,
                molecular_score=mol_score,
                histological_score=hist_score,
                pathway_score=pw_score,
                clinical_score=clin_score,
                composite_score=composite,
                shared_genes=shared_genes,
                shared_pathways=shared_pws,
                explanation=explanation,
                confidence=confidence,
            ))

        matches.sort(key=lambda m: m.composite_score, reverse=True)
        return matches[: self._top_k]

    def find_with_fallback(self, case: CaseModel) -> list[CohortMatch]:
        """Find cohorts with multi-axis fallback for rare cases.

        If the primary ``find()`` returns no strong matches (composite < 0.3),
        progressively relax matching axes until at least one cohort is found.
        """
        primary = self.find(case)
        strong = [m for m in primary if m.composite_score >= 0.3]
        if strong:
            return primary

        logger.info(
            "No strong cohort matches for case %s; engaging multi-axis fallback",
            case.case_id,
        )

        # Iteratively relax by using individual axes
        all_matches: list[CohortMatch] = list(primary)
        seen_ids: set[str] = {m.cohort.cohort_id for m in all_matches}

        for axis in MatchAxis.PRIORITY:
            axis_matches = self._find_by_axis(case, axis)
            for m in axis_matches:
                if m.cohort.cohort_id not in seen_ids:
                    all_matches.append(m)
                    seen_ids.add(m.cohort.cohort_id)

        if not all_matches:
            # Last resort: return the most-populated cohorts with minimal scores
            all_matches = self._fallback_by_size(case)

        all_matches.sort(key=lambda m: m.composite_score, reverse=True)
        return all_matches[: self._top_k]

    def to_donor_candidates(self, matches: list[CohortMatch]) -> list[DonorCandidate]:
        """Convert CohortMatch list to DonorCandidate list."""
        donors: list[DonorCandidate] = []
        for m in matches:
            disease = m.cohort.disease or DiseaseIdentity(primary_name=m.cohort.name)
            donors.append(DonorCandidate(
                disease=disease,
                analog_type=m.analog_type,
                similarity_scores={
                    "molecular": m.molecular_score,
                    "histological": m.histological_score,
                    "pathway": m.pathway_score,
                    "clinical": m.clinical_score,
                },
                composite_score=m.composite_score,
                shared_pathways=m.shared_pathways,
                shared_biomarkers=m.shared_genes,
                confidence=m.confidence,
                explanation=m.explanation,
            ))
        return donors

    # ------------------------------------------------------------------
    # Similarity scoring
    # ------------------------------------------------------------------

    def _get_altered_genes(self, case: CaseModel) -> set[str]:
        return {normalize_gene_symbol(g) for g in case.get_all_altered_genes()}

    def _get_pathway_set(self, case: CaseModel) -> set[str]:
        biomarkers = self._bm_extractor.extract(
            mutations=case.molecular.mutations,
            fusions=case.molecular.fusions,
            copy_number_events=case.molecular.copy_number_events,
        )
        return {
            bm.name.replace("Pathway:", "")
            for bm in biomarkers
            if bm.category == "signature" and bm.status in ("activated", "single_hit")
        }

    def _molecular_similarity(self, query_genes: set[str], cohort: CohortProfile) -> float:
        """Jaccard overlap of altered genes between case and cohort top genes."""
        cohort_genes = {normalize_gene_symbol(g) for g in cohort.top_mutated_genes}
        cohort_genes |= {normalize_gene_symbol(g) for g in cohort.top_cnv_genes}
        cohort_genes |= {normalize_gene_symbol(g) for g in cohort.top_fusions}
        return jaccard_similarity(query_genes, cohort_genes)

    @staticmethod
    def _histological_similarity(query_hist: str, cohort: CohortProfile) -> float:
        """String-match histology between query and cohort."""
        if not query_hist or not cohort.histology:
            return 0.0
        cohort_hist = cohort.histology.lower().strip()
        if query_hist == cohort_hist:
            return 1.0
        # Partial match
        if query_hist in cohort_hist or cohort_hist in query_hist:
            return 0.6
        # Token overlap
        tokens_q = set(query_hist.split())
        tokens_c = set(cohort_hist.split())
        overlap = len(tokens_q & tokens_c)
        union = len(tokens_q | tokens_c)
        if union > 0:
            return 0.4 * overlap / union
        return 0.0

    def _pathway_similarity(self, query_pathways: set[str], cohort: CohortProfile) -> float:
        """Jaccard on activated pathways."""
        cohort_pw = set(cohort.pathway_labels)
        return jaccard_similarity(query_pathways, cohort_pw)

    @staticmethod
    def _clinical_similarity(case: CaseModel, cohort: CohortProfile) -> float:
        """Simple clinical proximity score based on age and site."""
        score = 0.0
        components = 0

        # Age proximity
        if case.clinical.age_at_diagnosis is not None and cohort.median_age is not None:
            age_diff = abs(case.clinical.age_at_diagnosis - cohort.median_age)
            score += max(0.0, 1.0 - age_diff / 50.0)
            components += 1

        # Pediatric match
        if case.clinical.is_pediatric == cohort.is_pediatric:
            score += 1.0
            components += 1
        else:
            components += 1

        # Site match
        case_site = (case.clinical.anatomical_site or "").lower()
        cohort_site = (cohort.anatomical_site or "").lower()
        if case_site and cohort_site:
            if case_site == cohort_site:
                score += 1.0
            elif case_site in cohort_site or cohort_site in case_site:
                score += 0.5
            components += 1

        if components == 0:
            return 0.0
        return score / components

    # ------------------------------------------------------------------
    # Analog type classification
    # ------------------------------------------------------------------

    @staticmethod
    def _classify_analog_type(
        mol_score: float,
        hist_score: float,
        pw_score: float,
        query_disease: str,
        cohort: CohortProfile,
    ) -> AnalogType:
        """Classify the analog type of a cohort match."""
        # Direct match: same disease name
        cohort_disease = ""
        if cohort.disease:
            cohort_disease = cohort.disease.primary_name.lower()
        elif cohort.name:
            cohort_disease = cohort.name.lower()

        if query_disease and cohort_disease and (
            query_disease == cohort_disease
            or query_disease in cohort_disease
            or cohort_disease in query_disease
        ):
            return AnalogType.DIRECT

        # High histological similarity → lineage
        if hist_score >= 0.8:
            return AnalogType.LINEAGE

        # Pathway match
        if pw_score >= 0.5:
            return AnalogType.PATHWAY

        # Site match
        if hist_score >= 0.3:
            return AnalogType.SITE

        # Molecular only
        if mol_score >= 0.2:
            return AnalogType.PATHWAY

        if mol_score > 0 or pw_score > 0:
            return AnalogType.WEAK

        return AnalogType.NONE

    # ------------------------------------------------------------------
    # Confidence and explanation
    # ------------------------------------------------------------------

    @staticmethod
    def _confidence_boost(cohort: CohortProfile) -> float:
        """Compute a confidence multiplier based on cohort quality."""
        boost = 1.0
        # Larger cohorts → higher confidence
        if cohort.n_cases >= 100:
            boost *= 1.2
        elif cohort.n_cases >= 50:
            boost *= 1.1
        elif cohort.n_cases >= 20:
            boost *= 1.0
        else:
            boost *= 0.8
        # Multi-source cohorts → higher confidence
        if len(cohort.sources) >= 2:
            boost *= 1.1
        return boost

    @staticmethod
    def _build_explanation(
        cohort: CohortProfile,
        analog_type: AnalogType,
        mol: float,
        hist: float,
        pw: float,
        shared_genes: list[str],
        shared_pws: list[str],
    ) -> str:
        """Build a human-readable explanation for the match."""
        parts: list[str] = [f"Matched to {cohort.name} (n={cohort.n_cases})"]
        parts.append(f"as {analog_type.value} analog")

        if shared_genes:
            parts.append(f"sharing genes: {', '.join(shared_genes[:5])}")
        if shared_pws:
            parts.append(f"sharing pathways: {', '.join(shared_pws[:5])}")

        strengths: list[str] = []
        if mol >= 0.3:
            strengths.append("strong molecular")
        if hist >= 0.5:
            strengths.append("histological")
        if pw >= 0.4:
            strengths.append("pathway")
        if strengths:
            parts.append(f"({', '.join(strengths)} evidence)")

        return "; ".join(parts)

    # ------------------------------------------------------------------
    # Axis-specific finders for fallback
    # ------------------------------------------------------------------

    def _find_by_axis(self, case: CaseModel, axis: str) -> list[CohortMatch]:
        """Find cohorts matched on a single specific axis."""
        matches: list[CohortMatch] = []
        query_genes = self._get_altered_genes(case)
        query_pathways = self._get_pathway_set(case)
        query_hist = (case.clinical.histology or "").lower()

        for cohort in self._cohorts:
            if cohort.n_cases < self._min_cohort_size:
                continue

            score = 0.0
            if axis == MatchAxis.HISTOLOGY:
                score = self._histological_similarity(query_hist, cohort)
            elif axis == MatchAxis.MOLECULAR:
                score = self._molecular_similarity(query_genes, cohort)
            elif axis == MatchAxis.PATHWAY:
                score = self._pathway_similarity(query_pathways, cohort)
            elif axis == MatchAxis.SITE:
                case_site = (case.clinical.anatomical_site or "").lower()
                cohort_site = (cohort.anatomical_site or "").lower()
                if case_site and cohort_site:
                    score = 1.0 if case_site == cohort_site else (
                        0.5 if case_site in cohort_site or cohort_site in case_site else 0.0
                    )
            elif axis == MatchAxis.AGE_GROUP:
                if case.clinical.is_pediatric == cohort.is_pediatric:
                    score = 0.5
            elif axis == MatchAxis.LINEAGE:
                score = self._histological_similarity(query_hist, cohort) * 0.8

            if score < 0.1:
                continue

            matches.append(CohortMatch(
                cohort=cohort,
                analog_type=AnalogType.WEAK,
                molecular_score=0.0,
                histological_score=0.0,
                pathway_score=0.0,
                clinical_score=0.0,
                composite_score=score * 0.5,  # penalise single-axis matches
                explanation=f"Single-axis match on {axis} (score={score:.2f})",
                confidence=score * 0.3,
            ))

        matches.sort(key=lambda m: m.composite_score, reverse=True)
        return matches[: self._top_k]

    def _fallback_by_size(self, case: CaseModel) -> list[CohortMatch]:
        """Last-resort fallback: return largest cohorts with minimal scoring."""
        sorted_cohorts = sorted(self._cohorts, key=lambda c: c.n_cases, reverse=True)
        matches: list[CohortMatch] = []
        for cohort in sorted_cohorts[:5]:
            matches.append(CohortMatch(
                cohort=cohort,
                analog_type=AnalogType.NONE,
                composite_score=0.01,
                explanation=f"Fallback: large cohort {cohort.name} (n={cohort.n_cases}), no strong axis match",
                confidence=0.05,
            ))
        return matches
