"""
DonorSelector — select donor cohorts for knowledge transfer.

Implements multi-criteria scoring (molecular similarity, pathway overlap,
histological affinity, evidence strength) and "Analog Constellation" logic
to find multiple partial analogs rather than one perfect match.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np

from rareoncograph.constants import AnalogType, EdgeType, EvidenceTier, NodeType
from rareoncograph.exceptions import NoDonorsFoundError
from rareoncograph.types import (
    CaseInput,
    ConfidenceScore,
    DiseaseIdentity,
    DonorCandidate,
    GeneSymbol,
    PathwayInfo,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Scoring criteria
# ---------------------------------------------------------------------------

@dataclass
class ScoringWeights:
    """Weights for the multi-criteria donor scoring function."""
    molecular: float = 0.30
    pathway: float = 0.25
    histology: float = 0.20
    evidence: float = 0.15
    lineage: float = 0.10

    def as_array(self) -> np.ndarray:
        return np.array([
            self.molecular, self.pathway, self.histology,
            self.evidence, self.lineage,
        ], dtype=np.float64)


@dataclass
class DonorProfile:
    """Precomputed profile of a candidate donor disease."""
    disease: DiseaseIdentity
    mutation_set: set[GeneSymbol] = field(default_factory=set)
    pathways: list[str] = field(default_factory=list)
    histology_code: Optional[str] = None
    lineage: Optional[str] = None
    evidence_count: int = 0
    evidence_tier_best: EvidenceTier = EvidenceTier.INSUFFICIENT
    sample_count: int = 0
    expression_vector: Optional[np.ndarray] = None


@dataclass
class ConstellationPoint:
    """A single point in the Analog Constellation — one partial analog."""
    donor: DonorCandidate
    view_scores: dict[str, float] = field(default_factory=dict)
    dominant_view: str = ""
    contribution_rank: int = 0


# ---------------------------------------------------------------------------
# Core selector
# ---------------------------------------------------------------------------

class DonorSelector:
    """Select donor cohorts for rare-cancer knowledge transfer.

    The selector operates in two phases:

    1. **Broad screening** — rapidly filter the disease catalogue to a short
       list using cheap set-overlap heuristics.
    2. **Detailed scoring** — compute per-view similarity and combine via
       weighted aggregation to produce a ranked list of :class:`DonorCandidate`
       objects that form the *Analog Constellation*.
    """

    def __init__(
        self,
        weights: Optional[ScoringWeights] = None,
        max_donors: int = 20,
        min_similarity: float = 0.10,
        min_evidence_count: int = 1,
        driver_gene_bonus: float = 0.15,
        lineage_match_bonus: float = 0.20,
        molecular_similarity: Any = None,
        pathway_similarity: Any = None,
        clinical_similarity: Any = None,
    ) -> None:
        self.weights = weights or ScoringWeights()
        self.max_donors = max_donors
        self.min_similarity = min_similarity
        self.min_evidence_count = min_evidence_count
        self.driver_gene_bonus = driver_gene_bonus
        self.lineage_match_bonus = lineage_match_bonus
        self._mol_sim = molecular_similarity
        self._pw_sim = pathway_similarity
        self._clin_sim = clinical_similarity
        self._donor_profiles: dict[str, DonorProfile] = {}

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def register_donors(self, profiles: Sequence[DonorProfile]) -> None:
        """Pre-register donor profiles for rapid lookup."""
        for p in profiles:
            key = p.disease.primary_name.lower()
            self._donor_profiles[key] = p
        logger.info("Registered %d donor profiles", len(profiles))

    def select(
        self,
        case: CaseInput,
        disease: Optional[DiseaseIdentity],
        graph_data: Any = None,
        max_donors: Optional[int] = None,
        min_similarity: Optional[float] = None,
    ) -> list[DonorCandidate]:
        """Run full donor selection pipeline and return ranked donors."""

        max_d = max_donors or self.max_donors
        min_s = min_similarity or self.min_similarity

        # Phase 1 — broad screening
        shortlist = self._broad_screen(case, disease, graph_data)
        if not shortlist:
            logger.warning("No donors passed broad screening for %s", case.case_id)
            return []

        # Phase 2 — detailed scoring
        scored = self._detailed_score(case, disease, shortlist, graph_data)

        # Filter and sort
        scored = [d for d in scored if d.composite_score >= min_s]
        scored.sort(key=lambda d: d.composite_score, reverse=True)
        donors = scored[:max_d]

        # Build constellation
        constellation = self._build_constellation(donors)
        self._log_constellation(case.case_id, constellation)

        return donors

    # ------------------------------------------------------------------ #
    # Broad screening
    # ------------------------------------------------------------------ #

    def _broad_screen(
        self,
        case: CaseInput,
        disease: Optional[DiseaseIdentity],
        graph_data: Any,
    ) -> list[DonorProfile]:
        """Fast pre-filter based on mutation overlap and pathway membership."""

        case_genes = {v.gene for v in case.mutations}
        case_pathways = set(case.expression_programs)
        candidates: list[DonorProfile] = []

        for profile in self._donor_profiles.values():
            gene_overlap = len(case_genes & profile.mutation_set)
            pathway_overlap = len(case_pathways & set(profile.pathways))
            if gene_overlap > 0 or pathway_overlap > 0 or profile.evidence_count >= self.min_evidence_count:
                candidates.append(profile)

        if not candidates and self._donor_profiles:
            candidates = sorted(
                self._donor_profiles.values(),
                key=lambda p: p.evidence_count, reverse=True,
            )[:50]

        return candidates

    # ------------------------------------------------------------------ #
    # Detailed scoring
    # ------------------------------------------------------------------ #

    def _detailed_score(
        self,
        case: CaseInput,
        disease: Optional[DiseaseIdentity],
        shortlist: list[DonorProfile],
        graph_data: Any,
    ) -> list[DonorCandidate]:
        """Compute per-view similarity and composite score."""

        case_genes = {v.gene for v in case.mutations}
        case_pathways = set(case.expression_programs)
        results: list[DonorCandidate] = []

        for profile in shortlist:
            view_scores: dict[str, float] = {}

            # Molecular similarity
            if self._mol_sim is not None:
                view_scores["molecular"] = float(
                    self._mol_sim.compute(case, profile)
                )
            else:
                view_scores["molecular"] = self._jaccard(case_genes, profile.mutation_set)

            # Pathway similarity
            if self._pw_sim is not None:
                view_scores["pathway"] = float(
                    self._pw_sim.compute(case_pathways, set(profile.pathways))
                )
            else:
                view_scores["pathway"] = self._jaccard(
                    case_pathways, set(profile.pathways)
                )

            # Histology similarity
            view_scores["histology"] = self._histology_score(case, disease, profile)

            # Evidence strength
            view_scores["evidence"] = self._evidence_score(profile)

            # Lineage similarity
            view_scores["lineage"] = self._lineage_score(disease, profile)

            # Bonuses
            bonus = 0.0
            driver_overlap = case_genes & profile.mutation_set
            if any(self._is_driver(g) for g in driver_overlap):
                bonus += self.driver_gene_bonus
            if view_scores["lineage"] > 0.8:
                bonus += self.lineage_match_bonus

            # Composite
            w = self.weights.as_array()
            scores_arr = np.array([
                view_scores["molecular"],
                view_scores["pathway"],
                view_scores["histology"],
                view_scores["evidence"],
                view_scores["lineage"],
            ], dtype=np.float64)
            composite = float(np.dot(w, scores_arr) + bonus)
            composite = float(np.clip(composite, 0.0, 1.0))

            # Determine analog type
            analog_type = self._classify_analog(view_scores, composite)

            results.append(DonorCandidate(
                disease=profile.disease,
                analog_type=analog_type,
                similarity_scores=view_scores,
                composite_score=composite,
                shared_pathways=list(case_pathways & set(profile.pathways)),
                shared_biomarkers=list(case_genes & profile.mutation_set),
                shared_lineage=profile.lineage,
                confidence=self._confidence_from_scores(view_scores, composite),
                explanation=self._explain_selection(profile, view_scores, analog_type),
            ))

        return results

    # ------------------------------------------------------------------ #
    # Analog Constellation
    # ------------------------------------------------------------------ #

    def _build_constellation(
        self, donors: list[DonorCandidate]
    ) -> list[ConstellationPoint]:
        """Build the Analog Constellation from ranked donors.

        Instead of choosing a single best analog, we identify each donor's
        *dominant contribution view* so clinicians see which aspects of the
        rare cancer each donor covers.
        """
        constellation: list[ConstellationPoint] = []
        for rank, donor in enumerate(donors, 1):
            dominant = max(donor.similarity_scores, key=donor.similarity_scores.get) if donor.similarity_scores else "unknown"
            constellation.append(ConstellationPoint(
                donor=donor,
                view_scores=dict(donor.similarity_scores),
                dominant_view=dominant,
                contribution_rank=rank,
            ))
        return constellation

    @staticmethod
    def _log_constellation(case_id: str, constellation: list[ConstellationPoint]) -> None:
        logger.info(
            "Analog Constellation for %s: %d points", case_id, len(constellation),
        )
        for pt in constellation[:5]:
            logger.info(
                "  #%d %s (dominant=%s, score=%.3f)",
                pt.contribution_rank,
                pt.donor.disease.primary_name,
                pt.dominant_view,
                pt.donor.composite_score,
            )

    # ------------------------------------------------------------------ #
    # Scoring helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _jaccard(a: set, b: set) -> float:
        if not a and not b:
            return 0.0
        intersection = len(a & b)
        union = len(a | b)
        return intersection / union if union else 0.0

    @staticmethod
    def _histology_score(
        case: CaseInput,
        disease: Optional[DiseaseIdentity],
        profile: DonorProfile,
    ) -> float:
        if case.histology_code and profile.histology_code:
            if case.histology_code == profile.histology_code:
                return 1.0
            if case.histology_code[:3] == profile.histology_code[:3]:
                return 0.6
            return 0.1
        if case.histology and profile.disease.primary_name:
            overlap = set(case.histology.lower().split()) & set(
                profile.disease.primary_name.lower().split()
            )
            return min(1.0, len(overlap) * 0.25)
        return 0.0

    @staticmethod
    def _evidence_score(profile: DonorProfile) -> float:
        tier_scores = {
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
        base = tier_scores.get(profile.evidence_tier_best, 0.0)
        count_bonus = min(0.3, math.log1p(profile.evidence_count) * 0.05)
        return float(np.clip(base + count_bonus, 0.0, 1.0))

    @staticmethod
    def _lineage_score(
        disease: Optional[DiseaseIdentity], profile: DonorProfile
    ) -> float:
        if disease is None or profile.lineage is None:
            return 0.0
        if disease.parent_disease and profile.lineage:
            if disease.parent_disease.lower() == profile.lineage.lower():
                return 1.0
        return 0.1

    @staticmethod
    def _is_driver(gene: GeneSymbol) -> bool:
        known_drivers = {
            "TP53", "KRAS", "BRAF", "PIK3CA", "EGFR", "PTEN", "RB1",
            "APC", "NRAS", "IDH1", "IDH2", "FGFR2", "ALK", "RET",
            "MET", "ERBB2", "BRCA1", "BRCA2", "CDKN2A", "NF1",
        }
        return gene.upper() in known_drivers

    @staticmethod
    def _classify_analog(scores: dict[str, float], composite: float) -> AnalogType:
        if composite > 0.8:
            return AnalogType.DIRECT
        if scores.get("lineage", 0) > 0.7:
            return AnalogType.LINEAGE
        if scores.get("pathway", 0) > 0.5:
            return AnalogType.PATHWAY
        if scores.get("histology", 0) > 0.5:
            return AnalogType.SITE
        if scores.get("evidence", 0) > 0.3 and composite > 0.2:
            return AnalogType.PRECLINICAL
        if composite > 0.15:
            return AnalogType.WEAK
        return AnalogType.NONE

    @staticmethod
    def _confidence_from_scores(
        scores: dict[str, float], composite: float
    ) -> ConfidenceScore:
        top2 = sorted(scores.values(), reverse=True)[:2]
        avg_top2 = float(np.mean(top2)) if top2 else 0.0
        return float(np.clip(0.5 * composite + 0.5 * avg_top2, 0.0, 1.0))

    @staticmethod
    def _explain_selection(
        profile: DonorProfile,
        scores: dict[str, float],
        analog_type: AnalogType,
    ) -> str:
        dominant = max(scores, key=scores.get) if scores else "unknown"
        parts = [
            f"Analog type: {analog_type.value}.",
            f"Dominant view: {dominant} ({scores.get(dominant, 0):.2f}).",
        ]
        if profile.mutation_set:
            parts.append(f"Shared driver genes possible from {len(profile.mutation_set)} mutations.")
        if profile.evidence_count:
            parts.append(f"{profile.evidence_count} evidence statements available.")
        return " ".join(parts)
