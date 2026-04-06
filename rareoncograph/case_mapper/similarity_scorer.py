"""
CaseSimilarityScorer — compute multi-view similarity between CaseModel instances.

Views:
  * Genomic similarity: Jaccard on mutation sets, cosine on expression vectors.
  * Clinical similarity: Gower distance over mixed clinical features.
  * Pathway similarity: Jaccard on activated pathways.
  * Evidence overlap: shared evidence statements.
  * Weighted combination into a single composite score.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Optional, Sequence

import numpy as np

from rareoncograph.case_mapper.case_model import CaseModel
from rareoncograph.case_mapper.biomarker_extractor import BiomarkerExtractor
from rareoncograph.case_mapper.utils import normalize_gene_symbol

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Distance / similarity functions
# ---------------------------------------------------------------------------

def jaccard_similarity(set_a: set[str], set_b: set[str]) -> float:
    """Jaccard index between two sets. Returns 0.0 if both are empty."""
    if not set_a and not set_b:
        return 0.0
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union if union > 0 else 0.0


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors."""
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom < 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


def gower_distance_element(
    val_a: Any,
    val_b: Any,
    kind: str,
    range_val: float = 1.0,
) -> tuple[float, float]:
    """Compute the Gower distance contribution for one feature.

    Returns (distance_contribution, weight) where weight=0 when either
    value is missing.
    """
    if val_a is None or val_b is None:
        return (0.0, 0.0)

    if kind == "numeric":
        r = range_val if range_val > 0 else 1.0
        d = abs(float(val_a) - float(val_b)) / r
        return (d, 1.0)
    elif kind == "binary":
        d = 0.0 if val_a == val_b else 1.0
        return (d, 1.0)
    elif kind == "categorical":
        d = 0.0 if str(val_a).lower() == str(val_b).lower() else 1.0
        return (d, 1.0)
    return (0.0, 0.0)


def gower_distance(
    features_a: dict[str, Any],
    features_b: dict[str, Any],
    feature_specs: list[dict[str, Any]],
) -> float:
    """Compute Gower distance between two feature dicts.

    feature_specs: list of {name, kind, range} dicts.
    Returns a distance in [0, 1].
    """
    total_dist = 0.0
    total_weight = 0.0
    for spec in feature_specs:
        name = spec["name"]
        kind = spec.get("kind", "numeric")
        range_val = spec.get("range", 1.0)
        d, w = gower_distance_element(
            features_a.get(name), features_b.get(name), kind, range_val,
        )
        total_dist += d * w
        total_weight += w

    if total_weight < 1e-9:
        return 1.0  # completely missing → max distance
    return total_dist / total_weight


# ---------------------------------------------------------------------------
# Feature extraction helpers for similarity
# ---------------------------------------------------------------------------

_CLINICAL_FEATURE_SPECS: list[dict[str, Any]] = [
    {"name": "age", "kind": "numeric", "range": 100.0},
    {"name": "stage_numeric", "kind": "numeric", "range": 4.0},
    {"name": "grade_numeric", "kind": "numeric", "range": 4.0},
    {"name": "ecog_ps", "kind": "numeric", "range": 5.0},
    {"name": "sex", "kind": "categorical"},
    {"name": "histology", "kind": "categorical"},
    {"name": "anatomical_site", "kind": "categorical"},
    {"name": "is_pediatric", "kind": "binary"},
    {"name": "tmb", "kind": "numeric", "range": 50.0},
    {"name": "n_mutations", "kind": "numeric", "range": 100.0},
]


def _extract_clinical_dict(case: CaseModel) -> dict[str, Any]:
    """Extract clinical feature dict for Gower distance."""
    from rareoncograph.case_mapper.clinical_feature_extractor import (
        stage_to_numeric,
        grade_to_numeric,
    )
    return {
        "age": case.clinical.age_at_diagnosis,
        "stage_numeric": stage_to_numeric(case.clinical.stage),
        "grade_numeric": grade_to_numeric(case.clinical.grade),
        "ecog_ps": case.clinical.ecog_ps,
        "sex": case.clinical.sex,
        "histology": case.clinical.histology,
        "anatomical_site": case.clinical.anatomical_site,
        "is_pediatric": case.clinical.is_pediatric,
        "tmb": case.molecular.tmb,
        "n_mutations": len(case.molecular.mutations),
    }


def _extract_pathway_set(case: CaseModel, extractor: BiomarkerExtractor) -> set[str]:
    """Extract the set of activated pathway labels for a case."""
    biomarkers = extractor.extract(
        mutations=case.molecular.mutations,
        fusions=case.molecular.fusions,
        copy_number_events=case.molecular.copy_number_events,
    )
    return {
        bm.name.replace("Pathway:", "")
        for bm in biomarkers
        if bm.category == "signature" and bm.status in ("activated", "single_hit")
    }


# ---------------------------------------------------------------------------
# CaseSimilarityScorer
# ---------------------------------------------------------------------------

class CaseSimilarityScorer:
    """Compute multi-view similarity between CaseModel instances.

    Views:
      * **genomic**: Jaccard on mutated-gene sets + cosine on expression.
      * **clinical**: Gower distance on clinical features.
      * **pathway**: Jaccard on activated pathways.
      * **evidence**: Jaccard on shared biomarker labels.
      * **composite**: Weighted combination of all views.

    Usage::

        scorer = CaseSimilarityScorer()
        score = scorer.composite(case_a, case_b)
        detail = scorer.all_views(case_a, case_b)
    """

    def __init__(
        self,
        weights: Optional[dict[str, float]] = None,
        biomarker_extractor: Optional[BiomarkerExtractor] = None,
    ) -> None:
        """
        Args:
            weights: Per-view weights for composite score.
                Defaults: genomic=0.35, clinical=0.25, pathway=0.25, evidence=0.15.
            biomarker_extractor: For pathway extraction.
        """
        self._weights = weights or {
            "genomic": 0.35,
            "clinical": 0.25,
            "pathway": 0.25,
            "evidence": 0.15,
        }
        self._bm_extractor = biomarker_extractor or BiomarkerExtractor()

    # ------------------------------------------------------------------
    # Individual view scores
    # ------------------------------------------------------------------

    def genomic_similarity(self, a: CaseModel, b: CaseModel) -> float:
        """Genomic view: Jaccard on mutated genes + cosine on expression.

        If neither case has expression data, only mutation Jaccard is returned.
        """
        gene_jacc = jaccard_similarity(a.get_all_altered_genes(), b.get_all_altered_genes())

        # Expression cosine (if both have expression data)
        expr_cos = 0.0
        if a.molecular.expression_values and b.molecular.expression_values:
            shared_genes = sorted(set(a.molecular.expression_values) & set(b.molecular.expression_values))
            if shared_genes:
                vec_a = np.array([a.molecular.expression_values[g] for g in shared_genes])
                vec_b = np.array([b.molecular.expression_values[g] for g in shared_genes])
                expr_cos = cosine_similarity(vec_a, vec_b)
            # Blend: 50% mutation, 50% expression
            return 0.5 * gene_jacc + 0.5 * max(0.0, expr_cos)

        return gene_jacc

    def clinical_similarity(self, a: CaseModel, b: CaseModel) -> float:
        """Clinical view: 1 - Gower distance on clinical features."""
        feat_a = _extract_clinical_dict(a)
        feat_b = _extract_clinical_dict(b)
        dist = gower_distance(feat_a, feat_b, _CLINICAL_FEATURE_SPECS)
        return 1.0 - dist

    def pathway_similarity(self, a: CaseModel, b: CaseModel) -> float:
        """Pathway view: Jaccard on activated pathway labels."""
        pw_a = _extract_pathway_set(a, self._bm_extractor)
        pw_b = _extract_pathway_set(b, self._bm_extractor)
        return jaccard_similarity(pw_a, pw_b)

    def evidence_similarity(self, a: CaseModel, b: CaseModel) -> float:
        """Evidence overlap: Jaccard on extracted biomarker labels."""
        bm_a = self._bm_extractor.extract(
            mutations=a.molecular.mutations,
            fusions=a.molecular.fusions,
            copy_number_events=a.molecular.copy_number_events,
            tmb=a.molecular.tmb,
            msi_status=a.molecular.msi_status,
            hrd_score=a.molecular.hrd_score,
        )
        bm_b = self._bm_extractor.extract(
            mutations=b.molecular.mutations,
            fusions=b.molecular.fusions,
            copy_number_events=b.molecular.copy_number_events,
            tmb=b.molecular.tmb,
            msi_status=b.molecular.msi_status,
            hrd_score=b.molecular.hrd_score,
        )
        labels_a = {bm.label for bm in bm_a}
        labels_b = {bm.label for bm in bm_b}
        return jaccard_similarity(labels_a, labels_b)

    # ------------------------------------------------------------------
    # Composite score
    # ------------------------------------------------------------------

    def composite(self, a: CaseModel, b: CaseModel) -> float:
        """Weighted composite similarity score in [0, 1]."""
        scores = self.all_views(a, b)
        total_w = sum(self._weights.values())
        if total_w < 1e-9:
            return 0.0
        composite_score = sum(
            self._weights.get(view, 0.0) * scores.get(view, 0.0)
            for view in self._weights
        )
        return composite_score / total_w

    def all_views(self, a: CaseModel, b: CaseModel) -> dict[str, float]:
        """Compute all view scores and composite."""
        views = {
            "genomic": self.genomic_similarity(a, b),
            "clinical": self.clinical_similarity(a, b),
            "pathway": self.pathway_similarity(a, b),
            "evidence": self.evidence_similarity(a, b),
        }
        total_w = sum(self._weights.values())
        if total_w > 0:
            views["composite"] = sum(
                self._weights.get(v, 0.0) * views.get(v, 0.0) for v in self._weights
            ) / total_w
        else:
            views["composite"] = 0.0
        return views

    # ------------------------------------------------------------------
    # Pairwise computation
    # ------------------------------------------------------------------

    def pairwise_matrix(
        self,
        cases: Sequence[CaseModel],
        view: str = "composite",
    ) -> np.ndarray:
        """Compute an N×N pairwise similarity matrix for a list of cases.

        Args:
            cases: List of CaseModel instances.
            view: Which view to compute ("genomic", "clinical", "pathway",
                  "evidence", or "composite").

        Returns:
            NxN numpy array of similarities.
        """
        n = len(cases)
        mat = np.eye(n)
        scorer_fn = {
            "genomic": self.genomic_similarity,
            "clinical": self.clinical_similarity,
            "pathway": self.pathway_similarity,
            "evidence": self.evidence_similarity,
            "composite": self.composite,
        }.get(view, self.composite)

        for i in range(n):
            for j in range(i + 1, n):
                score = scorer_fn(cases[i], cases[j])
                mat[i, j] = score
                mat[j, i] = score
        return mat

    def top_similar(
        self,
        query: CaseModel,
        candidates: Sequence[CaseModel],
        top_k: int = 10,
        view: str = "composite",
    ) -> list[tuple[int, float, dict[str, float]]]:
        """Find the top-k most similar cases from a candidate list.

        Returns list of (index, composite_score, view_scores) sorted desc.
        """
        scored: list[tuple[int, float, dict[str, float]]] = []
        for idx, candidate in enumerate(candidates):
            views = self.all_views(query, candidate)
            if view in views:
                score = views[view]
            else:
                score = views.get("composite", 0.0)
            scored.append((idx, score, views))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]
