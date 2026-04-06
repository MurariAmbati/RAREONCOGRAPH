"""
ClinicalSimilarity — clinical-feature comparison for cancer cases.

Computes Gower distance on mixed clinical features, stage-aware comparison,
age-group matching, and histology similarity via ontology distance.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np

from rareoncograph.types import CaseInput, DiseaseIdentity

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Ontology distance helper
# ---------------------------------------------------------------------------

_STAGE_ORDER = ["I", "IA", "IB", "II", "IIA", "IIB", "III", "IIIA", "IIIB", "IIIC", "IV", "IVA", "IVB"]
_STAGE_INDEX = {s: i for i, s in enumerate(_STAGE_ORDER)}

_AGE_GROUPS = [
    (0, 4, "infant"),
    (5, 14, "child"),
    (15, 29, "aya"),
    (30, 49, "young_adult"),
    (50, 69, "adult"),
    (70, 120, "elderly"),
]


def _age_to_group(age: Optional[int]) -> Optional[str]:
    if age is None:
        return None
    for lo, hi, label in _AGE_GROUPS:
        if lo <= age <= hi:
            return label
    return "elderly" if age > 120 else None


# ---------------------------------------------------------------------------
# Gower distance components
# ---------------------------------------------------------------------------

def _numerical_distance(a: Optional[float], b: Optional[float], range_val: float) -> Optional[float]:
    """Normalised absolute difference for a numerical feature."""
    if a is None or b is None or range_val <= 0:
        return None
    return abs(a - b) / range_val


def _categorical_match(a: Optional[str], b: Optional[str]) -> Optional[float]:
    """0/1 indicator for categorical feature equality."""
    if a is None or b is None:
        return None
    return 0.0 if a.strip().lower() == b.strip().lower() else 1.0


def _ordinal_distance(
    a: Optional[str], b: Optional[str], order: dict[str, int]
) -> Optional[float]:
    """Normalised ordinal distance."""
    if a is None or b is None:
        return None
    ia = order.get(a.upper().strip())
    ib = order.get(b.upper().strip())
    if ia is None or ib is None:
        return None
    max_range = max(order.values()) - min(order.values())
    if max_range == 0:
        return 0.0
    return abs(ia - ib) / max_range


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class ClinicalSimilarityConfig:
    """Weights and parameters for clinical similarity."""
    stage_weight: float = 0.20
    age_weight: float = 0.15
    sex_weight: float = 0.05
    histology_weight: float = 0.25
    site_weight: float = 0.15
    grade_weight: float = 0.10
    pediatric_weight: float = 0.10
    age_range: float = 100.0  # normalisation range for age


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class ClinicalSimilarity:
    """Multi-attribute clinical similarity using Gower distance.

    Handles mixed data types:
    - **Numerical**: age (normalised absolute difference).
    - **Ordinal**: stage, grade (normalised rank distance).
    - **Categorical**: sex, histology, site (exact match or ontology distance).
    - **Binary**: is_pediatric.

    Missing values are excluded pair-wise (Gower convention).
    """

    def __init__(
        self,
        config: Optional[ClinicalSimilarityConfig] = None,
        histology_ontology: Optional[dict[str, list[str]]] = None,
    ) -> None:
        self.cfg = config or ClinicalSimilarityConfig()
        self._histology_ontology = histology_ontology or {}

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def compute(self, case_a: CaseInput, case_b: CaseInput) -> float:
        """Return similarity in [0, 1] (1 = identical)."""
        dist = self.gower_distance(case_a, case_b)
        return 1.0 - dist

    def gower_distance(self, case_a: CaseInput, case_b: CaseInput) -> float:
        """Return Gower distance in [0, 1] (0 = identical)."""
        components: list[tuple[Optional[float], float]] = []

        # Stage (ordinal)
        components.append((
            _ordinal_distance(case_a.stage, case_b.stage, _STAGE_INDEX),
            self.cfg.stage_weight,
        ))

        # Age (numerical)
        components.append((
            _numerical_distance(
                float(case_a.age_at_diagnosis) if case_a.age_at_diagnosis is not None else None,
                float(case_b.age_at_diagnosis) if case_b.age_at_diagnosis is not None else None,
                self.cfg.age_range,
            ),
            self.cfg.age_weight,
        ))

        # Sex (categorical)
        components.append((
            _categorical_match(case_a.sex, case_b.sex),
            self.cfg.sex_weight,
        ))

        # Histology (ontology-aware)
        components.append((
            self._histology_distance(case_a, case_b),
            self.cfg.histology_weight,
        ))

        # Anatomical site (categorical)
        components.append((
            _categorical_match(case_a.anatomical_site, case_b.anatomical_site),
            self.cfg.site_weight,
        ))

        # Grade (ordinal-ish)
        components.append((
            _categorical_match(case_a.grade, case_b.grade),
            self.cfg.grade_weight,
        ))

        # Pediatric flag (binary)
        ped_dist: Optional[float] = 0.0 if case_a.is_pediatric == case_b.is_pediatric else 1.0
        components.append((ped_dist, self.cfg.pediatric_weight))

        # Aggregate (Gower: weighted mean of available components)
        numerator = 0.0
        denominator = 0.0
        for dist_val, weight in components:
            if dist_val is not None:
                numerator += weight * dist_val
                denominator += weight

        if denominator < 1e-12:
            return 1.0  # no information → maximal distance
        return float(np.clip(numerator / denominator, 0.0, 1.0))

    # ------------------------------------------------------------------ #
    # Pairwise
    # ------------------------------------------------------------------ #

    def pairwise_matrix(self, cases: Sequence[CaseInput]) -> np.ndarray:
        """Return N×N similarity matrix."""
        n = len(cases)
        mat = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            mat[i, i] = 1.0
            for j in range(i + 1, n):
                sim = self.compute(cases[i], cases[j])
                mat[i, j] = sim
                mat[j, i] = sim
        return mat

    # ------------------------------------------------------------------ #
    # Age-group matching
    # ------------------------------------------------------------------ #

    def age_group_similarity(self, case_a: CaseInput, case_b: CaseInput) -> float:
        """Binary age-group match (1.0 if same group, else partial credit)."""
        ga = _age_to_group(case_a.age_at_diagnosis)
        gb = _age_to_group(case_b.age_at_diagnosis)
        if ga is None or gb is None:
            return 0.0
        if ga == gb:
            return 1.0
        # Partial credit for adjacent groups
        group_labels = [g[2] for g in _AGE_GROUPS]
        try:
            ia = group_labels.index(ga)
            ib = group_labels.index(gb)
        except ValueError:
            return 0.0
        distance = abs(ia - ib)
        return max(0.0, 1.0 - distance * 0.25)

    # ------------------------------------------------------------------ #
    # Stage-aware comparison
    # ------------------------------------------------------------------ #

    @staticmethod
    def stage_similarity(stage_a: Optional[str], stage_b: Optional[str]) -> float:
        """Normalised stage similarity."""
        dist = _ordinal_distance(stage_a, stage_b, _STAGE_INDEX)
        if dist is None:
            return 0.0
        return 1.0 - dist

    # ------------------------------------------------------------------ #
    # Histology via ontology
    # ------------------------------------------------------------------ #

    def _histology_distance(self, case_a: CaseInput, case_b: CaseInput) -> Optional[float]:
        """Distance between histologies using the ontology tree."""
        ha = case_a.histology_code or (case_a.histology or "").strip().lower()
        hb = case_b.histology_code or (case_b.histology or "").strip().lower()
        if not ha or not hb:
            return None
        if ha == hb:
            return 0.0

        # Ontology path distance
        path_a = self._histology_ontology.get(ha, [ha])
        path_b = self._histology_ontology.get(hb, [hb])
        common = set(path_a) & set(path_b)
        if not common:
            return 1.0

        max_depth = max(len(path_a), len(path_b))
        deepest_common = max(
            (min(path_a.index(c) if c in path_a else max_depth,
                 path_b.index(c) if c in path_b else max_depth)
             for c in common),
            default=max_depth,
        )
        return float(np.clip(deepest_common / max(max_depth, 1), 0.0, 1.0))

    def histology_similarity(self, case_a: CaseInput, case_b: CaseInput) -> float:
        """Return histology similarity in [0, 1]."""
        dist = self._histology_distance(case_a, case_b)
        if dist is None:
            return 0.0
        return 1.0 - dist
