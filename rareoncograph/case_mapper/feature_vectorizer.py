"""
FeatureVectorizer — convert a CaseModel into a fixed-length feature vector
for downstream ML.

Handles mixed types (categorical, numerical, binary, multi-hot), missing-value
imputation strategies, feature selection via mutual information, and
dimensionality reduction via PCA.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from typing import Any, Optional, Sequence

import numpy as np

from rareoncograph.case_mapper.case_model import CaseModel
from rareoncograph.case_mapper.clinical_feature_extractor import (
    ClinicalFeatureExtractor,
    normalize_grade,
    normalize_stage,
    stage_to_numeric,
    grade_to_numeric,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Imputation strategies
# ---------------------------------------------------------------------------

class ImputationStrategy:
    """Numeric imputation strategies."""
    ZERO = "zero"
    MEAN = "mean"
    MEDIAN = "median"
    MINUS_ONE = "minus_one"


def _impute_values(
    values: list[Optional[float]],
    strategy: str = ImputationStrategy.MEDIAN,
) -> list[float]:
    """Impute None values in a list of floats."""
    present = [v for v in values if v is not None]
    if not present:
        fill = 0.0
    elif strategy == ImputationStrategy.MEAN:
        fill = sum(present) / len(present)
    elif strategy == ImputationStrategy.MEDIAN:
        s = sorted(present)
        mid = len(s) // 2
        fill = s[mid] if len(s) % 2 == 1 else (s[mid - 1] + s[mid]) / 2
    elif strategy == ImputationStrategy.MINUS_ONE:
        fill = -1.0
    else:
        fill = 0.0

    return [v if v is not None else fill for v in values]


# ---------------------------------------------------------------------------
# Feature schema
# ---------------------------------------------------------------------------

class FeatureSpec:
    """Specification for a single feature."""

    def __init__(
        self,
        name: str,
        kind: str,  # "numeric", "binary", "categorical", "multi_hot"
        categories: Optional[list[str]] = None,
        default: float = 0.0,
    ) -> None:
        self.name = name
        self.kind = kind
        self.categories = categories or []
        self.default = default

    @property
    def dim(self) -> int:
        """Dimensionality contributed by this feature."""
        if self.kind == "categorical":
            return len(self.categories)
        if self.kind == "multi_hot":
            return len(self.categories)
        return 1


# Default clinical schema
_DEFAULT_NUMERIC_FEATURES = [
    "age", "tmb", "hrd_score", "pdl1_tps", "ecog_ps",
    "n_mutations", "n_fusions", "n_cnvs", "n_treatments",
]

_DEFAULT_BINARY_FEATURES = [
    "msi_high", "tmb_high", "hrd_positive", "pdl1_high",
    "is_pediatric",
]

_STAGE_CATEGORIES = ["0", "I", "II", "III", "IV"]
_GRADE_CATEGORIES = ["G1", "G2", "G3", "G4"]
_SEX_CATEGORIES = ["male", "female", "other"]


# ---------------------------------------------------------------------------
# FeatureVectorizer
# ---------------------------------------------------------------------------

class FeatureVectorizer:
    """Convert CaseModel instances into fixed-length numeric feature vectors.

    Pipeline:
    1. Extract numeric, binary, categorical, and multi-hot features.
    2. Impute missing values.
    3. Normalise / scale.
    4. (Optional) Select features via mutual information.
    5. (Optional) Reduce dimensionality via PCA.

    Usage::

        vectorizer = FeatureVectorizer()
        vectorizer.fit(cases)
        vec = vectorizer.transform(case)
    """

    def __init__(
        self,
        gene_vocabulary: Optional[list[str]] = None,
        imputation: str = ImputationStrategy.MEDIAN,
        max_gene_dims: int = 200,
    ) -> None:
        """
        Args:
            gene_vocabulary: Fixed gene list for multi-hot mutation encoding.
            imputation: Imputation strategy for missing numeric values.
            max_gene_dims: Maximum number of gene dimensions to include.
        """
        self._gene_vocab: list[str] = gene_vocabulary or []
        self._imputation = imputation
        self._max_gene_dims = max_gene_dims

        # Fitted parameters
        self._fitted = False
        self._feature_specs: list[FeatureSpec] = []
        self._means: dict[str, float] = {}
        self._stds: dict[str, float] = {}
        self._pca_components: Optional[np.ndarray] = None
        self._pca_mean: Optional[np.ndarray] = None
        self._clinical_extractor = ClinicalFeatureExtractor()

    @property
    def n_features(self) -> int:
        """Total dimensionality of the output vector."""
        if self._pca_components is not None:
            return self._pca_components.shape[0]
        return sum(fs.dim for fs in self._feature_specs)

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(self, cases: Sequence[CaseModel]) -> "FeatureVectorizer":
        """Fit the vectorizer on a collection of cases.

        Learns: gene vocabulary (if not provided), per-feature mean/std.
        """
        # Build gene vocabulary from training data if not provided
        if not self._gene_vocab:
            gene_counts: Counter[str] = Counter()
            for case in cases:
                gene_counts.update(case.get_all_altered_genes())
            # Keep most common genes up to max_gene_dims
            self._gene_vocab = [
                g for g, _ in gene_counts.most_common(self._max_gene_dims)
            ]

        # Build feature specs
        self._feature_specs = self._build_feature_specs()

        # Compute means / stds for numeric features from training data
        numeric_vals: dict[str, list[Optional[float]]] = {
            fs.name: [] for fs in self._feature_specs if fs.kind == "numeric"
        }
        for case in cases:
            numeric = case.get_numeric_features()
            for name in numeric_vals:
                numeric_vals[name].append(numeric.get(name))

        for name, vals in numeric_vals.items():
            present = [v for v in vals if v is not None]
            if present:
                self._means[name] = sum(present) / len(present)
                var = sum((x - self._means[name]) ** 2 for x in present) / len(present)
                self._stds[name] = math.sqrt(var) if var > 0 else 1.0
            else:
                self._means[name] = 0.0
                self._stds[name] = 1.0

        self._fitted = True
        logger.info(
            "FeatureVectorizer fitted: %d features, %d gene dims",
            self.n_features, len(self._gene_vocab),
        )
        return self

    def _build_feature_specs(self) -> list[FeatureSpec]:
        specs: list[FeatureSpec] = []
        for name in _DEFAULT_NUMERIC_FEATURES:
            specs.append(FeatureSpec(name, "numeric"))
        for name in _DEFAULT_BINARY_FEATURES:
            specs.append(FeatureSpec(name, "binary"))
        specs.append(FeatureSpec("stage", "categorical", _STAGE_CATEGORIES))
        specs.append(FeatureSpec("grade", "categorical", _GRADE_CATEGORIES))
        specs.append(FeatureSpec("sex", "categorical", _SEX_CATEGORIES))
        specs.append(FeatureSpec("mutated_genes", "multi_hot", self._gene_vocab))
        return specs

    # ------------------------------------------------------------------
    # Transform
    # ------------------------------------------------------------------

    def transform(self, case: CaseModel) -> np.ndarray:
        """Transform a single CaseModel into a feature vector.

        Returns a 1-D numpy array of shape (n_features,).
        """
        if not self._fitted:
            raise RuntimeError("FeatureVectorizer must be fit() before transform().")

        parts: list[np.ndarray] = []
        numeric = case.get_numeric_features()
        binary = case.get_binary_feature_dict()

        for fs in self._feature_specs:
            if fs.kind == "numeric":
                raw_val = numeric.get(fs.name)
                if raw_val is None:
                    val = 0.0  # will be scaled to mean
                else:
                    mean = self._means.get(fs.name, 0.0)
                    std = self._stds.get(fs.name, 1.0)
                    val = (raw_val - mean) / std
                parts.append(np.array([val]))

            elif fs.kind == "binary":
                parts.append(np.array([float(binary.get(fs.name, 0))]))

            elif fs.kind == "categorical":
                one_hot = np.zeros(fs.dim)
                raw_val = self._get_categorical_value(case, fs.name)
                if raw_val is not None and raw_val in fs.categories:
                    idx = fs.categories.index(raw_val)
                    one_hot[idx] = 1.0
                parts.append(one_hot)

            elif fs.kind == "multi_hot":
                multi = np.zeros(fs.dim)
                if fs.name == "mutated_genes":
                    altered = case.get_all_altered_genes()
                    for i, gene in enumerate(fs.categories):
                        if gene in altered:
                            multi[i] = 1.0
                parts.append(multi)

        vec = np.concatenate(parts)

        if self._pca_components is not None and self._pca_mean is not None:
            vec = (vec - self._pca_mean) @ self._pca_components.T

        return vec

    def transform_batch(self, cases: Sequence[CaseModel]) -> np.ndarray:
        """Transform multiple cases into a feature matrix (n_cases × n_features)."""
        return np.vstack([self.transform(c) for c in cases])

    # ------------------------------------------------------------------
    # PCA dimensionality reduction
    # ------------------------------------------------------------------

    def fit_pca(self, cases: Sequence[CaseModel], n_components: int = 50) -> "FeatureVectorizer":
        """Fit PCA on training cases for dimensionality reduction.

        Must be called after ``fit()``.
        """
        if not self._fitted:
            raise RuntimeError("Call fit() before fit_pca().")

        mat = self.transform_batch(cases)
        n_components = min(n_components, mat.shape[0], mat.shape[1])

        self._pca_mean = np.mean(mat, axis=0)
        centered = mat - self._pca_mean

        # SVD-based PCA
        U, S, Vt = np.linalg.svd(centered, full_matrices=False)
        self._pca_components = Vt[:n_components, :]

        explained = (S[:n_components] ** 2) / (np.sum(S ** 2) + 1e-12)
        logger.info(
            "PCA fitted: %d components, %.1f%% variance explained",
            n_components, 100 * float(np.sum(explained)),
        )
        return self

    # ------------------------------------------------------------------
    # Feature selection via mutual information
    # ------------------------------------------------------------------

    def select_features_mi(
        self,
        cases: Sequence[CaseModel],
        labels: Sequence[int],
        top_k: int = 100,
    ) -> list[str]:
        """Select the top-k features by mutual information with labels.

        Args:
            cases: Training cases.
            labels: Integer labels (e.g., disease class indices).
            top_k: Number of features to keep.

        Returns:
            List of selected feature names.
        """
        mat = self.transform_batch(cases)
        y = np.array(labels)
        n_samples, n_features = mat.shape
        top_k = min(top_k, n_features)

        mi_scores = np.zeros(n_features)
        # Discretise feature values into bins for MI estimation
        n_bins = max(3, int(math.sqrt(n_samples)))

        for j in range(n_features):
            col = mat[:, j]
            if np.std(col) < 1e-9:
                continue
            # Bin the feature
            bins = np.linspace(col.min() - 1e-9, col.max() + 1e-9, n_bins + 1)
            digitized = np.digitize(col, bins) - 1

            mi_scores[j] = self._mutual_information(digitized, y)

        top_indices = np.argsort(mi_scores)[::-1][:top_k]

        # Map indices to feature names
        feature_names = self._index_to_names()
        selected = [feature_names[i] for i in top_indices if i < len(feature_names)]
        logger.info("MI feature selection: kept %d / %d features", len(selected), n_features)
        return selected

    @staticmethod
    def _mutual_information(x: np.ndarray, y: np.ndarray) -> float:
        """Compute mutual information I(X;Y) for discrete variables."""
        n = len(x)
        if n == 0:
            return 0.0

        # Joint and marginal distributions
        xy_counts: dict[tuple[int, int], int] = {}
        x_counts: dict[int, int] = {}
        y_counts: dict[int, int] = {}

        for xi, yi in zip(x, y):
            xy_counts[(xi, yi)] = xy_counts.get((xi, yi), 0) + 1
            x_counts[xi] = x_counts.get(xi, 0) + 1
            y_counts[yi] = y_counts.get(yi, 0) + 1

        mi = 0.0
        for (xi, yi), count in xy_counts.items():
            p_xy = count / n
            p_x = x_counts[xi] / n
            p_y = y_counts[yi] / n
            if p_xy > 0 and p_x > 0 and p_y > 0:
                mi += p_xy * math.log(p_xy / (p_x * p_y))

        return max(mi, 0.0)

    def _index_to_names(self) -> list[str]:
        """Map flat vector indices to feature names."""
        names: list[str] = []
        for fs in self._feature_specs:
            if fs.kind in ("categorical", "multi_hot"):
                for cat in fs.categories:
                    names.append(f"{fs.name}:{cat}")
            else:
                names.append(fs.name)
        return names

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _get_categorical_value(case: CaseModel, feature_name: str) -> Optional[str]:
        """Extract a categorical value from a CaseModel for a known feature."""
        if feature_name == "stage":
            return normalize_stage(case.clinical.stage)
        if feature_name == "grade":
            return normalize_grade(case.clinical.grade)
        if feature_name == "sex":
            sex = case.clinical.sex
            if sex:
                return sex.strip().lower()
            return None
        return None

    def get_feature_names(self) -> list[str]:
        """Return list of all feature names in order."""
        if not self._fitted:
            return []
        return self._index_to_names()

    def feature_importances(
        self,
        cases: Sequence[CaseModel],
        labels: Sequence[int],
    ) -> dict[str, float]:
        """Compute mutual-information importance for each feature.

        Returns {feature_name: MI_score}.
        """
        mat = self.transform_batch(cases)
        y = np.array(labels)
        n_samples, n_features = mat.shape
        n_bins = max(3, int(math.sqrt(n_samples)))

        names = self._index_to_names()
        importances: dict[str, float] = {}
        for j in range(min(n_features, len(names))):
            col = mat[:, j]
            if np.std(col) < 1e-9:
                importances[names[j]] = 0.0
                continue
            bins = np.linspace(col.min() - 1e-9, col.max() + 1e-9, n_bins + 1)
            digitized = np.digitize(col, bins) - 1
            importances[names[j]] = self._mutual_information(digitized, y)
        return importances
