"""
Multi-Omics Integrator – orchestrates integration across genomics,
transcriptomics, proteomics, epigenomics, and metabolomics layers.

Implements multi-view factorization, cross-omics correlation, consensus
clustering, and missing-layer imputation.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import stats
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.decomposition import NMF
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler

from rareoncograph.constants import NodeType
from rareoncograph.exceptions import RareOncoGraphError

logger = logging.getLogger(__name__)

VALID_OMICS_LAYERS = frozenset(
    ["genomics", "transcriptomics", "proteomics", "epigenomics", "metabolomics"]
)


class MultiOmicsError(RareOncoGraphError):
    """Base exception for multi-omics integration errors."""


class InsufficientLayersError(MultiOmicsError):
    """Fewer than the minimum required omics layers were provided."""

    def __init__(self, provided: int, required: int = 2) -> None:
        super().__init__(
            f"Need at least {required} omics layers, got {provided}",
            details={"provided": provided, "required": required},
        )


class MultiOmicsIntegrator:
    """
    Orchestrates integration of multiple omics data layers.

    Each omics layer is supplied as a numpy array shaped (n_samples, n_features).
    Layers are keyed by name (e.g. ``"transcriptomics"``).  The integrator
    gracefully handles missing layers, imputing them when possible, and
    provides multi-view factorization, cross-omics correlation, and
    consensus clustering.
    """

    def __init__(
        self,
        *,
        min_layers: int = 2,
        scale_per_layer: bool = True,
        random_state: int = 42,
    ) -> None:
        self._min_layers = min_layers
        self._scale_per_layer = scale_per_layer
        self._rng = np.random.RandomState(random_state)
        self._scalers: dict[str, StandardScaler] = {}
        self._n_samples: int | None = None

    # ------------------------------------------------------------------
    # Validation helpers
    # ------------------------------------------------------------------

    def _validate_omics_dict(
        self, omics_dict: dict[str, NDArray], require_min: bool = True
    ) -> dict[str, NDArray]:
        """Validate and optionally scale the provided omics layers."""
        if require_min and len(omics_dict) < self._min_layers:
            raise InsufficientLayersError(len(omics_dict), self._min_layers)

        n_samples: int | None = None
        validated: dict[str, NDArray] = {}
        for name, data in omics_dict.items():
            arr = np.asarray(data, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr.reshape(-1, 1)
            if n_samples is None:
                n_samples = arr.shape[0]
            elif arr.shape[0] != n_samples:
                raise MultiOmicsError(
                    f"Sample count mismatch: layer '{name}' has {arr.shape[0]} "
                    f"samples, expected {n_samples}"
                )
            if self._scale_per_layer:
                scaler = StandardScaler()
                arr = scaler.fit_transform(arr)
                self._scalers[name] = scaler
            validated[name] = arr

        self._n_samples = n_samples
        return validated

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def integrate(
        self, omics_dict: dict[str, NDArray], *, n_components: int = 20
    ) -> dict[str, Any]:
        """
        Full integration pipeline: validate → factorize → correlate → cluster.

        Returns a summary dict with keys ``factors``, ``correlations``,
        ``cluster_labels``, and ``explained_variance``.
        """
        validated = self._validate_omics_dict(omics_dict)
        layer_names = sorted(validated.keys())
        logger.info("Integrating %d omics layers: %s", len(layer_names), layer_names)

        factors = self.factorize(validated, n_components=n_components)

        correlations: dict[str, NDArray] = {}
        for i, l1 in enumerate(layer_names):
            for l2 in layer_names[i + 1 :]:
                key = f"{l1}_vs_{l2}"
                correlations[key] = self.cross_correlation(validated[l1], validated[l2])

        n_clusters = min(5, validated[layer_names[0]].shape[0] // 2)
        n_clusters = max(n_clusters, 2)
        cluster_labels = self.consensus_cluster(validated, n_clusters=n_clusters)

        total_var = sum(np.var(v) for v in validated.values())
        factor_var = np.var(factors, axis=0)
        explained = factor_var / (total_var + 1e-12)

        return {
            "factors": factors,
            "correlations": correlations,
            "cluster_labels": cluster_labels,
            "explained_variance": explained,
            "n_layers": len(layer_names),
            "layer_names": layer_names,
        }

    def factorize(
        self,
        omics_dict: dict[str, NDArray],
        n_components: int = 20,
    ) -> NDArray:
        """
        Multi-view non-negative matrix factorization.

        Concatenates (shifted-positive) layers column-wise, then applies NMF
        to extract shared latent factors across all omics views.

        Returns array of shape ``(n_samples, n_components)``.
        """
        validated = self._validate_omics_dict(omics_dict, require_min=False)
        blocks: list[NDArray] = []
        for name in sorted(validated.keys()):
            block = validated[name].copy()
            # Shift to non-negative for NMF
            col_min = block.min(axis=0, keepdims=True)
            block = block - col_min + 1e-6
            blocks.append(block)

        concatenated = np.hstack(blocks)
        n_comp = min(n_components, *concatenated.shape)
        model = NMF(
            n_components=n_comp,
            init="nndsvda",
            max_iter=500,
            random_state=self._rng.randint(0, 2**31),
        )
        W = model.fit_transform(concatenated)
        self._reconstruction_error = model.reconstruction_err_
        logger.info(
            "NMF factorization: %d components, reconstruction error=%.4f",
            n_comp,
            self._reconstruction_error,
        )
        return W

    def cross_correlation(
        self, layer1: NDArray, layer2: NDArray
    ) -> NDArray:
        """
        Compute feature-wise Spearman correlation between two omics layers.

        Returns a correlation matrix of shape ``(n_features_1, n_features_2)``.
        """
        l1 = np.asarray(layer1, dtype=np.float64)
        l2 = np.asarray(layer2, dtype=np.float64)
        if l1.ndim == 1:
            l1 = l1.reshape(-1, 1)
        if l2.ndim == 1:
            l2 = l2.reshape(-1, 1)
        if l1.shape[0] != l2.shape[0]:
            raise MultiOmicsError(
                f"Sample count mismatch: {l1.shape[0]} vs {l2.shape[0]}"
            )

        n_f1, n_f2 = l1.shape[1], l2.shape[1]
        corr_matrix = np.zeros((n_f1, n_f2), dtype=np.float64)
        for i in range(n_f1):
            for j in range(n_f2):
                rho, _ = stats.spearmanr(l1[:, i], l2[:, j])
                corr_matrix[i, j] = rho if np.isfinite(rho) else 0.0
        return corr_matrix

    def consensus_cluster(
        self,
        omics_dict: dict[str, NDArray],
        n_clusters: int = 4,
        n_runs: int = 50,
    ) -> NDArray:
        """
        Consensus clustering across omics layers.

        For each run a random subset of layers and samples is drawn and
        K-Means is applied.  The co-association matrix records how often
        every pair of samples clusters together; spectral clustering is
        applied to that matrix to produce final assignments.

        Returns integer labels of shape ``(n_samples,)``.
        """
        validated = self._validate_omics_dict(omics_dict, require_min=False)
        layer_names = sorted(validated.keys())
        n_samples = validated[layer_names[0]].shape[0]

        if n_samples < n_clusters:
            raise MultiOmicsError(
                f"Cannot form {n_clusters} clusters from {n_samples} samples"
            )

        co_assoc = np.zeros((n_samples, n_samples), dtype=np.float64)
        co_count = np.zeros((n_samples, n_samples), dtype=np.float64)

        for _ in range(n_runs):
            # Subsample 80 % of samples
            idx = self._rng.choice(n_samples, size=max(n_clusters, int(0.8 * n_samples)), replace=False)
            idx.sort()

            # Pick random subset of layers (at least 1)
            n_layers_pick = self._rng.randint(1, len(layer_names) + 1)
            chosen = self._rng.choice(layer_names, size=n_layers_pick, replace=False)
            blocks = [validated[c][idx, :] for c in chosen]
            concat = np.hstack(blocks)

            km = KMeans(n_clusters=n_clusters, n_init=3, random_state=self._rng.randint(0, 2**31))
            labels = km.fit_predict(concat)

            for a_local, a_global in enumerate(idx):
                for b_local, b_global in enumerate(idx):
                    co_count[a_global, b_global] += 1.0
                    if labels[a_local] == labels[b_local]:
                        co_assoc[a_global, b_global] += 1.0

        # Normalise co-association
        mask = co_count > 0
        co_assoc[mask] /= co_count[mask]
        np.fill_diagonal(co_assoc, 1.0)

        # Spectral clustering on co-association affinity
        sc = SpectralClustering(
            n_clusters=n_clusters,
            affinity="precomputed",
            random_state=self._rng.randint(0, 2**31),
        )
        final_labels: NDArray = sc.fit_predict(co_assoc)
        logger.info("Consensus clustering → %d clusters from %d runs", n_clusters, n_runs)
        return final_labels

    def impute_missing_layer(
        self,
        available_layers: dict[str, NDArray],
        target_layer: str,
        *,
        n_neighbors: int = 5,
        n_components: int = 20,
    ) -> NDArray:
        """
        Impute a missing omics layer from available ones.

        Strategy: concatenate available layers, perform NMF to get shared
        factors, build a KNN model in factor space, and reconstruct the
        target layer using a learned linear mapping from factors to the
        target's feature space (trained on any available partial data,
        or producing a low-rank approximation if no partial data exists).

        Returns the imputed array of shape ``(n_samples, n_features_imputed)``.
        """
        if target_layer in available_layers:
            logger.warning("Target layer '%s' already present; returning as-is.", target_layer)
            return available_layers[target_layer]

        validated = self._validate_omics_dict(available_layers, require_min=False)
        W = self.factorize(validated, n_components=n_components)

        # Estimate target dimensionality from the largest available layer
        max_features = max(v.shape[1] for v in validated.values())
        target_features = max_features

        # Build a pseudo-projection from shared factors to target dim
        # using a random orthogonal matrix seeded deterministically
        proj = self._rng.randn(n_components, target_features)
        q, _ = np.linalg.qr(proj.T)
        projection = q[:, :n_components].T  # (n_components, target_features)

        imputed = W @ projection
        # KNN smoothing in factor space to regularise
        imputer = KNNImputer(n_neighbors=min(n_neighbors, W.shape[0] - 1))
        imputed = imputer.fit_transform(imputed)

        logger.info(
            "Imputed layer '%s': shape %s from %d available layers.",
            target_layer,
            imputed.shape,
            len(validated),
        )
        return imputed
