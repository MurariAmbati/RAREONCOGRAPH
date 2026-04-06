"""
Similarity Network Fusion (SNF) implementation.

Fuses patient-similarity networks derived from individual omics layers
into a single consensus network via iterative diffusion (Wang et al.,
Nature Methods 2014).  Final sample grouping is recovered by spectral
clustering on the fused affinity matrix.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.distance import cdist, squareform, pdist
from sklearn.cluster import SpectralClustering
from sklearn.neighbors import NearestNeighbors

from rareoncograph.exceptions import RareOncoGraphError

logger = logging.getLogger(__name__)


class SNFError(RareOncoGraphError):
    """Errors specific to similarity network fusion."""


class SimilarityNetworkFusion:
    """
    Fuses multiple patient-similarity networks into one consensus network
    via the iterative diffusion approach of Wang et al. (2014).

    Workflow
    --------
    1. ``compute_similarity`` – build distance / similarity per layer.
    2. ``create_affinity_matrix`` – convert to a sparse KNN affinity.
    3. ``fuse_networks`` – iterative cross-diffusion of affinities.
    4. ``spectral_cluster`` – cluster the fused network.
    5. ``label_propagation`` – propagate known labels through the network.
    """

    def __init__(
        self,
        *,
        mu: float = 0.5,
        random_state: int = 42,
    ) -> None:
        """
        Parameters
        ----------
        mu : float
            Scaling factor for the scaled exponential kernel.
        random_state : int
            Seed for spectral clustering reproducibility.
        """
        self._mu = mu
        self._rng = np.random.RandomState(random_state)

    # ------------------------------------------------------------------
    # Step 1 – similarity computation
    # ------------------------------------------------------------------

    def compute_similarity(
        self,
        data: NDArray,
        metric: str = "euclidean",
    ) -> NDArray:
        """
        Compute a pairwise similarity matrix from a feature matrix.

        Parameters
        ----------
        data : array (N, D)
        metric : distance metric understood by ``scipy.spatial.distance.cdist``.

        Returns
        -------
        similarity : array (N, N) in [0, 1].
        """
        X = np.asarray(data, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        dist = cdist(X, X, metric=metric)
        # Scaled exponential kernel
        eps = np.mean(dist) * self._mu + 1e-12
        similarity = np.exp(-(dist ** 2) / (2 * eps ** 2))
        np.fill_diagonal(similarity, 1.0)
        return similarity

    # ------------------------------------------------------------------
    # Step 2 – affinity matrix
    # ------------------------------------------------------------------

    def create_affinity_matrix(
        self,
        similarity: NDArray,
        k_neighbors: int = 20,
    ) -> NDArray:
        """
        Create a sparse KNN affinity matrix that retains only the
        k-nearest-neighbor structure of the dense similarity.

        The affinity ``P`` is computed via a *scaled exponential similarity
        kernel* restricted to the KNN neighbourhood, then row-normalised.

        Parameters
        ----------
        similarity : (N, N) dense similarity (e.g. from ``compute_similarity``).
        k_neighbors : neighbourhood size K.

        Returns
        -------
        P : (N, N) row-normalised sparse affinity.
        """
        S = np.asarray(similarity, dtype=np.float64)
        N = S.shape[0]
        k_neighbors = min(k_neighbors, N - 1)

        # Find KNN per row (excluding self)
        nn = NearestNeighbors(n_neighbors=k_neighbors + 1, metric="precomputed")
        nn.fit(1.0 - S)  # distances = 1 - similarity
        knn_dist, knn_idx = nn.kneighbors()

        # Build sparse affinity – full kernel but zero outside KNN
        P = np.zeros_like(S)
        for i in range(N):
            neighbours = knn_idx[i]
            neighbours = neighbours[neighbours != i][:k_neighbors]
            for j in neighbours:
                P[i, j] = S[i, j]
                P[j, i] = S[j, i]  # symmetrise

        # Row normalise
        row_sums = P.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        P = P / row_sums
        return P

    @staticmethod
    def _full_kernel(similarity: NDArray) -> NDArray:
        """Row-normalised full-kernel matrix (S')."""
        S = similarity.copy()
        np.fill_diagonal(S, 0.0)
        row_sums = S.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        return S / row_sums

    # ------------------------------------------------------------------
    # Step 3 – iterative network fusion
    # ------------------------------------------------------------------

    def fuse_networks(
        self,
        affinity_matrices: list[NDArray],
        n_iterations: int = 20,
    ) -> NDArray:
        """
        Fuse a list of per-view affinity matrices using iterative
        cross-diffusion.

        At each iteration, every view's affinity ``P^(v)`` is updated:

            P^(v) ← S'^(avg_other) × P^(v) × S'^(avg_other)^T

        where ``S'^(avg_other)`` is the average of the full-kernel
        matrices from all *other* views.

        Parameters
        ----------
        affinity_matrices : list of (N, N) sparse affinities.
        n_iterations : diffusion steps.

        Returns
        -------
        fused : (N, N) fused affinity matrix.
        """
        n_views = len(affinity_matrices)
        if n_views < 2:
            raise SNFError(f"Need ≥2 affinity matrices, got {n_views}.")

        N = affinity_matrices[0].shape[0]
        for idx, am in enumerate(affinity_matrices):
            if am.shape != (N, N):
                raise SNFError(
                    f"Affinity matrix {idx} shape {am.shape} != ({N}, {N})"
                )

        # Initialise P_list and compute full-kernel matrices
        P_list = [a.copy() for a in affinity_matrices]
        S_full = [self._full_kernel(a) for a in affinity_matrices]

        for it in range(n_iterations):
            new_P_list: list[NDArray] = []
            for v in range(n_views):
                # Average of full-kernels from other views
                other_S = np.mean(
                    [S_full[u] for u in range(n_views) if u != v], axis=0
                )
                # Diffusion step
                P_new = other_S @ P_list[v] @ other_S.T
                # Row normalise
                row_s = P_new.sum(axis=1, keepdims=True)
                row_s[row_s == 0] = 1.0
                P_new = P_new / row_s
                new_P_list.append(P_new)
            P_list = new_P_list

        # Final fused network: average across views
        fused = np.mean(P_list, axis=0)
        # Symmetrise and normalise
        fused = (fused + fused.T) / 2.0
        row_s = fused.sum(axis=1, keepdims=True)
        row_s[row_s == 0] = 1.0
        fused = fused / row_s

        logger.info(
            "SNF: fused %d networks over %d iterations, %d samples",
            n_views, n_iterations, N,
        )
        return fused

    # ------------------------------------------------------------------
    # Step 4 – spectral clustering
    # ------------------------------------------------------------------

    def spectral_cluster(
        self,
        fused_network: NDArray,
        n_clusters: int = 4,
    ) -> NDArray:
        """
        Spectral clustering on the fused affinity network.

        Parameters
        ----------
        fused_network : (N, N) symmetric affinity matrix.
        n_clusters : desired cluster count.

        Returns
        -------
        labels : integer array of shape (N,).
        """
        W = np.asarray(fused_network, dtype=np.float64)
        W = (W + W.T) / 2.0
        np.fill_diagonal(W, 0.0)

        N = W.shape[0]
        if n_clusters > N:
            raise SNFError(
                f"n_clusters ({n_clusters}) > n_samples ({N})"
            )

        sc = SpectralClustering(
            n_clusters=n_clusters,
            affinity="precomputed",
            random_state=self._rng.randint(0, 2**31),
            n_init=10,
        )
        labels: NDArray = sc.fit_predict(W)
        logger.info("Spectral clustering → %d clusters", n_clusters)
        return labels

    # ------------------------------------------------------------------
    # Step 5 – label propagation
    # ------------------------------------------------------------------

    def label_propagation(
        self,
        fused_network: NDArray,
        known_labels: dict[int, int],
        *,
        n_iterations: int = 50,
        alpha: float = 0.8,
    ) -> NDArray:
        """
        Propagate known labels through the fused similarity network.

        Uses a simple iterative scheme where each unlabelled node's
        label distribution is updated as a weighted combination of its
        neighbours' distributions and the clamped known labels.

        Parameters
        ----------
        fused_network : (N, N) affinity matrix.
        known_labels : ``{sample_index: class_label}`` for labelled nodes.
        n_iterations : propagation steps.
        alpha : retention weight for neighbour information (vs. prior).

        Returns
        -------
        labels : integer array of shape (N,) with propagated class labels.
        """
        W = np.asarray(fused_network, dtype=np.float64)
        W = (W + W.T) / 2.0
        np.fill_diagonal(W, 0.0)
        N = W.shape[0]

        # Normalise transition matrix
        row_s = W.sum(axis=1, keepdims=True)
        row_s[row_s == 0] = 1.0
        T = W / row_s

        # Build label matrix
        unique_classes = sorted(set(known_labels.values()))
        n_classes = len(unique_classes)
        if n_classes < 2:
            raise SNFError("Label propagation requires at least 2 classes.")

        class_to_idx = {c: i for i, c in enumerate(unique_classes)}
        Y = np.full((N, n_classes), 1.0 / n_classes, dtype=np.float64)
        labelled_mask = np.zeros(N, dtype=bool)

        for node, label in known_labels.items():
            if 0 <= node < N:
                Y[node, :] = 0.0
                Y[node, class_to_idx[label]] = 1.0
                labelled_mask[node] = True

        Y_clamped = Y.copy()

        for _ in range(n_iterations):
            Y = alpha * (T @ Y) + (1 - alpha) * Y_clamped
            # Re-clamp labelled nodes
            Y[labelled_mask] = Y_clamped[labelled_mask]

        # Convert soft assignments to hard labels
        hard_indices = np.argmax(Y, axis=1)
        labels = np.array([unique_classes[i] for i in hard_indices])
        logger.info(
            "Label propagation: %d labelled → %d total, %d classes",
            int(labelled_mask.sum()), N, n_classes,
        )
        return labels
