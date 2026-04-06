"""
TrajectoryAnalysis — pseudotime and trajectory inference from scRNA-seq.

Implements:
  * Diffusion pseudotime (DPT)
  * RNA-velocity-like state transition scoring
  * Lineage mapping for cancer progression trajectories
  * Branch detection and cell fate assignment
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.distance import cdist

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Trajectory:
    """A single trajectory / lineage."""
    trajectory_id: str
    pseudotime: np.ndarray = field(default_factory=lambda: np.array([]))
    branch_labels: np.ndarray = field(default_factory=lambda: np.array([]))
    root_cell: str = ""
    terminal_cells: list[str] = field(default_factory=list)
    branch_points: list[int] = field(default_factory=list)
    cell_indices: list[int] = field(default_factory=list)


@dataclass
class StateTransition:
    """A detected cell-state transition along a trajectory."""
    from_state: str
    to_state: str
    transition_probability: float
    gene_drivers: list[str] = field(default_factory=list)
    n_cells: int = 0


@dataclass
class TrajectoryResult:
    """Result of trajectory analysis."""
    trajectories: list[Trajectory] = field(default_factory=list)
    pseudotime: np.ndarray = field(default_factory=lambda: np.array([]))
    transitions: list[StateTransition] = field(default_factory=list)
    diffusion_components: np.ndarray | None = None
    root_cell_index: int = -1


# ---------------------------------------------------------------------------
# Diffusion map utilities
# ---------------------------------------------------------------------------

def _build_transition_matrix(
    X: np.ndarray,
    n_neighbors: int = 30,
    sigma: float | None = None,
) -> np.ndarray:
    """Build a cell-cell transition probability matrix via k-NN Gaussian kernel."""
    n = X.shape[0]
    dists = cdist(X, X, metric="euclidean")

    # k-NN sparsification
    knn_dists = np.sort(dists, axis=1)[:, :n_neighbors + 1]
    if sigma is None:
        sigma = float(np.median(knn_dists[:, -1]))
    if sigma < 1e-9:
        sigma = 1.0

    W = np.exp(-(dists ** 2) / (2 * sigma ** 2))
    # k-NN mask
    mask = np.zeros_like(W, dtype=bool)
    for i in range(n):
        idx = np.argsort(dists[i])[:n_neighbors + 1]
        mask[i, idx] = True
    W = W * mask
    W = (W + W.T) / 2  # symmetrise
    np.fill_diagonal(W, 0)

    # Row-normalise to transition probabilities
    row_sums = W.sum(axis=1, keepdims=True)
    row_sums[row_sums < 1e-12] = 1.0
    T = W / row_sums
    return T


def _diffusion_map(T: np.ndarray, n_components: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Compute diffusion components from transition matrix.

    Returns (eigenvectors, eigenvalues) sorted by descending eigenvalue.
    """
    eigenvalues, eigenvectors = np.linalg.eigh(T)
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    # Skip the trivial first component (constant)
    return eigenvectors[:, 1: n_components + 1], eigenvalues[1: n_components + 1]


def _compute_pseudotime(
    T: np.ndarray,
    root_idx: int,
) -> np.ndarray:
    """Compute diffusion pseudotime from a root cell."""
    n = T.shape[0]
    # Convert to graph distances (shortest path on -log(T))
    with np.errstate(divide="ignore"):
        log_T = -np.log(T + 1e-15)
    log_T[T < 1e-12] = 1e12

    dist_matrix = shortest_path(log_T, directed=False, indices=root_idx)
    pt = dist_matrix.copy()
    pt[np.isinf(pt)] = pt[~np.isinf(pt)].max() if (~np.isinf(pt)).any() else 0.0
    # Normalise to [0, 1]
    pt_max = pt.max()
    if pt_max > 0:
        pt /= pt_max
    return pt


# ---------------------------------------------------------------------------
# TrajectoryAnalysis
# ---------------------------------------------------------------------------

class TrajectoryAnalysis:
    """Pseudotime and trajectory analysis for scRNA-seq."""

    def __init__(
        self,
        *,
        n_neighbors: int = 30,
        n_diffusion_components: int = 10,
        n_branches_max: int = 5,
        root_cell_type: str | None = None,
    ) -> None:
        self._n_neighbors = n_neighbors
        self._n_dc = n_diffusion_components
        self._n_branches = n_branches_max
        self._root_ct = root_cell_type

    # -- main analysis -------------------------------------------------------

    def analyze(
        self,
        adata: Any,
        root_cell: str | int | None = None,
        use_rep: str = "X_pca",
    ) -> TrajectoryResult:
        """Run trajectory analysis on an AnnData object."""
        X = np.asarray(adata.obsm[use_rep]) if use_rep in adata.obsm else self._fallback_pca(adata)
        n = X.shape[0]

        # Build transition matrix
        T = _build_transition_matrix(X, n_neighbors=self._n_neighbors)

        # Diffusion map
        dc, evals = _diffusion_map(T, n_components=self._n_dc)
        adata.obsm["X_diffmap"] = dc

        # Root cell
        root_idx = self._select_root(adata, dc, root_cell)

        # Pseudotime
        pt = _compute_pseudotime(T, root_idx)
        adata.obs["dpt_pseudotime"] = pt

        # Branch detection
        branches = self._detect_branches(dc, pt)
        adata.obs["trajectory_branch"] = branches

        # State transitions
        transitions = self._infer_transitions(adata, pt, branches)

        # Build result
        unique_branches = sorted(set(branches))
        trajectories: list[Trajectory] = []
        for bid in unique_branches:
            mask = branches == bid
            indices = np.where(mask)[0].tolist()
            term_cells = self._find_terminal_cells(pt, mask, adata)
            trajectories.append(Trajectory(
                trajectory_id=f"branch_{bid}",
                pseudotime=pt[mask],
                branch_labels=branches[mask],
                root_cell=str(adata.obs_names[root_idx]),
                terminal_cells=term_cells,
                cell_indices=indices,
            ))

        return TrajectoryResult(
            trajectories=trajectories,
            pseudotime=pt,
            transitions=transitions,
            diffusion_components=dc,
            root_cell_index=root_idx,
        )

    # -- root selection ------------------------------------------------------

    def _select_root(
        self,
        adata: Any,
        dc: np.ndarray,
        root_cell: str | int | None,
    ) -> int:
        if root_cell is not None:
            if isinstance(root_cell, int):
                return root_cell
            if root_cell in adata.obs_names:
                return list(adata.obs_names).index(root_cell)

        # Heuristic: use cell type if specified
        if self._root_ct and "cell_type" in adata.obs.columns:
            ct_mask = adata.obs["cell_type"] == self._root_ct
            if ct_mask.any():
                candidates = np.where(ct_mask)[0]
                # Pick the one most extreme in DC1
                return int(candidates[np.argmin(dc[candidates, 0])])

        # Default: cell most extreme in diffusion component 1
        return int(np.argmin(dc[:, 0]))

    # -- branch detection ----------------------------------------------------

    def _detect_branches(self, dc: np.ndarray, pt: np.ndarray) -> np.ndarray:
        """Detect trajectory branches via k-means on diffusion components."""
        from sklearn.cluster import KMeans

        n = dc.shape[0]
        n_comp = min(self._n_dc, dc.shape[1])
        features = np.column_stack([dc[:, :n_comp], pt.reshape(-1, 1)])

        n_clusters = min(self._n_branches, n)
        km = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
        labels = km.fit_predict(features)

        # Reorder labels by pseudotime
        cluster_pt = {c: pt[labels == c].mean() for c in set(labels)}
        sorted_clusters = sorted(cluster_pt, key=cluster_pt.get)
        remap = {old: new for new, old in enumerate(sorted_clusters)}
        labels = np.array([remap[l] for l in labels])

        return labels

    # -- terminal cells ------------------------------------------------------

    @staticmethod
    def _find_terminal_cells(
        pt: np.ndarray,
        branch_mask: np.ndarray,
        adata: Any,
        n: int = 3,
    ) -> list[str]:
        """Find cells at the end of a branch (highest pseudotime)."""
        indices = np.where(branch_mask)[0]
        if len(indices) == 0:
            return []
        branch_pt = pt[indices]
        top = np.argsort(branch_pt)[::-1][:n]
        return [str(adata.obs_names[indices[i]]) for i in top]

    # -- state transitions ---------------------------------------------------

    def _infer_transitions(
        self,
        adata: Any,
        pt: np.ndarray,
        branches: np.ndarray,
    ) -> list[StateTransition]:
        """Infer cell state transitions along the trajectory."""
        transitions: list[StateTransition] = []
        if "cell_type" not in adata.obs.columns:
            return transitions

        cell_types = adata.obs["cell_type"].values
        unique_branches = sorted(set(branches))

        for i in range(len(unique_branches) - 1):
            b1 = unique_branches[i]
            b2 = unique_branches[i + 1]
            mask1 = branches == b1
            mask2 = branches == b2
            from collections import Counter
            ct1 = Counter(cell_types[mask1]).most_common(1)
            ct2 = Counter(cell_types[mask2]).most_common(1)
            if ct1 and ct2:
                from_state = ct1[0][0]
                to_state = ct2[0][0]
                prob = float(mask2.sum()) / max(mask1.sum() + mask2.sum(), 1)
                transitions.append(StateTransition(
                    from_state=from_state,
                    to_state=to_state,
                    transition_probability=prob,
                    n_cells=int(mask1.sum() + mask2.sum()),
                ))

        return transitions

    # -- velocity-like scoring -----------------------------------------------

    def compute_velocity_scores(
        self,
        adata: Any,
        spliced_layer: str = "spliced",
        unspliced_layer: str = "unspliced",
    ) -> np.ndarray:
        """Compute RNA-velocity-like scores from spliced/unspliced layers."""
        if spliced_layer not in adata.layers or unspliced_layer not in adata.layers:
            logger.warning("Spliced/unspliced layers not found; returning zeros")
            return np.zeros(adata.n_obs)

        S = adata.layers[spliced_layer]
        U = adata.layers[unspliced_layer]
        if sparse.issparse(S):
            S = np.asarray(S.todense())
        if sparse.issparse(U):
            U = np.asarray(U.todense())

        # Simplified velocity: ratio of unspliced to spliced
        S_sum = np.asarray(S).sum(axis=1)
        U_sum = np.asarray(U).sum(axis=1)
        ratio = np.where(S_sum > 0, U_sum / S_sum, 0.0)
        return ratio

    # -- fallback PCA --------------------------------------------------------

    @staticmethod
    def _fallback_pca(adata: Any) -> np.ndarray:
        from sklearn.decomposition import PCA
        X = adata.X
        if sparse.issparse(X):
            X = np.asarray(X.todense())
        n_comp = min(50, X.shape[0] - 1, X.shape[1])
        return PCA(n_components=n_comp).fit_transform(X)
