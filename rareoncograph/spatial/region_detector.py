"""
RegionDetector — identify spatial domains / niches in spatial transcriptomics.

Implements unsupervised clustering of spatially coherent regions using a
combination of gene expression similarity and spatial proximity (loosely
inspired by BayesSpace / SpaGCN concepts).  Identifies:
  * Tumor core
  * Invasive margin
  * Immune hot / cold regions
  * Necrotic zones
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
from scipy.spatial.distance import cdist

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class SpatialRegion:
    """A detected spatial region / niche."""
    region_id: int
    label: str  # e.g. "tumor_core", "invasive_margin", "immune_hot"
    spot_indices: list[int] = field(default_factory=list)
    centroid: tuple[float, float] = (0.0, 0.0)
    area_fraction: float = 0.0
    mean_expression: dict[str, float] = field(default_factory=dict)
    dominant_cell_type: str = "unknown"


@dataclass
class RegionDetectionResult:
    """Output of spatial region detection."""
    regions: list[SpatialRegion] = field(default_factory=list)
    labels: np.ndarray = field(default_factory=lambda: np.array([]))
    n_regions: int = 0
    silhouette_score: float = 0.0


# ---------------------------------------------------------------------------
# Spatial weighting
# ---------------------------------------------------------------------------

def _spatial_weight_matrix(
    coords: np.ndarray,
    bandwidth: float = 0.1,
) -> np.ndarray:
    """Compute Gaussian spatial weight matrix from coordinates."""
    dists = cdist(coords, coords, metric="euclidean")
    W = np.exp(-(dists ** 2) / (2 * bandwidth ** 2))
    np.fill_diagonal(W, 0.0)
    row_sums = W.sum(axis=1, keepdims=True)
    row_sums[row_sums < 1e-12] = 1.0
    return W / row_sums


def _smooth_expression(
    X: np.ndarray,
    W: np.ndarray,
    alpha: float = 0.5,
) -> np.ndarray:
    """Spatially smooth expression using weighted average.

    result = (1 - alpha) * X + alpha * W @ X
    """
    return (1 - alpha) * X + alpha * (W @ X)


# ---------------------------------------------------------------------------
# RegionDetector
# ---------------------------------------------------------------------------

class RegionDetector:
    """Identify spatial domains / niches from spatial transcriptomics data."""

    def __init__(
        self,
        *,
        n_regions: int = 7,
        spatial_weight: float = 0.5,
        bandwidth: float = 0.1,
        n_pcs: int = 30,
        random_state: int = 42,
        smoothing_iterations: int = 2,
    ) -> None:
        self._n_regions = n_regions
        self._spatial_weight = spatial_weight
        self._bandwidth = bandwidth
        self._n_pcs = n_pcs
        self._rng = np.random.default_rng(random_state)
        self._smoothing_iters = smoothing_iterations

    # -- main detection ------------------------------------------------------

    def detect(
        self,
        adata: Any,
        cell_types: list[str] | None = None,
    ) -> RegionDetectionResult:
        """Detect spatial regions from an AnnData object.

        Expects ``adata.obsm["spatial"]`` to contain 2-D coordinates.
        """
        from sklearn.cluster import KMeans
        from sklearn.decomposition import PCA
        from sklearn.metrics import silhouette_score as _sil

        coords = np.asarray(adata.obsm.get("spatial", np.zeros((adata.n_obs, 2))))
        X = self._get_expression_matrix(adata)

        # PCA
        n_pcs = min(self._n_pcs, X.shape[1], X.shape[0])
        pca = PCA(n_components=n_pcs, random_state=int(self._rng.integers(1e6)))
        X_pca = pca.fit_transform(X)

        # Spatial smoothing
        W = _spatial_weight_matrix(coords, self._bandwidth)
        X_smooth = X_pca.copy()
        for _ in range(self._smoothing_iters):
            X_smooth = _smooth_expression(X_smooth, W, self._spatial_weight)

        # Clustering
        n_clust = min(self._n_regions, X_smooth.shape[0])
        km = KMeans(n_clusters=n_clust, n_init=10, random_state=int(self._rng.integers(1e6)))
        labels = km.fit_predict(X_smooth)

        sil = _sil(X_smooth, labels) if n_clust > 1 and len(set(labels)) > 1 else 0.0

        # Build regions
        regions = self._build_regions(labels, coords, adata, cell_types)

        return RegionDetectionResult(
            regions=regions,
            labels=labels,
            n_regions=len(regions),
            silhouette_score=float(sil),
        )

    # -- region labelling ----------------------------------------------------

    def _build_regions(
        self,
        labels: np.ndarray,
        coords: np.ndarray,
        adata: Any,
        cell_types: list[str] | None,
    ) -> list[SpatialRegion]:
        regions: list[SpatialRegion] = []
        unique_labels = sorted(set(labels))
        n = len(labels)
        gene_names = np.array(adata.var_names)

        for rid in unique_labels:
            mask = labels == rid
            indices = np.where(mask)[0].tolist()
            centroid = tuple(coords[mask].mean(axis=0).tolist())
            area_frac = mask.sum() / max(n, 1)

            # Mean expression of marker genes
            X_region = self._get_expression_matrix(adata)[mask]
            mean_expr = X_region.mean(axis=0)
            top_genes_idx = np.argsort(mean_expr)[::-1][:10]
            mean_expression = {gene_names[i]: float(mean_expr[i]) for i in top_genes_idx}

            # Dominant cell type
            dominant_ct = "unknown"
            if cell_types and len(cell_types) == n:
                region_cts = [cell_types[i] for i in indices]
                from collections import Counter
                ct_counts = Counter(region_cts)
                dominant_ct = ct_counts.most_common(1)[0][0] if ct_counts else "unknown"

            label_name = self._assign_region_label(mean_expression, dominant_ct, area_frac)

            regions.append(SpatialRegion(
                region_id=rid,
                label=label_name,
                spot_indices=indices,
                centroid=centroid,
                area_fraction=area_frac,
                mean_expression=mean_expression,
                dominant_cell_type=dominant_ct,
            ))

        return regions

    def _assign_region_label(
        self,
        mean_expression: dict[str, float],
        dominant_ct: str,
        area_frac: float,
    ) -> str:
        """Heuristic labelling of regions based on expression and cell type."""
        prolif_genes = {"MKI67", "TOP2A", "PCNA", "CDK1"}
        immune_genes = {"CD3D", "CD8A", "CD68", "CD19", "NKG7"}
        necrosis_genes = {"HMGB1", "LDHA", "HIF1A", "SLC2A1"}

        expr_genes = set(mean_expression.keys())
        prolif_overlap = len(prolif_genes & expr_genes)
        immune_overlap = len(immune_genes & expr_genes)
        necrosis_overlap = len(necrosis_genes & expr_genes)

        if dominant_ct == "tumor" and prolif_overlap >= 2:
            return "tumor_core"
        if dominant_ct == "tumor":
            return "tumor_periphery"
        if "T_cell" in dominant_ct or "NK" in dominant_ct:
            return "immune_hot"
        if dominant_ct in ("Macrophage", "Dendritic"):
            return "myeloid_rich"
        if dominant_ct == "Fibroblast":
            return "stroma"
        if necrosis_overlap >= 2:
            return "necrotic_zone"
        if immune_overlap == 0:
            return "immune_cold"
        return "mixed"

    # -- utility -------------------------------------------------------------

    @staticmethod
    def _get_expression_matrix(adata: Any) -> np.ndarray:
        """Convert AnnData.X to dense numpy array."""
        from scipy import sparse as sp
        X = adata.X
        if sp.issparse(X):
            return np.asarray(X.todense())
        return np.asarray(X)

    # -- post-hoc annotation -------------------------------------------------

    def annotate_invasive_margin(
        self,
        result: RegionDetectionResult,
        coords: np.ndarray,
        margin_width: float = 0.05,
    ) -> RegionDetectionResult:
        """Refine detection to annotate invasive margin between tumor + immune regions."""
        tumor_indices: set[int] = set()
        non_tumor_indices: set[int] = set()
        for r in result.regions:
            if "tumor" in r.label:
                tumor_indices.update(r.spot_indices)
            else:
                non_tumor_indices.update(r.spot_indices)

        if not tumor_indices or not non_tumor_indices:
            return result

        tumor_coords = coords[list(tumor_indices)]
        margin_spots: list[int] = []

        for idx in non_tumor_indices:
            dists = np.sqrt(((tumor_coords - coords[idx]) ** 2).sum(axis=1))
            if dists.min() < margin_width:
                margin_spots.append(idx)

        if margin_spots:
            centroid = tuple(coords[margin_spots].mean(axis=0).tolist())
            result.regions.append(SpatialRegion(
                region_id=max(r.region_id for r in result.regions) + 1,
                label="invasive_margin",
                spot_indices=margin_spots,
                centroid=centroid,
                area_fraction=len(margin_spots) / max(len(result.labels), 1),
            ))
            result.n_regions = len(result.regions)

        return result
