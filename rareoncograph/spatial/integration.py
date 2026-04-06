"""
SpatialIntegration — integrate spatial data with bulk / clinical data.

Maps spatial features to patient-level summaries for graph enrichment:
  * TME spatial score
  * Immune infiltrate spatial pattern
  * Tumor heterogeneity index
  * Spatial diversity metrics
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
from scipy.stats import entropy

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class SpatialFeatureVector:
    """Patient-level feature vector derived from spatial data."""
    sample_id: str = ""
    tumor_fraction: float = 0.0
    immune_fraction: float = 0.0
    stroma_fraction: float = 0.0
    interface_fraction: float = 0.0
    spatial_diversity: float = 0.0
    tme_spatial_score: float = 0.0
    immune_hot_fraction: float = 0.0
    immune_cold_fraction: float = 0.0
    tumor_heterogeneity_index: float = 0.0
    n_spatial_regions: int = 0
    dominant_region: str = ""
    cell_type_proportions: dict[str, float] = field(default_factory=dict)
    pathway_activity: dict[str, float] = field(default_factory=dict)
    spatial_autocorrelation: float = 0.0
    features: dict[str, float] = field(default_factory=dict)


@dataclass
class IntegrationResult:
    """Result of spatial → patient-level integration."""
    feature_vector: SpatialFeatureVector
    graph_nodes: list[dict[str, Any]] = field(default_factory=list)
    graph_edges: list[dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Spatial diversity metrics
# ---------------------------------------------------------------------------

def _shannon_diversity(proportions: np.ndarray) -> float:
    """Shannon diversity index from proportions."""
    p = proportions[proportions > 0]
    if len(p) == 0:
        return 0.0
    return float(entropy(p, base=2))


def _simpson_diversity(proportions: np.ndarray) -> float:
    """Simpson's diversity index (1 - sum(p_i^2))."""
    return float(1.0 - np.sum(proportions ** 2))


def _moran_i(values: np.ndarray, W: np.ndarray) -> float:
    """Compute Moran's I spatial autocorrelation.

    Parameters
    ----------
    values : (n,) expression or score vector
    W : (n, n) spatial weight matrix (row-normalised)
    """
    n = len(values)
    if n < 3:
        return 0.0
    mean = values.mean()
    z = values - mean
    numerator = float(n * (z[:, None] * W * z[None, :]).sum())
    denominator = float(W.sum() * (z ** 2).sum())
    if abs(denominator) < 1e-12:
        return 0.0
    return numerator / denominator


def _spatial_weight_matrix(coords: np.ndarray, bandwidth: float = 0.1) -> np.ndarray:
    from scipy.spatial.distance import cdist
    dists = cdist(coords, coords, metric="euclidean")
    W = np.exp(-(dists ** 2) / (2 * bandwidth ** 2))
    np.fill_diagonal(W, 0.0)
    row_sums = W.sum(axis=1, keepdims=True)
    row_sums[row_sums < 1e-12] = 1.0
    return W / row_sums


# ---------------------------------------------------------------------------
# Heterogeneity index
# ---------------------------------------------------------------------------

def _tumor_heterogeneity_index(
    adata: Any,
    tumor_mask: np.ndarray,
    n_pcs: int = 20,
) -> float:
    """Compute intra-tumoral heterogeneity as mean pairwise distance in PCA space."""
    from scipy import sparse as sp
    if tumor_mask.sum() < 5:
        return 0.0

    X = adata.X[tumor_mask]
    if sp.issparse(X):
        X = np.asarray(X.todense())
    X = np.asarray(X, dtype=np.float32)

    from sklearn.decomposition import PCA
    n_pcs_use = min(n_pcs, X.shape[0] - 1, X.shape[1])
    if n_pcs_use < 2:
        return 0.0
    pca = PCA(n_components=n_pcs_use)
    X_pca = pca.fit_transform(X)

    from scipy.spatial.distance import pdist
    dists = pdist(X_pca, metric="euclidean")
    return float(np.mean(dists)) if len(dists) > 0 else 0.0


# ---------------------------------------------------------------------------
# SpatialIntegration
# ---------------------------------------------------------------------------

class SpatialIntegration:
    """Integrate spatial transcriptomic features into patient-level summaries."""

    def __init__(
        self,
        *,
        spatial_bandwidth: float = 0.1,
        n_pcs_heterogeneity: int = 20,
    ) -> None:
        self._bandwidth = spatial_bandwidth
        self._n_pcs = n_pcs_heterogeneity

    # -- main integration ----------------------------------------------------

    def integrate(
        self,
        adata: Any,
        regions: Any | None = None,
        deconv_proportions: np.ndarray | None = None,
        cell_type_labels: list[str] | None = None,
        sample_id: str = "",
    ) -> IntegrationResult:
        """Compute patient-level spatial features from an AnnData."""
        coords = np.asarray(adata.obsm.get("spatial", np.zeros((adata.n_obs, 2))))
        n = adata.n_obs

        # Cell-type fractions
        ct_props: dict[str, float] = {}
        tumor_mask = np.zeros(n, dtype=bool)
        immune_mask = np.zeros(n, dtype=bool)
        stroma_mask = np.zeros(n, dtype=bool)

        if cell_type_labels and len(cell_type_labels) == n:
            from collections import Counter
            ct_counts = Counter(cell_type_labels)
            total = sum(ct_counts.values()) or 1
            ct_props = {k: v / total for k, v in ct_counts.items()}
            for i, ct in enumerate(cell_type_labels):
                if ct.lower() in ("tumor", "cancer", "malignant"):
                    tumor_mask[i] = True
                elif ct.lower() in ("t_cell", "b_cell", "nk_cell", "macrophage", "dendritic", "neutrophil"):
                    immune_mask[i] = True
                elif ct.lower() in ("fibroblast", "stroma", "caf"):
                    stroma_mask[i] = True

        if deconv_proportions is not None:
            mean_props = deconv_proportions.mean(axis=0)
            p = mean_props / mean_props.sum() if mean_props.sum() > 0 else mean_props
            cell_type_diversity = _shannon_diversity(p)
        else:
            cell_type_diversity = _shannon_diversity(np.array(list(ct_props.values()))) if ct_props else 0.0

        # Region-based features
        n_regions = 0
        region_labels: list[str] = []
        immune_hot_frac = 0.0
        immune_cold_frac = 0.0
        dominant_region = "unknown"

        if regions is not None:
            region_list = regions.regions if hasattr(regions, "regions") else regions
            n_regions = len(region_list)
            from collections import Counter
            label_counter: Counter[str] = Counter()
            for r in region_list:
                label_counter[r.label] += 1
                region_labels.append(r.label)
                if "immune_hot" in r.label:
                    immune_hot_frac += r.area_fraction
                if "immune_cold" in r.label:
                    immune_cold_frac += r.area_fraction
            if label_counter:
                dominant_region = label_counter.most_common(1)[0][0]

        # Heterogeneity index
        het_index = _tumor_heterogeneity_index(adata, tumor_mask, self._n_pcs)

        # Spatial autocorrelation of tumor score
        spatial_autocorr = 0.0
        if coords.shape[0] > 3:
            W = _spatial_weight_matrix(coords, self._bandwidth)
            tumor_score = tumor_mask.astype(float)
            spatial_autocorr = _moran_i(tumor_score, W)

        # TME score: composite
        tumor_frac = float(tumor_mask.sum()) / max(n, 1)
        immune_frac = float(immune_mask.sum()) / max(n, 1)
        stroma_frac = float(stroma_mask.sum()) / max(n, 1)
        interface_frac = self._compute_interface_fraction(tumor_mask, immune_mask, coords)

        tme_score = (
            0.3 * immune_frac
            + 0.2 * interface_frac
            + 0.2 * cell_type_diversity
            + 0.15 * (1.0 - het_index / max(het_index, 1.0))
            + 0.15 * immune_hot_frac
        )

        features = {
            "tumor_fraction": tumor_frac,
            "immune_fraction": immune_frac,
            "stroma_fraction": stroma_frac,
            "interface_fraction": interface_frac,
            "spatial_diversity": cell_type_diversity,
            "tme_spatial_score": tme_score,
            "tumor_heterogeneity_index": het_index,
            "spatial_autocorrelation": spatial_autocorr,
        }

        fv = SpatialFeatureVector(
            sample_id=sample_id,
            tumor_fraction=tumor_frac,
            immune_fraction=immune_frac,
            stroma_fraction=stroma_frac,
            interface_fraction=interface_frac,
            spatial_diversity=cell_type_diversity,
            tme_spatial_score=tme_score,
            immune_hot_fraction=immune_hot_frac,
            immune_cold_fraction=immune_cold_frac,
            tumor_heterogeneity_index=het_index,
            n_spatial_regions=n_regions,
            dominant_region=dominant_region,
            cell_type_proportions=ct_props,
            spatial_autocorrelation=spatial_autocorr,
            features=features,
        )

        # Build graph nodes and edges
        graph_nodes, graph_edges = self._build_graph_elements(fv, sample_id)

        return IntegrationResult(
            feature_vector=fv,
            graph_nodes=graph_nodes,
            graph_edges=graph_edges,
        )

    # -- interface fraction --------------------------------------------------

    @staticmethod
    def _compute_interface_fraction(
        tumor_mask: np.ndarray,
        immune_mask: np.ndarray,
        coords: np.ndarray,
        radius: float = 0.05,
    ) -> float:
        if tumor_mask.sum() == 0 or immune_mask.sum() == 0:
            return 0.0
        from scipy.spatial.distance import cdist
        tumor_coords = coords[tumor_mask]
        immune_coords = coords[immune_mask]
        dists = cdist(tumor_coords, immune_coords, metric="euclidean")
        interface_tumor = (dists.min(axis=1) < radius).sum()
        return float(interface_tumor) / max(tumor_mask.sum(), 1)

    # -- graph element generation --------------------------------------------

    def _build_graph_elements(
        self,
        fv: SpatialFeatureVector,
        sample_id: str,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Create knowledge-graph node/edge dicts from spatial features."""
        nodes: list[dict[str, Any]] = []
        edges: list[dict[str, Any]] = []

        # Spatial TME node
        tme_node_id = f"spatial_tme:{sample_id}"
        nodes.append({
            "node_id": tme_node_id,
            "node_type": "spatial_tme_profile",
            "label": f"Spatial TME - {sample_id}",
            "properties": {
                "tme_score": fv.tme_spatial_score,
                "tumor_fraction": fv.tumor_fraction,
                "immune_fraction": fv.immune_fraction,
                "heterogeneity": fv.tumor_heterogeneity_index,
                "diversity": fv.spatial_diversity,
                "dominant_region": fv.dominant_region,
            },
        })

        if sample_id:
            edges.append({
                "source_id": f"sample:{sample_id}",
                "target_id": tme_node_id,
                "edge_type": "has_spatial_profile",
                "properties": {"source": "spatial_integration"},
            })

        # Cell-type composition nodes
        for ct, prop in fv.cell_type_proportions.items():
            if prop > 0.01:
                ct_node_id = f"spatial_ct:{sample_id}:{ct}"
                nodes.append({
                    "node_id": ct_node_id,
                    "node_type": "spatial_cell_type",
                    "label": f"{ct} ({prop:.1%})",
                    "properties": {"cell_type": ct, "proportion": prop},
                })
                edges.append({
                    "source_id": tme_node_id,
                    "target_id": ct_node_id,
                    "edge_type": "contains_cell_type",
                    "properties": {"proportion": prop},
                })

        return nodes, edges
