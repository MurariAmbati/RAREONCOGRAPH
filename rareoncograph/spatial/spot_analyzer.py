"""
SpotAnalyzer — analyze individual spatial spots / cells.

Features:
  * Per-spot gene expression statistics
  * Cell-type assignment via marker scoring
  * Tumor vs. normal classification
  * Tumor-immune interface spot identification
  * Expression deconvolution per spot
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
from scipy import sparse

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class SpotProfile:
    """Expression profile and annotations for a single spot."""
    barcode: str
    total_counts: float = 0.0
    n_genes_detected: int = 0
    mito_fraction: float = 0.0
    cell_type: str = "unknown"
    cell_type_score: float = 0.0
    is_tumor: bool = False
    tumor_score: float = 0.0
    is_interface: bool = False
    deconvolution: dict[str, float] = field(default_factory=dict)


@dataclass
class SpotAnalysisResult:
    """Result of analysing all spots in a spatial dataset."""
    profiles: list[SpotProfile] = field(default_factory=list)
    n_tumor_spots: int = 0
    n_normal_spots: int = 0
    n_interface_spots: int = 0
    tumor_fraction: float = 0.0


# ---------------------------------------------------------------------------
# Default marker gene sets
# ---------------------------------------------------------------------------

_TUMOR_MARKERS: set[str] = {
    "MKI67", "TOP2A", "PCNA", "MCM2", "MCM6",
    "BIRC5", "AURKA", "AURKB", "CDK1", "CCNB1",
    "CCND1", "CCNE1", "E2F1", "MYC", "TERT",
}

_IMMUNE_MARKERS: dict[str, list[str]] = {
    "T_cell": ["CD3D", "CD3E", "CD3G", "CD4", "CD8A", "CD8B"],
    "B_cell": ["CD19", "CD79A", "MS4A1", "CD20"],
    "Macrophage": ["CD68", "CD163", "CSF1R", "MARCO"],
    "NK_cell": ["NCAM1", "NKG7", "KLRD1", "GNLY"],
    "Dendritic": ["ITGAX", "CD1C", "CLEC9A", "FCER1A"],
    "Neutrophil": ["FCGR3B", "CSF3R", "S100A8", "S100A9"],
    "Fibroblast": ["COL1A1", "COL1A2", "FAP", "ACTA2", "VIM"],
    "Endothelial": ["PECAM1", "VWF", "CDH5", "FLT1"],
    "Epithelial": ["EPCAM", "KRT8", "KRT18", "KRT19"],
}


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _to_dense_row(X: Any, i: int) -> np.ndarray:
    """Extract row i from a (possibly sparse) matrix as dense 1-D array."""
    row = X[i]
    if sparse.issparse(row):
        return np.asarray(row.todense()).flatten()
    return np.asarray(row).flatten()


def _marker_score(
    expression: np.ndarray,
    gene_names: np.ndarray,
    markers: set[str] | list[str],
) -> float:
    """Score a spot by mean expression of marker genes."""
    marker_set = set(markers)
    mask = np.isin(gene_names, list(marker_set))
    if mask.sum() == 0:
        return 0.0
    vals = expression[mask]
    return float(np.mean(vals))


# ---------------------------------------------------------------------------
# SpotAnalyzer
# ---------------------------------------------------------------------------

class SpotAnalyzer:
    """Analyse individual spots in spatial transcriptomics data."""

    def __init__(
        self,
        *,
        tumor_markers: set[str] | None = None,
        immune_markers: dict[str, list[str]] | None = None,
        tumor_threshold: float = 0.5,
        interface_radius: float = 0.05,
    ) -> None:
        self._tumor_markers = tumor_markers or _TUMOR_MARKERS
        self._immune_markers = immune_markers or _IMMUNE_MARKERS
        self._tumor_threshold = tumor_threshold
        self._interface_radius = interface_radius

    # -- main analysis -------------------------------------------------------

    def analyze(self, adata: Any) -> SpotAnalysisResult:
        """Run full spot-level analysis on an AnnData object."""
        n = adata.n_obs
        gene_names = np.array(adata.var_names)
        profiles: list[SpotProfile] = []

        # Pre-compute per-spot stats
        mito_genes = [g for g in gene_names if g.startswith("MT-") or g.startswith("mt-")]
        mito_mask = np.isin(gene_names, mito_genes)

        tumor_scores = np.zeros(n)
        coords = adata.obsm.get("spatial", np.zeros((n, 2)))

        for i in range(n):
            expr = _to_dense_row(adata.X, i)
            total = float(expr.sum())
            n_genes = int((expr > 0).sum())
            mito_frac = float(expr[mito_mask].sum() / total) if total > 0 else 0.0

            # Tumor score
            t_score = _marker_score(expr, gene_names, self._tumor_markers)
            tumor_scores[i] = t_score
            is_tumor = t_score > self._tumor_threshold

            # Cell type assignment via best marker set match
            best_ct = "unknown"
            best_ct_score = 0.0
            for ct, markers in self._immune_markers.items():
                s = _marker_score(expr, gene_names, markers)
                if s > best_ct_score:
                    best_ct_score = s
                    best_ct = ct
            if is_tumor and t_score > best_ct_score:
                best_ct = "tumor"
                best_ct_score = t_score

            profiles.append(SpotProfile(
                barcode=str(adata.obs_names[i]),
                total_counts=total,
                n_genes_detected=n_genes,
                mito_fraction=mito_frac,
                cell_type=best_ct,
                cell_type_score=best_ct_score,
                is_tumor=is_tumor,
                tumor_score=t_score,
            ))

        # Normalise tumor scores for thresholding
        ts_max = tumor_scores.max() if tumor_scores.max() > 0 else 1.0
        norm_ts = tumor_scores / ts_max
        for i, p in enumerate(profiles):
            p.tumor_score = float(norm_ts[i])
            p.is_tumor = norm_ts[i] > self._tumor_threshold

        # Identify interface spots
        self._mark_interface_spots(profiles, coords)

        n_tumor = sum(1 for p in profiles if p.is_tumor)
        n_normal = n - n_tumor
        n_interface = sum(1 for p in profiles if p.is_interface)
        return SpotAnalysisResult(
            profiles=profiles,
            n_tumor_spots=n_tumor,
            n_normal_spots=n_normal,
            n_interface_spots=n_interface,
            tumor_fraction=n_tumor / max(n, 1),
        )

    # -- interface detection -------------------------------------------------

    def _mark_interface_spots(
        self,
        profiles: list[SpotProfile],
        coords: np.ndarray,
    ) -> None:
        """Mark spots at the tumor-normal interface."""
        n = len(profiles)
        if n == 0 or coords.shape[0] != n:
            return

        is_tumor = np.array([p.is_tumor for p in profiles])
        for i in range(n):
            # Compute distances to all other spots
            diffs = coords - coords[i]
            dists = np.sqrt((diffs ** 2).sum(axis=1))
            neighbours = np.where((dists > 0) & (dists < self._interface_radius))[0]
            if len(neighbours) == 0:
                continue
            neighbour_tumor = is_tumor[neighbours]
            # Interface = spot where neighbours include both tumor and non-tumor
            if neighbour_tumor.any() and (~neighbour_tumor).any():
                profiles[i].is_interface = True

    # -- per-spot deconvolution (simple signature scoring) -------------------

    def deconvolve_spots(
        self,
        adata: Any,
        reference_signatures: dict[str, list[str]] | None = None,
    ) -> list[dict[str, float]]:
        """Simple marker-based deconvolution: fraction of marker expression per cell type."""
        sigs = reference_signatures or self._immune_markers
        gene_names = np.array(adata.var_names)
        results: list[dict[str, float]] = []

        for i in range(adata.n_obs):
            expr = _to_dense_row(adata.X, i)
            total = float(expr.sum()) or 1.0
            fracs: dict[str, float] = {}
            total_sig_expr = 0.0
            for ct, markers in sigs.items():
                mask = np.isin(gene_names, markers)
                sig_expr = float(expr[mask].sum())
                fracs[ct] = sig_expr
                total_sig_expr += sig_expr
            # Normalise to proportions
            if total_sig_expr > 0:
                fracs = {k: v / total_sig_expr for k, v in fracs.items()}
            else:
                fracs = {k: 0.0 for k in sigs}
            results.append(fracs)

        return results

    # -- gene scoring --------------------------------------------------------

    def score_gene_set(
        self,
        adata: Any,
        gene_set: list[str],
        score_name: str = "gene_set_score",
    ) -> np.ndarray:
        """Score each spot by mean expression of a gene set."""
        gene_names = np.array(adata.var_names)
        mask = np.isin(gene_names, gene_set)
        n = adata.n_obs
        scores = np.zeros(n)
        if mask.sum() == 0:
            return scores
        for i in range(n):
            expr = _to_dense_row(adata.X, i)
            scores[i] = float(np.mean(expr[mask]))
        return scores
