"""
SpatialDeconvolution — cell type deconvolution for spatial data.

Implements RCTD / cell2location-style non-negative matrix factorisation using
a single-cell reference profile to estimate cell-type proportions per spot,
with uncertainty quantification.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
from scipy import sparse
from scipy.optimize import nnls

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class CellTypeReference:
    """Reference expression profiles from scRNA-seq."""
    cell_types: list[str]
    gene_names: list[str]
    profiles: np.ndarray  # (n_cell_types, n_genes) mean expression
    n_cells_per_type: list[int] = field(default_factory=list)


@dataclass
class DeconvolutionResult:
    """Per-spot cell-type proportion estimates."""
    proportions: np.ndarray  # (n_spots, n_cell_types)
    cell_types: list[str] = field(default_factory=list)
    uncertainty: np.ndarray | None = None  # (n_spots, n_cell_types)
    residuals: np.ndarray | None = None  # (n_spots,)
    gene_names: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Reference builder
# ---------------------------------------------------------------------------

def build_reference_from_adata(
    sc_adata: Any,
    cell_type_key: str = "cell_type",
    n_top_genes: int = 2000,
) -> CellTypeReference:
    """Create a cell-type reference from a single-cell AnnData.

    Computes mean expression per cell type for the top variable genes.
    """
    import scanpy as sc

    if "highly_variable" not in sc_adata.var.columns:
        sc.pp.highly_variable_genes(sc_adata, n_top_genes=n_top_genes, flavor="seurat_v3")

    hvg_mask = sc_adata.var["highly_variable"].values
    gene_names = list(sc_adata.var_names[hvg_mask])
    X = sc_adata[:, hvg_mask].X
    if sparse.issparse(X):
        X = np.asarray(X.todense())
    else:
        X = np.asarray(X)

    cell_types_col = sc_adata.obs[cell_type_key]
    unique_cts = sorted(cell_types_col.unique())
    profiles = np.zeros((len(unique_cts), len(gene_names)), dtype=np.float32)
    n_cells_per = []

    for i, ct in enumerate(unique_cts):
        mask = cell_types_col.values == ct
        n_cells_per.append(int(mask.sum()))
        profiles[i] = X[mask].mean(axis=0)

    return CellTypeReference(
        cell_types=unique_cts,
        gene_names=gene_names,
        profiles=profiles,
        n_cells_per_type=n_cells_per,
    )


# ---------------------------------------------------------------------------
# Deconvolution engines
# ---------------------------------------------------------------------------

class _NNLSDeconvolver:
    """Non-negative least squares deconvolution (RCTD-style)."""

    def deconvolve(
        self,
        spatial_matrix: np.ndarray,
        reference: CellTypeReference,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Returns (proportions, residuals) arrays."""
        n_spots = spatial_matrix.shape[0]
        n_ct = len(reference.cell_types)
        proportions = np.zeros((n_spots, n_ct), dtype=np.float64)
        residuals = np.zeros(n_spots, dtype=np.float64)

        A = reference.profiles.T  # (n_genes, n_cell_types)

        for i in range(n_spots):
            b = spatial_matrix[i]
            x, rnorm = nnls(A, b)
            total = x.sum()
            if total > 0:
                proportions[i] = x / total
            residuals[i] = rnorm

        return proportions, residuals


class _NMFDeconvolver:
    """NMF-based deconvolution using sklearn."""

    def __init__(self, n_components: int | None = None, max_iter: int = 500) -> None:
        self._n_components = n_components
        self._max_iter = max_iter

    def deconvolve(
        self,
        spatial_matrix: np.ndarray,
        reference: CellTypeReference,
    ) -> tuple[np.ndarray, np.ndarray]:
        from sklearn.decomposition import NMF

        n_ct = len(reference.cell_types)
        n_comp = self._n_components or n_ct

        # Initialise W from reference
        model = NMF(
            n_components=n_comp,
            init="custom",
            max_iter=self._max_iter,
            random_state=42,
        )

        H_init = reference.profiles[:n_comp].copy()
        H_init = np.maximum(H_init, 1e-9)
        W_init = np.random.RandomState(42).rand(spatial_matrix.shape[0], n_comp).astype(np.float64)
        W_init = np.maximum(W_init, 1e-9)
        spatial_nn = np.maximum(spatial_matrix, 0)

        W = model.fit_transform(spatial_nn, W=W_init, H=H_init)
        row_sums = W.sum(axis=1, keepdims=True)
        row_sums[row_sums < 1e-12] = 1.0
        proportions = W / row_sums

        # Residuals
        reconstructed = W @ model.components_
        residuals = np.sqrt(((spatial_nn - reconstructed) ** 2).mean(axis=1))

        return proportions, residuals


# ---------------------------------------------------------------------------
# Bootstrap uncertainty estimation
# ---------------------------------------------------------------------------

def _bootstrap_uncertainty(
    spatial_matrix: np.ndarray,
    reference: CellTypeReference,
    n_bootstrap: int = 50,
) -> np.ndarray:
    """Estimate uncertainty via bootstrap resampling of genes."""
    n_spots = spatial_matrix.shape[0]
    n_ct = len(reference.cell_types)
    n_genes = spatial_matrix.shape[1]
    rng = np.random.default_rng(42)
    all_props = np.zeros((n_bootstrap, n_spots, n_ct))

    engine = _NNLSDeconvolver()
    for b in range(n_bootstrap):
        gene_indices = rng.choice(n_genes, size=n_genes, replace=True)
        resampled_spatial = spatial_matrix[:, gene_indices]
        resampled_ref = CellTypeReference(
            cell_types=reference.cell_types,
            gene_names=[reference.gene_names[g] for g in gene_indices],
            profiles=reference.profiles[:, gene_indices],
        )
        props, _ = engine.deconvolve(resampled_spatial, resampled_ref)
        all_props[b] = props

    return all_props.std(axis=0)  # (n_spots, n_ct)


# ---------------------------------------------------------------------------
# SpatialDeconvolution
# ---------------------------------------------------------------------------

class SpatialDeconvolution:
    """Cell-type deconvolution for spatial transcriptomics."""

    def __init__(
        self,
        method: str = "nnls",
        *,
        n_bootstrap: int = 50,
        estimate_uncertainty: bool = True,
    ) -> None:
        self._method = method
        self._n_bootstrap = n_bootstrap
        self._estimate_uncertainty = estimate_uncertainty

    def build_reference(
        self,
        sc_adata: Any,
        cell_type_key: str = "cell_type",
        n_top_genes: int = 2000,
    ) -> CellTypeReference:
        """Build a cell-type reference from a single-cell AnnData."""
        return build_reference_from_adata(sc_adata, cell_type_key, n_top_genes)

    def deconvolve(
        self,
        spatial_adata: Any,
        reference: CellTypeReference,
    ) -> DeconvolutionResult:
        """Run deconvolution on spatial data against the reference."""
        # Align genes
        spatial_genes = list(spatial_adata.var_names)
        ref_genes = reference.gene_names
        common_genes = sorted(set(spatial_genes) & set(ref_genes))

        if len(common_genes) < 10:
            raise ValueError(
                f"Too few common genes between spatial and reference: {len(common_genes)}"
            )

        sp_idx = [spatial_genes.index(g) for g in common_genes]
        ref_idx = [ref_genes.index(g) for g in common_genes]

        X_spatial = spatial_adata.X
        if sparse.issparse(X_spatial):
            X_spatial = np.asarray(X_spatial.todense())
        X_spatial = np.asarray(X_spatial)[:, sp_idx]

        aligned_ref = CellTypeReference(
            cell_types=reference.cell_types,
            gene_names=common_genes,
            profiles=reference.profiles[:, ref_idx],
        )

        # Run deconvolution
        if self._method == "nmf":
            engine = _NMFDeconvolver()
        else:
            engine = _NNLSDeconvolver()

        proportions, residuals = engine.deconvolve(X_spatial, aligned_ref)

        # Uncertainty
        uncertainty = None
        if self._estimate_uncertainty:
            uncertainty = _bootstrap_uncertainty(
                X_spatial, aligned_ref, self._n_bootstrap,
            )

        # Store in adata
        import pandas as pd
        spatial_adata.obsm["deconvolution"] = proportions
        for i, ct in enumerate(reference.cell_types):
            spatial_adata.obs[f"deconv_{ct}"] = proportions[:, i]

        logger.info(
            "Deconvolution complete: %d spots × %d cell types, %d genes used",
            proportions.shape[0], proportions.shape[1], len(common_genes),
        )

        return DeconvolutionResult(
            proportions=proportions,
            cell_types=reference.cell_types,
            uncertainty=uncertainty,
            residuals=residuals,
            gene_names=common_genes,
        )
