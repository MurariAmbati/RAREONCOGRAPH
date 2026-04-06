"""
SingleCellPreprocessor — QC, normalisation, and dimensionality reduction.

Pipeline steps:
  1. QC filtering (min genes, min cells, mito %)
  2. Normalisation (library-size, scran-style, or scanpy default)
  3. Highly variable gene selection
  4. Log-transformation
  5. Batch correction (Harmony / regress-out)
  6. PCA → UMAP / t-SNE
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class QCConfig:
    """QC filtering thresholds."""
    min_genes: int = 200
    max_genes: int = 8000
    min_cells: int = 3
    max_mito_pct: float = 20.0
    min_counts: int = 500
    max_counts: int = 50_000


@dataclass
class NormConfig:
    """Normalisation parameters."""
    target_sum: float = 1e4
    method: str = "scanpy"  # "scanpy", "scran"
    log_transform: bool = True


@dataclass
class HVGConfig:
    """Highly variable gene selection."""
    n_top_genes: int = 2000
    flavor: str = "seurat_v3"
    batch_key: str | None = None


@dataclass
class DimRedConfig:
    """Dimensionality reduction config."""
    n_pcs: int = 50
    n_neighbors: int = 15
    umap: bool = True
    tsne: bool = False
    umap_min_dist: float = 0.5


@dataclass
class BatchCorrectionConfig:
    """Batch correction config."""
    method: str = "harmony"  # "harmony", "regress", "none"
    batch_key: str = "batch"
    covariates: list[str] = field(default_factory=list)


@dataclass
class PreprocessConfig:
    """Full preprocessing config."""
    qc: QCConfig = field(default_factory=QCConfig)
    norm: NormConfig = field(default_factory=NormConfig)
    hvg: HVGConfig = field(default_factory=HVGConfig)
    dim_red: DimRedConfig = field(default_factory=DimRedConfig)
    batch: BatchCorrectionConfig = field(default_factory=BatchCorrectionConfig)


@dataclass
class PreprocessResult:
    """Summary of preprocessing."""
    n_cells_before: int = 0
    n_cells_after: int = 0
    n_genes_before: int = 0
    n_genes_after: int = 0
    n_hvg: int = 0
    n_pcs: int = 0
    batch_corrected: bool = False
    steps_applied: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# SingleCellPreprocessor
# ---------------------------------------------------------------------------

class SingleCellPreprocessor:
    """Full preprocessing pipeline for scRNA-seq data."""

    def __init__(self, config: PreprocessConfig | None = None) -> None:
        self.cfg = config or PreprocessConfig()

    def run(self, adata: Any) -> PreprocessResult:
        """Run the full preprocessing pipeline, modifying *adata* in place."""
        result = PreprocessResult(
            n_cells_before=adata.n_obs,
            n_genes_before=adata.n_vars,
        )

        self._qc_filter(adata, result)
        self._normalize(adata, result)
        self._select_hvg(adata, result)
        self._pca(adata, result)
        self._batch_correct(adata, result)
        self._neighbors_and_embedding(adata, result)

        result.n_cells_after = adata.n_obs
        result.n_genes_after = adata.n_vars
        logger.info(
            "Preprocessing complete: %d→%d cells, %d→%d genes",
            result.n_cells_before, result.n_cells_after,
            result.n_genes_before, result.n_genes_after,
        )
        return result

    # -- QC ------------------------------------------------------------------

    def _qc_filter(self, adata: Any, result: PreprocessResult) -> None:
        import scanpy as sc

        # Compute QC metrics
        adata.var["mt"] = adata.var_names.str.startswith("MT-") | adata.var_names.str.startswith("mt-")
        sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], percent_top=None, inplace=True)

        # Filter cells
        mask = (
            (adata.obs["n_genes_by_counts"] >= self.cfg.qc.min_genes)
            & (adata.obs["n_genes_by_counts"] <= self.cfg.qc.max_genes)
            & (adata.obs["total_counts"] >= self.cfg.qc.min_counts)
            & (adata.obs["total_counts"] <= self.cfg.qc.max_counts)
            & (adata.obs["pct_counts_mt"] <= self.cfg.qc.max_mito_pct)
        )
        n_before = adata.n_obs
        adata._inplace_subset_obs(mask.values)

        # Filter genes
        sc.pp.filter_genes(adata, min_cells=self.cfg.qc.min_cells)

        logger.info("QC: %d → %d cells", n_before, adata.n_obs)
        result.steps_applied.append("qc_filter")

    # -- Normalisation -------------------------------------------------------

    def _normalize(self, adata: Any, result: PreprocessResult) -> None:
        import scanpy as sc

        # Save raw counts
        adata.layers["counts"] = adata.X.copy()

        if self.cfg.norm.method == "scran":
            self._scran_normalize(adata)
        else:
            sc.pp.normalize_total(adata, target_sum=self.cfg.norm.target_sum)

        if self.cfg.norm.log_transform:
            sc.pp.log1p(adata)

        # Store normalised as raw for later reference
        adata.raw = adata.copy()
        result.steps_applied.append("normalise")

    @staticmethod
    def _scran_normalize(adata: Any) -> None:
        """Scran-style size-factor normalisation using pooling."""
        import scanpy as sc
        from scipy import sparse

        X = adata.X
        if sparse.issparse(X):
            lib_sizes = np.asarray(X.sum(axis=1)).flatten()
        else:
            lib_sizes = np.asarray(X.sum(axis=1)).flatten()

        # Pool-based size factors (simplified)
        median_lib = np.median(lib_sizes)
        size_factors = lib_sizes / median_lib
        size_factors[size_factors < 0.1] = 0.1

        adata.obs["size_factor"] = size_factors
        if sparse.issparse(X):
            from scipy.sparse import diags
            inv_sf = diags(1.0 / size_factors)
            adata.X = inv_sf @ X
        else:
            adata.X = X / size_factors[:, None]

    # -- HVG selection -------------------------------------------------------

    def _select_hvg(self, adata: Any, result: PreprocessResult) -> None:
        import scanpy as sc

        sc.pp.highly_variable_genes(
            adata,
            n_top_genes=self.cfg.hvg.n_top_genes,
            flavor=self.cfg.hvg.flavor,
            batch_key=self.cfg.hvg.batch_key,
        )
        n_hvg = int(adata.var["highly_variable"].sum())
        adata._inplace_subset_var(adata.var["highly_variable"].values)
        result.n_hvg = n_hvg
        result.steps_applied.append("hvg_selection")
        logger.info("Selected %d HVGs", n_hvg)

    # -- PCA -----------------------------------------------------------------

    def _pca(self, adata: Any, result: PreprocessResult) -> None:
        import scanpy as sc

        sc.pp.scale(adata, max_value=10)
        n_pcs = min(self.cfg.dim_red.n_pcs, adata.n_vars - 1, adata.n_obs - 1)
        sc.tl.pca(adata, n_comps=n_pcs)
        result.n_pcs = n_pcs
        result.steps_applied.append("pca")

    # -- Batch correction ----------------------------------------------------

    def _batch_correct(self, adata: Any, result: PreprocessResult) -> None:
        batch_key = self.cfg.batch.batch_key
        if self.cfg.batch.method == "none" or batch_key not in adata.obs.columns:
            return

        if self.cfg.batch.method == "harmony":
            self._harmony_correct(adata, batch_key)
        elif self.cfg.batch.method == "regress":
            import scanpy as sc
            keys = [batch_key] + self.cfg.batch.covariates
            sc.pp.regress_out(adata, keys)

        result.batch_corrected = True
        result.steps_applied.append(f"batch_correction_{self.cfg.batch.method}")

    @staticmethod
    def _harmony_correct(adata: Any, batch_key: str) -> None:
        """Harmony integration on PCA space."""
        try:
            import harmonypy

            ho = harmonypy.run_harmony(
                adata.obsm["X_pca"],
                adata.obs,
                batch_key,
                max_iter_harmony=30,
            )
            adata.obsm["X_pca_harmony"] = ho.Z_corr.T
            adata.obsm["X_pca"] = adata.obsm["X_pca_harmony"]
            logger.info("Harmony batch correction applied")
        except ImportError:
            logger.warning("harmonypy not installed; skipping Harmony correction")

    # -- Neighbours and embedding --------------------------------------------

    def _neighbors_and_embedding(self, adata: Any, result: PreprocessResult) -> None:
        import scanpy as sc

        sc.pp.neighbors(adata, n_neighbors=self.cfg.dim_red.n_neighbors, n_pcs=result.n_pcs)

        if self.cfg.dim_red.umap:
            sc.tl.umap(adata, min_dist=self.cfg.dim_red.umap_min_dist)
            result.steps_applied.append("umap")

        if self.cfg.dim_red.tsne:
            sc.tl.tsne(adata, n_pcs=result.n_pcs)
            result.steps_applied.append("tsne")

    # -- convenience ---------------------------------------------------------

    def cluster(
        self,
        adata: Any,
        resolution: float = 1.0,
        key_added: str = "leiden",
    ) -> None:
        """Leiden clustering (often run after preprocessing)."""
        import scanpy as sc
        sc.tl.leiden(adata, resolution=resolution, key_added=key_added)
        n_clusters = len(adata.obs[key_added].unique())
        logger.info("Leiden clustering: %d clusters (resolution=%.2f)", n_clusters, resolution)
