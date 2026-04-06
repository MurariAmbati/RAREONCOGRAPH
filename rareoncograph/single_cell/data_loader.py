"""
SingleCellLoader — load scRNA-seq data from h5ad, loom, 10x HDF5.

Handles scanpy AnnData objects, metadata parsing, and sample
multiplexing / demultiplexing information.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Format enum
# ---------------------------------------------------------------------------

class SingleCellFormat(str, Enum):
    H5AD = "h5ad"
    LOOM = "loom"
    TEN_X_H5 = "10x_h5"
    TEN_X_MTX = "10x_mtx"
    CSV = "csv"
    UNKNOWN = "unknown"


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class SampleInfo:
    """Metadata for a single sample within a multiplexed dataset."""
    sample_id: str
    n_cells: int = 0
    condition: str = ""
    patient_id: str = ""
    tissue: str = ""
    platform: str = ""
    hashtag: str = ""


@dataclass
class SingleCellDataset:
    """Container for loaded single-cell data."""
    adata: Any  # AnnData
    format: SingleCellFormat = SingleCellFormat.UNKNOWN
    n_cells: int = 0
    n_genes: int = 0
    samples: list[SampleInfo] = field(default_factory=list)
    is_multiplexed: bool = False
    has_raw: bool = False
    metadata_keys: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# SingleCellLoader
# ---------------------------------------------------------------------------

class SingleCellLoader:
    """Load single-cell RNA-seq data from various formats."""

    def __init__(
        self,
        *,
        backed: bool = False,
    ) -> None:
        self._backed = backed

    # -- main loader ---------------------------------------------------------

    def load(self, path: str | Path) -> SingleCellDataset:
        """Auto-detect format and load scRNA-seq data."""
        path = Path(path)
        fmt = self._detect_format(path)

        loaders = {
            SingleCellFormat.H5AD: self._load_h5ad,
            SingleCellFormat.LOOM: self._load_loom,
            SingleCellFormat.TEN_X_H5: self._load_10x_h5,
            SingleCellFormat.TEN_X_MTX: self._load_10x_mtx,
            SingleCellFormat.CSV: self._load_csv,
        }
        loader = loaders.get(fmt, self._load_h5ad)
        ds = loader(path)
        ds.format = fmt
        ds = self._extract_metadata(ds)
        return ds

    # -- format detection ----------------------------------------------------

    @staticmethod
    def _detect_format(path: Path) -> SingleCellFormat:
        suffix = path.suffix.lower()
        if suffix == ".h5ad":
            return SingleCellFormat.H5AD
        if suffix == ".loom":
            return SingleCellFormat.LOOM
        if suffix == ".h5":
            return SingleCellFormat.TEN_X_H5
        if path.is_dir() and (path / "matrix.mtx.gz").exists():
            return SingleCellFormat.TEN_X_MTX
        if path.is_dir() and (path / "matrix.mtx").exists():
            return SingleCellFormat.TEN_X_MTX
        if suffix == ".csv":
            return SingleCellFormat.CSV
        return SingleCellFormat.UNKNOWN

    # -- h5ad loader ---------------------------------------------------------

    def _load_h5ad(self, path: Path) -> SingleCellDataset:
        import scanpy as sc
        adata = sc.read_h5ad(path, backed="r" if self._backed else None)
        has_raw = adata.raw is not None
        return SingleCellDataset(
            adata=adata, n_cells=adata.n_obs, n_genes=adata.n_vars, has_raw=has_raw,
        )

    # -- loom loader ---------------------------------------------------------

    def _load_loom(self, path: Path) -> SingleCellDataset:
        import scanpy as sc
        adata = sc.read_loom(path)
        return SingleCellDataset(
            adata=adata, n_cells=adata.n_obs, n_genes=adata.n_vars,
        )

    # -- 10x HDF5 loader -----------------------------------------------------

    def _load_10x_h5(self, path: Path) -> SingleCellDataset:
        import scanpy as sc
        adata = sc.read_10x_h5(path)
        adata.var_names_make_unique()
        return SingleCellDataset(
            adata=adata, n_cells=adata.n_obs, n_genes=adata.n_vars,
        )

    # -- 10x MTX loader ------------------------------------------------------

    def _load_10x_mtx(self, path: Path) -> SingleCellDataset:
        import scanpy as sc
        adata = sc.read_10x_mtx(path, var_names="gene_symbols", cache=True)
        adata.var_names_make_unique()
        return SingleCellDataset(
            adata=adata, n_cells=adata.n_obs, n_genes=adata.n_vars,
        )

    # -- CSV loader ----------------------------------------------------------

    def _load_csv(self, path: Path) -> SingleCellDataset:
        import scanpy as sc
        adata = sc.read_csv(path)
        return SingleCellDataset(
            adata=adata, n_cells=adata.n_obs, n_genes=adata.n_vars,
        )

    # -- metadata extraction -------------------------------------------------

    @staticmethod
    def _extract_metadata(ds: SingleCellDataset) -> SingleCellDataset:
        """Extract sample and metadata information from the AnnData."""
        adata = ds.adata
        ds.metadata_keys = list(adata.obs.columns) if hasattr(adata.obs, "columns") else []

        # Detect multiplexing
        multiplex_keys = {"sample", "sample_id", "orig.ident", "batch", "patient"}
        found_key = None
        for k in multiplex_keys:
            if k in ds.metadata_keys:
                found_key = k
                break

        if found_key:
            ds.is_multiplexed = True
            sample_col = adata.obs[found_key]
            unique_samples = sample_col.unique()
            for sid in unique_samples:
                mask = sample_col == sid
                n = int(mask.sum())
                info = SampleInfo(sample_id=str(sid), n_cells=n)
                # Try to pull condition/patient info
                if "condition" in ds.metadata_keys:
                    vals = adata.obs.loc[mask, "condition"].unique()
                    info.condition = str(vals[0]) if len(vals) > 0 else ""
                if "patient" in ds.metadata_keys or "patient_id" in ds.metadata_keys:
                    pk = "patient" if "patient" in ds.metadata_keys else "patient_id"
                    vals = adata.obs.loc[mask, pk].unique()
                    info.patient_id = str(vals[0]) if len(vals) > 0 else ""
                ds.samples.append(info)

        logger.info(
            "Loaded: %d cells, %d genes, %d samples, multiplexed=%s",
            ds.n_cells, ds.n_genes, len(ds.samples), ds.is_multiplexed,
        )
        return ds

    # -- demultiplexing helpers ----------------------------------------------

    def demultiplex_hashtags(
        self,
        ds: SingleCellDataset,
        hashtag_key: str = "HTO_classification",
    ) -> dict[str, Any]:
        """Split a multiplexed dataset by hashtag labels."""
        adata = ds.adata
        if hashtag_key not in adata.obs.columns:
            logger.warning("Hashtag key '%s' not found in obs", hashtag_key)
            return {}

        subsets: dict[str, Any] = {}
        for label in adata.obs[hashtag_key].unique():
            mask = adata.obs[hashtag_key] == label
            sub = adata[mask].copy()
            subsets[str(label)] = sub
            logger.info("Demux: %s → %d cells", label, sub.n_obs)
        return subsets

    def merge_datasets(
        self,
        datasets: list[SingleCellDataset],
        batch_key: str = "batch",
    ) -> SingleCellDataset:
        """Merge multiple SingleCellDatasets into one."""
        import anndata

        adatas = []
        for i, ds in enumerate(datasets):
            ad = ds.adata.copy()
            ad.obs[batch_key] = f"batch_{i}"
            adatas.append(ad)

        merged = anndata.concat(adatas, join="outer", label=batch_key)
        merged.var_names_make_unique()

        return SingleCellDataset(
            adata=merged,
            n_cells=merged.n_obs,
            n_genes=merged.n_vars,
            is_multiplexed=True,
            samples=[s for ds in datasets for s in ds.samples],
        )
