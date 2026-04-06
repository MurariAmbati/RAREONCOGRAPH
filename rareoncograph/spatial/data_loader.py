"""
SpatialDataLoader — load spatial transcriptomics data from multiple platforms.

Supports 10x Visium (SpaceRanger output), MERFISH, Slide-seq, and Stereo-seq.
Parses h5ad (AnnData), CSV spot matrices, and image metadata.  Normalises
coordinate systems to a common reference frame.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Platform enumeration
# ---------------------------------------------------------------------------

class SpatialPlatform(str, Enum):
    VISIUM = "visium"
    MERFISH = "merfish"
    SLIDE_SEQ = "slide_seq"
    STEREO_SEQ = "stereo_seq"
    UNKNOWN = "unknown"


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class SpotMetadata:
    """Metadata for a single spot / cell in spatial data."""
    barcode: str
    x: float
    y: float
    in_tissue: bool = True
    array_row: int = -1
    array_col: int = -1
    cell_id: str = ""


@dataclass
class ImageMetadata:
    """Metadata for the tissue image associated with spatial data."""
    image_path: str = ""
    scale_factor_hires: float = 1.0
    scale_factor_lowres: float = 1.0
    spot_diameter_fullres: float = 55.0
    tissue_hires_shape: tuple[int, int] = (0, 0)
    tissue_lowres_shape: tuple[int, int] = (0, 0)


@dataclass
class SpatialDataset:
    """Container for loaded spatial transcriptomics data."""
    adata: Any  # AnnData
    platform: SpatialPlatform
    spots: list[SpotMetadata] = field(default_factory=list)
    image_meta: ImageMetadata = field(default_factory=ImageMetadata)
    coordinate_system: str = "pixel"
    sample_id: str = ""
    n_spots: int = 0
    n_genes: int = 0


# ---------------------------------------------------------------------------
# Coordinate normalisation
# ---------------------------------------------------------------------------

def normalise_coordinates(
    coords: np.ndarray,
    method: str = "unit",
) -> np.ndarray:
    """Normalise 2-D coordinates.

    Methods:
      * 'unit' — scale to [0, 1] range.
      * 'center' — center at origin, unit variance.
      * 'pixel' — no transformation.
    """
    if method == "pixel":
        return coords.copy()
    if method == "unit":
        mins = coords.min(axis=0)
        maxs = coords.max(axis=0)
        ranges = maxs - mins
        ranges[ranges < 1e-9] = 1.0
        return (coords - mins) / ranges
    if method == "center":
        mean = coords.mean(axis=0)
        std = coords.std(axis=0)
        std[std < 1e-9] = 1.0
        return (coords - mean) / std
    raise ValueError(f"Unknown normalisation method: {method}")


# ---------------------------------------------------------------------------
# SpatialDataLoader
# ---------------------------------------------------------------------------

class SpatialDataLoader:
    """Load spatial transcriptomics data from multiple platforms."""

    def __init__(
        self,
        *,
        coordinate_system: str = "unit",
        min_counts: int = 100,
        min_genes: int = 50,
    ) -> None:
        self._coord_system = coordinate_system
        self._min_counts = min_counts
        self._min_genes = min_genes

    # -- public loaders ------------------------------------------------------

    def load(
        self,
        path: str | Path,
        platform: SpatialPlatform | str = SpatialPlatform.UNKNOWN,
    ) -> SpatialDataset:
        """Auto-detect format and load spatial data."""
        path = Path(path)
        if isinstance(platform, str):
            platform = SpatialPlatform(platform) if platform in SpatialPlatform.__members__.values() else SpatialPlatform.UNKNOWN

        if platform == SpatialPlatform.UNKNOWN:
            platform = self._detect_platform(path)

        loaders = {
            SpatialPlatform.VISIUM: self._load_visium,
            SpatialPlatform.MERFISH: self._load_merfish,
            SpatialPlatform.SLIDE_SEQ: self._load_slide_seq,
            SpatialPlatform.STEREO_SEQ: self._load_stereo_seq,
        }
        loader = loaders.get(platform, self._load_h5ad_generic)
        ds = loader(path)
        ds.platform = platform
        ds = self._basic_qc(ds)
        return ds

    def load_h5ad(self, path: str | Path) -> SpatialDataset:
        """Load from an AnnData h5ad file."""
        return self._load_h5ad_generic(Path(path))

    # -- platform detection --------------------------------------------------

    @staticmethod
    def _detect_platform(path: Path) -> SpatialPlatform:
        if path.is_dir():
            if (path / "spatial").is_dir():
                return SpatialPlatform.VISIUM
            if any(path.glob("*merfish*")):
                return SpatialPlatform.MERFISH
        name = path.name.lower()
        if "visium" in name or "spaceranger" in name:
            return SpatialPlatform.VISIUM
        if "merfish" in name:
            return SpatialPlatform.MERFISH
        if "slideseq" in name or "slide_seq" in name or "slide-seq" in name:
            return SpatialPlatform.SLIDE_SEQ
        if "stereo" in name:
            return SpatialPlatform.STEREO_SEQ
        return SpatialPlatform.UNKNOWN

    # -- Visium loader -------------------------------------------------------

    def _load_visium(self, path: Path) -> SpatialDataset:
        import scanpy as sc

        if path.suffix in (".h5", ".h5ad"):
            adata = sc.read_h5ad(path) if path.suffix == ".h5ad" else sc.read_10x_h5(path)
        elif path.is_dir():
            h5_files = list(path.glob("*.h5"))
            if h5_files:
                adata = sc.read_10x_h5(h5_files[0])
            else:
                adata = sc.read_10x_mtx(path / "filtered_feature_bc_matrix")
        else:
            adata = sc.read_h5ad(path)

        # Load spatial info
        spatial_dir = path.parent / "spatial" if path.is_file() else path / "spatial"
        spots = self._parse_visium_tissue_positions(spatial_dir)
        image_meta = self._parse_visium_scale_factors(spatial_dir)

        # Attach coordinates to adata
        if spots:
            barcodes = [s.barcode for s in spots]
            coords = np.array([[s.x, s.y] for s in spots])
            # Match to adata obs
            bc_to_coord = dict(zip(barcodes, coords))
            matched_coords = np.array([
                bc_to_coord.get(bc, [0.0, 0.0]) for bc in adata.obs_names
            ])
            adata.obsm["spatial"] = normalise_coordinates(matched_coords, self._coord_system)

        return SpatialDataset(
            adata=adata,
            platform=SpatialPlatform.VISIUM,
            spots=spots,
            image_meta=image_meta,
            coordinate_system=self._coord_system,
            n_spots=adata.n_obs,
            n_genes=adata.n_vars,
        )

    @staticmethod
    def _parse_visium_tissue_positions(spatial_dir: Path) -> list[SpotMetadata]:
        spots: list[SpotMetadata] = []
        for fname in ("tissue_positions_list.csv", "tissue_positions.csv"):
            fp = spatial_dir / fname
            if fp.exists():
                import csv
                with open(fp, newline="") as f:
                    reader = csv.reader(f)
                    for row in reader:
                        if len(row) >= 6:
                            spots.append(SpotMetadata(
                                barcode=row[0],
                                in_tissue=row[1] == "1",
                                array_row=int(row[2]),
                                array_col=int(row[3]),
                                y=float(row[4]),
                                x=float(row[5]),
                            ))
                break
        return spots

    @staticmethod
    def _parse_visium_scale_factors(spatial_dir: Path) -> ImageMetadata:
        sf_path = spatial_dir / "scalefactors_json.json"
        if not sf_path.exists():
            return ImageMetadata()
        with open(sf_path) as f:
            sf = json.load(f)
        return ImageMetadata(
            scale_factor_hires=sf.get("tissue_hires_scalef", 1.0),
            scale_factor_lowres=sf.get("tissue_lowres_scalef", 1.0),
            spot_diameter_fullres=sf.get("spot_diameter_fullres", 55.0),
        )

    # -- MERFISH loader ------------------------------------------------------

    def _load_merfish(self, path: Path) -> SpatialDataset:
        import scanpy as sc
        import pandas as pd

        if path.suffix == ".h5ad":
            adata = sc.read_h5ad(path)
        elif path.suffix == ".csv":
            df = pd.read_csv(path, index_col=0)
            from anndata import AnnData
            adata = AnnData(df)
        else:
            adata = sc.read_h5ad(path)

        spots = []
        if "spatial" in adata.obsm:
            for i, bc in enumerate(adata.obs_names):
                coord = adata.obsm["spatial"][i]
                spots.append(SpotMetadata(barcode=bc, x=float(coord[0]), y=float(coord[1])))
            adata.obsm["spatial"] = normalise_coordinates(adata.obsm["spatial"], self._coord_system)

        return SpatialDataset(
            adata=adata, platform=SpatialPlatform.MERFISH, spots=spots,
            coordinate_system=self._coord_system, n_spots=adata.n_obs, n_genes=adata.n_vars,
        )

    # -- Slide-seq loader ----------------------------------------------------

    def _load_slide_seq(self, path: Path) -> SpatialDataset:
        import scanpy as sc

        adata = sc.read_h5ad(path) if path.suffix == ".h5ad" else sc.read_csv(path)

        spots = []
        if "spatial" in adata.obsm:
            for i, bc in enumerate(adata.obs_names):
                coord = adata.obsm["spatial"][i]
                spots.append(SpotMetadata(barcode=bc, x=float(coord[0]), y=float(coord[1])))
            adata.obsm["spatial"] = normalise_coordinates(adata.obsm["spatial"], self._coord_system)

        return SpatialDataset(
            adata=adata, platform=SpatialPlatform.SLIDE_SEQ, spots=spots,
            coordinate_system=self._coord_system, n_spots=adata.n_obs, n_genes=adata.n_vars,
        )

    # -- Stereo-seq loader ---------------------------------------------------

    def _load_stereo_seq(self, path: Path) -> SpatialDataset:
        import scanpy as sc
        import pandas as pd

        if path.suffix == ".h5ad":
            adata = sc.read_h5ad(path)
        elif path.suffix in (".gem", ".gz"):
            df = pd.read_csv(path, sep="\t", comment="#")
            from anndata import AnnData
            from scipy.sparse import csr_matrix
            genes = df["geneID"].unique()
            cells = df["x"].astype(str) + "_" + df["y"].astype(str)
            cell_ids = cells.unique()
            gene_idx = {g: i for i, g in enumerate(genes)}
            cell_idx = {c: i for i, c in enumerate(cell_ids)}
            rows = [cell_idx[c] for c in cells]
            cols = [gene_idx[g] for g in df["geneID"]]
            vals = df["MIDCount"].values if "MIDCount" in df else np.ones(len(df))
            mat = csr_matrix((vals, (rows, cols)), shape=(len(cell_ids), len(genes)))
            adata = AnnData(X=mat)
            adata.obs_names = pd.Index(cell_ids)
            adata.var_names = pd.Index(genes)
            coords = np.array([list(map(float, c.split("_"))) for c in cell_ids])
            adata.obsm["spatial"] = coords
        else:
            adata = sc.read_h5ad(path)

        spots = []
        if "spatial" in adata.obsm:
            for i, bc in enumerate(adata.obs_names):
                coord = adata.obsm["spatial"][i]
                spots.append(SpotMetadata(barcode=bc, x=float(coord[0]), y=float(coord[1])))
            adata.obsm["spatial"] = normalise_coordinates(adata.obsm["spatial"], self._coord_system)

        return SpatialDataset(
            adata=adata, platform=SpatialPlatform.STEREO_SEQ, spots=spots,
            coordinate_system=self._coord_system, n_spots=adata.n_obs, n_genes=adata.n_vars,
        )

    # -- generic h5ad --------------------------------------------------------

    def _load_h5ad_generic(self, path: Path) -> SpatialDataset:
        import scanpy as sc

        adata = sc.read_h5ad(path)
        spots = []
        if "spatial" in adata.obsm:
            for i, bc in enumerate(adata.obs_names):
                coord = adata.obsm["spatial"][i]
                spots.append(SpotMetadata(barcode=bc, x=float(coord[0]), y=float(coord[1])))
            adata.obsm["spatial"] = normalise_coordinates(adata.obsm["spatial"], self._coord_system)

        return SpatialDataset(
            adata=adata, platform=SpatialPlatform.UNKNOWN, spots=spots,
            coordinate_system=self._coord_system, n_spots=adata.n_obs, n_genes=adata.n_vars,
        )

    # -- QC filtering --------------------------------------------------------

    def _basic_qc(self, ds: SpatialDataset) -> SpatialDataset:
        """Apply basic QC filters to the spatial dataset."""
        import scanpy as sc

        adata = ds.adata
        sc.pp.filter_cells(adata, min_counts=self._min_counts)
        sc.pp.filter_cells(adata, min_genes=self._min_genes)
        ds.n_spots = adata.n_obs
        ds.n_genes = adata.n_vars
        logger.info("After QC: %d spots, %d genes", ds.n_spots, ds.n_genes)
        return ds
