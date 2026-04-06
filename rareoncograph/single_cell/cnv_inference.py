"""
InferCNV — infer copy-number variations from scRNA-seq expression data.

Compares gene expression in tumour cells to a normal reference to detect
chromosomal gains and losses.  Identifies sub-clonal CNV patterns through
hierarchical clustering of inferred CNV profiles.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
from scipy import sparse
from scipy.ndimage import uniform_filter1d
from scipy.cluster.hierarchy import linkage, fcluster

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Chromosome gene positions (simplified human representative ordering)
# ---------------------------------------------------------------------------

_CHROMOSOME_ORDER = [
    "chr1", "chr2", "chr3", "chr4", "chr5", "chr6", "chr7", "chr8",
    "chr9", "chr10", "chr11", "chr12", "chr13", "chr14", "chr15",
    "chr16", "chr17", "chr18", "chr19", "chr20", "chr21", "chr22",
    "chrX", "chrY",
]

_CHR_INT = {c: i for i, c in enumerate(_CHROMOSOME_ORDER)}


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class CNVSegment:
    """A contiguous genomic segment with inferred copy-number change."""
    chromosome: str
    start_gene_idx: int
    end_gene_idx: int
    n_genes: int
    mean_log2_ratio: float
    call: str  # "gain", "loss", "neutral", "amplification", "deep_deletion"
    genes: list[str] = field(default_factory=list)


@dataclass
class CellCNVProfile:
    """CNV profile for a single cell or cell cluster."""
    cell_id: str
    cnv_vector: np.ndarray = field(default_factory=lambda: np.array([]))
    segments: list[CNVSegment] = field(default_factory=list)
    clone_id: int = -1


@dataclass
class InferCNVResult:
    """Aggregate result of CNV inference."""
    cnv_matrix: np.ndarray = field(default_factory=lambda: np.array([]))  # (n_cells, n_genes)
    gene_order: list[str] = field(default_factory=list)
    chromosomes: list[str] = field(default_factory=list)
    n_clones: int = 0
    clone_labels: np.ndarray = field(default_factory=lambda: np.array([]))
    cell_profiles: list[CellCNVProfile] = field(default_factory=list)
    reference_mean: np.ndarray = field(default_factory=lambda: np.array([]))


# ---------------------------------------------------------------------------
# InferCNV
# ---------------------------------------------------------------------------

class InferCNV:
    """Infer copy-number variations from scRNA-seq expression."""

    def __init__(
        self,
        *,
        window_size: int = 101,
        noise_threshold: float = 0.1,
        gain_threshold: float = 0.3,
        loss_threshold: float = -0.3,
        amp_threshold: float = 0.7,
        deep_del_threshold: float = -0.7,
        n_clones_max: int = 10,
        min_genes_per_chr: int = 5,
    ) -> None:
        self._window = window_size
        self._noise_thresh = noise_threshold
        self._gain = gain_threshold
        self._loss = loss_threshold
        self._amp = amp_threshold
        self._deep_del = deep_del_threshold
        self._n_clones_max = n_clones_max
        self._min_genes = min_genes_per_chr

    # -- main inference ------------------------------------------------------

    def infer(
        self,
        adata: Any,
        reference_cells: np.ndarray | list[bool] | None = None,
        tumor_cells: np.ndarray | list[bool] | None = None,
        gene_order_key: str | None = None,
    ) -> InferCNVResult:
        """Infer CNVs from scRNA-seq data.

        Parameters
        ----------
        adata : AnnData with log-normalised expression
        reference_cells : boolean mask or indices for normal cells
        tumor_cells : boolean mask or indices for tumor cells
        gene_order_key : adata.var column with chromosome info
        """
        # Prepare expression matrix and gene ordering
        gene_order, chr_labels = self._order_genes(adata, gene_order_key)
        X = self._get_ordered_matrix(adata, gene_order)

        # Reference mean
        if reference_cells is not None:
            ref_mask = np.asarray(reference_cells, dtype=bool)
            ref_mean = X[ref_mask].mean(axis=0)
        else:
            ref_mean = X.mean(axis=0)

        # Tumor cells
        if tumor_cells is not None:
            tum_mask = np.asarray(tumor_cells, dtype=bool)
        else:
            tum_mask = ~ref_mask if reference_cells is not None else np.ones(X.shape[0], dtype=bool)

        X_tumor = X[tum_mask]
        n_tumor = X_tumor.shape[0]

        # Compute residuals (log-ratio against reference)
        cnv_raw = X_tumor - ref_mean[None, :]

        # Smoothing across genomic position
        cnv_smoothed = np.zeros_like(cnv_raw)
        for i in range(n_tumor):
            cnv_smoothed[i] = uniform_filter1d(cnv_raw[i], size=self._window, mode="nearest")

        # Center per cell to remove global biases
        cell_medians = np.median(cnv_smoothed, axis=1, keepdims=True)
        cnv_centered = cnv_smoothed - cell_medians

        # Threshold noise
        cnv_final = np.where(np.abs(cnv_centered) < self._noise_thresh, 0.0, cnv_centered)

        # Clonal structure
        clone_labels = self._identify_clones(cnv_final)
        n_clones = len(set(clone_labels))

        # Cell profiles
        tumor_indices = np.where(tum_mask)[0]
        cell_profiles: list[CellCNVProfile] = []
        for i in range(n_tumor):
            segments = self._call_segments(cnv_final[i], gene_order, chr_labels)
            cell_profiles.append(CellCNVProfile(
                cell_id=str(adata.obs_names[tumor_indices[i]]),
                cnv_vector=cnv_final[i],
                segments=segments,
                clone_id=int(clone_labels[i]),
            ))

        # Store in adata
        cnv_full = np.zeros((adata.n_obs, len(gene_order)), dtype=np.float32)
        cnv_full[tum_mask] = cnv_final
        adata.obsm["X_cnv"] = cnv_full

        logger.info(
            "InferCNV: %d tumor cells, %d genes ordered, %d clones detected",
            n_tumor, len(gene_order), n_clones,
        )

        return InferCNVResult(
            cnv_matrix=cnv_final,
            gene_order=gene_order,
            chromosomes=chr_labels,
            n_clones=n_clones,
            clone_labels=clone_labels,
            cell_profiles=cell_profiles,
            reference_mean=ref_mean,
        )

    # -- gene ordering -------------------------------------------------------

    def _order_genes(
        self, adata: Any, key: str | None,
    ) -> tuple[list[str], list[str]]:
        """Order genes by genomic position.  Falls back to var_names order."""
        if key and key in adata.var.columns:
            var = adata.var.copy()
            var["_chr_int"] = var[key].map(lambda c: _CHR_INT.get(str(c), 99))
            if "start" in var.columns:
                var = var.sort_values(["_chr_int", "start"])
            else:
                var = var.sort_values("_chr_int")
            gene_order = list(var.index)
            chr_labels = list(var[key].values)
            return gene_order, chr_labels

        # Fallback: use existing order and assume uniform chromosome blocks
        gene_order = list(adata.var_names)
        chr_labels = ["unknown"] * len(gene_order)

        # Try to infer chromosome from var columns
        for col in ("chromosome", "chr", "chrom", "chromosome_name"):
            if col in adata.var.columns:
                chr_labels = list(adata.var[col].values)
                # Sort by chromosome
                order = sorted(
                    range(len(gene_order)),
                    key=lambda i: (_CHR_INT.get(str(chr_labels[i]), 99), i),
                )
                gene_order = [gene_order[i] for i in order]
                chr_labels = [chr_labels[i] for i in order]
                break

        return gene_order, chr_labels

    def _get_ordered_matrix(self, adata: Any, gene_order: list[str]) -> np.ndarray:
        """Extract expression matrix reordered by gene_order."""
        gene_names = list(adata.var_names)
        present = [g for g in gene_order if g in gene_names]
        idx = [gene_names.index(g) for g in present]
        X = adata.X
        if sparse.issparse(X):
            X = np.asarray(X.todense())
        return np.asarray(X)[:, idx]

    # -- segment calling -----------------------------------------------------

    def _call_segments(
        self,
        cnv_vector: np.ndarray,
        gene_order: list[str],
        chr_labels: list[str],
    ) -> list[CNVSegment]:
        """Call CNV segments from a per-cell smoothed vector."""
        segments: list[CNVSegment] = []
        n = len(cnv_vector)
        if n == 0:
            return segments

        current_call = self._classify(cnv_vector[0])
        current_chr = chr_labels[0] if chr_labels else "unknown"
        start = 0

        for i in range(1, n):
            call = self._classify(cnv_vector[i])
            chrom = chr_labels[i] if i < len(chr_labels) else "unknown"
            if call != current_call or chrom != current_chr:
                if current_call != "neutral":
                    segments.append(CNVSegment(
                        chromosome=current_chr,
                        start_gene_idx=start,
                        end_gene_idx=i - 1,
                        n_genes=i - start,
                        mean_log2_ratio=float(cnv_vector[start:i].mean()),
                        call=current_call,
                        genes=gene_order[start:i],
                    ))
                current_call = call
                current_chr = chrom
                start = i

        # Final segment
        if current_call != "neutral":
            segments.append(CNVSegment(
                chromosome=current_chr,
                start_gene_idx=start,
                end_gene_idx=n - 1,
                n_genes=n - start,
                mean_log2_ratio=float(cnv_vector[start:n].mean()),
                call=current_call,
                genes=gene_order[start:n],
            ))

        return segments

    def _classify(self, val: float) -> str:
        if val >= self._amp:
            return "amplification"
        if val >= self._gain:
            return "gain"
        if val <= self._deep_del:
            return "deep_deletion"
        if val <= self._loss:
            return "loss"
        return "neutral"

    # -- clonal structure ----------------------------------------------------

    def _identify_clones(self, cnv_matrix: np.ndarray) -> np.ndarray:
        """Hierarchical clustering of CNV profiles into clones."""
        n = cnv_matrix.shape[0]
        if n < 2:
            return np.zeros(n, dtype=int)

        Z = linkage(cnv_matrix, method="ward", metric="euclidean")
        n_clones = min(self._n_clones_max, n)

        best_k = 2
        best_score = -1.0
        for k in range(2, n_clones + 1):
            labels = fcluster(Z, t=k, criterion="maxclust")
            if len(set(labels)) < 2:
                continue
            from sklearn.metrics import silhouette_score
            try:
                score = silhouette_score(cnv_matrix, labels)
                if score > best_score:
                    best_score = score
                    best_k = k
            except ValueError:
                continue

        labels = fcluster(Z, t=best_k, criterion="maxclust")
        logger.info("Identified %d clones (silhouette=%.3f)", best_k, best_score)
        return labels - 1  # 0-indexed
