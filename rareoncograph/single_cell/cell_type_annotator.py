"""
CellTypeAnnotator — automated cell-type annotation for scRNA-seq.

Methods:
  * Reference-based annotation (SingleR / scType-style correlation)
  * Marker-based annotation (curated marker gene scoring)
  * Consensus annotation from multiple methods
  * Per-cell confidence scoring
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
from scipy import sparse

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Curated marker gene sets (representative for TME annotation)
# ---------------------------------------------------------------------------

_DEFAULT_MARKERS: dict[str, list[str]] = {
    "T_CD4": ["CD3D", "CD3E", "CD4", "IL7R", "CCR7", "LEF1"],
    "T_CD8": ["CD3D", "CD3E", "CD8A", "CD8B", "GZMB", "PRF1"],
    "T_reg": ["CD3D", "FOXP3", "IL2RA", "CTLA4", "IKZF2"],
    "T_exhausted": ["CD3D", "CD8A", "PDCD1", "LAG3", "HAVCR2", "TIGIT", "TOX"],
    "NK": ["NKG7", "GNLY", "KLRD1", "NCAM1", "FCGR3A"],
    "B_cell": ["CD19", "MS4A1", "CD79A", "CD79B", "PAX5"],
    "Plasma": ["JCHAIN", "MZB1", "SDC1", "XBP1", "IGHA1"],
    "Mono_classical": ["CD14", "LYZ", "S100A8", "S100A9", "VCAN"],
    "Mono_nonclassical": ["FCGR3A", "MS4A7", "CX3CR1"],
    "Macrophage_M1": ["CD68", "NOS2", "IL1B", "TNF", "CD80"],
    "Macrophage_M2": ["CD68", "CD163", "MRC1", "MSR1", "CD200R1"],
    "DC_cDC1": ["CLEC9A", "XCR1", "BATF3", "IRF8"],
    "DC_cDC2": ["CD1C", "FCER1A", "CLEC10A", "ITGAX"],
    "pDC": ["LILRA4", "IRF7", "CLEC4C", "IL3RA"],
    "Neutrophil": ["FCGR3B", "CSF3R", "S100A8", "CXCR2"],
    "Mast": ["TPSAB1", "TPSB2", "CPA3", "KIT"],
    "Endothelial": ["PECAM1", "VWF", "CDH5", "FLT1", "CLDN5"],
    "Fibroblast": ["COL1A1", "COL1A2", "DCN", "LUM", "FAP"],
    "CAF": ["FAP", "ACTA2", "PDGFRA", "POSTN", "COL11A1"],
    "Epithelial": ["EPCAM", "KRT8", "KRT18", "KRT19", "CDH1"],
    "Tumor": ["MKI67", "TOP2A", "PCNA", "MCM2", "BIRC5"],
}


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class CellAnnotation:
    """Annotation result for a single cell."""
    barcode: str
    cell_type: str
    confidence: float
    method: str
    alternative_types: list[tuple[str, float]] = field(default_factory=list)


@dataclass
class AnnotationResult:
    """Aggregate annotation result."""
    annotations: list[CellAnnotation] = field(default_factory=list)
    cell_type_counts: dict[str, int] = field(default_factory=dict)
    n_annotated: int = 0
    n_unknown: int = 0
    methods_used: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Annotation engines
# ---------------------------------------------------------------------------

class _MarkerScorer:
    """Score cells against marker gene sets."""

    def __init__(self, markers: dict[str, list[str]]) -> None:
        self._markers = markers

    def score(self, adata: Any) -> tuple[np.ndarray, list[str]]:
        """Return (n_cells, n_types) score matrix and list of type names."""
        gene_names = np.array(adata.var_names)
        cell_types = list(self._markers.keys())
        n_cells = adata.n_obs
        n_types = len(cell_types)
        score_matrix = np.zeros((n_cells, n_types), dtype=np.float32)

        for j, ct in enumerate(cell_types):
            markers = self._markers[ct]
            mask = np.isin(gene_names, markers)
            if mask.sum() == 0:
                continue
            X = adata.X
            if sparse.issparse(X):
                vals = np.asarray(X[:, mask].mean(axis=1)).flatten()
            else:
                vals = np.asarray(X[:, mask]).mean(axis=1)
            score_matrix[:, j] = vals

        return score_matrix, cell_types


class _ReferenceAnnotator:
    """Reference-based annotation via correlation with mean profiles."""

    def __init__(self, ref_adata: Any, label_key: str = "cell_type") -> None:
        self._ref = ref_adata
        self._label_key = label_key
        self._profiles: np.ndarray | None = None
        self._types: list[str] = []
        self._ref_genes: list[str] = []

    def fit(self) -> None:
        labels = self._ref.obs[self._label_key]
        self._types = sorted(labels.unique())
        self._ref_genes = list(self._ref.var_names)
        n_genes = len(self._ref_genes)
        self._profiles = np.zeros((len(self._types), n_genes), dtype=np.float32)

        X = self._ref.X
        if sparse.issparse(X):
            X = np.asarray(X.todense())

        for i, ct in enumerate(self._types):
            mask = (labels == ct).values
            self._profiles[i] = X[mask].mean(axis=0)

    def annotate(self, adata: Any) -> tuple[np.ndarray, list[str]]:
        """Return (n_cells, n_types) correlation matrix."""
        if self._profiles is None:
            raise RuntimeError("Must call fit() first")

        # Align genes
        query_genes = list(adata.var_names)
        common_genes = sorted(set(query_genes) & set(self._ref_genes))
        if len(common_genes) < 50:
            logger.warning("Only %d common genes for reference annotation", len(common_genes))
            return np.zeros((adata.n_obs, len(self._types))), self._types

        q_idx = [query_genes.index(g) for g in common_genes]
        r_idx = [self._ref_genes.index(g) for g in common_genes]

        X = adata.X
        if sparse.issparse(X):
            X = np.asarray(X.todense())
        X_query = np.asarray(X)[:, q_idx]
        profiles = self._profiles[:, r_idx]

        # Pearson correlation per cell against each reference profile
        n_cells = X_query.shape[0]
        n_types = len(self._types)
        corr = np.zeros((n_cells, n_types), dtype=np.float32)

        X_centered = X_query - X_query.mean(axis=1, keepdims=True)
        P_centered = profiles - profiles.mean(axis=1, keepdims=True)

        X_norm = np.linalg.norm(X_centered, axis=1, keepdims=True)
        P_norm = np.linalg.norm(P_centered, axis=1, keepdims=True)
        X_norm[X_norm < 1e-9] = 1.0
        P_norm[P_norm < 1e-9] = 1.0

        X_normed = X_centered / X_norm
        P_normed = P_centered / P_norm
        corr = X_normed @ P_normed.T

        return corr, self._types


# ---------------------------------------------------------------------------
# CellTypeAnnotator
# ---------------------------------------------------------------------------

class CellTypeAnnotator:
    """Automated cell-type annotation for scRNA-seq data."""

    def __init__(
        self,
        *,
        marker_genes: dict[str, list[str]] | None = None,
        reference_adata: Any | None = None,
        reference_label_key: str = "cell_type",
        min_confidence: float = 0.1,
    ) -> None:
        self._markers = marker_genes or _DEFAULT_MARKERS
        self._ref_adata = reference_adata
        self._ref_label_key = reference_label_key
        self._min_conf = min_confidence

    # -- main annotation -----------------------------------------------------

    def annotate(
        self,
        adata: Any,
        methods: list[str] | None = None,
        key_added: str = "cell_type",
    ) -> AnnotationResult:
        """Annotate cells, store result in adata.obs[key_added]."""
        methods = methods or (["marker", "reference"] if self._ref_adata is not None else ["marker"])

        scores_list: list[tuple[np.ndarray, list[str], str]] = []

        if "marker" in methods:
            scorer = _MarkerScorer(self._markers)
            matrix, types = scorer.score(adata)
            scores_list.append((matrix, types, "marker"))

        if "reference" in methods and self._ref_adata is not None:
            ref_ann = _ReferenceAnnotator(self._ref_adata, self._ref_label_key)
            ref_ann.fit()
            matrix, types = ref_ann.annotate(adata)
            scores_list.append((matrix, types, "reference"))

        # Consensus
        annotations = self._consensus(adata, scores_list)

        # Store in adata
        cell_types = [a.cell_type for a in annotations]
        confidences = [a.confidence for a in annotations]
        adata.obs[key_added] = cell_types
        adata.obs[f"{key_added}_confidence"] = confidences

        counts = Counter(cell_types)
        n_unknown = counts.get("unknown", 0)

        result = AnnotationResult(
            annotations=annotations,
            cell_type_counts=dict(counts),
            n_annotated=len(annotations) - n_unknown,
            n_unknown=n_unknown,
            methods_used=methods,
        )

        logger.info(
            "Annotated %d cells: %d types, %d unknown",
            adata.n_obs, len(counts), n_unknown,
        )
        return result

    # -- consensus engine ----------------------------------------------------

    def _consensus(
        self,
        adata: Any,
        scores_list: list[tuple[np.ndarray, list[str], str]],
    ) -> list[CellAnnotation]:
        """Merge scores across methods into consensus annotations."""
        n_cells = adata.n_obs
        annotations: list[CellAnnotation] = []

        # Build unified type list
        all_types: list[str] = []
        for _, types, _ in scores_list:
            for t in types:
                if t not in all_types:
                    all_types.append(t)
        type_to_idx = {t: i for i, t in enumerate(all_types)}
        n_types = len(all_types)

        # Aggregate: normalise each method's scores to [0, 1] then average
        combined = np.zeros((n_cells, n_types), dtype=np.float32)
        for matrix, types, method in scores_list:
            # Normalise per cell to [0, 1]
            row_max = matrix.max(axis=1, keepdims=True)
            row_max[row_max < 1e-9] = 1.0
            normed = matrix / row_max
            for j, t in enumerate(types):
                idx = type_to_idx[t]
                combined[:, idx] += normed[:, j]
        combined /= max(len(scores_list), 1)

        method_str = "+".join(m for _, _, m in scores_list)

        for i in range(n_cells):
            scores = combined[i]
            ranked = np.argsort(scores)[::-1]
            best_idx = ranked[0]
            best_score = float(scores[best_idx])
            best_type = all_types[best_idx] if best_score >= self._min_conf else "unknown"

            alts = []
            for r in ranked[1:4]:
                if scores[r] > 0:
                    alts.append((all_types[r], float(scores[r])))

            annotations.append(CellAnnotation(
                barcode=str(adata.obs_names[i]),
                cell_type=best_type,
                confidence=best_score,
                method=method_str,
                alternative_types=alts,
            ))

        return annotations

    # -- marker customisation ------------------------------------------------

    def add_markers(self, cell_type: str, genes: list[str]) -> None:
        """Add or update marker genes for a cell type."""
        if cell_type in self._markers:
            existing = set(self._markers[cell_type])
            self._markers[cell_type] = list(existing | set(genes))
        else:
            self._markers[cell_type] = genes

    def remove_cell_type(self, cell_type: str) -> None:
        """Remove a cell type from the marker dictionary."""
        self._markers.pop(cell_type, None)

    def list_cell_types(self) -> list[str]:
        return list(self._markers.keys())
