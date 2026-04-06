"""
ExpressionMapper — map gene expression data to expression programs, pathway
scores, expression subtypes, z-score normalisation, and batch-effect correction.

Implements NMF/SVD-based program discovery, GSEA-style pathway scoring,
PAM50-like subtyping, and a ComBat-like batch-correction approach — all in
pure NumPy so the module has no external ML framework dependency.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Optional, Sequence

import numpy as np

from rareoncograph.types import (
    ExpressionProgram,
    GeneSymbol,
    PathwayInfo,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Reference signatures (PAM50-like centroid stubs for breast subtypes,
# extended to a generic subtyping pattern).
# ---------------------------------------------------------------------------

_PAM50_CENTROIDS: dict[str, dict[str, float]] = {
    "Luminal_A": {
        "ESR1": 1.8, "PGR": 1.2, "ERBB2": -0.5, "MKI67": -0.9,
        "GATA3": 1.5, "FOXA1": 1.3, "BCL2": 1.0, "CCNB1": -1.1,
    },
    "Luminal_B": {
        "ESR1": 1.0, "PGR": 0.3, "ERBB2": 0.2, "MKI67": 0.8,
        "GATA3": 0.8, "FOXA1": 0.7, "BCL2": 0.4, "CCNB1": 0.5,
    },
    "HER2_enriched": {
        "ESR1": -0.5, "PGR": -0.7, "ERBB2": 2.0, "MKI67": 0.7,
        "GATA3": -0.3, "FOXA1": -0.4, "BCL2": -0.5, "CCNB1": 0.6,
    },
    "Basal_like": {
        "ESR1": -1.5, "PGR": -1.3, "ERBB2": -0.3, "MKI67": 1.5,
        "GATA3": -1.2, "FOXA1": -1.3, "BCL2": -1.0, "CCNB1": 1.3,
    },
    "Normal_like": {
        "ESR1": 0.3, "PGR": 0.2, "ERBB2": -0.4, "MKI67": -0.7,
        "GATA3": 0.5, "FOXA1": 0.5, "BCL2": 0.6, "CCNB1": -0.6,
    },
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors."""
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom < 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


def _pearson_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation between two vectors."""
    if len(a) < 2:
        return 0.0
    a_mean = a - np.mean(a)
    b_mean = b - np.mean(b)
    denom = np.linalg.norm(a_mean) * np.linalg.norm(b_mean)
    if denom < 1e-12:
        return 0.0
    return float(np.dot(a_mean, b_mean) / denom)


# ---------------------------------------------------------------------------
# ExpressionMapper
# ---------------------------------------------------------------------------

class ExpressionMapper:
    """Map gene expression data to expression programs and pathway scores.

    Capabilities:
    * Z-score normalisation against a reference cohort.
    * Batch-effect correction via a simplified ComBat-like approach.
    * GSEA-style pathway enrichment scoring.
    * PAM50-like expression subtyping.
    * NMF / truncated-SVD decomposition for programme discovery.

    All methods accept expression as ``dict[GeneSymbol, float]`` (gene→log2 value).
    """

    def __init__(
        self,
        reference_means: Optional[dict[str, float]] = None,
        reference_stds: Optional[dict[str, float]] = None,
    ) -> None:
        """
        Args:
            reference_means: Per-gene mean expression in a reference cohort.
            reference_stds: Per-gene standard deviation in reference cohort.
        """
        self._ref_means = reference_means or {}
        self._ref_stds = reference_stds or {}

    # ------------------------------------------------------------------
    # Z-score normalisation
    # ------------------------------------------------------------------

    def zscore_normalize(
        self,
        expression: dict[str, float],
        fallback_mean: float = 0.0,
        fallback_std: float = 1.0,
    ) -> dict[str, float]:
        """Z-score normalise expression values against the reference cohort.

        Genes absent from the reference use ``fallback_mean``/``fallback_std``.
        """
        result: dict[str, float] = {}
        for gene, val in expression.items():
            mu = self._ref_means.get(gene, fallback_mean)
            sigma = self._ref_stds.get(gene, fallback_std)
            if sigma < 1e-9:
                sigma = fallback_std
            result[gene] = (val - mu) / sigma
        return result

    # ------------------------------------------------------------------
    # Batch-effect correction (simplified ComBat)
    # ------------------------------------------------------------------

    @staticmethod
    def combat_correct(
        expression_matrix: dict[str, dict[str, float]],
        batch_labels: dict[str, str],
    ) -> dict[str, dict[str, float]]:
        """Apply a simplified ComBat-like batch correction.

        Parameters:
            expression_matrix: sample_id → {gene → value}
            batch_labels: sample_id → batch_id

        Returns corrected expression_matrix.

        Uses an empirical Bayes location-and-scale adjustment per batch.
        """
        if not expression_matrix or not batch_labels:
            return dict(expression_matrix)

        # Collect all genes
        all_genes: set[str] = set()
        for vals in expression_matrix.values():
            all_genes.update(vals.keys())
        genes = sorted(all_genes)

        # Build sample × gene matrix
        sample_ids = sorted(expression_matrix.keys())
        n_samples = len(sample_ids)
        n_genes = len(genes)
        gene_idx = {g: i for i, g in enumerate(genes)}

        mat = np.zeros((n_samples, n_genes))
        for i, sid in enumerate(sample_ids):
            for g, v in expression_matrix[sid].items():
                mat[i, gene_idx[g]] = v

        # Compute global gene means and stds
        global_mean = np.mean(mat, axis=0)
        global_std = np.std(mat, axis=0)
        global_std[global_std < 1e-9] = 1.0

        # Per-batch statistics
        batches = sorted(set(batch_labels.get(s, "default") for s in sample_ids))
        batch_to_row: dict[str, list[int]] = {b: [] for b in batches}
        for i, sid in enumerate(sample_ids):
            b = batch_labels.get(sid, "default")
            batch_to_row[b].append(i)

        corrected = mat.copy()
        for batch, rows in batch_to_row.items():
            if len(rows) < 2:
                continue
            batch_mat = mat[rows, :]
            batch_mean = np.mean(batch_mat, axis=0)
            batch_std = np.std(batch_mat, axis=0)
            batch_std[batch_std < 1e-9] = 1.0

            # Empirical Bayes shrinkage (using pooled variance prior)
            prior_var = np.var(global_std ** 2)
            if prior_var < 1e-9:
                prior_var = 1.0
            shrinkage = prior_var / (prior_var + batch_std ** 2)

            adjusted_std = np.sqrt(shrinkage * global_std ** 2 + (1 - shrinkage) * batch_std ** 2)
            adjusted_std[adjusted_std < 1e-9] = 1.0

            for row in rows:
                corrected[row, :] = global_mean + (mat[row, :] - batch_mean) / adjusted_std * global_std

        # Rebuild expression dicts
        result: dict[str, dict[str, float]] = {}
        for i, sid in enumerate(sample_ids):
            result[sid] = {genes[j]: float(corrected[i, j]) for j in range(n_genes)}
        return result

    # ------------------------------------------------------------------
    # GSEA-style pathway scoring
    # ------------------------------------------------------------------

    def score_pathways(
        self,
        expression: dict[str, float],
        pathways: Sequence[PathwayInfo],
        *,
        normalize: bool = True,
    ) -> dict[str, float]:
        """Compute a GSEA-style enrichment score for each pathway.

        Uses a simple mean-rank gene-set enrichment: for each pathway,
        computes the mean z-score of its member genes present in the
        expression profile.

        Args:
            expression: Gene → expression value (ideally z-scored).
            pathways: List of PathwayInfo objects with gene lists.
            normalize: If True, z-score the expression first.
        """
        if normalize:
            expr = self.zscore_normalize(expression)
        else:
            expr = expression

        scores: dict[str, float] = {}
        for pw in pathways:
            present_vals = [expr[g] for g in pw.genes if g in expr]
            if not present_vals:
                scores[pw.pathway_id] = 0.0
                continue
            # Enrichment = mean z-score of pathway genes / sqrt(n)
            mean_z = sum(present_vals) / len(present_vals)
            scores[pw.pathway_id] = mean_z * math.sqrt(len(present_vals))
        return scores

    def score_geneset(
        self,
        expression: dict[str, float],
        geneset: set[str],
        *,
        normalize: bool = True,
    ) -> float:
        """Score a single gene set against the expression profile."""
        if normalize:
            expr = self.zscore_normalize(expression)
        else:
            expr = expression
        vals = [expr[g] for g in geneset if g in expr]
        if not vals:
            return 0.0
        return sum(vals) / len(vals) * math.sqrt(len(vals))

    # ------------------------------------------------------------------
    # Expression subtyping (PAM50-like correlation classifier)
    # ------------------------------------------------------------------

    def classify_subtype(
        self,
        expression: dict[str, float],
        centroids: Optional[dict[str, dict[str, float]]] = None,
    ) -> tuple[str, dict[str, float]]:
        """Classify a sample into an expression subtype using centroid correlation.

        Args:
            expression: Gene → z-scored value.
            centroids: Subtype → {gene → centroid value}. Defaults to PAM50-like.

        Returns:
            (best_subtype, {subtype: correlation_score})
        """
        centroids = centroids or _PAM50_CENTROIDS

        # Find shared genes
        all_centroid_genes: set[str] = set()
        for cvals in centroids.values():
            all_centroid_genes.update(cvals.keys())
        shared_genes = sorted(all_centroid_genes & set(expression.keys()))

        if len(shared_genes) < 3:
            return ("Unclassified", {st: 0.0 for st in centroids})

        sample_vec = np.array([expression.get(g, 0.0) for g in shared_genes])
        scores: dict[str, float] = {}
        for subtype, cvals in centroids.items():
            centroid_vec = np.array([cvals.get(g, 0.0) for g in shared_genes])
            scores[subtype] = _pearson_correlation(sample_vec, centroid_vec)

        best = max(scores, key=lambda k: scores[k])
        return (best, scores)

    # ------------------------------------------------------------------
    # NMF decomposition for expression program discovery
    # ------------------------------------------------------------------

    @staticmethod
    def discover_programs_nmf(
        expression_matrix: dict[str, dict[str, float]],
        n_programs: int = 10,
        max_iter: int = 200,
        tol: float = 1e-4,
    ) -> list[ExpressionProgram]:
        """Discover expression programs from a sample × gene matrix via NMF.

        Uses multiplicative-update NMF on the non-negative part of the data.

        Args:
            expression_matrix: sample_id → {gene → value}
            n_programs: Number of programs / components.
            max_iter: Maximum NMF iterations.
            tol: Convergence tolerance (relative change in Frobenius norm).

        Returns:
            List of ExpressionProgram with top genes and weights per program.
        """
        if not expression_matrix:
            return []

        all_genes: set[str] = set()
        for vals in expression_matrix.values():
            all_genes.update(vals.keys())
        genes = sorted(all_genes)
        sample_ids = sorted(expression_matrix.keys())
        gene_idx = {g: i for i, g in enumerate(genes)}

        n_samples = len(sample_ids)
        n_genes_total = len(genes)
        n_programs = min(n_programs, n_samples, n_genes_total)

        # Build matrix
        V = np.zeros((n_samples, n_genes_total))
        for i, sid in enumerate(sample_ids):
            for g, v in expression_matrix[sid].items():
                V[i, gene_idx[g]] = v

        # Shift to non-negative
        v_min = V.min()
        if v_min < 0:
            V = V - v_min

        # Random init
        rng = np.random.default_rng(42)
        W = rng.random((n_samples, n_programs)) + 1e-6
        H = rng.random((n_programs, n_genes_total)) + 1e-6

        # Multiplicative updates
        prev_err = float("inf")
        for it in range(max_iter):
            WH = W @ H
            WH[WH < 1e-12] = 1e-12

            # Update H
            H *= (W.T @ V) / (W.T @ WH + 1e-12)
            # Update W
            WH = W @ H
            WH[WH < 1e-12] = 1e-12
            W *= (V @ H.T) / (WH @ H.T + 1e-12)

            err = float(np.linalg.norm(V - W @ H, "fro"))
            if abs(prev_err - err) / (prev_err + 1e-12) < tol:
                logger.debug("NMF converged at iteration %d", it)
                break
            prev_err = err

        # Build ExpressionPrograms from H rows
        programs: list[ExpressionProgram] = []
        top_k = min(50, n_genes_total)
        for p in range(n_programs):
            row = H[p, :]
            top_indices = np.argsort(row)[::-1][:top_k]
            prog_genes = [genes[idx] for idx in top_indices]
            prog_weights = [float(row[idx]) for idx in top_indices]
            programs.append(ExpressionProgram(
                program_id=f"NMF_{p}",
                name=f"NMF_program_{p}",
                genes=prog_genes,
                weights=prog_weights,
                source="NMF",
                description=f"NMF component {p} ({n_programs} total, {n_samples} samples)",
            ))
        return programs

    # ------------------------------------------------------------------
    # SVD decomposition for expression programs
    # ------------------------------------------------------------------

    @staticmethod
    def discover_programs_svd(
        expression_matrix: dict[str, dict[str, float]],
        n_components: int = 10,
    ) -> list[ExpressionProgram]:
        """Discover expression programs via truncated SVD.

        Args:
            expression_matrix: sample_id → {gene → value}
            n_components: Number of components to keep.

        Returns:
            List of ExpressionProgram.
        """
        if not expression_matrix:
            return []

        all_genes: set[str] = set()
        for vals in expression_matrix.values():
            all_genes.update(vals.keys())
        genes = sorted(all_genes)
        sample_ids = sorted(expression_matrix.keys())
        gene_idx = {g: i for i, g in enumerate(genes)}

        n_samples = len(sample_ids)
        n_genes_total = len(genes)
        n_components = min(n_components, n_samples, n_genes_total)

        mat = np.zeros((n_samples, n_genes_total))
        for i, sid in enumerate(sample_ids):
            for g, v in expression_matrix[sid].items():
                mat[i, gene_idx[g]] = v

        # Center
        mat = mat - np.mean(mat, axis=0)

        # Full SVD then truncate
        U, S, Vt = np.linalg.svd(mat, full_matrices=False)

        programs: list[ExpressionProgram] = []
        top_k = min(50, n_genes_total)
        for c in range(n_components):
            loadings = Vt[c, :]
            top_indices = np.argsort(np.abs(loadings))[::-1][:top_k]
            prog_genes = [genes[idx] for idx in top_indices]
            prog_weights = [float(loadings[idx]) for idx in top_indices]
            var_explained = float(S[c] ** 2 / (np.sum(S ** 2) + 1e-12))
            programs.append(ExpressionProgram(
                program_id=f"SVD_{c}",
                name=f"SVD_component_{c}",
                genes=prog_genes,
                weights=prog_weights,
                source="SVD",
                description=f"SVD component {c}, var_explained={var_explained:.3f}",
            ))
        return programs

    # ------------------------------------------------------------------
    # Expression-to-vector (for downstream ML)
    # ------------------------------------------------------------------

    def expression_to_vector(
        self,
        expression: dict[str, float],
        gene_order: list[str],
        *,
        normalize: bool = True,
        fill_missing: float = 0.0,
    ) -> np.ndarray:
        """Convert expression dict to a fixed-length NumPy vector following gene_order.

        Args:
            expression: Gene → value.
            gene_order: Ordered list of genes defining vector positions.
            normalize: Z-score against reference first.
            fill_missing: Value for missing genes.
        """
        expr = self.zscore_normalize(expression) if normalize else expression
        vec = np.full(len(gene_order), fill_missing, dtype=np.float64)
        for i, gene in enumerate(gene_order):
            if gene in expr:
                vec[i] = expr[gene]
        return vec
