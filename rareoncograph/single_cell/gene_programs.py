"""
GeneProgramDiscovery — discover expression programs from scRNA-seq.

Implements cNMF-style consensus non-negative matrix factorisation to identify
gene expression programs, score them per cell, and find shared programs across
cancer types for transfer learning.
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
class GeneProgram:
    """A discovered gene expression program."""
    program_id: str
    name: str = ""
    top_genes: list[str] = field(default_factory=list)
    gene_weights: list[float] = field(default_factory=list)
    n_genes: int = 0
    usage_mean: float = 0.0
    usage_std: float = 0.0
    description: str = ""
    associated_cell_types: list[str] = field(default_factory=list)
    pathway_enrichment: dict[str, float] = field(default_factory=dict)


@dataclass
class ProgramScores:
    """Per-cell program scores matrix."""
    scores: np.ndarray  # (n_cells, n_programs)
    program_ids: list[str]
    barcodes: list[str] = field(default_factory=list)


@dataclass
class DiscoveryResult:
    """Result of gene program discovery."""
    programs: list[GeneProgram] = field(default_factory=list)
    W: np.ndarray = field(default_factory=lambda: np.array([]))  # (n_cells, k)
    H: np.ndarray = field(default_factory=lambda: np.array([]))  # (k, n_genes)
    gene_names: list[str] = field(default_factory=list)
    reconstruction_error: float = 0.0
    stability_scores: list[float] = field(default_factory=list)
    n_programs: int = 0


# ---------------------------------------------------------------------------
# Consensus NMF engine
# ---------------------------------------------------------------------------

class _ConsensusNMF:
    """Consensus NMF implementing the cNMF approach.

    Runs NMF multiple times with different random seeds, then clusters
    the resulting components to find robust programs.
    """

    def __init__(
        self,
        k: int = 15,
        n_runs: int = 30,
        max_iter: int = 500,
        random_state: int = 42,
    ) -> None:
        self._k = k
        self._n_runs = n_runs
        self._max_iter = max_iter
        self._rng = np.random.default_rng(random_state)

    def fit(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[float]]:
        """Run consensus NMF.

        Returns (W_consensus, H_consensus, stability_scores).
        """
        from sklearn.decomposition import NMF
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score as sil_score

        n_cells, n_genes = X.shape
        all_H = []

        for run in range(self._n_runs):
            seed = int(self._rng.integers(0, 1_000_000))
            model = NMF(
                n_components=self._k,
                init="random",
                max_iter=self._max_iter,
                random_state=seed,
            )
            W = model.fit_transform(X)
            H = model.components_  # (k, n_genes)
            # Normalise each component to unit L2 norm
            norms = np.linalg.norm(H, axis=1, keepdims=True)
            norms[norms < 1e-9] = 1.0
            H_normed = H / norms
            all_H.append(H_normed)

        # Stack all components: (n_runs * k, n_genes)
        stacked = np.vstack(all_H)

        # Cluster to find consensus components
        km = KMeans(n_clusters=self._k, n_init=20, random_state=42)
        labels = km.fit_predict(stacked)

        # Stability: silhouette of each cluster
        stability: list[float] = []
        try:
            sil_vals = sil_score(stacked, labels, metric="cosine")
        except ValueError:
            sil_vals = 0.0

        H_consensus = km.cluster_centers_  # (k, n_genes)

        # Compute W_consensus via NNLS
        from scipy.optimize import nnls
        W_consensus = np.zeros((n_cells, self._k), dtype=np.float64)
        for i in range(n_cells):
            w, _ = nnls(H_consensus.T, X[i])
            W_consensus[i] = w

        # Per-program stability
        for c in range(self._k):
            cluster_mask = labels == c
            n_members = cluster_mask.sum()
            if n_members > 1:
                members = stacked[cluster_mask]
                pairwise = members @ members.T
                # Mean off-diagonal cosine sim
                np.fill_diagonal(pairwise, 0)
                mean_sim = pairwise.sum() / (n_members * (n_members - 1))
                stability.append(float(mean_sim))
            else:
                stability.append(0.0)

        return W_consensus, H_consensus, stability


# ---------------------------------------------------------------------------
# GeneProgramDiscovery
# ---------------------------------------------------------------------------

class GeneProgramDiscovery:
    """Discover gene expression programs from scRNA-seq data."""

    def __init__(
        self,
        *,
        n_programs: int = 15,
        n_top_genes: int = 50,
        n_runs: int = 30,
        max_iter: int = 500,
        random_state: int = 42,
    ) -> None:
        self._k = n_programs
        self._n_top = n_top_genes
        self._n_runs = n_runs
        self._max_iter = max_iter
        self._seed = random_state

    # -- main discovery ------------------------------------------------------

    def discover(
        self,
        adata: Any,
        layer: str | None = None,
    ) -> DiscoveryResult:
        """Discover gene programs from an AnnData object."""
        X = self._get_matrix(adata, layer)
        gene_names = list(adata.var_names)

        engine = _ConsensusNMF(
            k=self._k, n_runs=self._n_runs,
            max_iter=self._max_iter, random_state=self._seed,
        )
        W, H, stability = engine.fit(X)

        # Build programs
        programs: list[GeneProgram] = []
        for c in range(H.shape[0]):
            weights = H[c]
            top_idx = np.argsort(weights)[::-1][: self._n_top]
            top_genes = [gene_names[i] for i in top_idx]
            top_weights = [float(weights[i]) for i in top_idx]

            usage = W[:, c]
            program = GeneProgram(
                program_id=f"program_{c}",
                name=f"GEP-{c}",
                top_genes=top_genes,
                gene_weights=top_weights,
                n_genes=int((weights > 0.01).sum()),
                usage_mean=float(usage.mean()),
                usage_std=float(usage.std()),
            )
            programs.append(program)

        # Annotate with cell types if available
        if "cell_type" in adata.obs.columns:
            self._annotate_programs(programs, W, adata.obs["cell_type"].values)

        # Store in adata
        adata.obsm["X_gene_programs"] = W
        for i, p in enumerate(programs):
            adata.obs[f"program_{i}_score"] = W[:, i]

        recon = W @ H
        recon_error = float(np.mean((X - recon) ** 2))

        logger.info(
            "Discovered %d programs, recon error=%.4f", len(programs), recon_error,
        )

        return DiscoveryResult(
            programs=programs,
            W=W, H=H,
            gene_names=gene_names,
            reconstruction_error=recon_error,
            stability_scores=stability,
            n_programs=len(programs),
        )

    # -- scoring new data ----------------------------------------------------

    def score_cells(
        self,
        adata: Any,
        programs: list[GeneProgram],
        gene_names: list[str],
    ) -> ProgramScores:
        """Score cells in a new dataset against discovered programs."""
        X = self._get_matrix(adata)
        query_genes = list(adata.var_names)
        common = sorted(set(query_genes) & set(gene_names))
        if len(common) < 20:
            logger.warning("Only %d common genes for scoring", len(common))

        q_idx = [query_genes.index(g) for g in common]
        r_idx = [gene_names.index(g) for g in common]

        X_aligned = X[:, q_idx]
        n_cells = X_aligned.shape[0]
        n_prog = len(programs)

        scores = np.zeros((n_cells, n_prog), dtype=np.float32)
        for j, prog in enumerate(programs):
            prog_gene_set = set(prog.top_genes)
            mask = np.array([g in prog_gene_set for g in common])
            if mask.sum() == 0:
                continue
            prog_weights = np.zeros(mask.sum())
            prog_genes_common = [g for g in common if g in prog_gene_set]
            for k, g in enumerate(prog_genes_common):
                if g in prog.top_genes:
                    idx = prog.top_genes.index(g)
                    prog_weights[k] = prog.gene_weights[idx]
            prog_weights /= (prog_weights.sum() + 1e-9)
            expr = X_aligned[:, mask]
            scores[:, j] = expr @ prog_weights

        return ProgramScores(
            scores=scores,
            program_ids=[p.program_id for p in programs],
            barcodes=list(adata.obs_names),
        )

    # -- cross-cancer comparison ---------------------------------------------

    def find_shared_programs(
        self,
        results: list[DiscoveryResult],
        labels: list[str],
        similarity_threshold: float = 0.5,
    ) -> list[dict[str, Any]]:
        """Find shared programs across multiple cancer types."""
        shared: list[dict[str, Any]] = []
        n = len(results)

        for i in range(n):
            for j in range(i + 1, n):
                H_i = results[i].H
                H_j = results[j].H

                # Align gene sets
                genes_i = results[i].gene_names
                genes_j = results[j].gene_names
                common = sorted(set(genes_i) & set(genes_j))
                if len(common) < 50:
                    continue

                idx_i = [genes_i.index(g) for g in common]
                idx_j = [genes_j.index(g) for g in common]

                H_i_aligned = H_i[:, idx_i]
                H_j_aligned = H_j[:, idx_j]

                # Cosine similarity between programs
                for pi in range(H_i_aligned.shape[0]):
                    for pj in range(H_j_aligned.shape[0]):
                        v1 = H_i_aligned[pi]
                        v2 = H_j_aligned[pj]
                        norm = np.linalg.norm(v1) * np.linalg.norm(v2)
                        if norm < 1e-9:
                            continue
                        sim = float(np.dot(v1, v2) / norm)
                        if sim >= similarity_threshold:
                            shared.append({
                                "cancer_a": labels[i],
                                "cancer_b": labels[j],
                                "program_a": f"program_{pi}",
                                "program_b": f"program_{pj}",
                                "similarity": sim,
                                "n_shared_genes": len(common),
                            })

        shared.sort(key=lambda x: x["similarity"], reverse=True)
        logger.info("Found %d shared programs across %d cancer types", len(shared), n)
        return shared

    # -- annotation helpers --------------------------------------------------

    @staticmethod
    def _annotate_programs(
        programs: list[GeneProgram],
        W: np.ndarray,
        cell_types: np.ndarray,
    ) -> None:
        """Associate programs with cell types based on usage patterns."""
        from collections import Counter
        unique_cts = sorted(set(cell_types))
        for i, prog in enumerate(programs):
            usage = W[:, i]
            # Top quartile cells
            threshold = np.percentile(usage, 75)
            high_mask = usage >= threshold
            if high_mask.sum() == 0:
                continue
            ct_counts = Counter(cell_types[high_mask])
            top_cts = ct_counts.most_common(3)
            prog.associated_cell_types = [ct for ct, _ in top_cts]

    # -- utility -------------------------------------------------------------

    @staticmethod
    def _get_matrix(adata: Any, layer: str | None = None) -> np.ndarray:
        X = adata.layers[layer] if layer else adata.X
        if sparse.issparse(X):
            X = np.asarray(X.todense())
        X = np.asarray(X, dtype=np.float64)
        X = np.maximum(X, 0)
        return X
