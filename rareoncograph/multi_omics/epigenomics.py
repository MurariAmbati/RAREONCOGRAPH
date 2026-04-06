"""
Epigenomics integration module.

Integrates histone modification data, chromatin accessibility (ATAC-seq),
and regulatory element analysis with gene-expression data.  Provides
chromatin-state annotation, enhancer–gene linkage, super-enhancer
detection, and regulatory-element alteration scoring.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import stats
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from rareoncograph.exceptions import RareOncoGraphError

logger = logging.getLogger(__name__)


class EpigenomicsError(RareOncoGraphError):
    """Error in epigenomics integration."""


# ------------------------------------------------------------------
# Chromatin state constants
# ------------------------------------------------------------------

CHROMATIN_STATES = [
    "active_promoter",
    "weak_promoter",
    "poised_promoter",
    "strong_enhancer",
    "weak_enhancer",
    "insulator",
    "transcribed",
    "repressed",
    "heterochromatin",
    "quiescent",
]

# Histone mark patterns that define chromatin states (simplified ChromHMM-like)
# Each row: [H3K4me3, H3K4me1, H3K27ac, H3K27me3, H3K36me3, H3K9me3]
STATE_SIGNATURES = np.array(
    [
        [1.0, 0.2, 1.0, 0.0, 0.2, 0.0],   # active_promoter
        [0.6, 0.3, 0.3, 0.0, 0.1, 0.0],   # weak_promoter
        [0.7, 0.2, 0.0, 0.8, 0.0, 0.0],   # poised_promoter
        [0.1, 0.8, 1.0, 0.0, 0.1, 0.0],   # strong_enhancer
        [0.1, 0.6, 0.3, 0.0, 0.1, 0.0],   # weak_enhancer
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],   # insulator (CTCF – not histone)
        [0.0, 0.1, 0.1, 0.0, 0.9, 0.0],   # transcribed
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.3],   # repressed
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],   # heterochromatin
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],   # quiescent
    ],
    dtype=np.float64,
)


@dataclass
class EnhancerGeneLink:
    """Link between an ATAC-seq peak (putative enhancer) and a gene."""
    peak_index: int
    gene_index: int
    correlation: float
    distance: int = 0      # genomic distance in bp, if known
    is_super_enhancer: bool = False


@dataclass
class SuperEnhancer:
    """A super-enhancer region."""
    start_index: int
    end_index: int
    constituent_peaks: list[int] = field(default_factory=list)
    total_signal: float = 0.0
    rank: int = 0


@dataclass
class RegulatoryAlteration:
    """Somatic mutation overlapping a regulatory element."""
    mutation_index: int
    element_type: str       # chromatin state label
    element_index: int
    disruption_score: float


class EpigenomicsIntegrator:
    """
    Integrate epigenomic data layers with expression data.

    Supports histone ChIP-seq, ATAC-seq, and regulatory element analysis
    for rare-cancer characterization.

    Expected histone marks (columns): H3K4me3, H3K4me1, H3K27ac,
    H3K27me3, H3K36me3, H3K9me3.
    """

    def __init__(self, *, p_threshold: float = 0.05) -> None:
        self._p_thresh = p_threshold

    # ------------------------------------------------------------------
    # Chromatin state annotation
    # ------------------------------------------------------------------

    def annotate_chromatin_states(
        self,
        histone_marks: NDArray,
    ) -> dict[str, Any]:
        """
        Assign each genomic region to a chromatin state based on its
        histone-mark signal profile.

        Uses cosine similarity to the canonical state signatures
        (simplified ChromHMM approach).

        Parameters
        ----------
        histone_marks : (n_regions, n_marks)  where n_marks ≤ 6.

        Returns dict with ``"labels"`` (n_regions,), ``"probabilities"``
        (n_regions, n_states), and ``"state_names"``.
        """
        H = np.asarray(histone_marks, dtype=np.float64)
        if H.ndim == 1:
            H = H.reshape(1, -1)

        n_regions, n_marks = H.shape
        sigs = STATE_SIGNATURES[:, :n_marks]

        # Cosine similarity
        H_norm = H / (np.linalg.norm(H, axis=1, keepdims=True) + 1e-12)
        S_norm = sigs / (np.linalg.norm(sigs, axis=1, keepdims=True) + 1e-12)
        similarity = H_norm @ S_norm.T  # (n_regions, n_states)

        # Softmax to get probabilities
        exp_sim = np.exp(similarity - similarity.max(axis=1, keepdims=True))
        probs = exp_sim / exp_sim.sum(axis=1, keepdims=True)

        labels = np.array([CHROMATIN_STATES[i] for i in np.argmax(probs, axis=1)])

        state_counts = {s: int((labels == s).sum()) for s in CHROMATIN_STATES}
        logger.info("Chromatin states annotated: %s", state_counts)
        return {
            "labels": labels,
            "probabilities": probs,
            "state_names": CHROMATIN_STATES,
        }

    # ------------------------------------------------------------------
    # Enhancer–gene linkage
    # ------------------------------------------------------------------

    def link_enhancers_to_genes(
        self,
        atac_peaks: NDArray,
        gene_expression: NDArray,
        *,
        max_distance: int | None = None,
        distance_matrix: NDArray | None = None,
    ) -> list[EnhancerGeneLink]:
        """
        Link ATAC-seq peaks (potential enhancers) to genes via
        correlation of peak accessibility with gene expression across
        samples.  Optionally filter by genomic distance.

        Parameters
        ----------
        atac_peaks : (n_samples, n_peaks)
        gene_expression : (n_samples, n_genes)
        max_distance : if provided, only consider peak–gene pairs within
            this distance (requires ``distance_matrix``).
        distance_matrix : (n_peaks, n_genes) genomic distance.

        Returns list of significant EnhancerGeneLinks.
        """
        A = np.asarray(atac_peaks, dtype=np.float64)
        E = np.asarray(gene_expression, dtype=np.float64)
        if A.shape[0] != E.shape[0]:
            raise EpigenomicsError("Sample count mismatch.")

        n_peaks = A.shape[1]
        n_genes = E.shape[1]

        links: list[EnhancerGeneLink] = []
        pvals: list[float] = []
        candidates: list[tuple[int, int, float, float, int]] = []

        for p in range(n_peaks):
            if np.std(A[:, p]) < 1e-10:
                continue
            for g in range(n_genes):
                # Distance filter
                dist = 0
                if distance_matrix is not None:
                    dist = int(distance_matrix[p, g])
                    if max_distance is not None and dist > max_distance:
                        continue

                if np.std(E[:, g]) < 1e-10:
                    continue

                rho, pv = stats.pearsonr(A[:, p], E[:, g])
                if np.isnan(pv) or rho < 0:
                    continue  # enhancers → positive corr expected

                pvals.append(pv)
                candidates.append((p, g, float(rho), pv, dist))

        if not pvals:
            return []

        # FDR
        q_arr = self._fdr_correction(np.array(pvals))
        for (pi, gi, rho, _, dist), q in zip(candidates, q_arr):
            if q < self._p_thresh and rho > 0.3:
                links.append(
                    EnhancerGeneLink(
                        peak_index=pi,
                        gene_index=gi,
                        correlation=rho,
                        distance=dist,
                    )
                )

        logger.info("Enhancer–gene links: %d significant", len(links))
        return links

    # ------------------------------------------------------------------
    # Super-enhancer detection
    # ------------------------------------------------------------------

    def detect_super_enhancers(
        self,
        h3k27ac_signal: NDArray,
        *,
        percentile_cutoff: float = 90.0,
    ) -> list[SuperEnhancer]:
        """
        Detect super-enhancers using the ROSE algorithm concept.

        Regions are ranked by H3K27ac signal; those above an inflection
        point (or the supplied percentile) are called super-enhancers.

        Parameters
        ----------
        h3k27ac_signal : (n_regions,) – H3K27ac ChIP-seq signal per region.
        percentile_cutoff : percentile threshold for super-enhancer calling.

        Returns list of SuperEnhancer.
        """
        sig = np.asarray(h3k27ac_signal, dtype=np.float64).ravel()
        n = len(sig)

        ranked_idx = np.argsort(sig)
        ranked_vals = sig[ranked_idx]

        # Hockey-stick plot: find inflection point
        x_norm = np.linspace(0, 1, n)
        y_norm = (ranked_vals - ranked_vals.min()) / (ranked_vals.max() - ranked_vals.min() + 1e-12)

        # Second derivative to find elbow
        dy = np.gradient(y_norm, x_norm)
        d2y = np.gradient(dy, x_norm)
        inflection_candidates = np.where(d2y > np.percentile(d2y, percentile_cutoff))[0]

        if len(inflection_candidates) > 0:
            cutoff_rank = inflection_candidates[0]
        else:
            cutoff_rank = int(n * percentile_cutoff / 100.0)

        se_indices = ranked_idx[cutoff_rank:]

        # Group consecutive SE regions
        se_sorted = np.sort(se_indices)
        ses: list[SuperEnhancer] = []
        if len(se_sorted) == 0:
            return ses

        current_start = int(se_sorted[0])
        current_peaks = [current_start]
        for i in range(1, len(se_sorted)):
            if se_sorted[i] - se_sorted[i - 1] <= 2:  # merge close peaks
                current_peaks.append(int(se_sorted[i]))
            else:
                total_sig = float(sig[current_peaks].sum())
                ses.append(
                    SuperEnhancer(
                        start_index=current_start,
                        end_index=current_peaks[-1],
                        constituent_peaks=current_peaks,
                        total_signal=total_sig,
                    )
                )
                current_start = int(se_sorted[i])
                current_peaks = [current_start]

        # Last group
        total_sig = float(sig[current_peaks].sum())
        ses.append(
            SuperEnhancer(
                start_index=current_start,
                end_index=current_peaks[-1],
                constituent_peaks=current_peaks,
                total_signal=total_sig,
            )
        )

        # Rank by total signal
        ses.sort(key=lambda s: s.total_signal, reverse=True)
        for rank, se in enumerate(ses):
            se.rank = rank + 1

        logger.info("Super-enhancers: %d detected from %d regions", len(ses), n)
        return ses

    # ------------------------------------------------------------------
    # Regulatory element alteration by mutations
    # ------------------------------------------------------------------

    def regulatory_element_alteration(
        self,
        mutations: NDArray,
        chromatin_state: dict[str, Any],
    ) -> list[RegulatoryAlteration]:
        """
        Score mutations that overlap regulatory elements.

        Parameters
        ----------
        mutations : (n_mutations, 2) – columns [region_index, allele_freq].
        chromatin_state : output of ``annotate_chromatin_states``.

        Returns list of RegulatoryAlteration.
        """
        muts = np.asarray(mutations, dtype=np.float64)
        if muts.ndim == 1:
            muts = muts.reshape(-1, 2)

        labels = chromatin_state.get("labels", np.array([]))
        probs = chromatin_state.get("probabilities", np.array([]))

        # Disruption weights by state importance
        state_weights = {
            "active_promoter": 1.0,
            "strong_enhancer": 0.9,
            "poised_promoter": 0.7,
            "weak_enhancer": 0.5,
            "weak_promoter": 0.5,
            "insulator": 0.6,
            "transcribed": 0.3,
            "repressed": 0.2,
            "heterochromatin": 0.1,
            "quiescent": 0.05,
        }

        alterations: list[RegulatoryAlteration] = []
        for mi in range(muts.shape[0]):
            region_idx = int(muts[mi, 0])
            allele_freq = float(muts[mi, 1])

            if region_idx < 0 or region_idx >= len(labels):
                continue

            state = str(labels[region_idx])
            weight = state_weights.get(state, 0.1)
            prob_conf = float(probs[region_idx].max()) if probs.size > 0 else 1.0
            disruption = weight * allele_freq * prob_conf

            alterations.append(
                RegulatoryAlteration(
                    mutation_index=mi,
                    element_type=state,
                    element_index=region_idx,
                    disruption_score=disruption,
                )
            )

        alterations.sort(key=lambda a: a.disruption_score, reverse=True)
        logger.info("Regulatory alterations: %d scored", len(alterations))
        return alterations

    # ------------------------------------------------------------------
    # Integration with expression
    # ------------------------------------------------------------------

    def integrate_with_expression(
        self,
        epigenomic_state: dict[str, Any],
        expression: NDArray,
    ) -> dict[str, Any]:
        """
        Integrate chromatin-state annotations with expression data.

        Groups genes by their chromatin state and computes expression
        statistics per state.

        Parameters
        ----------
        epigenomic_state : output from ``annotate_chromatin_states``.
        expression : (n_samples, n_genes) – columns correspond to region
            indices.

        Returns dict with per-state expression summaries and states that
        are significantly linked to high or low expression.
        """
        E = np.asarray(expression, dtype=np.float64)
        labels = epigenomic_state.get("labels", np.array([]))
        n_genes_avail = min(E.shape[1], len(labels))

        state_expr: dict[str, list[float]] = {s: [] for s in CHROMATIN_STATES}
        for g in range(n_genes_avail):
            state = str(labels[g])
            mean_expr = float(np.mean(E[:, g]))
            if state in state_expr:
                state_expr[state].append(mean_expr)

        state_summary: dict[str, dict[str, float]] = {}
        for state, vals in state_expr.items():
            if not vals:
                state_summary[state] = {"mean": 0.0, "std": 0.0, "n": 0}
                continue
            arr = np.array(vals)
            state_summary[state] = {
                "mean": float(arr.mean()),
                "std": float(arr.std()),
                "n": len(vals),
            }

        # Test which states have significantly different expression
        all_means = [float(np.mean(E[:, g])) for g in range(n_genes_avail)]
        global_mean = np.mean(all_means)
        significant_states: dict[str, str] = {}
        for state, vals in state_expr.items():
            if len(vals) < 5:
                continue
            t_stat, pv = stats.ttest_1samp(vals, global_mean)
            if not np.isnan(pv) and pv < self._p_thresh:
                direction = "high" if t_stat > 0 else "low"
                significant_states[state] = direction

        logger.info(
            "Epigenomics-expression integration: %d significant states", len(significant_states)
        )
        return {
            "state_summary": state_summary,
            "significant_states": significant_states,
            "n_genes_analysed": n_genes_avail,
        }

    # ------------------------------------------------------------------
    # FDR helper
    # ------------------------------------------------------------------

    @staticmethod
    def _fdr_correction(p_values: NDArray) -> NDArray:
        p = np.asarray(p_values, dtype=np.float64)
        n = len(p)
        if n == 0:
            return p
        order = np.argsort(p)
        ranked = np.empty_like(p)
        ranked[order] = np.arange(1, n + 1)
        adjusted = p * n / ranked
        adj_sorted = adjusted[np.argsort(ranked)[::-1]]
        for i in range(1, len(adj_sorted)):
            adj_sorted[i] = min(adj_sorted[i], adj_sorted[i - 1])
        result = np.empty_like(p)
        result[np.argsort(ranked)[::-1]] = adj_sorted
        return np.clip(result, 0.0, 1.0)
