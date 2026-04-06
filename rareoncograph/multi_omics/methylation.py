"""
DNA methylation analysis for rare cancers.

Provides beta-value preprocessing, M-value conversion, differentially
methylated region (DMR) detection, CpG-island analysis, promoter-
methylation–based gene-silencing scoring, and CIMP classification.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import stats
from scipy.ndimage import uniform_filter1d
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from rareoncograph.exceptions import RareOncoGraphError

logger = logging.getLogger(__name__)


class MethylationError(RareOncoGraphError):
    """Error in methylation analysis."""


@dataclass
class DMR:
    """Differentially Methylated Region."""
    chromosome: str
    start: int
    end: int
    n_probes: int
    mean_diff: float
    p_value: float
    q_value: float
    direction: str          # "hyper" or "hypo"
    genes: list[str] = field(default_factory=list)


@dataclass
class CIMPResult:
    """CpG Island Methylator Phenotype classification result."""
    sample_labels: NDArray          # 0 = CIMP-neg, 1 = CIMP-low, 2 = CIMP-high
    cimp_scores: NDArray            # continuous score per sample
    marker_means: NDArray           # mean methylation of CIMP markers
    n_markers_used: int


class MethylationAnalyzer:
    """
    DNA methylation analysis tailored for rare-cancer characterisation.

    Beta values are expected in ``[0, 1]``; M-values are
    ``log2(beta / (1 - beta))``.

    Typical workflow:
    1. ``preprocess_beta`` – quality control, normalisation.
    2. ``detect_dmrs`` – find differentially methylated regions.
    3. ``gene_silencing_score`` – correlate with expression.
    4. ``classify_cimp`` – classify samples by methylation phenotype.
    5. ``integrate_with_expression`` – joint methylation-expression analysis.
    """

    def __init__(
        self,
        *,
        beta_min: float = 0.001,
        beta_max: float = 0.999,
        p_threshold: float = 0.05,
        min_probes_per_dmr: int = 3,
    ) -> None:
        self._beta_min = beta_min
        self._beta_max = beta_max
        self._p_thresh = p_threshold
        self._min_probes_dmr = min_probes_per_dmr

    # ------------------------------------------------------------------
    # Preprocessing
    # ------------------------------------------------------------------

    def preprocess_beta(
        self,
        beta_values: NDArray,
        *,
        quantile_normalize: bool = True,
    ) -> dict[str, NDArray]:
        """
        Preprocess beta-value matrix.

        Steps
        -----
        1. Clip to ``[beta_min, beta_max]`` to avoid infinite M-values.
        2. Remove probes with near-zero variance.
        3. Optional quantile normalisation across samples.
        4. Compute M-values.

        Parameters
        ----------
        beta_values : (n_samples, n_probes)
        quantile_normalize : apply quantile normalisation.

        Returns
        -------
        dict with keys ``"beta"``, ``"m_values"``, ``"kept_mask"``.
        """
        B = np.asarray(beta_values, dtype=np.float64)
        B = np.clip(B, self._beta_min, self._beta_max)

        # Remove low-variance probes
        probe_var = np.var(B, axis=0)
        keep = probe_var > 1e-6
        B = B[:, keep]

        if quantile_normalize:
            B = self._quantile_normalize(B)
            B = np.clip(B, self._beta_min, self._beta_max)

        M = np.log2(B / (1.0 - B))

        logger.info(
            "Methylation preprocess: %d probes kept of %d, %d samples",
            B.shape[1], len(keep), B.shape[0],
        )
        return {"beta": B, "m_values": M, "kept_mask": keep}

    @staticmethod
    def _quantile_normalize(data: NDArray) -> NDArray:
        """Quantile normalise columns (probes) across samples."""
        X = data.copy()
        n_samples, n_probes = X.shape
        sorted_indices = np.argsort(X, axis=0)
        sorted_vals = np.sort(X, axis=0)
        mean_vals = sorted_vals.mean(axis=1)

        normalised = np.empty_like(X)
        for j in range(n_probes):
            normalised[sorted_indices[:, j], j] = mean_vals
        return normalised

    # ------------------------------------------------------------------
    # DMR detection
    # ------------------------------------------------------------------

    def detect_dmrs(
        self,
        methylation: NDArray,
        groups: NDArray,
        *,
        probe_positions: list[tuple[str, int]] | None = None,
        window_size: int = 5,
    ) -> list[DMR]:
        """
        Detect differentially methylated regions between two groups.

        Parameters
        ----------
        methylation : (n_samples, n_probes) beta or M-values.
        groups : (n_samples,) binary group labels (0 / 1).
        probe_positions : optional list of ``(chrom, position)`` per probe,
            used to define spatial windows.  If *None*, probes are treated
            as consecutively ordered.
        window_size : number of consecutive probes per sliding window.

        Returns
        -------
        List of significant DMRs.
        """
        M = np.asarray(methylation, dtype=np.float64)
        g = np.asarray(groups).astype(int)
        mask0 = g == 0
        mask1 = g == 1

        if int(mask0.sum()) < 2 or int(mask1.sum()) < 2:
            raise MethylationError("Each group needs at least 2 samples for DMR detection.")

        n_probes = M.shape[1]

        # Per-probe test
        probe_pvals = np.ones(n_probes, dtype=np.float64)
        probe_diffs = np.zeros(n_probes, dtype=np.float64)
        for p in range(n_probes):
            t_stat, pv = stats.ttest_ind(M[mask0, p], M[mask1, p], equal_var=False)
            if not np.isnan(pv):
                probe_pvals[p] = pv
                probe_diffs[p] = float(np.mean(M[mask1, p]) - np.mean(M[mask0, p]))

        # Smooth p-values and diffs in windows
        smoothed_sig = uniform_filter1d(-np.log10(probe_pvals + 1e-300), size=window_size)
        smoothed_diff = uniform_filter1d(probe_diffs, size=window_size)

        # Identify contiguous DMR regions
        sig_threshold = -np.log10(self._p_thresh)
        is_sig = smoothed_sig > sig_threshold

        dmrs: list[DMR] = []
        region_start: int | None = None
        for i in range(n_probes):
            if is_sig[i]:
                if region_start is None:
                    region_start = i
            else:
                if region_start is not None and (i - region_start) >= self._min_probes_dmr:
                    dmrs.append(self._build_dmr(region_start, i - 1, probe_diffs, probe_pvals, probe_positions))
                region_start = None
        # Handle trailing region
        if region_start is not None and (n_probes - region_start) >= self._min_probes_dmr:
            dmrs.append(self._build_dmr(region_start, n_probes - 1, probe_diffs, probe_pvals, probe_positions))

        # FDR correction on DMR-level p-values
        if dmrs:
            pvals_arr = np.array([d.p_value for d in dmrs])
            qvals = self._fdr_correction(pvals_arr)
            filtered: list[DMR] = []
            for dmr, q in zip(dmrs, qvals):
                dmr.q_value = float(q)
                if q < self._p_thresh:
                    filtered.append(dmr)
            dmrs = filtered

        logger.info("Detected %d significant DMRs", len(dmrs))
        return dmrs

    def _build_dmr(
        self,
        start: int,
        end: int,
        probe_diffs: NDArray,
        probe_pvals: NDArray,
        positions: list[tuple[str, int]] | None,
    ) -> DMR:
        region_diff = float(np.mean(probe_diffs[start: end + 1]))
        region_p = float(stats.combine_pvalues(probe_pvals[start: end + 1], method="fisher")[1])
        chrom = positions[start][0] if positions else "unknown"
        pos_start = positions[start][1] if positions else start
        pos_end = positions[end][1] if positions else end
        return DMR(
            chromosome=chrom,
            start=pos_start,
            end=pos_end,
            n_probes=end - start + 1,
            mean_diff=region_diff,
            p_value=region_p,
            q_value=1.0,
            direction="hyper" if region_diff > 0 else "hypo",
        )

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

    # ------------------------------------------------------------------
    # Gene silencing score
    # ------------------------------------------------------------------

    def gene_silencing_score(
        self,
        methylation: dict[str, NDArray],
        expression: dict[str, NDArray],
    ) -> dict[str, float]:
        """
        Compute a silencing score per gene: the negative Spearman
        correlation between promoter methylation and expression.

        Returns ``{gene: silencing_score}`` (higher → stronger silencing).
        """
        common = sorted(set(methylation) & set(expression))
        scores: dict[str, float] = {}
        for gene in common:
            m = np.asarray(methylation[gene], dtype=np.float64)
            e = np.asarray(expression[gene], dtype=np.float64)
            if np.std(m) < 1e-10 or np.std(e) < 1e-10:
                scores[gene] = 0.0
                continue
            rho, _ = stats.spearmanr(m, e)
            scores[gene] = float(-rho) if np.isfinite(rho) else 0.0
        return scores

    # ------------------------------------------------------------------
    # CIMP classification
    # ------------------------------------------------------------------

    def classify_cimp(
        self,
        methylation: NDArray,
        *,
        n_markers: int = 100,
    ) -> CIMPResult:
        """
        Classify samples into CIMP-negative, CIMP-low, and CIMP-high
        using K-Means on the most variable CpG sites.

        Parameters
        ----------
        methylation : (n_samples, n_probes)
        n_markers : number of most-variable probes used as CIMP markers.

        Returns CIMPResult.
        """
        B = np.asarray(methylation, dtype=np.float64)
        B = np.clip(B, self._beta_min, self._beta_max)
        n_probes = B.shape[1]
        n_markers = min(n_markers, n_probes)

        var = np.var(B, axis=0)
        top_idx = np.argsort(var)[::-1][:n_markers]
        marker_data = B[:, top_idx]

        marker_means = marker_data.mean(axis=1)

        km = KMeans(n_clusters=3, n_init=10, random_state=42)
        labels = km.fit_predict(marker_data)

        # Order clusters by mean methylation → 0=neg, 1=low, 2=high
        cluster_means = [marker_means[labels == c].mean() for c in range(3)]
        rank = np.argsort(cluster_means)
        label_map = {int(rank[i]): i for i in range(3)}  # old → new
        ordered_labels = np.array([label_map[int(l)] for l in labels])

        logger.info(
            "CIMP classification: neg=%d, low=%d, high=%d",
            int((ordered_labels == 0).sum()),
            int((ordered_labels == 1).sum()),
            int((ordered_labels == 2).sum()),
        )
        return CIMPResult(
            sample_labels=ordered_labels,
            cimp_scores=marker_means,
            marker_means=np.array(cluster_means)[rank],
            n_markers_used=n_markers,
        )

    # ------------------------------------------------------------------
    # Integration with expression
    # ------------------------------------------------------------------

    def integrate_with_expression(
        self,
        methylation: NDArray,
        expression: NDArray,
    ) -> dict[str, Any]:
        """
        Joint analysis of methylation and expression matrices.

        Computes per-probe methylation–expression correlation, identifies
        probes with inverse correlation (silenced genes), and returns
        a summary.

        Parameters
        ----------
        methylation : (n_samples, n_probes)
        expression : (n_samples, n_genes)

        Returns dict with ``correlations``, ``silenced_features``,
        ``activated_features``.
        """
        M = np.asarray(methylation, dtype=np.float64)
        E = np.asarray(expression, dtype=np.float64)
        if M.shape[0] != E.shape[0]:
            raise MethylationError("Sample count mismatch between methylation and expression.")

        n_probes = M.shape[1]
        n_genes = E.shape[1]
        n_tests = min(n_probes, n_genes)

        correlations = np.zeros(n_tests, dtype=np.float64)
        p_values = np.zeros(n_tests, dtype=np.float64)
        for i in range(n_tests):
            m_col = M[:, i % n_probes]
            e_col = E[:, i % n_genes]
            if np.std(m_col) < 1e-10 or np.std(e_col) < 1e-10:
                continue
            rho, pv = stats.spearmanr(m_col, e_col)
            correlations[i] = rho if np.isfinite(rho) else 0.0
            p_values[i] = pv if np.isfinite(pv) else 1.0

        silenced = np.where((correlations < -0.3) & (p_values < self._p_thresh))[0].tolist()
        activated = np.where((correlations > 0.3) & (p_values < self._p_thresh))[0].tolist()

        logger.info(
            "Methylation-expression integration: %d silenced, %d activated features",
            len(silenced), len(activated),
        )
        return {
            "correlations": correlations,
            "p_values": p_values,
            "silenced_features": silenced,
            "activated_features": activated,
        }
