"""
Pathway-level activity scoring from multi-omics data.

Implements PARADIGM-like integrative scoring, GSVA, ssGSEA, and
composite multi-omics pathway activity features suitable for
downstream machine-learning models.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import stats
from sklearn.preprocessing import StandardScaler

from rareoncograph.exceptions import RareOncoGraphError

logger = logging.getLogger(__name__)


class PathwayActivityError(RareOncoGraphError):
    """Error in pathway activity scoring."""


@dataclass
class PathwayScore:
    """Activity score for a single pathway in a single sample."""
    pathway_id: str
    sample_index: int
    score: float
    contributing_genes: list[str] = field(default_factory=list)
    alteration_count: int = 0


class PathwayActivityScorer:
    """
    Compute pathway-level activity scores from multi-omics data.

    Supports:
    * **PARADIGM-like** integrative scoring combining mutations, expression,
      and copy-number data per pathway.
    * **GSVA** – Gene Set Variation Analysis (Hänzelmann et al., 2013).
    * **ssGSEA** – single-sample Gene Set Enrichment Analysis.
    * Composite multi-omics pathway scores.
    * Pathway ranking by alteration burden.
    """

    def __init__(self, *, random_state: int = 42) -> None:
        self._rng = np.random.RandomState(random_state)

    # ------------------------------------------------------------------
    # PARADIGM-like scoring
    # ------------------------------------------------------------------

    def paradigm_score(
        self,
        mutations: dict[str, NDArray],
        expression: dict[str, NDArray],
        cnv: dict[str, NDArray],
        pathway: dict[str, Any],
    ) -> NDArray:
        """
        PARADIGM-inspired integrative pathway score.

        For each sample, each gene in the pathway receives a gene-level
        integrated score combining mutation status, expression z-score,
        and copy-number signal.  Per-gene scores are aggregated via a
        weighted mean incorporating the gene's centrality in the pathway
        (uniform if not provided).

        Parameters
        ----------
        mutations : ``{gene: bool_array(n_samples)}``
        expression : ``{gene: float_array(n_samples)}``
        cnv : ``{gene: float_array(n_samples)}``
        pathway : dict with keys ``"genes"`` (list[str]) and optional
            ``"weights"`` (dict[str, float]).

        Returns
        -------
        scores : array (n_samples,)
        """
        genes: list[str] = pathway.get("genes", [])
        weights_map: dict[str, float] = pathway.get("weights", {})
        if not genes:
            raise PathwayActivityError("Pathway has no genes.")

        # Determine n_samples from first available array
        n_samples: int | None = None
        for g in genes:
            for src in (mutations, expression, cnv):
                if g in src:
                    n_samples = len(src[g])
                    break
            if n_samples is not None:
                break
        if n_samples is None:
            raise PathwayActivityError("No gene data overlaps the pathway.")

        gene_scores = np.zeros((n_samples, len(genes)), dtype=np.float64)
        gene_weights = np.zeros(len(genes), dtype=np.float64)

        for gi, gene in enumerate(genes):
            w = weights_map.get(gene, 1.0)
            gene_weights[gi] = w

            score = np.zeros(n_samples, dtype=np.float64)
            n_layers = 0

            # Mutation component: +1 for mutated samples
            if gene in mutations:
                mut = np.asarray(mutations[gene], dtype=bool)
                score += mut.astype(np.float64) * 1.0
                n_layers += 1

            # Expression z-score component
            if gene in expression:
                expr = np.asarray(expression[gene], dtype=np.float64)
                std = np.std(expr)
                if std > 1e-10:
                    score += (expr - np.mean(expr)) / std
                n_layers += 1

            # CNV component (log2 ratio or segment mean)
            if gene in cnv:
                cn = np.asarray(cnv[gene], dtype=np.float64)
                score += cn
                n_layers += 1

            if n_layers > 0:
                score /= n_layers

            gene_scores[:, gi] = score

        # Weighted aggregation across genes
        total_w = gene_weights.sum()
        if total_w < 1e-12:
            total_w = 1.0
        pathway_scores = (gene_scores * gene_weights[None, :]).sum(axis=1) / total_w
        return pathway_scores

    # ------------------------------------------------------------------
    # GSVA
    # ------------------------------------------------------------------

    def gsva_score(
        self,
        expression: NDArray,
        gene_sets: dict[str, list[int]],
    ) -> dict[str, NDArray]:
        """
        Gene Set Variation Analysis (GSVA).

        Ranks genes per sample, converts ranks to a Gaussian-like kernel
        CDF, then computes a Kolmogorov-Smirnov–like statistic comparing
        genes inside vs outside the set.

        Parameters
        ----------
        expression : array (n_samples, n_genes) – expression matrix.
        gene_sets : ``{set_name: [gene_indices]}`` – column indices.

        Returns
        -------
        scores : ``{set_name: array(n_samples)}``
        """
        X = np.asarray(expression, dtype=np.float64)
        n_samples, n_genes = X.shape

        # Rank genes per sample (1-based)
        ranks = np.zeros_like(X)
        for s in range(n_samples):
            order = np.argsort(X[s, :])
            ranks[s, order] = np.arange(1, n_genes + 1)

        # Gaussian kernel CDF transformation
        mu = (n_genes + 1) / 2.0
        sigma = np.sqrt((n_genes ** 2 - 1) / 12.0)
        z = (ranks - mu) / sigma
        cdf = stats.norm.cdf(z)

        results: dict[str, NDArray] = {}
        for name, indices in gene_sets.items():
            idx_set = set(indices)
            in_mask = np.array([i in idx_set for i in range(n_genes)])
            out_mask = ~in_mask
            n_in = int(in_mask.sum())
            n_out = int(out_mask.sum())
            if n_in == 0 or n_out == 0:
                results[name] = np.zeros(n_samples, dtype=np.float64)
                continue

            scores = np.zeros(n_samples, dtype=np.float64)
            for s in range(n_samples):
                cdf_row = cdf[s, :]
                sorted_idx = np.argsort(cdf_row)[::-1]

                # Walking statistic
                running_sum = 0.0
                max_dev = 0.0
                min_dev = 0.0
                for rank_pos, gene_idx in enumerate(sorted_idx):
                    if in_mask[gene_idx]:
                        running_sum += 1.0 / n_in
                    else:
                        running_sum -= 1.0 / n_out
                    if running_sum > max_dev:
                        max_dev = running_sum
                    if running_sum < min_dev:
                        min_dev = running_sum

                scores[s] = max_dev + min_dev  # difference of peaks
            results[name] = scores

        logger.info("GSVA: scored %d gene sets across %d samples", len(gene_sets), n_samples)
        return results

    # ------------------------------------------------------------------
    # ssGSEA
    # ------------------------------------------------------------------

    def ssgsea_score(
        self,
        expression: NDArray,
        gene_sets: dict[str, list[int]],
        *,
        alpha_weight: float = 0.25,
    ) -> dict[str, NDArray]:
        """
        Single-sample Gene Set Enrichment Analysis.

        For each sample, genes are ranked by expression.  A weighted
        running-sum statistic (with exponent ``alpha_weight``) is
        accumulated over the ranked list; the enrichment score is the
        integrated difference of hits vs. misses.

        Parameters
        ----------
        expression : (n_samples, n_genes)
        gene_sets : ``{set_name: [gene_indices]}``
        alpha_weight : exponent applied to the absolute expression rank
            for the running-sum weight.

        Returns
        -------
        scores : ``{set_name: array(n_samples)}``
        """
        X = np.asarray(expression, dtype=np.float64)
        n_samples, n_genes = X.shape

        results: dict[str, NDArray] = {}
        for name, indices in gene_sets.items():
            idx_set = set(indices)
            scores = np.zeros(n_samples, dtype=np.float64)

            for s in range(n_samples):
                sorted_idx = np.argsort(X[s, :])[::-1]
                abs_vals = np.abs(X[s, sorted_idx])

                in_gene = np.array([g in idx_set for g in sorted_idx], dtype=bool)

                # Weighted hit scores
                hit_weights = np.where(in_gene, abs_vals ** alpha_weight, 0.0)
                total_hit = hit_weights.sum()
                if total_hit < 1e-12:
                    continue

                miss_step = 1.0 / max(int((~in_gene).sum()), 1)

                running = 0.0
                es = 0.0
                for k in range(n_genes):
                    if in_gene[k]:
                        running += hit_weights[k] / total_hit
                    else:
                        running -= miss_step
                    es += running  # integral form

                scores[s] = es

            # Normalise per gene-set
            range_val = scores.max() - scores.min()
            if range_val > 1e-12:
                scores = (scores - scores.mean()) / range_val
            results[name] = scores

        logger.info("ssGSEA: scored %d gene sets across %d samples", len(gene_sets), n_samples)
        return results

    # ------------------------------------------------------------------
    # Multi-omics combined pathway score
    # ------------------------------------------------------------------

    def multi_omics_pathway_score(
        self,
        omics_dict: dict[str, dict[str, NDArray]],
        pathway: dict[str, Any],
    ) -> NDArray:
        """
        Combine pathway signals from multiple omics layers.

        Each layer contributes a per-sample score; layers are z-scored
        and averaged to produce a final composite score.

        Parameters
        ----------
        omics_dict : ``{layer_name: {gene: array(n_samples)}}``
        pathway : dict with key ``"genes"`` listing gene names.

        Returns
        -------
        scores : array (n_samples,)
        """
        genes: list[str] = pathway.get("genes", [])
        layer_scores: list[NDArray] = []

        for layer_name, gene_data in omics_dict.items():
            overlap = [g for g in genes if g in gene_data]
            if not overlap:
                continue
            n_samples = len(gene_data[overlap[0]])
            vals = np.column_stack([np.asarray(gene_data[g], dtype=np.float64) for g in overlap])
            # Mean across genes per sample
            s = vals.mean(axis=1)
            std = np.std(s)
            if std > 1e-10:
                s = (s - np.mean(s)) / std
            layer_scores.append(s)

        if not layer_scores:
            raise PathwayActivityError("No omics layers overlap with the pathway genes.")

        composite = np.mean(layer_scores, axis=0)
        return composite

    # ------------------------------------------------------------------
    # Pathway ranking
    # ------------------------------------------------------------------

    def rank_altered_pathways(
        self,
        omics_dict: dict[str, dict[str, NDArray]],
        pathways: list[dict[str, Any]],
    ) -> list[tuple[str, float, int]]:
        """
        Rank pathways by composite multi-omics alteration score.

        Returns a list of ``(pathway_id, mean_score, overlap_gene_count)``
        tuples sorted by descending absolute mean score.
        """
        rankings: list[tuple[str, float, int]] = []

        for pw in pathways:
            pw_id = pw.get("pathway_id", pw.get("name", "unknown"))
            genes: list[str] = pw.get("genes", [])

            total_overlap = 0
            for gene_data in omics_dict.values():
                total_overlap += len([g for g in genes if g in gene_data])

            try:
                scores = self.multi_omics_pathway_score(omics_dict, pw)
                mean_score = float(np.mean(np.abs(scores)))
            except PathwayActivityError:
                mean_score = 0.0

            rankings.append((pw_id, mean_score, total_overlap))

        rankings.sort(key=lambda x: x[1], reverse=True)
        logger.info("Ranked %d pathways by multi-omics alteration", len(rankings))
        return rankings
