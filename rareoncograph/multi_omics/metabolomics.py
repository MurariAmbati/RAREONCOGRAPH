"""
Metabolomics integration with genomic and transcriptomic layers.

Provides metabolite preprocessing, metabolite-set enrichment analysis,
pathway flux estimation, metabolite–gene-expression correlation, and
identification of metabolic vulnerabilities in rare cancers.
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


class MetabolomicsError(RareOncoGraphError):
    """Error in metabolomics integration."""


@dataclass
class EnrichmentResult:
    """Result of metabolite set enrichment analysis."""
    set_name: str
    enrichment_score: float
    p_value: float
    q_value: float
    leading_edge: list[str] = field(default_factory=list)
    n_hits: int = 0


@dataclass
class FluxEstimate:
    """Estimated flux through a metabolic pathway."""
    pathway_id: str
    sample_fluxes: NDArray            # (n_samples,)
    reaction_contributions: dict[str, float] = field(default_factory=dict)
    confidence: float = 0.0


@dataclass
class MetabolicVulnerability:
    """Metabolic vulnerability linked to a mutation."""
    metabolite: str
    gene: str
    mutation_present: bool
    effect_size: float
    p_value: float
    mechanism: str = ""


class MetabolomicsIntegrator:
    """
    Integrate metabolomics data with genomic / transcriptomic layers.

    Workflow
    -------
    1. ``preprocess_metabolites`` – log-transform, impute, normalise.
    2. ``metabolite_set_enrichment`` – enrichment testing.
    3. ``estimate_flux`` – pathway-level flux from metabolite levels.
    4. ``correlate_with_expression`` – metabolite ↔ gene expression.
    5. ``identify_metabolic_vulnerabilities`` – mutation-linked metabolic shifts.
    """

    def __init__(
        self,
        *,
        p_threshold: float = 0.05,
        min_set_size: int = 3,
        random_state: int = 42,
    ) -> None:
        self._p_thresh = p_threshold
        self._min_set_size = min_set_size
        self._rng = np.random.RandomState(random_state)

    # ------------------------------------------------------------------
    # Preprocessing
    # ------------------------------------------------------------------

    def preprocess_metabolites(
        self,
        raw_data: NDArray,
        *,
        log_transform: bool = True,
        impute_missing: bool = True,
    ) -> dict[str, NDArray]:
        """
        Preprocess raw metabolomics data.

        Steps
        -----
        1. Replace zeros / negatives with NaN.
        2. Optionally log2-transform.
        3. Impute missing values with per-metabolite medians.
        4. Z-score normalise.

        Parameters
        ----------
        raw_data : (n_samples, n_metabolites)

        Returns
        -------
        dict with ``"normalised"``, ``"log_data"``, ``"imputed_mask"``.
        """
        X = np.asarray(raw_data, dtype=np.float64).copy()
        # Step 1: replace non-positive with NaN
        X[X <= 0] = np.nan

        imputed_mask = np.isnan(X)

        # Step 2: log transform
        if log_transform:
            with np.errstate(invalid="ignore"):
                X_log = np.log2(X)
        else:
            X_log = X.copy()

        # Step 3: impute with per-column median
        if impute_missing:
            for j in range(X_log.shape[1]):
                col = X_log[:, j]
                nan_mask = np.isnan(col)
                if nan_mask.any():
                    median_val = np.nanmedian(col)
                    if np.isnan(median_val):
                        median_val = 0.0
                    col[nan_mask] = median_val
                    X_log[:, j] = col

        # Step 4: z-score
        scaler = StandardScaler()
        normalised = scaler.fit_transform(X_log)

        logger.info(
            "Metabolomics preprocess: %d samples × %d metabolites, %.1f%% imputed",
            X.shape[0], X.shape[1], 100.0 * imputed_mask.sum() / imputed_mask.size,
        )
        return {
            "normalised": normalised,
            "log_data": X_log,
            "imputed_mask": imputed_mask,
        }

    # ------------------------------------------------------------------
    # Metabolite set enrichment
    # ------------------------------------------------------------------

    def metabolite_set_enrichment(
        self,
        levels: NDArray,
        metabolite_sets: dict[str, list[int]],
        *,
        n_permutations: int = 1000,
    ) -> list[EnrichmentResult]:
        """
        Metabolite-set enrichment analysis (MSEA) using a permutation-
        based running-sum statistic (GSEA-like).

        Parameters
        ----------
        levels : (n_metabolites,) – mean fold-change or z-score per metabolite.
        metabolite_sets : ``{set_name: [metabolite_indices]}``
        n_permutations : number of permutations for p-value estimation.

        Returns
        -------
        List of EnrichmentResult, FDR-corrected.
        """
        x = np.asarray(levels, dtype=np.float64).ravel()
        n = len(x)
        sorted_idx = np.argsort(np.abs(x))[::-1]

        results: list[EnrichmentResult] = []
        for set_name, indices in metabolite_sets.items():
            idx_set = set(indices)
            if len(idx_set) < self._min_set_size:
                continue

            # Observed enrichment score
            es_obs = self._running_sum(sorted_idx, idx_set, x)

            # Permutation null
            null_dist = np.zeros(n_permutations, dtype=np.float64)
            for p in range(n_permutations):
                perm_idx = self._rng.permutation(n)
                null_dist[p] = self._running_sum(perm_idx, idx_set, x)

            # Two-sided p-value
            if es_obs >= 0:
                p_val = float((null_dist >= es_obs).sum() + 1) / (n_permutations + 1)
            else:
                p_val = float((null_dist <= es_obs).sum() + 1) / (n_permutations + 1)

            # Leading edge: members in the top portion
            top_n = len(idx_set)
            leading = [int(sorted_idx[k]) for k in range(min(top_n, n)) if sorted_idx[k] in idx_set]

            results.append(
                EnrichmentResult(
                    set_name=set_name,
                    enrichment_score=float(es_obs),
                    p_value=p_val,
                    q_value=1.0,
                    leading_edge=[str(i) for i in leading],
                    n_hits=len(idx_set),
                )
            )

        # FDR
        if results:
            pvals = np.array([r.p_value for r in results])
            qvals = self._fdr_correction(pvals)
            for r, q in zip(results, qvals):
                r.q_value = float(q)
            results = [r for r in results if r.q_value < self._p_thresh]

        results.sort(key=lambda r: r.q_value)
        logger.info("MSEA: %d significant metabolite sets", len(results))
        return results

    @staticmethod
    def _running_sum(sorted_idx: NDArray, hit_set: set[int], values: NDArray) -> float:
        """Running-sum enrichment statistic."""
        n = len(sorted_idx)
        n_hit = len(hit_set)
        n_miss = n - n_hit
        if n_hit == 0 or n_miss == 0:
            return 0.0

        hit_weights = np.abs(values[list(hit_set)])
        total_hit_weight = hit_weights.sum()
        if total_hit_weight < 1e-12:
            total_hit_weight = 1.0

        running = 0.0
        max_dev = 0.0
        min_dev = 0.0
        for idx in sorted_idx:
            if idx in hit_set:
                running += np.abs(values[idx]) / total_hit_weight
            else:
                running -= 1.0 / n_miss
            max_dev = max(max_dev, running)
            min_dev = min(min_dev, running)

        return max_dev if abs(max_dev) >= abs(min_dev) else min_dev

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
    # Flux estimation
    # ------------------------------------------------------------------

    def estimate_flux(
        self,
        metabolite_levels: NDArray,
        pathway: dict[str, Any],
    ) -> FluxEstimate:
        """
        Estimate pathway-level metabolic flux from metabolite levels.

        Uses substrate / product ratio approximation: for each reaction in
        the pathway, flux ~ product_level / (substrate_level + ε).
        The pathway flux is the geometric mean of per-reaction fluxes.

        Parameters
        ----------
        metabolite_levels : (n_samples, n_metabolites)
        pathway : dict with ``"pathway_id"``, ``"reactions"``
            (list of ``{"substrates": [col_idx], "products": [col_idx]}``).
        """
        X = np.asarray(metabolite_levels, dtype=np.float64)
        reactions = pathway.get("reactions", [])
        pw_id = pathway.get("pathway_id", "unknown")
        n_samples = X.shape[0]

        if not reactions:
            raise MetabolomicsError(f"Pathway '{pw_id}' has no reactions defined.")

        reaction_fluxes = np.ones((n_samples, len(reactions)), dtype=np.float64)
        contrib: dict[str, float] = {}

        for ri, rxn in enumerate(reactions):
            subs = rxn.get("substrates", [])
            prods = rxn.get("products", [])
            rxn_name = rxn.get("name", f"reaction_{ri}")

            sub_mean = np.ones(n_samples, dtype=np.float64)
            if subs:
                sub_vals = X[:, subs]
                sub_mean = sub_vals.mean(axis=1)

            prod_mean = np.ones(n_samples, dtype=np.float64)
            if prods:
                prod_vals = X[:, prods]
                prod_mean = prod_vals.mean(axis=1)

            flux = prod_mean / (sub_mean + 1e-8)
            reaction_fluxes[:, ri] = flux
            contrib[rxn_name] = float(np.mean(flux))

        # Geometric mean across reactions
        log_fluxes = np.log(reaction_fluxes + 1e-12)
        pathway_flux = np.exp(log_fluxes.mean(axis=1))

        conf = 1.0 - float(np.std(pathway_flux) / (np.mean(pathway_flux) + 1e-12))
        conf = max(0.0, min(1.0, conf))

        logger.info("Flux estimate for '%s': mean=%.3f, conf=%.3f", pw_id, pathway_flux.mean(), conf)
        return FluxEstimate(
            pathway_id=pw_id,
            sample_fluxes=pathway_flux,
            reaction_contributions=contrib,
            confidence=conf,
        )

    # ------------------------------------------------------------------
    # Metabolite–expression correlation
    # ------------------------------------------------------------------

    def correlate_with_expression(
        self,
        metabolites: NDArray,
        expression: NDArray,
    ) -> dict[str, Any]:
        """
        Correlate metabolite levels with gene expression.

        Parameters
        ----------
        metabolites : (n_samples, n_metabolites)
        expression : (n_samples, n_genes)

        Returns dict with ``"correlation_matrix"`` (n_metabolites, n_genes),
        ``"p_value_matrix"``, and ``"significant_pairs"``.
        """
        M = np.asarray(metabolites, dtype=np.float64)
        E = np.asarray(expression, dtype=np.float64)
        if M.shape[0] != E.shape[0]:
            raise MetabolomicsError("Sample count mismatch.")

        n_met = M.shape[1]
        n_gene = E.shape[1]
        corr = np.zeros((n_met, n_gene), dtype=np.float64)
        pvals = np.ones((n_met, n_gene), dtype=np.float64)

        for i in range(n_met):
            if np.std(M[:, i]) < 1e-10:
                continue
            for j in range(n_gene):
                if np.std(E[:, j]) < 1e-10:
                    continue
                rho, p = stats.spearmanr(M[:, i], E[:, j])
                if np.isfinite(rho):
                    corr[i, j] = rho
                    pvals[i, j] = p

        # FDR on flattened p-values
        flat_p = pvals.ravel()
        flat_q = self._fdr_correction(flat_p)
        qvals = flat_q.reshape(pvals.shape)

        sig = np.argwhere((np.abs(corr) > 0.3) & (qvals < self._p_thresh))
        significant_pairs = [(int(r), int(c), float(corr[r, c])) for r, c in sig]

        logger.info(
            "Metabolite-expression: %d significant pairs (threshold rho>0.3, q<%.2f)",
            len(significant_pairs), self._p_thresh,
        )
        return {
            "correlation_matrix": corr,
            "p_value_matrix": pvals,
            "q_value_matrix": qvals,
            "significant_pairs": significant_pairs,
        }

    # ------------------------------------------------------------------
    # Metabolic vulnerabilities
    # ------------------------------------------------------------------

    def identify_metabolic_vulnerabilities(
        self,
        metabolites: dict[str, NDArray],
        mutations: dict[str, NDArray],
    ) -> list[MetabolicVulnerability]:
        """
        Identify metabolic vulnerabilities linked to mutations.

        For each mutated gene, test whether any metabolite level differs
        significantly between mutant and wild-type samples.	

        Parameters
        ----------
        metabolites : ``{metabolite_name: array(n_samples)}``
        mutations : ``{gene_name: bool_array(n_samples)}``

        Returns list of MetabolicVulnerability sorted by p-value.
        """
        vulns: list[MetabolicVulnerability] = []
        p_vals_all: list[float] = []
        raw: list[tuple[str, str, float, float]] = []

        for gene, mut_vec in mutations.items():
            mut = np.asarray(mut_vec, dtype=bool)
            if int(mut.sum()) < 3 or int((~mut).sum()) < 3:
                continue

            for met_name, met_vec in metabolites.items():
                vals = np.asarray(met_vec, dtype=np.float64)
                t_stat, pv = stats.ttest_ind(vals[mut], vals[~mut], equal_var=False)
                if np.isnan(pv):
                    continue
                eff = float(np.mean(vals[mut]) - np.mean(vals[~mut]))
                p_vals_all.append(pv)
                raw.append((met_name, gene, eff, pv))

        if not p_vals_all:
            return []

        qvals = self._fdr_correction(np.array(p_vals_all))
        for (met, gene, eff, _), q in zip(raw, qvals):
            if q < self._p_thresh:
                mechanism = "accumulation" if eff > 0 else "depletion"
                vulns.append(
                    MetabolicVulnerability(
                        metabolite=met,
                        gene=gene,
                        mutation_present=True,
                        effect_size=eff,
                        p_value=float(q),
                        mechanism=mechanism,
                    )
                )

        vulns.sort(key=lambda v: v.p_value)
        logger.info("Metabolic vulnerabilities: %d identified", len(vulns))
        return vulns
