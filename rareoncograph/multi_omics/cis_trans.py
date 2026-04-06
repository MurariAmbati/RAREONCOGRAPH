"""
Cis/Trans regulatory analysis across multi-omics layers.

Analyses how genetic alterations (mutations, copy-number variation, methylation)
propagate to downstream expression, protein abundance, and phosphorylation
through cis (same-gene) and trans (distal / pathway-mediated) effects.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import stats
from sklearn.linear_model import LassoCV

from rareoncograph.exceptions import RareOncoGraphError

logger = logging.getLogger(__name__)


class CisTransError(RareOncoGraphError):
    """Errors in cis/trans regulatory analysis."""


@dataclass
class RegulatoryEffect:
    """A single regulatory effect between two molecular entities."""
    source_gene: str
    target_gene: str
    effect_type: str          # "cis" or "trans"
    statistic: float          # test statistic (e.g. t-stat)
    p_value: float
    effect_size: float        # difference of means or correlation
    mechanism: str = ""       # "mutation", "cnv", "methylation", "protein"
    pathway: str | None = None


@dataclass
class RegulatoryNetwork:
    """Collection of regulatory effects forming a network."""
    effects: list[RegulatoryEffect] = field(default_factory=list)
    adjacency: dict[str, list[str]] = field(default_factory=dict)
    n_cis: int = 0
    n_trans: int = 0

    def add_effect(self, effect: RegulatoryEffect) -> None:
        self.effects.append(effect)
        self.adjacency.setdefault(effect.source_gene, []).append(effect.target_gene)
        if effect.effect_type == "cis":
            self.n_cis += 1
        else:
            self.n_trans += 1


class CisTransAnalyzer:
    """
    Analyse cis and trans regulatory effects across omics layers.

    * Mutation → expression (cis if same gene, trans if distal)
    * Copy number → expression correlation
    * Methylation → expression silencing
    * Protein → phosphoprotein effects

    All methods accept data frames / arrays indexed by gene symbol for
    features and sample IDs along the sample axis.  We use the common
    convention ``(n_samples, n_genes)`` unless stated otherwise.
    """

    def __init__(
        self,
        *,
        p_threshold: float = 0.05,
        fdr_method: str = "bh",
        min_mutated_samples: int = 3,
    ) -> None:
        self._p_thresh = p_threshold
        self._fdr_method = fdr_method
        self._min_mutated = min_mutated_samples

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _fdr_correction(p_values: NDArray) -> NDArray:
        """Benjamini-Hochberg FDR correction."""
        p = np.asarray(p_values, dtype=np.float64)
        n = len(p)
        if n == 0:
            return p
        order = np.argsort(p)
        ranked = np.empty_like(p)
        ranked[order] = np.arange(1, n + 1)
        adjusted = p * n / ranked
        # Enforce monotonicity (from largest rank down)
        adjusted_sorted = adjusted[np.argsort(ranked)[::-1]]
        for i in range(1, len(adjusted_sorted)):
            adjusted_sorted[i] = min(adjusted_sorted[i], adjusted_sorted[i - 1])
        result = np.empty_like(p)
        result[np.argsort(ranked)[::-1]] = adjusted_sorted
        return np.clip(result, 0.0, 1.0)

    # ------------------------------------------------------------------
    # Cis expression effects (mutation → expression of the SAME gene)
    # ------------------------------------------------------------------

    def cis_expression_effects(
        self,
        mutations: dict[str, NDArray],
        expression: dict[str, NDArray],
    ) -> list[RegulatoryEffect]:
        """
        Identify cis effects of mutations on expression.

        Parameters
        ----------
        mutations : ``{gene: bool_array(n_samples)}`` – True if mutated.
        expression : ``{gene: float_array(n_samples)}`` – expression levels.

        Returns significant cis effects after FDR correction.
        """
        common_genes = sorted(set(mutations) & set(expression))
        if not common_genes:
            logger.warning("No overlapping genes between mutation and expression data.")
            return []

        effects: list[RegulatoryEffect] = []
        p_vals: list[float] = []
        raw_effects: list[tuple[str, float, float, float]] = []

        for gene in common_genes:
            mut = np.asarray(mutations[gene], dtype=bool)
            expr = np.asarray(expression[gene], dtype=np.float64)
            n_mut = int(mut.sum())
            n_wt = int((~mut).sum())

            if n_mut < self._min_mutated or n_wt < self._min_mutated:
                continue

            expr_mut = expr[mut]
            expr_wt = expr[~mut]
            t_stat, p_val = stats.ttest_ind(expr_mut, expr_wt, equal_var=False)
            if np.isnan(p_val):
                continue

            effect_size = float(np.mean(expr_mut) - np.mean(expr_wt))
            p_vals.append(p_val)
            raw_effects.append((gene, float(t_stat), float(p_val), effect_size))

        if not p_vals:
            return []

        q_vals = self._fdr_correction(np.array(p_vals))
        for (gene, t_stat, _, eff), q in zip(raw_effects, q_vals):
            if q < self._p_thresh:
                effects.append(
                    RegulatoryEffect(
                        source_gene=gene,
                        target_gene=gene,
                        effect_type="cis",
                        statistic=t_stat,
                        p_value=float(q),
                        effect_size=eff,
                        mechanism="mutation",
                    )
                )

        logger.info("Cis effects: %d / %d genes significant", len(effects), len(common_genes))
        return effects

    # ------------------------------------------------------------------
    # Trans expression effects (mutation → expression of OTHER genes)
    # ------------------------------------------------------------------

    def trans_expression_effects(
        self,
        mutations: dict[str, NDArray],
        expression: dict[str, NDArray],
        pathways: dict[str, list[str]],
    ) -> list[RegulatoryEffect]:
        """
        Trans-regulatory effects of mutations on expression of distal genes,
        constrained to known pathway membership to reduce the testing burden.
        """
        effects: list[RegulatoryEffect] = []
        p_vals: list[float] = []
        raw: list[tuple[str, str, str, float, float, float]] = []

        for mut_gene, mut_vec in mutations.items():
            mut = np.asarray(mut_vec, dtype=bool)
            if int(mut.sum()) < self._min_mutated:
                continue

            # Identify pathway members as candidate trans targets
            targets: set[str] = set()
            pathway_lookup: dict[str, str] = {}
            for pw_name, pw_genes in pathways.items():
                if mut_gene in pw_genes:
                    for g in pw_genes:
                        if g != mut_gene and g in expression:
                            targets.add(g)
                            pathway_lookup[g] = pw_name

            for target in targets:
                expr = np.asarray(expression[target], dtype=np.float64)
                n_wt = int((~mut).sum())
                if n_wt < self._min_mutated:
                    continue

                t_stat, p_val = stats.ttest_ind(expr[mut], expr[~mut], equal_var=False)
                if np.isnan(p_val):
                    continue

                eff = float(np.mean(expr[mut]) - np.mean(expr[~mut]))
                p_vals.append(p_val)
                raw.append((mut_gene, target, pathway_lookup.get(target, ""), float(t_stat), p_val, eff))

        if not p_vals:
            return []

        q_vals = self._fdr_correction(np.array(p_vals))
        for (src, tgt, pw, t_stat, _, eff), q in zip(raw, q_vals):
            if q < self._p_thresh:
                effects.append(
                    RegulatoryEffect(
                        source_gene=src,
                        target_gene=tgt,
                        effect_type="trans",
                        statistic=t_stat,
                        p_value=float(q),
                        effect_size=eff,
                        mechanism="mutation",
                        pathway=pw or None,
                    )
                )

        logger.info("Trans effects: %d significant", len(effects))
        return effects

    # ------------------------------------------------------------------
    # CNV → expression correlation
    # ------------------------------------------------------------------

    def cnv_expression_correlation(
        self,
        cnv: dict[str, NDArray],
        expression: dict[str, NDArray],
    ) -> list[RegulatoryEffect]:
        """
        Correlation between copy-number and expression per gene (cis).
        """
        common = sorted(set(cnv) & set(expression))
        effects: list[RegulatoryEffect] = []
        p_vals: list[float] = []
        raw: list[tuple[str, float, float, float]] = []

        for gene in common:
            c = np.asarray(cnv[gene], dtype=np.float64)
            e = np.asarray(expression[gene], dtype=np.float64)
            if np.std(c) < 1e-10 or np.std(e) < 1e-10:
                continue
            rho, p = stats.pearsonr(c, e)
            if np.isnan(p):
                continue
            p_vals.append(p)
            raw.append((gene, float(rho), float(p), float(rho)))

        if not p_vals:
            return []

        q_vals = self._fdr_correction(np.array(p_vals))
        for (gene, rho, _, _), q in zip(raw, q_vals):
            if q < self._p_thresh:
                effects.append(
                    RegulatoryEffect(
                        source_gene=gene,
                        target_gene=gene,
                        effect_type="cis",
                        statistic=rho,
                        p_value=float(q),
                        effect_size=rho,
                        mechanism="cnv",
                    )
                )

        logger.info("CNV-expression: %d / %d genes correlated", len(effects), len(common))
        return effects

    # ------------------------------------------------------------------
    # Methylation → expression silencing
    # ------------------------------------------------------------------

    def methylation_silencing(
        self,
        methylation: dict[str, NDArray],
        expression: dict[str, NDArray],
    ) -> list[RegulatoryEffect]:
        """
        Detect inverse correlation between promoter methylation and
        gene expression (indicative of epigenetic silencing).
        """
        common = sorted(set(methylation) & set(expression))
        effects: list[RegulatoryEffect] = []
        p_vals: list[float] = []
        raw: list[tuple[str, float, float]] = []

        for gene in common:
            m = np.asarray(methylation[gene], dtype=np.float64)
            e = np.asarray(expression[gene], dtype=np.float64)
            if np.std(m) < 1e-10 or np.std(e) < 1e-10:
                continue
            rho, p = stats.spearmanr(m, e)
            if np.isnan(p):
                continue
            # Only negative correlations are silencing
            if rho >= 0:
                continue
            p_vals.append(p)
            raw.append((gene, float(rho), float(p)))

        if not p_vals:
            return []

        q_vals = self._fdr_correction(np.array(p_vals))
        for (gene, rho, _), q in zip(raw, q_vals):
            if q < self._p_thresh:
                effects.append(
                    RegulatoryEffect(
                        source_gene=gene,
                        target_gene=gene,
                        effect_type="cis",
                        statistic=rho,
                        p_value=float(q),
                        effect_size=rho,
                        mechanism="methylation",
                    )
                )

        logger.info("Methylation silencing: %d / %d genes", len(effects), len(common))
        return effects

    # ------------------------------------------------------------------
    # Build full regulatory network
    # ------------------------------------------------------------------

    def compute_regulatory_network(
        self,
        multi_omics_data: dict[str, Any],
    ) -> RegulatoryNetwork:
        """
        Build a comprehensive regulatory network from multi-omics data.

        Expected keys in ``multi_omics_data``: ``mutations``, ``expression``,
        ``cnv``, ``methylation``, ``pathways``.
        Missing keys are silently skipped.
        """
        network = RegulatoryNetwork()
        mutations = multi_omics_data.get("mutations", {})
        expression = multi_omics_data.get("expression", {})
        cnv = multi_omics_data.get("cnv", {})
        methylation = multi_omics_data.get("methylation", {})
        pathways = multi_omics_data.get("pathways", {})

        if mutations and expression:
            for eff in self.cis_expression_effects(mutations, expression):
                network.add_effect(eff)

        if mutations and expression and pathways:
            for eff in self.trans_expression_effects(mutations, expression, pathways):
                network.add_effect(eff)

        if cnv and expression:
            for eff in self.cnv_expression_correlation(cnv, expression):
                network.add_effect(eff)

        if methylation and expression:
            for eff in self.methylation_silencing(methylation, expression):
                network.add_effect(eff)

        logger.info(
            "Regulatory network: %d cis, %d trans, %d total effects",
            network.n_cis, network.n_trans, len(network.effects),
        )
        return network
