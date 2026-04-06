"""
Rare variant aggregation and burden testing.

Provides gene-level burden tests (SKAT, SKAT-O, simple burden), pathway-
level aggregation, cross-cancer variant sharing analysis, and singleton
enrichment statistics for rare-cancer cohorts.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
from scipy import stats
from scipy.optimize import minimize_scalar
from scipy.sparse import csr_matrix
from sklearn.kernel_approximation import RBFSampler

from rareoncograph.constants import NodeType, EvidenceTier
from rareoncograph.exceptions import RareOncoGraphError
from rareoncograph.types import (
    GeneSymbol,
    PathwayId,
    VariantInfo,
    ConfidenceScore,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MIN_VARIANTS_FOR_TEST = 2
MIN_CARRIERS_FOR_TEST = 1
SKAT_DAVIES_LIMIT = 10_000
DEFAULT_MAF_THRESHOLD = 0.01
CROSS_CANCER_MIN_OVERLAP = 2


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class VariantRecord:
    """A variant observed in a cohort with carrier information."""
    gene: GeneSymbol
    variant_id: str  # e.g. "chr7:140453136:A>T"
    position: int
    ref: str
    alt: str
    maf: float  # minor allele frequency
    n_carriers: int
    is_singleton: bool
    functional_weight: float = 1.0  # from CADD, REVEL, etc.
    cancer_types: list[str] = field(default_factory=list)


@dataclass
class BurdenTestResult:
    """Result of a gene-level or pathway-level burden test."""
    entity_id: str  # gene symbol or pathway ID
    entity_type: str  # "gene" or "pathway"
    test_method: str  # "skat", "skat_o", "burden", "cmc"
    statistic: float
    p_value: float
    n_variants: int
    n_carriers: int
    n_cases: int
    n_controls: int
    effect_size: float  # odds ratio or beta
    confidence_interval: tuple[float, float]
    variants_included: list[str] = field(default_factory=list)
    is_significant: bool = False
    fdr_adjusted_p: float | None = None


@dataclass
class CrossCancerResult:
    """Cross-cancer variant sharing analysis result."""
    gene: GeneSymbol
    cancer_type_a: str
    cancer_type_b: str
    shared_variants: list[str]
    n_shared: int
    jaccard_index: float
    fisher_p_value: float
    odds_ratio: float
    interpretation: str


@dataclass
class SingletonAnalysis:
    """Singleton (private variant) enrichment analysis."""
    gene: GeneSymbol
    n_singletons: int
    n_total_rare: int
    singleton_fraction: float
    expected_fraction: float
    enrichment_ratio: float
    p_value: float
    cancer_types_with_singletons: list[str] = field(default_factory=list)


@dataclass
class PathwayBurdenResult:
    """Pathway-level burden aggregation across genes."""
    pathway_id: PathwayId
    pathway_name: str
    genes_tested: list[GeneSymbol]
    gene_p_values: dict[str, float] = field(default_factory=dict)
    combined_p_value: float = 1.0
    combination_method: str = "fisher"
    n_significant_genes: int = 0
    top_gene: str = ""
    enrichment_score: float = 0.0


# ---------------------------------------------------------------------------
# RareVariantAggregator
# ---------------------------------------------------------------------------

class RareVariantAggregator:
    """Gene-level and pathway-level rare variant burden testing.

    Implements SKAT, SKAT-O, simple burden, and CMC tests for detecting
    gene-level associations.  Provides pathway aggregation via Fisher's
    and Brown's methods, cross-cancer sharing statistics, and singleton
    enrichment analysis.
    """

    def __init__(
        self,
        maf_threshold: float = DEFAULT_MAF_THRESHOLD,
        weighting: str = "beta",  # "beta", "equal", "functional"
        alpha: float = 0.05,
    ) -> None:
        self._maf_threshold = maf_threshold
        self._weighting = weighting
        self._alpha = alpha

    # ---- public API -------------------------------------------------------

    def gene_burden_test(
        self,
        gene: GeneSymbol,
        genotype_matrix: np.ndarray,
        phenotype: np.ndarray,
        covariates: np.ndarray | None = None,
        variant_records: list[VariantRecord] | None = None,
        method: str = "skat_o",
    ) -> BurdenTestResult:
        """Run a gene-level rare variant burden test.

        Parameters
        ----------
        gene : str
            Gene symbol.
        genotype_matrix : ndarray, shape (n_samples, n_variants)
            Genotype dosage matrix (0, 1, 2).
        phenotype : ndarray, shape (n_samples,)
            Binary phenotype (1 = case, 0 = control).
        covariates : ndarray, optional, shape (n_samples, n_covariates)
            Adjustment covariates (age, sex, PCs).
        variant_records : list of VariantRecord, optional
            Metadata for each variant column.
        method : str
            Test method: "skat", "skat_o", "burden", "cmc".
        """
        n_samples, n_variants = genotype_matrix.shape
        if n_variants < MIN_VARIANTS_FOR_TEST:
            return self._empty_result(gene, "gene", method, n_samples, phenotype)

        # Compute variant weights
        weights = self._compute_weights(genotype_matrix, variant_records)

        # Remove monomorphic variants
        mac = genotype_matrix.sum(axis=0)
        polymorphic = mac >= MIN_CARRIERS_FOR_TEST
        if polymorphic.sum() < MIN_VARIANTS_FOR_TEST:
            return self._empty_result(gene, "gene", method, n_samples, phenotype)

        G = genotype_matrix[:, polymorphic]
        w = weights[polymorphic]

        # Fit null model (logistic regression residuals)
        residuals = self._null_model_residuals(phenotype, covariates)

        if method == "skat":
            stat, p_val = self._skat_test(G, residuals, w)
        elif method == "skat_o":
            stat, p_val = self._skat_o_test(G, residuals, w)
        elif method == "burden":
            stat, p_val = self._burden_test(G, residuals, w)
        elif method == "cmc":
            stat, p_val = self._cmc_test(G, phenotype, covariates)
        else:
            raise RareOncoGraphError(f"Unknown burden test method: {method}")

        n_cases = int(phenotype.sum())
        n_controls = n_samples - n_cases
        effect = self._compute_effect_size(G, w, phenotype)

        variant_ids = []
        if variant_records:
            variant_ids = [vr.variant_id for vr, p in zip(variant_records, polymorphic) if p]

        return BurdenTestResult(
            entity_id=gene,
            entity_type="gene",
            test_method=method,
            statistic=float(stat),
            p_value=float(p_val),
            n_variants=int(polymorphic.sum()),
            n_carriers=int((G.sum(axis=1) > 0).sum()),
            n_cases=n_cases,
            n_controls=n_controls,
            effect_size=effect[0],
            confidence_interval=effect[1],
            variants_included=variant_ids,
            is_significant=p_val < self._alpha,
        )

    def pathway_burden_test(
        self,
        pathway_id: PathwayId,
        pathway_name: str,
        genes: list[GeneSymbol],
        gene_results: dict[str, BurdenTestResult],
        method: str = "fisher",
    ) -> PathwayBurdenResult:
        """Aggregate gene-level burden tests into a pathway-level p-value.

        Parameters
        ----------
        pathway_id : str
            Pathway identifier.
        pathway_name : str
            Human-readable pathway name.
        genes : list of str
            Gene symbols in this pathway.
        gene_results : dict
            Pre-computed gene-level burden test results.
        method : str
            Combination method: "fisher", "brown", "stouffer".
        """
        p_values: dict[str, float] = {}
        for gene in genes:
            if gene in gene_results:
                p_values[gene] = gene_results[gene].p_value

        if not p_values:
            return PathwayBurdenResult(
                pathway_id=pathway_id,
                pathway_name=pathway_name,
                genes_tested=genes,
                gene_p_values={},
                combined_p_value=1.0,
                combination_method=method,
            )

        pvals = np.array(list(p_values.values()))
        pvals = np.clip(pvals, 1e-300, 1.0)

        if method == "fisher":
            combined_stat = -2.0 * np.sum(np.log(pvals))
            combined_p = float(stats.chi2.sf(combined_stat, 2 * len(pvals)))
        elif method == "brown":
            combined_p = self._brown_combination(pvals)
        elif method == "stouffer":
            z_scores = stats.norm.ppf(1.0 - pvals)
            z_combined = z_scores.sum() / math.sqrt(len(z_scores))
            combined_p = float(stats.norm.sf(z_combined))
        else:
            raise RareOncoGraphError(f"Unknown combination method: {method}")

        n_sig = int(np.sum(pvals < self._alpha))
        top = min(p_values, key=p_values.get) if p_values else ""  # type: ignore[arg-type]

        # Enrichment score: fraction of genes under-threshold vs expected
        expected_sig = self._alpha * len(pvals)
        enrichment = n_sig / max(expected_sig, 0.01)

        return PathwayBurdenResult(
            pathway_id=pathway_id,
            pathway_name=pathway_name,
            genes_tested=genes,
            gene_p_values=p_values,
            combined_p_value=combined_p,
            combination_method=method,
            n_significant_genes=n_sig,
            top_gene=top,
            enrichment_score=enrichment,
        )

    def cross_cancer_sharing(
        self,
        gene: GeneSymbol,
        variants_by_cancer: dict[str, set[str]],
    ) -> list[CrossCancerResult]:
        """Analyze sharing of rare variants across cancer types.

        Tests whether two cancer types share more rare variants in a gene
        than expected by chance using Fisher's exact test.
        """
        cancer_types = sorted(variants_by_cancer.keys())
        results: list[CrossCancerResult] = []

        all_variants: set[str] = set()
        for vs in variants_by_cancer.values():
            all_variants |= vs
        n_total = len(all_variants)
        if n_total == 0:
            return results

        for i in range(len(cancer_types)):
            for j in range(i + 1, len(cancer_types)):
                ct_a = cancer_types[i]
                ct_b = cancer_types[j]
                set_a = variants_by_cancer[ct_a]
                set_b = variants_by_cancer[ct_b]
                shared = set_a & set_b
                n_shared = len(shared)

                if n_shared < CROSS_CANCER_MIN_OVERLAP:
                    continue

                # Jaccard index
                union_size = len(set_a | set_b)
                jaccard = n_shared / max(union_size, 1)

                # Fisher's exact test (2×2 contingency)
                a = n_shared
                b = len(set_a) - n_shared
                c = len(set_b) - n_shared
                d = n_total - len(set_a | set_b)
                table = np.array([[a, b], [c, max(d, 0)]])
                odds_ratio, fisher_p = stats.fisher_exact(table, alternative="greater")

                interpretation = self._interpret_sharing(jaccard, float(fisher_p), n_shared)

                results.append(CrossCancerResult(
                    gene=gene,
                    cancer_type_a=ct_a,
                    cancer_type_b=ct_b,
                    shared_variants=sorted(shared),
                    n_shared=n_shared,
                    jaccard_index=jaccard,
                    fisher_p_value=float(fisher_p),
                    odds_ratio=float(odds_ratio),
                    interpretation=interpretation,
                ))

        results.sort(key=lambda r: r.fisher_p_value)
        return results

    def singleton_analysis(
        self,
        gene: GeneSymbol,
        variants: list[VariantRecord],
    ) -> SingletonAnalysis:
        """Analyze singleton (private mutation) enrichment in a gene.

        Singletons are variants observed in exactly one individual.
        Compares the observed singleton fraction to the expected fraction
        under a neutral mutation model.
        """
        rare = [v for v in variants if v.maf <= self._maf_threshold]
        singletons = [v for v in rare if v.is_singleton]

        n_rare = len(rare)
        n_single = len(singletons)

        if n_rare == 0:
            return SingletonAnalysis(
                gene=gene, n_singletons=0, n_total_rare=0,
                singleton_fraction=0.0, expected_fraction=0.0,
                enrichment_ratio=1.0, p_value=1.0,
            )

        obs_frac = n_single / n_rare

        # Expected singleton fraction under neutral model
        # For a sample of size n with mutation rate mu, expected singletons ≈ mu*n
        # Simplified: use genome-wide singleton rate (~58% of rare variants)
        expected_frac = 0.58
        enrichment = obs_frac / max(expected_frac, 0.01)

        # Binomial test: is singleton fraction significantly different?
        p_val = float(stats.binom_test(n_single, n_rare, expected_frac, alternative="two-sided"))

        cancer_types: set[str] = set()
        for v in singletons:
            cancer_types.update(v.cancer_types)

        return SingletonAnalysis(
            gene=gene,
            n_singletons=n_single,
            n_total_rare=n_rare,
            singleton_fraction=obs_frac,
            expected_fraction=expected_frac,
            enrichment_ratio=enrichment,
            p_value=p_val,
            cancer_types_with_singletons=sorted(cancer_types),
        )

    def multi_gene_burden(
        self,
        genes: list[GeneSymbol],
        genotype_matrices: dict[str, np.ndarray],
        phenotype: np.ndarray,
        covariates: np.ndarray | None = None,
        method: str = "skat_o",
    ) -> list[BurdenTestResult]:
        """Run burden tests across multiple genes and apply FDR correction."""
        results: list[BurdenTestResult] = []
        for gene in genes:
            G = genotype_matrices.get(gene)
            if G is None or G.shape[1] == 0:
                continue
            result = self.gene_burden_test(gene, G, phenotype, covariates, method=method)
            results.append(result)

        # Benjamini-Hochberg FDR
        if results:
            p_values = np.array([r.p_value for r in results])
            fdr = self._benjamini_hochberg(p_values)
            for i, result in enumerate(results):
                result.fdr_adjusted_p = float(fdr[i])
                result.is_significant = fdr[i] < self._alpha

        results.sort(key=lambda r: r.p_value)
        return results

    # ---- private: SKAT implementation ------------------------------------

    def _skat_test(
        self,
        G: np.ndarray,
        residuals: np.ndarray,
        weights: np.ndarray,
    ) -> tuple[float, float]:
        """Sequence Kernel Association Test (SKAT).

        Q = (y - μ)' K (y - μ) where K = G W G'
        P-value via Davies' method (chi-squared mixture).
        """
        n, m = G.shape
        W = np.diag(weights ** 2)
        K = G @ W @ G.T

        Q = float(residuals @ K @ residuals)

        # Eigenvalues for Davies' method
        eigenvalues = np.linalg.eigvalsh(K)
        eigenvalues = eigenvalues[eigenvalues > 1e-10]

        if len(eigenvalues) == 0:
            return Q, 1.0

        p_val = self._davies_pvalue(Q, eigenvalues)
        return Q, p_val

    def _skat_o_test(
        self,
        G: np.ndarray,
        residuals: np.ndarray,
        weights: np.ndarray,
    ) -> tuple[float, float]:
        """SKAT-O: optimal combination of SKAT and burden test.

        Searches over rho in [0,1] where rho=0 is pure SKAT and rho=1
        is pure burden test.  Returns the minimum p-value with a
        Bonferroni-like correction for the search.
        """
        rho_grid = np.array([0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0])
        n, m = G.shape
        W = np.diag(weights)
        GW = G @ W

        # Burden component
        burden_score = GW.sum(axis=1)
        Q_burden = float((residuals * burden_score).sum() ** 2)

        # SKAT component
        K_skat = GW @ GW.T
        Q_skat = float(residuals @ K_skat @ residuals)

        best_p = 1.0
        best_stat = 0.0

        for rho in rho_grid:
            Q_rho = (1 - rho) * Q_skat + rho * Q_burden
            # Kernel for this rho
            K_rho = (1 - rho) * K_skat + rho * np.outer(burden_score, burden_score)
            eigenvalues = np.linalg.eigvalsh(K_rho)
            eigenvalues = eigenvalues[eigenvalues > 1e-10]

            if len(eigenvalues) == 0:
                continue

            p_rho = self._davies_pvalue(Q_rho, eigenvalues)
            if p_rho < best_p:
                best_p = p_rho
                best_stat = Q_rho

        # Adjust for multiple rho values (Lee et al. 2012 correction)
        adjusted_p = min(best_p * len(rho_grid), 1.0)
        return best_stat, adjusted_p

    def _burden_test(
        self,
        G: np.ndarray,
        residuals: np.ndarray,
        weights: np.ndarray,
    ) -> tuple[float, float]:
        """Simple burden test: collapse variants into single score per sample."""
        burden = G @ weights
        # Score test
        stat = float((residuals * burden).sum() ** 2)
        var = float(np.var(residuals) * np.sum(burden ** 2))
        if var < 1e-10:
            return stat, 1.0
        z = stat / math.sqrt(var) if var > 0 else 0.0
        p_val = float(2.0 * stats.norm.sf(abs(z)))
        return float(z ** 2), p_val

    def _cmc_test(
        self,
        G: np.ndarray,
        phenotype: np.ndarray,
        covariates: np.ndarray | None,
    ) -> tuple[float, float]:
        """Combined Multivariate and Collapsing (CMC) method.

        Collapses rare variants into a single binary indicator per
        sample, then tests association via chi-square.
        """
        collapsed = (G.sum(axis=1) > 0).astype(float)
        cases = phenotype == 1
        controls = phenotype == 0

        carrier_cases = collapsed[cases].sum()
        carrier_controls = collapsed[controls].sum()
        n_cases = cases.sum()
        n_controls = controls.sum()

        table = np.array([
            [carrier_cases, n_cases - carrier_cases],
            [carrier_controls, n_controls - carrier_controls],
        ])
        chi2, p_val = stats.chi2_contingency(table, correction=True)[:2]
        return float(chi2), float(p_val)

    # ---- private: helpers ------------------------------------------------

    def _compute_weights(
        self,
        genotype_matrix: np.ndarray,
        variant_records: list[VariantRecord] | None,
    ) -> np.ndarray:
        """Compute per-variant weights based on weighting scheme."""
        n_variants = genotype_matrix.shape[1]

        if self._weighting == "equal":
            return np.ones(n_variants)

        if self._weighting == "functional" and variant_records:
            return np.array([vr.functional_weight for vr in variant_records])

        # Beta(1, 25) weighting (Wu et al. 2011)
        mafs = genotype_matrix.sum(axis=0) / (2 * genotype_matrix.shape[0])
        mafs = np.clip(mafs, 1e-6, 0.5)
        weights = stats.beta.pdf(mafs, 1, 25)
        weights = weights / max(weights.max(), 1e-10)
        return weights

    def _null_model_residuals(self, phenotype: np.ndarray, covariates: np.ndarray | None) -> np.ndarray:
        """Compute Pearson residuals from the null logistic model."""
        if covariates is not None and covariates.shape[1] > 0:
            # Simple logistic regression residuals
            from sklearn.linear_model import LogisticRegression
            lr = LogisticRegression(C=1e6, max_iter=200, solver="lbfgs")
            lr.fit(covariates, phenotype)
            mu = lr.predict_proba(covariates)[:, 1]
        else:
            mu = np.full(len(phenotype), phenotype.mean())

        mu = np.clip(mu, 1e-6, 1 - 1e-6)
        residuals = (phenotype - mu) / np.sqrt(mu * (1 - mu))
        return residuals

    def _davies_pvalue(self, Q: float, eigenvalues: np.ndarray) -> float:
        """P-value for weighted chi-squared mixture via Satterthwaite approximation.

        Uses moment-matching: Q ~ a*chi2(d) + b
        """
        lambdas = eigenvalues
        c1 = float(np.sum(lambdas))
        c2 = float(np.sum(lambdas ** 2))
        c3 = float(np.sum(lambdas ** 3))

        if c2 < 1e-10:
            return 1.0

        # Satterthwaite approximation
        a = c3 / c2 if c2 > 0 else 1.0
        d = c2 ** 2 / c3 if c3 > 0 else 1.0
        b = c1 - a * d

        if a < 1e-10 or d < 1e-10:
            return 1.0

        adjusted_Q = (Q - b) / a
        if adjusted_Q < 0:
            return 1.0

        p_val = float(stats.chi2.sf(adjusted_Q, max(d, 0.5)))
        return float(np.clip(p_val, 0.0, 1.0))

    def _compute_effect_size(
        self,
        G: np.ndarray,
        weights: np.ndarray,
        phenotype: np.ndarray,
    ) -> tuple[float, tuple[float, float]]:
        """Compute weighted burden odds ratio and 95% CI."""
        burden = G @ weights
        cases = phenotype == 1
        controls = phenotype == 0

        mean_case = burden[cases].mean() if cases.any() else 0.0
        mean_ctrl = burden[controls].mean() if controls.any() else 0.0

        if mean_ctrl < 1e-6:
            or_val = float(mean_case + 1.0)
        else:
            or_val = float(mean_case / mean_ctrl) if mean_case > 0 else 0.5

        # Approximate CI via log-OR
        se = 1.0 / max(math.sqrt(cases.sum()), 1) + 1.0 / max(math.sqrt(controls.sum()), 1)
        log_or = math.log(max(or_val, 1e-6))
        ci_low = math.exp(log_or - 1.96 * se)
        ci_high = math.exp(log_or + 1.96 * se)

        return or_val, (ci_low, ci_high)

    def _brown_combination(self, p_values: np.ndarray) -> float:
        """Brown's method for combining correlated p-values."""
        k = len(p_values)
        if k == 0:
            return 1.0

        x = -2.0 * np.log(p_values)
        T = x.sum()

        # Approximate covariance assuming moderate correlation
        expected = 2.0 * k
        # Scale factor (Brown's approximation with estimated correlation)
        f = 2.0 * k  # degrees of freedom, adjusted below

        # Estimate variance inflation from data
        var_x = np.var(x) if k > 1 else 4.0
        expected_var = 4.0  # Var(chi2(2)) = 4
        c = var_x / max(expected_var, 0.01)

        f_adjusted = max(2 * k / max(c, 0.1), 1.0)
        scale = expected / f_adjusted

        p_val = float(stats.chi2.sf(T / max(scale, 0.01), f_adjusted))
        return float(np.clip(p_val, 0.0, 1.0))

    def _benjamini_hochberg(self, p_values: np.ndarray) -> np.ndarray:
        """Benjamini-Hochberg FDR correction."""
        n = len(p_values)
        if n == 0:
            return p_values

        sorted_idx = np.argsort(p_values)
        sorted_p = p_values[sorted_idx]
        fdr = np.zeros(n)

        for i in range(n):
            fdr[sorted_idx[i]] = sorted_p[i] * n / (i + 1)

        # Enforce monotonicity (step-up)
        result = np.zeros(n)
        result[sorted_idx[-1]] = min(fdr[sorted_idx[-1]], 1.0)
        for i in range(n - 2, -1, -1):
            result[sorted_idx[i]] = min(fdr[sorted_idx[i]], result[sorted_idx[i + 1]])

        return np.clip(result, 0.0, 1.0)

    def _empty_result(
        self,
        entity_id: str,
        entity_type: str,
        method: str,
        n_samples: int,
        phenotype: np.ndarray,
    ) -> BurdenTestResult:
        n_cases = int(phenotype.sum())
        return BurdenTestResult(
            entity_id=entity_id,
            entity_type=entity_type,
            test_method=method,
            statistic=0.0,
            p_value=1.0,
            n_variants=0,
            n_carriers=0,
            n_cases=n_cases,
            n_controls=n_samples - n_cases,
            effect_size=1.0,
            confidence_interval=(0.0, float("inf")),
            is_significant=False,
        )

    def _interpret_sharing(self, jaccard: float, p_value: float, n_shared: int) -> str:
        if p_value < 0.001 and jaccard > 0.3:
            return f"Strong sharing ({n_shared} variants, J={jaccard:.2f}, p={p_value:.2e})"
        if p_value < 0.01 and jaccard > 0.1:
            return f"Moderate sharing ({n_shared} variants, J={jaccard:.2f}, p={p_value:.2e})"
        if p_value < 0.05:
            return f"Weak sharing ({n_shared} variants, p={p_value:.2e})"
        return f"No significant sharing ({n_shared} variants, p={p_value:.2e})"
