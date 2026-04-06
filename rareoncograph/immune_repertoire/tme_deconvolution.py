"""
Tumour microenvironment deconvolution from bulk RNA-seq.

Implements a CIBERSORT-style constrained regression approach using
immune and stromal cell-type signature matrices to estimate the
fractional composition of the TME.  Supports 14 cell types and
provides immune / stromal scoring plus phenotype classification.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum, unique
from typing import Any, Mapping, Optional, Sequence

import numpy as np
from scipy.optimize import nnls
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from rareoncograph.exceptions import RareOncoGraphError
from rareoncograph.types import ConfidenceScore

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Enums & containers
# ---------------------------------------------------------------------------

@unique
class CellType(str, Enum):
    """TME cell types estimated by the deconvolver."""
    CD4_T = "CD4+ T cells"
    CD8_T = "CD8+ T cells"
    TREG = "Regulatory T cells"
    B_CELL = "B cells"
    NK = "NK cells"
    MACROPHAGE_M1 = "Macrophages M1"
    MACROPHAGE_M2 = "Macrophages M2"
    DENDRITIC = "Dendritic cells"
    NEUTROPHIL = "Neutrophils"
    EOSINOPHIL = "Eosinophils"
    MAST = "Mast cells"
    FIBROBLAST = "Fibroblasts"
    ENDOTHELIAL = "Endothelial cells"
    PLASMA = "Plasma cells"


@unique
class ImmunePhenotype(str, Enum):
    """Immune phenotype classification."""
    INFLAMED = "immune_inflamed"
    EXCLUDED = "immune_excluded"
    DESERT = "immune_desert"
    MIXED = "mixed"


@dataclass
class TMEFractions:
    """Cell-type fractions from deconvolution."""
    fractions: dict[str, float] = field(default_factory=dict)
    goodness_of_fit: float = 0.0
    p_value: float = 1.0
    correlation: float = 0.0
    rmse: float = 0.0

    def get(self, cell_type: CellType | str) -> float:
        key = cell_type.value if isinstance(cell_type, CellType) else cell_type
        return self.fractions.get(key, 0.0)


@dataclass
class ImmuneStromalScore:
    """Immune and stromal summary scores."""
    immune_score: float = 0.0
    stromal_score: float = 0.0
    estimate_score: float = 0.0  # combined purity estimate
    tumour_purity: float = 0.0
    cytolytic_activity: float = 0.0
    cd8_treg_ratio: float = 0.0


@dataclass
class CohortComparison:
    """Comparison of TME fractions to a reference cohort."""
    cell_type: str
    sample_fraction: float
    reference_mean: float
    reference_std: float
    z_score: float
    percentile: float
    is_significantly_different: bool = False


# ---------------------------------------------------------------------------
# Signature matrix builder
# ---------------------------------------------------------------------------

def build_default_signature_matrix(n_genes: int = 500) -> tuple[np.ndarray, list[str], list[str]]:
    """Build a minimal default signature matrix for 14 cell types.

    In production this would load LM22 or a custom matrix from file.
    Here we generate a structured random matrix with cell-type-specific
    marker gene blocks for testing and demonstration.
    """
    cell_types = [ct.value for ct in CellType]
    n_cell_types = len(cell_types)
    genes_per_type = n_genes // n_cell_types
    gene_names: list[str] = []
    sig = np.zeros((n_genes, n_cell_types), dtype=np.float64)

    rng = np.random.default_rng(42)
    for ct_idx in range(n_cell_types):
        start = ct_idx * genes_per_type
        end = start + genes_per_type
        for g in range(start, min(end, n_genes)):
            gene_names.append(f"SIG_{cell_types[ct_idx][:4]}_{g}")
            sig[g, ct_idx] = rng.uniform(5.0, 15.0)
            # Add cross-contamination
            for other in range(n_cell_types):
                if other != ct_idx:
                    sig[g, other] = rng.uniform(0.0, 1.0)

    # Fill remaining genes
    while len(gene_names) < n_genes:
        gene_names.append(f"SIG_BG_{len(gene_names)}")
    for g in range(n_cell_types * genes_per_type, n_genes):
        sig[g, :] = rng.uniform(0.5, 2.0, size=n_cell_types)

    return sig, gene_names, cell_types


# ---------------------------------------------------------------------------
# TME Deconvolver
# ---------------------------------------------------------------------------

class TMEDeconvolver:
    """Deconvolve tumour microenvironment from bulk RNA-seq expression.

    Uses constrained regression (NNLS or ν-SVR) to estimate the fraction
    of each cell type present in the tumour sample, given a cell-type
    signature matrix of marker-gene expression.
    """

    IMMUNE_TYPES = {
        CellType.CD4_T, CellType.CD8_T, CellType.TREG,
        CellType.B_CELL, CellType.NK,
        CellType.MACROPHAGE_M1, CellType.MACROPHAGE_M2,
        CellType.DENDRITIC, CellType.NEUTROPHIL,
        CellType.EOSINOPHIL, CellType.MAST, CellType.PLASMA,
    }
    STROMAL_TYPES = {CellType.FIBROBLAST, CellType.ENDOTHELIAL}

    def __init__(
        self,
        signature_matrix: np.ndarray | None = None,
        gene_names: list[str] | None = None,
        cell_type_names: list[str] | None = None,
        method: str = "nnls",
        n_permutations: int = 500,
    ) -> None:
        if signature_matrix is None:
            sig, gn, ct = build_default_signature_matrix()
            self._signature = sig
            self._gene_names = gn
            self._cell_type_names = ct
        else:
            self._signature = np.asarray(signature_matrix, dtype=np.float64)
            self._gene_names = gene_names or [f"gene_{i}" for i in range(self._signature.shape[0])]
            self._cell_type_names = cell_type_names or [f"cell_{i}" for i in range(self._signature.shape[1])]

        self.method = method
        self.n_permutations = n_permutations
        self._scaler = StandardScaler()
        logger.info(
            "TMEDeconvolver: %d genes × %d cell types, method=%s",
            self._signature.shape[0], self._signature.shape[1], method,
        )

    # ------------------------------------------------------------------
    # Core deconvolution
    # ------------------------------------------------------------------

    def deconvolve(
        self,
        expression_matrix: np.ndarray,
        signature_matrix: np.ndarray | None = None,
    ) -> list[TMEFractions]:
        """Deconvolve one or more samples.

        Parameters
        ----------
        expression_matrix : (n_genes,) or (n_samples, n_genes)
        signature_matrix : optional override for the signature.

        Returns
        -------
        List of TMEFractions, one per sample.
        """
        sig = signature_matrix if signature_matrix is not None else self._signature
        expr = np.atleast_2d(np.asarray(expression_matrix, dtype=np.float64))

        # Align dimensions
        n_sig_genes = sig.shape[0]
        if expr.shape[1] > n_sig_genes:
            expr = expr[:, :n_sig_genes]
        elif expr.shape[1] < n_sig_genes:
            pad = np.zeros((expr.shape[0], n_sig_genes - expr.shape[1]))
            expr = np.hstack([expr, pad])

        results: list[TMEFractions] = []
        for i in range(expr.shape[0]):
            sample = expr[i]
            fracs, gof, corr, rmse = self._solve_sample(sample, sig)

            # Permutation p-value
            pval = self._permutation_test(sample, sig, corr)

            frac_dict = {}
            for j, ct in enumerate(self._cell_type_names):
                frac_dict[ct] = float(fracs[j])

            results.append(TMEFractions(
                fractions=frac_dict,
                goodness_of_fit=gof,
                p_value=pval,
                correlation=corr,
                rmse=rmse,
            ))

        logger.info("Deconvolved %d samples", len(results))
        return results

    def _solve_sample(
        self,
        sample: np.ndarray,
        sig: np.ndarray,
    ) -> tuple[np.ndarray, float, float, float]:
        """Solve for cell fractions for a single sample."""
        if self.method == "nnls":
            fracs, residual = nnls(sig, sample)
        elif self.method == "svr":
            fracs = self._svr_solve(sig, sample)
            residual = float(np.sum((sig @ fracs - sample) ** 2))
        elif self.method == "elastic_net":
            model = ElasticNet(alpha=0.01, l1_ratio=0.5, positive=True, max_iter=5000)
            model.fit(sig, sample)
            fracs = model.coef_
            residual = float(np.sum((sig @ fracs - sample) ** 2))
        else:
            fracs, residual = nnls(sig, sample)

        # Normalise to sum to 1
        total = fracs.sum()
        if total > 0:
            fracs = fracs / total
        else:
            fracs = np.ones(len(fracs)) / len(fracs)

        reconstructed = sig @ fracs
        corr, _ = pearsonr(sample, reconstructed) if np.std(sample) > 0 else (0.0, 1.0)
        rmse = float(np.sqrt(np.mean((sample - reconstructed) ** 2)))
        gof = float(corr)

        return fracs, gof, float(corr), rmse

    def _svr_solve(self, sig: np.ndarray, sample: np.ndarray) -> np.ndarray:
        """CIBERSORT-style ν-SVR deconvolution."""
        n_types = sig.shape[1]
        fracs = np.zeros(n_types)
        for j in range(n_types):
            svr = SVR(kernel="linear", C=1.0)
            svr.fit(sig[:, j].reshape(-1, 1), sample)
            fracs[j] = max(0.0, svr.predict(np.array([[1.0]]))[0])
        return fracs

    def _permutation_test(
        self, sample: np.ndarray, sig: np.ndarray, observed_corr: float,
    ) -> float:
        """Permutation test for significance of deconvolution."""
        rng = np.random.default_rng(42)
        count_better = 0
        for _ in range(self.n_permutations):
            perm = rng.permutation(sample)
            fracs_perm, _ = nnls(sig, perm)
            recon = sig @ fracs_perm
            if np.std(perm) > 0:
                c, _ = pearsonr(perm, recon)
            else:
                c = 0.0
            if c >= observed_corr:
                count_better += 1
        return (count_better + 1) / (self.n_permutations + 1)

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def estimate_immune_score(self, fractions: TMEFractions) -> float:
        """Compute an aggregate immune infiltration score."""
        score = 0.0
        for ct in self.IMMUNE_TYPES:
            score += fractions.get(ct)
        return float(score)

    def estimate_stromal_score(self, fractions: TMEFractions) -> float:
        """Compute an aggregate stromal score."""
        score = 0.0
        for ct in self.STROMAL_TYPES:
            score += fractions.get(ct)
        return float(score)

    def compute_scores(self, fractions: TMEFractions) -> ImmuneStromalScore:
        """Get combined immune, stromal, and cytolytic scores."""
        immune = self.estimate_immune_score(fractions)
        stromal = self.estimate_stromal_score(fractions)
        purity = max(0.0, 1.0 - immune - stromal)

        cd8 = fractions.get(CellType.CD8_T)
        treg = fractions.get(CellType.TREG)
        ratio = cd8 / max(treg, 1e-6)

        # Cytolytic activity proxy: CD8 + NK
        nk = fractions.get(CellType.NK)
        cyt = cd8 + nk

        return ImmuneStromalScore(
            immune_score=immune,
            stromal_score=stromal,
            estimate_score=immune + stromal,
            tumour_purity=purity,
            cytolytic_activity=cyt,
            cd8_treg_ratio=ratio,
        )

    # ------------------------------------------------------------------
    # Phenotype classification
    # ------------------------------------------------------------------

    def classify_immune_phenotype(self, fractions: TMEFractions) -> ImmunePhenotype:
        """Classify the sample's immune phenotype.

        Thresholds:
            inflamed: immune_score > 0.40 and CD8 > 0.10
            excluded: stromal > 0.25 and immune > 0.20
            desert:   immune_score < 0.15
        """
        immune = self.estimate_immune_score(fractions)
        stromal = self.estimate_stromal_score(fractions)
        cd8 = fractions.get(CellType.CD8_T)

        if immune > 0.40 and cd8 > 0.10:
            return ImmunePhenotype.INFLAMED
        if stromal > 0.25 and immune > 0.20:
            return ImmunePhenotype.EXCLUDED
        if immune < 0.15:
            return ImmunePhenotype.DESERT
        return ImmunePhenotype.MIXED

    # ------------------------------------------------------------------
    # Cohort comparison
    # ------------------------------------------------------------------

    def compare_to_reference(
        self,
        fractions: TMEFractions,
        reference_cohort: Sequence[TMEFractions],
    ) -> list[CohortComparison]:
        """Compare sample fractions to a reference cohort."""
        comparisons: list[CohortComparison] = []

        for ct_name in self._cell_type_names:
            sample_val = fractions.fractions.get(ct_name, 0.0)
            ref_vals = np.array([r.fractions.get(ct_name, 0.0) for r in reference_cohort])

            if len(ref_vals) == 0:
                continue

            ref_mean = float(np.mean(ref_vals))
            ref_std = float(np.std(ref_vals))
            z = (sample_val - ref_mean) / max(ref_std, 1e-6)
            from scipy.stats import percentileofscore
            pctl = float(percentileofscore(ref_vals, sample_val))
            is_sig = abs(z) > 1.96

            comparisons.append(CohortComparison(
                cell_type=ct_name,
                sample_fraction=sample_val,
                reference_mean=ref_mean,
                reference_std=ref_std,
                z_score=z,
                percentile=pctl,
                is_significantly_different=is_sig,
            ))

        return comparisons
