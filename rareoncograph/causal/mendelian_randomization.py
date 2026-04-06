"""
Mendelian Randomization for causal inference in cancer genomics.

Uses genetic variants as instrumental variables to estimate causal effects
of modifiable exposures (e.g., pathway activity) on cancer outcomes.
Implements two-sample MR, MR-Egger, weighted median, and MR-PRESSO
for outlier detection.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
from scipy import optimize, stats

from rareoncograph.causal.structural_model import CausalEffect, CausalModelError
from rareoncograph.exceptions import RareOncoGraphError

logger = logging.getLogger(__name__)


@dataclass
class MRInstrument:
    """A genetic variant used as an instrument."""
    snp_id: str
    beta_exposure: float
    se_exposure: float
    beta_outcome: float
    se_outcome: float
    p_value_exposure: float = 0.0
    eaf: float = 0.5  # effect allele frequency
    gene: str = ""
    chromosome: str = ""
    position: int = 0


@dataclass
class MRResult:
    """Result of a Mendelian randomization analysis."""
    method: str
    estimate: float
    se: float
    ci_lower: float
    ci_upper: float
    p_value: float
    n_instruments: int
    f_statistic: float
    i_squared: float  # Heterogeneity
    cochran_q: float
    cochran_q_pvalue: float
    intercept: Optional[float] = None  # MR-Egger intercept (pleiotropy indicator)
    intercept_pvalue: Optional[float] = None
    outlier_indices: list[int] = field(default_factory=list)


@dataclass
class MRSensitivity:
    """Comprehensive sensitivity analysis results."""
    ivw_result: MRResult
    egger_result: MRResult
    median_result: MRResult
    modo_result: Optional[MRResult]  # MR-PRESSO
    is_consistent: bool
    pleiotropy_detected: bool
    outliers_detected: bool
    summary: str


class MendelianRandomizer:
    """Use genetic variants as instruments for causal inference in cancer."""

    def __init__(
        self,
        f_stat_threshold: float = 10.0,
        p_value_threshold: float = 5e-8,
        n_bootstrap: int = 1000,
        n_presso_iterations: int = 1000,
        seed: int = 42,
    ) -> None:
        self.f_stat_threshold = f_stat_threshold
        self.p_value_threshold = p_value_threshold
        self.n_bootstrap = n_bootstrap
        self.n_presso_iterations = n_presso_iterations
        self.rng = np.random.RandomState(seed)

    # -- Instrument validation ----------------------------------------------

    def validate_instruments(
        self, instruments: list[MRInstrument]
    ) -> tuple[list[MRInstrument], list[str]]:
        """Validate and filter instruments based on relevance and strength."""
        warnings: list[str] = []
        valid: list[MRInstrument] = []

        for inst in instruments:
            # Check instrument strength
            f_stat = (inst.beta_exposure / max(inst.se_exposure, 1e-15)) ** 2
            if f_stat < self.f_stat_threshold:
                warnings.append(
                    f"Weak instrument {inst.snp_id}: F={f_stat:.1f} < {self.f_stat_threshold}"
                )
                continue
            # Check significance
            if inst.p_value_exposure > self.p_value_threshold:
                warnings.append(
                    f"Instrument {inst.snp_id} not genome-wide significant: "
                    f"p={inst.p_value_exposure:.2e}"
                )
                continue
            valid.append(inst)

        if len(valid) < 3:
            warnings.append(f"Only {len(valid)} valid instruments; results may be unreliable")

        return valid, warnings

    def _extract_arrays(
        self, instruments: list[MRInstrument]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Extract arrays from instrument list."""
        bx = np.array([i.beta_exposure for i in instruments])
        by = np.array([i.beta_outcome for i in instruments])
        sx = np.array([i.se_exposure for i in instruments])
        sy = np.array([i.se_outcome for i in instruments])
        return bx, by, sx, sy

    # -- IVW (Inverse Variance Weighted) -----------------------------------

    def _ivw(
        self, bx: np.ndarray, by: np.ndarray,
        sx: np.ndarray, sy: np.ndarray,
    ) -> MRResult:
        """Inverse variance weighted MR estimate (multiplicative random effects)."""
        n = len(bx)
        ratio = by / bx
        weights = 1.0 / (sy ** 2 / bx ** 2)

        # Fixed-effects estimate
        beta_ivw = np.sum(weights * ratio) / np.sum(weights)
        se_ivw = np.sqrt(1.0 / np.sum(weights))

        # Cochran's Q for heterogeneity
        q_stat = np.sum(weights * (ratio - beta_ivw) ** 2)
        q_df = max(n - 1, 1)
        q_pvalue = float(1 - stats.chi2.cdf(q_stat, q_df))

        # I-squared
        i_sq = max((q_stat - q_df) / max(q_stat, 1e-15), 0.0)

        # If heterogeneity, use random effects
        if q_pvalue < 0.05 and n > 2:
            tau2 = max((q_stat - q_df) / (np.sum(weights) - np.sum(weights ** 2) / np.sum(weights)), 0)
            weights_re = 1.0 / (sy ** 2 / bx ** 2 + tau2)
            beta_ivw = np.sum(weights_re * ratio) / np.sum(weights_re)
            se_ivw = np.sqrt(1.0 / np.sum(weights_re))

        # F-statistic (mean across instruments)
        f_stats = (bx / sx) ** 2
        mean_f = float(np.mean(f_stats))

        p_val = float(2 * (1 - stats.norm.cdf(abs(beta_ivw / max(se_ivw, 1e-15)))))

        return MRResult(
            method="IVW",
            estimate=float(beta_ivw),
            se=float(se_ivw),
            ci_lower=float(beta_ivw - 1.96 * se_ivw),
            ci_upper=float(beta_ivw + 1.96 * se_ivw),
            p_value=p_val,
            n_instruments=n,
            f_statistic=mean_f,
            i_squared=float(i_sq),
            cochran_q=float(q_stat),
            cochran_q_pvalue=q_pvalue,
        )

    # -- MR-Egger -----------------------------------------------------------

    def mr_egger(
        self,
        beta_exposure: np.ndarray,
        beta_outcome: np.ndarray,
        se_exposure: np.ndarray,
        se_outcome: np.ndarray,
    ) -> MRResult:
        """MR-Egger regression allowing for directional pleiotropy."""
        n = len(beta_exposure)
        if n < 3:
            raise CausalModelError("MR-Egger requires at least 3 instruments")

        # Orientation: ensure majority of bx are positive
        sign = np.sign(beta_exposure)
        bx = beta_exposure * sign
        by = beta_outcome * sign

        # Weighted regression: by = alpha + beta * bx
        weights = 1.0 / (se_outcome ** 2)
        W = np.diag(weights)
        X = np.column_stack([np.ones(n), bx])

        XtWX = X.T @ W @ X
        try:
            XtWX_inv = np.linalg.inv(XtWX)
        except np.linalg.LinAlgError:
            XtWX_inv = np.linalg.pinv(XtWX)

        beta_hat = XtWX_inv @ X.T @ W @ by
        intercept = beta_hat[0]
        slope = beta_hat[1]

        residuals = by - X @ beta_hat
        sigma2 = float(np.sum(weights * residuals ** 2) / max(n - 2, 1))
        cov = sigma2 * XtWX_inv

        se_intercept = np.sqrt(max(cov[0, 0], 1e-15))
        se_slope = np.sqrt(max(cov[1, 1], 1e-15))

        # Cochran's Q (modified for Egger)
        q_stat = float(np.sum(weights * residuals ** 2))
        q_pvalue = float(1 - stats.chi2.cdf(q_stat, max(n - 2, 1)))
        i_sq = max((q_stat - (n - 2)) / max(q_stat, 1e-15), 0.0)

        # Intercept test (pleiotropy)
        p_intercept = float(2 * (1 - stats.norm.cdf(abs(intercept / max(se_intercept, 1e-15)))))
        p_slope = float(2 * (1 - stats.norm.cdf(abs(slope / max(se_slope, 1e-15)))))

        f_stats = (beta_exposure / se_exposure) ** 2
        mean_f = float(np.mean(f_stats))

        return MRResult(
            method="MR-Egger",
            estimate=float(slope),
            se=float(se_slope),
            ci_lower=float(slope - 1.96 * se_slope),
            ci_upper=float(slope + 1.96 * se_slope),
            p_value=p_slope,
            n_instruments=n,
            f_statistic=mean_f,
            i_squared=float(i_sq),
            cochran_q=q_stat,
            cochran_q_pvalue=q_pvalue,
            intercept=float(intercept),
            intercept_pvalue=p_intercept,
        )

    # -- Weighted Median ----------------------------------------------------

    def _weighted_median(
        self, bx: np.ndarray, by: np.ndarray,
        sx: np.ndarray, sy: np.ndarray,
    ) -> MRResult:
        """Weighted median MR estimator (robust to up to 50% invalid instruments)."""
        n = len(bx)
        ratio = by / bx
        weights = 1.0 / (sy ** 2 / bx ** 2)
        weights = weights / np.sum(weights)

        # Weighted median via interpolation
        sorted_idx = np.argsort(ratio)
        sorted_ratio = ratio[sorted_idx]
        sorted_weights = weights[sorted_idx]
        cumw = np.cumsum(sorted_weights)
        median_idx = np.searchsorted(cumw, 0.5)
        median_idx = min(median_idx, n - 1)
        beta_wm = float(sorted_ratio[median_idx])

        # Bootstrap SE
        boot_estimates: list[float] = []
        for _ in range(self.n_bootstrap):
            bx_b = bx + self.rng.normal(0, sx)
            by_b = by + self.rng.normal(0, sy)
            ratio_b = by_b / bx_b
            w_b = 1.0 / (sy ** 2 / bx_b ** 2)
            w_b = w_b / np.sum(w_b)
            si = np.argsort(ratio_b)
            cw = np.cumsum(w_b[si])
            mi = np.searchsorted(cw, 0.5)
            mi = min(mi, n - 1)
            boot_estimates.append(float(ratio_b[si][mi]))

        se_wm = float(np.std(boot_estimates))
        p_val = float(2 * (1 - stats.norm.cdf(abs(beta_wm / max(se_wm, 1e-15)))))

        f_stats = (bx / sx) ** 2

        return MRResult(
            method="Weighted Median",
            estimate=beta_wm,
            se=se_wm,
            ci_lower=beta_wm - 1.96 * se_wm,
            ci_upper=beta_wm + 1.96 * se_wm,
            p_value=p_val,
            n_instruments=n,
            f_statistic=float(np.mean(f_stats)),
            i_squared=0.0,
            cochran_q=0.0,
            cochran_q_pvalue=1.0,
        )

    # -- MR-PRESSO (outlier detection) -------------------------------------

    def detect_pleiotropy(self, instruments: list[MRInstrument]) -> MRResult:
        """MR-PRESSO: detect and correct for horizontal pleiotropy via outliers."""
        bx, by, sx, sy = self._extract_arrays(instruments)
        n = len(bx)

        if n < 4:
            raise CausalModelError("MR-PRESSO requires at least 4 instruments")

        # Global test: observed vs expected residual sum of squares
        ivw_result = self._ivw(bx, by, sx, sy)
        ratio = by / bx
        weights = 1.0 / (sy ** 2 / bx ** 2)

        rss_observed = float(np.sum(weights * (ratio - ivw_result.estimate) ** 2))

        # Permutation distribution of RSS
        rss_null: list[float] = []
        for _ in range(self.n_presso_iterations):
            by_perm = by[self.rng.permutation(n)]
            ratio_p = by_perm / bx
            beta_p = np.sum(weights * ratio_p) / np.sum(weights)
            rss_p = float(np.sum(weights * (ratio_p - beta_p) ** 2))
            rss_null.append(rss_p)

        global_p = float(np.mean(np.array(rss_null) >= rss_observed))

        # Outlier test: leave-one-out
        outlier_indices: list[int] = []
        if global_p < 0.05:
            for i in range(n):
                mask = np.ones(n, dtype=bool)
                mask[i] = False
                bx_loo = bx[mask]
                by_loo = by[mask]
                sx_loo = sx[mask]
                sy_loo = sy[mask]

                ivw_loo = self._ivw(bx_loo, by_loo, sx_loo, sy_loo)
                predicted_i = ivw_loo.estimate * bx[i]
                residual_i = by[i] - predicted_i
                se_residual = np.sqrt(sy[i] ** 2 + (ivw_loo.se * bx[i]) ** 2)
                t_stat = abs(residual_i / max(se_residual, 1e-15))
                p_outlier = 2 * (1 - stats.norm.cdf(t_stat))

                # Bonferroni correction
                if p_outlier < 0.05 / n:
                    outlier_indices.append(i)

        # Re-estimate after removing outliers
        if outlier_indices:
            mask = np.ones(n, dtype=bool)
            mask[outlier_indices] = False
            bx_clean = bx[mask]
            by_clean = by[mask]
            sx_clean = sx[mask]
            sy_clean = sy[mask]
            result = self._ivw(bx_clean, by_clean, sx_clean, sy_clean)
            result.method = "MR-PRESSO"
            result.outlier_indices = outlier_indices
            logger.info("MR-PRESSO removed %d outlier(s)", len(outlier_indices))
        else:
            result = ivw_result
            result.method = "MR-PRESSO"

        return result

    # -- Main API -----------------------------------------------------------

    def run_mr(
        self,
        instruments: list[MRInstrument],
        method: str = "ivw",
    ) -> MRResult:
        """Run Mendelian randomization analysis."""
        valid, warnings = self.validate_instruments(instruments)
        if not valid:
            raise CausalModelError("No valid instruments after filtering")
        for w in warnings:
            logger.warning(w)

        bx, by, sx, sy = self._extract_arrays(valid)

        if method == "ivw":
            return self._ivw(bx, by, sx, sy)
        elif method == "egger":
            return self.mr_egger(bx, by, sx, sy)
        elif method == "weighted_median":
            return self._weighted_median(bx, by, sx, sy)
        elif method == "presso":
            return self.detect_pleiotropy(valid)
        else:
            raise CausalModelError(f"Unknown MR method: {method}")

    def sensitivity_analysis(
        self, instruments: list[MRInstrument]
    ) -> MRSensitivity:
        """Run comprehensive sensitivity analysis across methods."""
        valid, _ = self.validate_instruments(instruments)
        if len(valid) < 3:
            raise CausalModelError("Need at least 3 valid instruments for sensitivity analysis")

        bx, by, sx, sy = self._extract_arrays(valid)

        ivw = self._ivw(bx, by, sx, sy)
        egger = self.mr_egger(bx, by, sx, sy)
        median = self._weighted_median(bx, by, sx, sy)

        modo = None
        if len(valid) >= 4:
            try:
                modo = self.detect_pleiotropy(valid)
            except Exception as e:
                logger.warning("MR-PRESSO failed: %s", e)

        # Check consistency across methods
        estimates = [ivw.estimate, egger.estimate, median.estimate]
        if modo:
            estimates.append(modo.estimate)

        est_range = max(estimates) - min(estimates)
        avg_se = np.mean([ivw.se, egger.se, median.se])
        is_consistent = est_range < 2 * avg_se  # Estimates within ~2 SE of each other

        # Check for pleiotropy via Egger intercept
        pleiotropy = (
            egger.intercept_pvalue is not None
            and egger.intercept_pvalue < 0.05
        )

        outliers = modo is not None and len(modo.outlier_indices) > 0

        direction = "increase" if ivw.estimate > 0 else "decrease"
        summary = (
            f"IVW estimate: {ivw.estimate:.3f} (p={ivw.p_value:.2e}). "
            f"{'Consistent' if is_consistent else 'INCONSISTENT'} across methods. "
        )
        if pleiotropy:
            summary += "Pleiotropy detected via MR-Egger intercept. "
        if outliers and modo:
            summary += f"{len(modo.outlier_indices)} outlier(s) detected by MR-PRESSO. "
        summary += (
            f"Exposure appears to causally {direction} the outcome "
            f"(weighted median: {median.estimate:.3f}, "
            f"Egger: {egger.estimate:.3f})."
        )

        return MRSensitivity(
            ivw_result=ivw,
            egger_result=egger,
            median_result=median,
            modo_result=modo,
            is_consistent=is_consistent,
            pleiotropy_detected=pleiotropy,
            outliers_detected=outliers,
            summary=summary,
        )

    def steiger_test(
        self, instruments: list[MRInstrument], n_exposure: int, n_outcome: int,
    ) -> dict[str, Any]:
        """Steiger directionality test: does the instrument explain more
        variance in the exposure than the outcome?"""
        bx, by, sx, sy = self._extract_arrays(instruments)

        # R-squared for exposure and outcome
        r2_exposure = np.sum(2 * instruments[0].eaf * (1 - instruments[0].eaf) * bx ** 2
                             if hasattr(instruments[0], 'eaf') else bx ** 2)
        r2_outcome = np.sum(2 * instruments[0].eaf * (1 - instruments[0].eaf) * by ** 2
                            if hasattr(instruments[0], 'eaf') else by ** 2)

        r2_exposure = min(r2_exposure, 0.99)
        r2_outcome = min(r2_outcome, 0.99)

        # Steiger Z-test
        z_exp = 0.5 * np.log((1 + np.sqrt(r2_exposure)) / (1 - np.sqrt(r2_exposure) + 1e-15))
        z_out = 0.5 * np.log((1 + np.sqrt(r2_outcome)) / (1 - np.sqrt(r2_outcome) + 1e-15))

        se_diff = np.sqrt(1 / max(n_exposure - 3, 1) + 1 / max(n_outcome - 3, 1))
        z_stat = (z_exp - z_out) / max(se_diff, 1e-15)
        p_value = float(1 - stats.norm.cdf(z_stat))

        correct_direction = r2_exposure > r2_outcome

        return {
            "r2_exposure": float(r2_exposure),
            "r2_outcome": float(r2_outcome),
            "correct_direction": correct_direction,
            "z_statistic": float(z_stat),
            "p_value": p_value,
            "interpretation": (
                "Correct causal direction confirmed"
                if correct_direction
                else "WARNING: Instrument explains more outcome variance; "
                     "consider reverse causation"
            ),
        }
