"""
Synthetic Control Arm for RareOncoGraph Real-World Evidence Engine.

Generates synthetic control arms for single-arm rare cancer trials using
inverse probability of treatment weighting (IPTW), dynamic power priors,
propensity-weighted survival comparison, and sensitivity analysis for
unmeasured confounders.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
from scipy import optimize as sp_opt
from scipy import stats as sp_stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from rareoncograph.exceptions import (
    DataTransformError,
    DataValidationError,
    RareOncoGraphError,
)
from rareoncograph.types import ConfidenceScore

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Result models
# ---------------------------------------------------------------------------


@dataclass
class SyntheticArmResult:
    """Result of synthetic control arm construction."""
    n_trial: int = 0
    n_external: int = 0
    n_effective: float = 0.0
    iptw_weights: np.ndarray = field(default_factory=lambda: np.array([]))
    weighted_survival_times: np.ndarray = field(default_factory=lambda: np.array([]))
    weighted_events: np.ndarray = field(default_factory=lambda: np.array([]))
    covariate_balance: dict[str, float] = field(default_factory=dict)
    max_weight: float = 0.0
    trimmed_count: int = 0
    overlap_coefficient: float = 0.0


@dataclass
class IPTWResult:
    """Inverse probability of treatment weights."""
    weights: np.ndarray = field(default_factory=lambda: np.array([]))
    propensity_scores: np.ndarray = field(default_factory=lambda: np.array([]))
    effective_sample_size: float = 0.0
    max_weight: float = 0.0
    mean_weight: float = 0.0
    trimmed_count: int = 0


@dataclass
class PowerPriorResult:
    """Dynamic power prior result."""
    a0: float = 0.0  # discount parameter
    effective_historical_n: float = 0.0
    posterior_mean: float = 0.0
    posterior_variance: float = 0.0
    credible_interval: tuple[float, float] = (0.0, 0.0)
    kl_divergence: float = 0.0
    compatible: bool = True


@dataclass
class TrialComparisonResult:
    """Comparison of trial arm vs. synthetic control."""
    trial_median_months: Optional[float] = None
    synthetic_median_months: Optional[float] = None
    hazard_ratio: float = 1.0
    hr_ci_lower: float = 1.0
    hr_ci_upper: float = 1.0
    logrank_p: float = 1.0
    rmst_difference: float = 0.0
    rmst_ci: tuple[float, float] = (0.0, 0.0)
    effective_n_synthetic: float = 0.0
    overall_quality_score: ConfidenceScore = 0.0


@dataclass
class SensitivityResult:
    """Sensitivity analysis for unmeasured confounding."""
    gamma_values: list[float] = field(default_factory=list)
    hr_lower_bounds: list[float] = field(default_factory=list)
    hr_upper_bounds: list[float] = field(default_factory=list)
    p_value_bounds: list[float] = field(default_factory=list)
    tipping_gamma: Optional[float] = None
    robust: bool = True
    e_value: float = 1.0


# ---------------------------------------------------------------------------
# SyntheticControlArm
# ---------------------------------------------------------------------------


class SyntheticControlArm:
    """Generate synthetic control arms for single-arm rare cancer trials."""

    def __init__(
        self,
        *,
        weight_cap: float = 10.0,
        trim_percentile: float = 99.0,
        alpha: float = 0.05,
        random_state: int = 42,
    ) -> None:
        self._weight_cap = weight_cap
        self._trim_pct = trim_percentile
        self._alpha = alpha
        self._rng = np.random.RandomState(random_state)

    # ------------------------------------------------------------------
    # Construct synthetic arm
    # ------------------------------------------------------------------

    def construct_synthetic_arm(
        self,
        trial_covariates: np.ndarray,
        external_covariates: np.ndarray,
        external_times: np.ndarray,
        external_events: np.ndarray,
        *,
        covariate_names: Optional[list[str]] = None,
    ) -> SyntheticArmResult:
        """Build a synthetic control arm from external real-world data."""
        X_trial = np.asarray(trial_covariates, dtype=np.float64)
        X_ext = np.asarray(external_covariates, dtype=np.float64)
        t_ext = np.asarray(external_times, dtype=np.float64).ravel()
        e_ext = np.asarray(external_events, dtype=np.int32).ravel()

        if X_trial.ndim == 1:
            X_trial = X_trial.reshape(-1, 1)
        if X_ext.ndim == 1:
            X_ext = X_ext.reshape(-1, 1)

        n_trial, p = X_trial.shape
        n_ext = X_ext.shape[0]

        if X_ext.shape[1] != p:
            raise DataValidationError("Trial and external covariate dimensions must match")
        if n_ext != len(t_ext) or n_ext != len(e_ext):
            raise DataValidationError("External data arrays must have same length")

        iptw = self.iptw_weights(X_trial, X_ext)

        weighted_times = t_ext.copy()
        weighted_events = e_ext.copy()

        names = covariate_names or [f"X{i}" for i in range(p)]
        balance = self._assess_balance(X_trial, X_ext, iptw.weights, names)

        overlap = self._overlap_coefficient(X_trial, X_ext)

        return SyntheticArmResult(
            n_trial=n_trial,
            n_external=n_ext,
            n_effective=iptw.effective_sample_size,
            iptw_weights=iptw.weights,
            weighted_survival_times=weighted_times,
            weighted_events=weighted_events,
            covariate_balance=balance,
            max_weight=iptw.max_weight,
            trimmed_count=iptw.trimmed_count,
            overlap_coefficient=overlap,
        )

    # ------------------------------------------------------------------
    # IPTW weights
    # ------------------------------------------------------------------

    def iptw_weights(
        self,
        trial_covariates: np.ndarray,
        external_covariates: np.ndarray,
    ) -> IPTWResult:
        """Compute inverse probability of treatment weights for external data."""
        X_trial = np.asarray(trial_covariates, dtype=np.float64)
        X_ext = np.asarray(external_covariates, dtype=np.float64)

        if X_trial.ndim == 1:
            X_trial = X_trial.reshape(-1, 1)
        if X_ext.ndim == 1:
            X_ext = X_ext.reshape(-1, 1)

        n_t = X_trial.shape[0]
        n_e = X_ext.shape[0]

        X_all = np.vstack([X_trial, X_ext])
        y_all = np.concatenate([np.ones(n_t), np.zeros(n_e)])

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_all)

        lr = LogisticRegression(
            max_iter=2000, solver="lbfgs", C=1.0,
            random_state=self._rng.randint(0, 2**31),
        )
        lr.fit(X_scaled, y_all)
        ps_all = lr.predict_proba(X_scaled)[:, 1]

        ps_ext = ps_all[n_t:]
        ps_ext = np.clip(ps_ext, 0.01, 0.99)

        raw_weights = ps_ext / (1 - ps_ext)

        cap = np.percentile(raw_weights, self._trim_pct)
        cap = min(cap, self._weight_cap)
        trimmed = int(np.sum(raw_weights > cap))
        weights = np.minimum(raw_weights, cap)

        weights = weights / np.sum(weights) * n_e

        ess = float(np.sum(weights) ** 2 / np.sum(weights ** 2))

        return IPTWResult(
            weights=weights,
            propensity_scores=ps_ext,
            effective_sample_size=round(ess, 1),
            max_weight=float(np.max(weights)),
            mean_weight=float(np.mean(weights)),
            trimmed_count=trimmed,
        )

    # ------------------------------------------------------------------
    # Dynamic power prior
    # ------------------------------------------------------------------

    def dynamic_power_prior(
        self,
        historical_data: np.ndarray,
        historical_events: np.ndarray,
        current_data: np.ndarray,
        current_events: np.ndarray,
        *,
        grid_size: int = 100,
    ) -> PowerPriorResult:
        """Compute dynamic power prior for borrowing historical control data."""
        h_times = np.asarray(historical_data, dtype=np.float64).ravel()
        h_events = np.asarray(historical_events, dtype=np.int32).ravel()
        c_times = np.asarray(current_data, dtype=np.float64).ravel()
        c_events = np.asarray(current_events, dtype=np.int32).ravel()

        n_h = len(h_times)
        n_c = len(c_times)

        d_h = float(np.sum(h_events))
        s_h = float(np.sum(h_times))
        d_c = float(np.sum(c_events))
        s_c = float(np.sum(c_times))

        a0_grid = np.linspace(0.0, 1.0, grid_size)
        log_marginals = np.zeros(grid_size)

        for i, a0 in enumerate(a0_grid):
            alpha_post = 0.01 + a0 * d_h + d_c
            beta_post = 0.01 + a0 * s_h + s_c
            log_marginals[i] = (
                alpha_post * np.log(beta_post + 1e-16)
                - self._log_gamma(alpha_post)
                + self._log_gamma(0.01 + a0 * d_h)
                - (0.01 + a0 * d_h) * np.log(0.01 + a0 * s_h + 1e-16)
            )

        log_marginals -= np.max(log_marginals)
        posterior_a0 = np.exp(log_marginals)
        posterior_a0 /= np.trapz(posterior_a0, a0_grid) + 1e-16

        a0_hat = float(np.sum(a0_grid * posterior_a0) / (np.sum(posterior_a0) + 1e-16))
        a0_hat = np.clip(a0_hat, 0.0, 1.0)

        alpha_final = 0.01 + a0_hat * d_h + d_c
        beta_final = 0.01 + a0_hat * s_h + s_c

        post_mean = alpha_final / beta_final if beta_final > 0 else 0.0
        post_var = alpha_final / (beta_final ** 2) if beta_final > 0 else 1.0

        z = sp_stats.norm.ppf(1 - self._alpha / 2)
        ci = (
            round(max(0, post_mean - z * np.sqrt(post_var)), 6),
            round(post_mean + z * np.sqrt(post_var), 6),
        )

        rate_h = d_h / s_h if s_h > 0 else 0
        rate_c = d_c / s_c if s_c > 0 else 0
        kl = self._kl_exponential(rate_h, rate_c)

        compatible = kl < 0.5

        return PowerPriorResult(
            a0=round(a0_hat, 4),
            effective_historical_n=round(a0_hat * n_h, 1),
            posterior_mean=round(post_mean, 6),
            posterior_variance=round(post_var, 8),
            credible_interval=ci,
            kl_divergence=round(kl, 4),
            compatible=compatible,
        )

    # ------------------------------------------------------------------
    # Trial vs synthetic comparison
    # ------------------------------------------------------------------

    def compare_trial_to_synthetic(
        self,
        trial_times: np.ndarray,
        trial_events: np.ndarray,
        synthetic_arm: SyntheticArmResult,
        *,
        tau: Optional[float] = None,
    ) -> TrialComparisonResult:
        """Compare trial outcomes against synthetic control arm."""
        t_trial = np.asarray(trial_times, dtype=np.float64).ravel()
        e_trial = np.asarray(trial_events, dtype=np.int32).ravel()
        t_ext = synthetic_arm.weighted_survival_times
        e_ext = synthetic_arm.weighted_events
        w_ext = synthetic_arm.iptw_weights

        median_trial = self._weighted_median_survival(t_trial, e_trial, np.ones(len(t_trial)))
        median_synth = self._weighted_median_survival(t_ext, e_ext, w_ext)

        hr, hr_lo, hr_hi = self._weighted_cox_hr(
            t_trial, e_trial, t_ext, e_ext, w_ext
        )

        lr_stat, lr_p = self._weighted_logrank(t_trial, e_trial, t_ext, e_ext, w_ext)

        tau_val = tau or float(min(np.max(t_trial), np.max(t_ext)))
        rmst_t = self._compute_rmst(t_trial, e_trial, np.ones(len(t_trial)), tau_val)
        rmst_s = self._compute_rmst(t_ext, e_ext, w_ext, tau_val)
        rmst_diff = rmst_t - rmst_s

        se_rmst = np.sqrt(0.5 * (tau_val / max(len(t_trial), 1) + tau_val / max(synthetic_arm.n_effective, 1)))
        z = sp_stats.norm.ppf(1 - self._alpha / 2)
        rmst_ci = (round(rmst_diff - z * se_rmst, 3), round(rmst_diff + z * se_rmst, 3))

        quality = self._compute_quality_score(synthetic_arm, hr, lr_p)

        return TrialComparisonResult(
            trial_median_months=round(median_trial, 2) if median_trial else None,
            synthetic_median_months=round(median_synth, 2) if median_synth else None,
            hazard_ratio=round(hr, 4),
            hr_ci_lower=round(hr_lo, 4),
            hr_ci_upper=round(hr_hi, 4),
            logrank_p=round(lr_p, 6),
            rmst_difference=round(rmst_diff, 3),
            rmst_ci=rmst_ci,
            effective_n_synthetic=synthetic_arm.n_effective,
            overall_quality_score=quality,
        )

    # ------------------------------------------------------------------
    # Sensitivity to unmeasured confounding
    # ------------------------------------------------------------------

    def sensitivity_to_unmeasured_confounding(
        self,
        observed_hr: float,
        observed_ci_lower: float,
        observed_ci_upper: float,
        *,
        gamma_range: tuple[float, float] = (1.0, 3.0),
        n_points: int = 20,
    ) -> SensitivityResult:
        """Rosenbaum-style sensitivity analysis for unmeasured confounders."""
        if observed_hr <= 0 or observed_ci_lower <= 0:
            raise DataValidationError("HR and CI bounds must be positive")

        gammas = np.linspace(gamma_range[0], gamma_range[1], n_points).tolist()

        log_hr = np.log(observed_hr)
        log_ci_lo = np.log(observed_ci_lower)
        log_ci_hi = np.log(observed_ci_upper)

        hr_lowers: list[float] = []
        hr_uppers: list[float] = []
        p_bounds: list[float] = []
        tipping: Optional[float] = None

        for gamma in gammas:
            log_bias = np.log(gamma)
            adjusted_lo = np.exp(log_ci_lo - log_bias)
            adjusted_hi = np.exp(log_ci_hi + log_bias)
            hr_lowers.append(round(float(adjusted_lo), 4))
            hr_uppers.append(round(float(adjusted_hi), 4))

            se = (log_ci_hi - log_ci_lo) / (2 * 1.96)
            z_adjusted = abs(log_hr) / (se + log_bias) if (se + log_bias) > 0 else 0
            p_adj = float(2 * (1 - sp_stats.norm.cdf(z_adjusted)))
            p_bounds.append(round(p_adj, 6))

            if adjusted_lo <= 1.0 <= adjusted_hi and tipping is None:
                tipping = round(gamma, 3)

        e_value = float(observed_hr + np.sqrt(observed_hr * (observed_hr - 1))) if observed_hr > 1 else 1.0
        if observed_hr < 1:
            inv_hr = 1.0 / observed_hr
            e_value = float(inv_hr + np.sqrt(inv_hr * (inv_hr - 1)))
        e_value = round(e_value, 3)

        robust = tipping is None or tipping > 1.5

        return SensitivityResult(
            gamma_values=gammas,
            hr_lower_bounds=hr_lowers,
            hr_upper_bounds=hr_uppers,
            p_value_bounds=p_bounds,
            tipping_gamma=tipping,
            robust=robust,
            e_value=e_value,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _assess_balance(
        self,
        X_trial: np.ndarray,
        X_ext: np.ndarray,
        weights: np.ndarray,
        names: list[str],
    ) -> dict[str, float]:
        balance: dict[str, float] = {}
        for j, name in enumerate(names):
            mean_t = float(np.mean(X_trial[:, j]))
            w_sum = np.sum(weights)
            if w_sum > 0:
                mean_e = float(np.sum(weights * X_ext[:, j]) / w_sum)
            else:
                mean_e = float(np.mean(X_ext[:, j]))
            var_t = float(np.var(X_trial[:, j]))
            var_e = float(np.var(X_ext[:, j]))
            pooled = np.sqrt((var_t + var_e) / 2)
            smd = (mean_t - mean_e) / pooled if pooled > 0 else 0.0
            balance[name] = round(abs(smd), 4)
        return balance

    @staticmethod
    def _overlap_coefficient(X1: np.ndarray, X2: np.ndarray) -> float:
        if X1.shape[1] == 0:
            return 0.0
        overlaps = []
        for j in range(X1.shape[1]):
            combined = np.concatenate([X1[:, j], X2[:, j]])
            bins = np.linspace(np.min(combined), np.max(combined), 30)
            h1, _ = np.histogram(X1[:, j], bins=bins, density=True)
            h2, _ = np.histogram(X2[:, j], bins=bins, density=True)
            width = bins[1] - bins[0]
            overlap = float(np.sum(np.minimum(h1, h2)) * width)
            overlaps.append(min(overlap, 1.0))
        return round(float(np.mean(overlaps)), 4)

    @staticmethod
    def _weighted_median_survival(
        times: np.ndarray, events: np.ndarray, weights: np.ndarray
    ) -> Optional[float]:
        order = np.argsort(times)
        t = times[order]
        e = events[order]
        w = weights[order]

        total_w = np.sum(w)
        if total_w <= 0:
            return None

        surv = 1.0
        for i in range(len(t)):
            if e[i] == 1:
                n_at_risk = np.sum(w[i:])
                if n_at_risk > 0:
                    surv *= (1 - w[i] / n_at_risk)
                if surv <= 0.5:
                    return float(t[i])
        return None

    def _weighted_cox_hr(
        self,
        t_trial: np.ndarray, e_trial: np.ndarray,
        t_ext: np.ndarray, e_ext: np.ndarray,
        w_ext: np.ndarray,
    ) -> tuple[float, float, float]:
        all_t = np.concatenate([t_trial, t_ext])
        all_e = np.concatenate([e_trial, e_ext])
        group = np.concatenate([np.ones(len(t_trial)), np.zeros(len(t_ext))])
        all_w = np.concatenate([np.ones(len(t_trial)), w_ext])

        order = np.argsort(-all_t)
        all_t = all_t[order]
        all_e = all_e[order]
        group = group[order]
        all_w = all_w[order]

        beta = 0.0
        for _ in range(50):
            exp_beta_z = np.exp(beta * group)
            wex = all_w * exp_beta_z

            cum_wex = np.cumsum(wex)
            cum_wex_z = np.cumsum(wex * group)

            gradient = 0.0
            hessian = 0.0
            for i in range(len(all_t)):
                if all_e[i] == 0:
                    continue
                if cum_wex[i] <= 0:
                    continue
                z_bar = cum_wex_z[i] / cum_wex[i]
                gradient += all_w[i] * (group[i] - z_bar)
                hessian -= all_w[i] * (
                    (np.sum(wex[:i+1] * group[:i+1] ** 2) / cum_wex[i]) - z_bar ** 2
                )

            if abs(hessian) < 1e-12:
                break
            step = gradient / hessian
            beta -= step
            if abs(step) < 1e-9:
                break

        hr = np.exp(beta)
        se = 1.0 / np.sqrt(abs(hessian)) if abs(hessian) > 1e-12 else 1.0
        z = sp_stats.norm.ppf(1 - self._alpha / 2)
        return (
            float(hr),
            float(np.exp(beta - z * se)),
            float(np.exp(beta + z * se)),
        )

    @staticmethod
    def _weighted_logrank(
        t1: np.ndarray, e1: np.ndarray,
        t2: np.ndarray, e2: np.ndarray,
        w2: np.ndarray,
    ) -> tuple[float, float]:
        all_event_times = np.unique(np.concatenate([
            t1[e1 == 1], t2[e2 == 1]
        ]))
        all_event_times.sort()

        num = 0.0
        den = 0.0

        for ut in all_event_times:
            r1 = float(np.sum(t1 >= ut))
            r2 = float(np.sum(w2[t2 >= ut]))
            n = r1 + r2
            if n == 0:
                continue
            d1 = float(np.sum((t1 == ut) & (e1 == 1)))
            d2 = float(np.sum(w2[(t2 == ut) & (e2 == 1)]))
            d = d1 + d2
            exp1 = d * r1 / n
            num += d1 - exp1
            if n > 1:
                den += d * r1 * r2 * (n - d) / (n ** 2 * (n - 1))

        if den <= 0:
            return 0.0, 1.0
        stat = num ** 2 / den
        p = float(1 - sp_stats.chi2.cdf(stat, 1))
        return float(stat), p

    @staticmethod
    def _compute_rmst(
        times: np.ndarray, events: np.ndarray, weights: np.ndarray, tau: float
    ) -> float:
        order = np.argsort(times)
        t = times[order]
        e = events[order]
        w = weights[order]

        unique_t = np.unique(t[t <= tau])
        if len(unique_t) == 0:
            return 0.0

        surv = 1.0
        km_t = [0.0]
        km_s = [1.0]

        for ut in unique_t:
            mask = t == ut
            d = float(np.sum(w[mask] * e[mask]))
            n = float(np.sum(w[t >= ut]))
            if n > 0 and d > 0:
                surv *= (1 - d / n)
            km_t.append(float(ut))
            km_s.append(float(surv))

        if km_t[-1] < tau:
            km_t.append(tau)
            km_s.append(km_s[-1])

        return float(np.trapz(km_s, km_t))

    @staticmethod
    def _compute_quality_score(
        arm: SyntheticArmResult, hr: float, p_value: float
    ) -> ConfidenceScore:
        score = 1.0

        if arm.n_effective < 20:
            score *= 0.5
        elif arm.n_effective < 50:
            score *= 0.75

        if arm.overlap_coefficient < 0.3:
            score *= 0.5
        elif arm.overlap_coefficient < 0.6:
            score *= 0.75

        max_smd = max(arm.covariate_balance.values()) if arm.covariate_balance else 0
        if max_smd > 0.25:
            score *= 0.6
        elif max_smd > 0.1:
            score *= 0.85

        if arm.max_weight > 5:
            score *= 0.8

        return round(min(max(score, 0.0), 1.0), 3)

    @staticmethod
    def _log_gamma(x: float) -> float:
        if x <= 0:
            return 0.0
        from math import lgamma
        return lgamma(x)

    @staticmethod
    def _kl_exponential(rate1: float, rate2: float) -> float:
        if rate1 <= 0 or rate2 <= 0:
            return float("inf")
        return float(np.log(rate2 / rate1) + rate1 / rate2 - 1)
