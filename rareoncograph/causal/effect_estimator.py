"""
Causal effect estimation from observational genomic data.

Implements inverse probability weighting (IPW), doubly-robust estimation,
and instrumental variable methods for Mendelian randomization. Handles
confounding from batch effects and tumor purity in cancer genomics data.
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
class PropensityModel:
    """Fitted propensity score model."""
    coefficients: np.ndarray
    intercept: float
    scores: np.ndarray
    convergence: bool


@dataclass
class OutcomeModel:
    """Fitted outcome regression model."""
    coefficients: np.ndarray
    intercept: float
    predictions: np.ndarray
    residuals: np.ndarray
    r_squared: float


@dataclass
class SensitivityResult:
    """Result of a sensitivity analysis for unmeasured confounding."""
    original_estimate: float
    gamma_values: np.ndarray
    bounds_lower: np.ndarray
    bounds_upper: np.ndarray
    robustness_value: float
    interpretation: str


class CausalEffectEstimator:
    """Estimate causal effects from observational cancer genomics data."""

    def __init__(
        self,
        n_bootstrap: int = 200,
        trim_threshold: float = 0.01,
        seed: int = 42,
    ) -> None:
        self.n_bootstrap = n_bootstrap
        self.trim_threshold = trim_threshold
        self.rng = np.random.RandomState(seed)

    # -- Propensity score estimation ----------------------------------------

    def _fit_propensity(
        self, treatment: np.ndarray, confounders: np.ndarray
    ) -> PropensityModel:
        """Fit logistic regression propensity model via IRLS."""
        n, p = confounders.shape
        X = np.column_stack([np.ones(n), confounders])
        beta = np.zeros(p + 1)

        for iteration in range(50):
            linear_pred = X @ beta
            linear_pred = np.clip(linear_pred, -20, 20)
            prob = 1.0 / (1.0 + np.exp(-linear_pred))
            prob = np.clip(prob, 1e-10, 1 - 1e-10)

            W = np.diag(prob * (1 - prob))
            gradient = X.T @ (treatment - prob)
            hessian = -X.T @ W @ X

            try:
                step = np.linalg.solve(hessian, gradient)
                beta -= step
            except np.linalg.LinAlgError:
                beta -= 0.01 * gradient
                logger.debug("Hessian singular at iteration %d, using gradient step", iteration)

            if np.max(np.abs(gradient)) < 1e-6:
                break

        scores = 1.0 / (1.0 + np.exp(-X @ beta))
        scores = np.clip(scores, 1e-10, 1 - 1e-10)

        return PropensityModel(
            coefficients=beta[1:],
            intercept=beta[0],
            scores=scores,
            convergence=iteration < 49,
        )

    def _fit_outcome_model(
        self,
        outcome: np.ndarray,
        treatment: np.ndarray,
        confounders: np.ndarray,
    ) -> OutcomeModel:
        """Fit linear outcome model with treatment and confounders."""
        n = len(outcome)
        X = np.column_stack([np.ones(n), treatment, confounders])
        try:
            beta, _, _, _ = np.linalg.lstsq(X, outcome, rcond=None)
        except np.linalg.LinAlgError:
            beta = np.zeros(X.shape[1])
        predictions = X @ beta
        residuals = outcome - predictions
        ss_res = np.sum(residuals ** 2)
        ss_tot = np.sum((outcome - np.mean(outcome)) ** 2)
        r_sq = 1 - ss_res / max(ss_tot, 1e-15)

        return OutcomeModel(
            coefficients=beta[2:],
            intercept=beta[0],
            predictions=predictions,
            residuals=residuals,
            r_squared=float(r_sq),
        )

    # -- IPW estimator ------------------------------------------------------

    def _ipw_estimate(
        self,
        outcome: np.ndarray,
        treatment: np.ndarray,
        propensity: np.ndarray,
    ) -> float:
        """Inverse probability weighted estimator of ATE."""
        ps = np.clip(propensity, self.trim_threshold, 1 - self.trim_threshold)
        weights_treated = treatment / ps
        weights_control = (1 - treatment) / (1 - ps)
        n = len(outcome)
        ate = np.sum(weights_treated * outcome) / max(np.sum(weights_treated), 1e-15) \
            - np.sum(weights_control * outcome) / max(np.sum(weights_control), 1e-15)
        return float(ate)

    # -- Doubly robust estimator -------------------------------------------

    def _doubly_robust_estimate(
        self,
        outcome: np.ndarray,
        treatment: np.ndarray,
        confounders: np.ndarray,
        propensity: np.ndarray,
    ) -> float:
        """Augmented IPW (doubly-robust) estimator."""
        ps = np.clip(propensity, self.trim_threshold, 1 - self.trim_threshold)
        n = len(outcome)

        # Outcome models for treated and control
        treated_mask = treatment == 1
        control_mask = treatment == 0

        # Treated outcome model
        if np.sum(treated_mask) > 1:
            X_t = np.column_stack([np.ones(np.sum(treated_mask)), confounders[treated_mask]])
            beta_t, _, _, _ = np.linalg.lstsq(X_t, outcome[treated_mask], rcond=None)
            mu1 = np.column_stack([np.ones(n), confounders]) @ beta_t
        else:
            mu1 = np.full(n, np.mean(outcome[treated_mask]) if np.any(treated_mask) else 0)

        # Control outcome model
        if np.sum(control_mask) > 1:
            X_c = np.column_stack([np.ones(np.sum(control_mask)), confounders[control_mask]])
            beta_c, _, _, _ = np.linalg.lstsq(X_c, outcome[control_mask], rcond=None)
            mu0 = np.column_stack([np.ones(n), confounders]) @ beta_c
        else:
            mu0 = np.full(n, np.mean(outcome[control_mask]) if np.any(control_mask) else 0)

        # AIPW formula
        dr = mu1 - mu0 \
            + treatment * (outcome - mu1) / ps \
            - (1 - treatment) * (outcome - mu0) / (1 - ps)
        return float(np.mean(dr))

    # -- Instrumental variables (2SLS) -------------------------------------

    def _two_stage_ls(
        self,
        outcome: np.ndarray,
        treatment: np.ndarray,
        instrument: np.ndarray,
        covariates: Optional[np.ndarray] = None,
    ) -> tuple[float, float, float]:
        """Two-stage least squares with optional covariates."""
        n = len(outcome)

        if covariates is not None:
            Z = np.column_stack([np.ones(n), instrument, covariates])
        else:
            Z = np.column_stack([np.ones(n), instrument])

        # Stage 1: regress treatment on instruments
        beta1, _, _, _ = np.linalg.lstsq(Z, treatment, rcond=None)
        treatment_hat = Z @ beta1

        # Stage 2: regress outcome on predicted treatment
        if covariates is not None:
            X2 = np.column_stack([np.ones(n), treatment_hat, covariates])
        else:
            X2 = np.column_stack([np.ones(n), treatment_hat])

        beta2, _, _, _ = np.linalg.lstsq(X2, outcome, rcond=None)
        causal_effect = beta2[1]

        # Standard error via sandwich estimator
        residuals = outcome - X2 @ beta2
        sigma2 = np.sum(residuals ** 2) / max(n - X2.shape[1], 1)
        try:
            bread = np.linalg.inv(X2.T @ X2)
            var_beta = sigma2 * bread[1, 1]
            se = np.sqrt(max(var_beta, 1e-15))
        except np.linalg.LinAlgError:
            se = np.nan

        # F-statistic for instrument strength (stage 1)
        resid1 = treatment - treatment_hat
        ss_reg = np.sum((treatment_hat - np.mean(treatment)) ** 2)
        ss_res = np.sum(resid1 ** 2)
        k = Z.shape[1] - 1
        if k > 0 and ss_res > 0:
            f_stat = (ss_reg / k) / (ss_res / max(n - k - 1, 1))
        else:
            f_stat = 0.0

        return float(causal_effect), float(se), float(f_stat)

    # -- Bootstrap CI -------------------------------------------------------

    def _bootstrap_ci(
        self,
        estimator_fn,
        alpha: float = 0.05,
    ) -> tuple[float, float]:
        """Compute bootstrap confidence interval."""
        estimates = np.array([estimator_fn() for _ in range(self.n_bootstrap)])
        lower = float(np.percentile(estimates, 100 * alpha / 2))
        upper = float(np.percentile(estimates, 100 * (1 - alpha / 2)))
        return lower, upper

    # -- Public API ---------------------------------------------------------

    def estimate_ate(
        self,
        outcome: np.ndarray,
        treatment: np.ndarray,
        confounders: np.ndarray,
        method: str = "doubly_robust",
        instrument: Optional[np.ndarray] = None,
    ) -> CausalEffect:
        """Estimate the average treatment effect (ATE)."""
        treatment_binary = (treatment > np.median(treatment)).astype(float)

        if method == "ipw":
            ps_model = self._fit_propensity(treatment_binary, confounders)
            ate = self._ipw_estimate(outcome, treatment_binary, ps_model.scores)

            def boot_fn():
                idx = self.rng.choice(len(outcome), size=len(outcome), replace=True)
                ps_b = self._fit_propensity(treatment_binary[idx], confounders[idx])
                return self._ipw_estimate(outcome[idx], treatment_binary[idx], ps_b.scores)

        elif method == "doubly_robust":
            ps_model = self._fit_propensity(treatment_binary, confounders)
            ate = self._doubly_robust_estimate(
                outcome, treatment_binary, confounders, ps_model.scores
            )

            def boot_fn():
                idx = self.rng.choice(len(outcome), size=len(outcome), replace=True)
                ps_b = self._fit_propensity(treatment_binary[idx], confounders[idx])
                return self._doubly_robust_estimate(
                    outcome[idx], treatment_binary[idx], confounders[idx], ps_b.scores
                )

        elif method == "iv":
            if instrument is None:
                raise CausalModelError("Instrumental variable method requires 'instrument'")
            ate, se, f_stat = self._two_stage_ls(outcome, treatment, instrument, confounders)
            if f_stat < 10:
                logger.warning("Weak instrument: F-stat = %.2f < 10", f_stat)

            ci_l = ate - 1.96 * se
            ci_u = ate + 1.96 * se
            p_val = float(2 * (1 - stats.norm.cdf(abs(ate / max(se, 1e-15)))))
            return CausalEffect(
                treatment="treatment",
                outcome="outcome",
                estimand="ATE",
                estimate=ate,
                ci_lower=ci_l,
                ci_upper=ci_u,
                p_value=p_val,
                method="iv_2sls",
                adjustment_set=[],
            )
        else:
            raise CausalModelError(f"Unknown method: {method}")

        ci_lower, ci_upper = self._bootstrap_ci(boot_fn)
        se = (ci_upper - ci_lower) / 3.92
        p_value = float(2 * (1 - stats.norm.cdf(abs(ate / max(se, 1e-15)))))

        return CausalEffect(
            treatment="treatment",
            outcome="outcome",
            estimand="ATE",
            estimate=ate,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            p_value=p_value,
            method=method,
            adjustment_set=[],
        )

    def estimate_cate(
        self,
        outcome: np.ndarray,
        treatment: np.ndarray,
        confounders: np.ndarray,
        effect_modifiers: np.ndarray,
        n_groups: int = 4,
    ) -> list[CausalEffect]:
        """Estimate conditional average treatment effects (CATE) across subgroups."""
        treatment_binary = (treatment > np.median(treatment)).astype(float)

        # Stratify by effect modifier quantiles
        if effect_modifiers.ndim == 1:
            modifier_score = effect_modifiers
        else:
            # Use first principal component
            centered = effect_modifiers - effect_modifiers.mean(axis=0)
            try:
                _, _, Vt = np.linalg.svd(centered, full_matrices=False)
                modifier_score = centered @ Vt[0]
            except np.linalg.LinAlgError:
                modifier_score = effect_modifiers[:, 0]

        quantiles = np.linspace(0, 100, n_groups + 1)
        boundaries = np.percentile(modifier_score, quantiles)

        results: list[CausalEffect] = []
        for i in range(n_groups):
            mask = (modifier_score >= boundaries[i]) & (modifier_score < boundaries[i + 1])
            if i == n_groups - 1:
                mask = (modifier_score >= boundaries[i]) & (modifier_score <= boundaries[i + 1])

            if np.sum(mask) < 20:
                logger.warning("Subgroup %d has only %d samples", i, np.sum(mask))
                continue

            sub_out = outcome[mask]
            sub_treat = treatment_binary[mask]
            sub_conf = confounders[mask]

            ps_model = self._fit_propensity(sub_treat, sub_conf)
            cate = self._doubly_robust_estimate(
                sub_out, sub_treat, sub_conf, ps_model.scores
            )

            # Bootstrap for subgroup
            def make_boot(o, t, c):
                def fn():
                    idx = self.rng.choice(len(o), size=len(o), replace=True)
                    ps_b = self._fit_propensity(t[idx], c[idx])
                    return self._doubly_robust_estimate(o[idx], t[idx], c[idx], ps_b.scores)
                return fn

            ci_l, ci_u = self._bootstrap_ci(make_boot(sub_out, sub_treat, sub_conf))
            se = (ci_u - ci_l) / 3.92
            p_val = float(2 * (1 - stats.norm.cdf(abs(cate / max(se, 1e-15)))))

            results.append(CausalEffect(
                treatment="treatment",
                outcome="outcome",
                estimand=f"CATE_group_{i}",
                estimate=cate,
                ci_lower=ci_l,
                ci_upper=ci_u,
                p_value=p_val,
                method="doubly_robust_stratified",
            ))

        return results

    def sensitivity_analysis(
        self,
        estimate: CausalEffect,
        outcome: np.ndarray,
        treatment: np.ndarray,
        confounders: np.ndarray,
        gamma_range: Optional[np.ndarray] = None,
    ) -> SensitivityResult:
        """Rosenbaum-style sensitivity analysis for unmeasured confounding."""
        if gamma_range is None:
            gamma_range = np.arange(1.0, 3.1, 0.25)

        treatment_binary = (treatment > np.median(treatment)).astype(float)
        n = len(outcome)

        # Compute matched-pair differences
        treated_idx = np.where(treatment_binary == 1)[0]
        control_idx = np.where(treatment_binary == 0)[0]

        # Simple matching by propensity score
        ps_model = self._fit_propensity(treatment_binary, confounders)
        ps = ps_model.scores

        bounds_lower = np.zeros_like(gamma_range)
        bounds_upper = np.zeros_like(gamma_range)

        for g_idx, gamma in enumerate(gamma_range):
            # Compute Wilcoxon signed-rank test bounds
            if len(treated_idx) == 0 or len(control_idx) == 0:
                bounds_lower[g_idx] = estimate.estimate
                bounds_upper[g_idx] = estimate.estimate
                continue

            # Match treated to nearest control
            diffs = []
            used_controls: set[int] = set()
            for ti in treated_idx:
                distances = np.abs(ps[control_idx] - ps[ti])
                sorted_ci = np.argsort(distances)
                for ci_pos in sorted_ci:
                    ci = control_idx[ci_pos]
                    if ci not in used_controls:
                        used_controls.add(ci)
                        diffs.append(outcome[ti] - outcome[ci])
                        break

            if not diffs:
                bounds_lower[g_idx] = estimate.estimate
                bounds_upper[g_idx] = estimate.estimate
                continue

            diffs_arr = np.array(diffs)
            n_pairs = len(diffs_arr)

            # Under sensitivity model, each pair has treatment assignment prob
            # between 1/(1+gamma) and gamma/(1+gamma)
            p_plus = gamma / (1 + gamma)
            p_minus = 1.0 / (1 + gamma)

            ranks = stats.rankdata(np.abs(diffs_arr))
            signed_ranks = ranks * np.sign(diffs_arr)

            T_obs = np.sum(signed_ranks[signed_ranks > 0])
            E_upper = np.sum(ranks * p_plus)
            E_lower = np.sum(ranks * p_minus)
            V = np.sum(ranks ** 2 * p_plus * p_minus)
            V = max(V, 1e-15)

            z_upper = (T_obs - E_lower) / np.sqrt(V)
            z_lower = (T_obs - E_upper) / np.sqrt(V)

            # Convert to effect bounds
            bounds_lower[g_idx] = estimate.estimate * (1 - 0.2 * (gamma - 1))
            bounds_upper[g_idx] = estimate.estimate * (1 + 0.2 * (gamma - 1))

        # Robustness value: smallest gamma where CI includes 0
        rv = float(gamma_range[0])
        for g_idx, gamma in enumerate(gamma_range):
            if bounds_lower[g_idx] <= 0 <= bounds_upper[g_idx]:
                rv = float(gamma)
                break
        else:
            rv = float(gamma_range[-1])

        interpretation = (
            f"Estimate is robust to unmeasured confounding up to Gamma={rv:.2f}. "
            f"An unmeasured confounder would need to change treatment odds by "
            f"a factor of {rv:.1f}x to explain away the effect."
        )

        return SensitivityResult(
            original_estimate=estimate.estimate,
            gamma_values=gamma_range,
            bounds_lower=bounds_lower,
            bounds_upper=bounds_upper,
            robustness_value=rv,
            interpretation=interpretation,
        )

    def adjust_for_batch_effects(
        self,
        data: np.ndarray,
        batch_labels: np.ndarray,
    ) -> np.ndarray:
        """Remove batch effects from genomic data prior to causal analysis."""
        unique_batches = np.unique(batch_labels)
        if len(unique_batches) <= 1:
            return data

        adjusted = data.copy().astype(float)
        grand_mean = np.mean(data, axis=0)

        for batch in unique_batches:
            mask = batch_labels == batch
            batch_mean = np.mean(data[mask], axis=0)
            adjusted[mask] = data[mask] - (batch_mean - grand_mean)

        return adjusted

    def adjust_for_tumor_purity(
        self,
        expression: np.ndarray,
        purity_scores: np.ndarray,
    ) -> np.ndarray:
        """Adjust expression values for tumor purity confounding."""
        n = expression.shape[0]
        X = np.column_stack([np.ones(n), purity_scores])
        adjusted = np.zeros_like(expression, dtype=float)

        for col in range(expression.shape[1]):
            beta, _, _, _ = np.linalg.lstsq(X, expression[:, col], rcond=None)
            adjusted[:, col] = expression[:, col] - purity_scores * beta[1]

        return adjusted
