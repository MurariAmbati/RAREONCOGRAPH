"""
ParameterSensitivityAnalyzer — global sensitivity analysis for digital twins.

Implements Sobol' indices (first-order and total), Morris elementary-effects
screening, and Partial Rank Correlation Coefficients (PRCC) to identify
which biological parameters most influence predicted outcomes.  Results
guide clinical data-collection priorities and model-reduction decisions.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np
from scipy.stats import spearmanr, rankdata

from rareoncograph.exceptions import RareOncoGraphError

logger = logging.getLogger(__name__)

ModelFn = Callable[[dict[str, float]], float]


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class ParameterRange:
    """Definition of a parameter and its uncertainty range."""
    name: str
    lower: float
    upper: float
    distribution: str = "uniform"  # uniform, normal, lognormal
    nominal: Optional[float] = None


@dataclass
class SobolResult:
    """Results from Sobol sensitivity analysis."""
    parameter_names: list[str]
    first_order: dict[str, float]
    total_order: dict[str, float]
    second_order: dict[tuple[str, str], float]
    n_samples: int
    confidence_intervals: dict[str, tuple[float, float]] = field(default_factory=dict)


@dataclass
class MorrisResult:
    """Results from Morris screening."""
    parameter_names: list[str]
    mu_star: dict[str, float]      # absolute mean of elementary effects
    sigma: dict[str, float]        # std of elementary effects
    mu: dict[str, float]           # signed mean
    n_trajectories: int


@dataclass
class PRCCResult:
    """Partial Rank Correlation Coefficient results."""
    parameter_names: list[str]
    prcc_values: dict[str, float]
    p_values: dict[str, float]
    n_samples: int


# ---------------------------------------------------------------------------
# Sampling utilities
# ---------------------------------------------------------------------------

def _saltelli_sample(
    param_ranges: list[ParameterRange],
    n_samples: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate Saltelli sample matrices A and B for Sobol analysis.

    Returns matrices of shape (n_samples, n_params).
    """
    k = len(param_ranges)
    # quasi-random in [0,1]
    A_unit = rng.random((n_samples, k))
    B_unit = rng.random((n_samples, k))

    def scale(unit_vals: np.ndarray, pr: ParameterRange) -> np.ndarray:
        if pr.distribution == "normal":
            mu = (pr.upper + pr.lower) / 2.0
            sigma = (pr.upper - pr.lower) / 4.0
            from scipy.stats import norm
            return norm.ppf(np.clip(unit_vals, 0.001, 0.999), loc=mu, scale=sigma)
        elif pr.distribution == "lognormal":
            mu = np.log((pr.upper + pr.lower) / 2.0)
            sigma = 0.5
            from scipy.stats import lognorm
            return lognorm.ppf(np.clip(unit_vals, 0.001, 0.999), s=sigma, scale=np.exp(mu))
        return pr.lower + unit_vals * (pr.upper - pr.lower)

    A = np.column_stack([scale(A_unit[:, i], param_ranges[i]) for i in range(k)])
    B = np.column_stack([scale(B_unit[:, i], param_ranges[i]) for i in range(k)])
    return A, B


def _eval_model(
    model_fn: ModelFn,
    param_names: list[str],
    sample_matrix: np.ndarray,
) -> np.ndarray:
    """Evaluate model on each row of sample matrix."""
    n = sample_matrix.shape[0]
    outputs = np.zeros(n)
    for i in range(n):
        params = {name: float(sample_matrix[i, j]) for j, name in enumerate(param_names)}
        outputs[i] = model_fn(params)
    return outputs


# ---------------------------------------------------------------------------
# Analyzer
# ---------------------------------------------------------------------------

class ParameterSensitivityAnalyzer:
    """Global sensitivity analysis for digital twin model parameters."""

    def __init__(self, seed: Optional[int] = None) -> None:
        self.rng = np.random.default_rng(seed)

    # -- Sobol analysis -----------------------------------------------------

    def sobol_analysis(
        self,
        model_fn: ModelFn,
        param_ranges: list[ParameterRange],
        n_samples: int = 1024,
    ) -> SobolResult:
        """Compute first-order and total Sobol sensitivity indices.

        Uses Saltelli's scheme: (2 + k) * N model evaluations.
        """
        k = len(param_ranges)
        names = [pr.name for pr in param_ranges]

        A, B = _saltelli_sample(param_ranges, n_samples, self.rng)
        y_A = _eval_model(model_fn, names, A)
        y_B = _eval_model(model_fn, names, B)

        total_var = np.var(np.concatenate([y_A, y_B]))
        if total_var < 1e-30:
            logger.warning("Model output has near-zero variance; Sobol indices undefined")
            zeros = {n: 0.0 for n in names}
            return SobolResult(names, zeros, dict(zeros), {}, n_samples)

        first_order: dict[str, float] = {}
        total_order: dict[str, float] = {}
        second_order: dict[tuple[str, str], float] = {}

        # AB_i matrices: A with column i replaced by B
        y_ABi: dict[int, np.ndarray] = {}
        for i in range(k):
            AB_i = A.copy()
            AB_i[:, i] = B[:, i]
            y_ABi[i] = _eval_model(model_fn, names, AB_i)

        f0 = np.mean(y_A)

        for i in range(k):
            # first order: V_i / V
            vi = np.mean(y_B * (y_ABi[i] - y_A))
            first_order[names[i]] = float(np.clip(vi / total_var, -0.5, 1.5))

            # total order: 1 - V_~i / V
            vti = 0.5 * np.mean((y_A - y_ABi[i]) ** 2)
            total_order[names[i]] = float(np.clip(vti / total_var, 0, 2.0))

        # second-order (pairs)
        for i in range(k):
            for j in range(i + 1, k):
                AB_ij = A.copy()
                AB_ij[:, i] = B[:, i]
                AB_ij[:, j] = B[:, j]
                y_AB_ij = _eval_model(model_fn, names, AB_ij)
                vij = np.mean(y_B * (y_AB_ij - y_ABi[i] - y_ABi[j] + y_A))
                s2 = vij / total_var - first_order[names[i]] - first_order[names[j]]
                second_order[(names[i], names[j])] = float(np.clip(s2, -1.0, 1.0))

        # bootstrap confidence intervals
        conf: dict[str, tuple[float, float]] = {}
        n_boot = 100
        boot_first = {n: [] for n in names}
        for _ in range(n_boot):
            idx = self.rng.choice(n_samples, n_samples, replace=True)
            for i, n in enumerate(names):
                vi = np.mean(y_B[idx] * (y_ABi[i][idx] - y_A[idx]))
                boot_first[n].append(vi / total_var)
        for n in names:
            arr = np.array(boot_first[n])
            conf[n] = (float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5)))

        return SobolResult(
            parameter_names=names,
            first_order=first_order,
            total_order=total_order,
            second_order=second_order,
            n_samples=n_samples,
            confidence_intervals=conf,
        )

    # -- Morris screening ---------------------------------------------------

    def morris_screening(
        self,
        model_fn: ModelFn,
        param_ranges: list[ParameterRange],
        n_trajectories: int = 50,
        n_levels: int = 4,
    ) -> MorrisResult:
        """Morris method of elementary effects for parameter screening.

        Efficient for high-dimensional models — only (k+1)*r evaluations.
        """
        k = len(param_ranges)
        names = [pr.name for pr in param_ranges]
        delta = n_levels / (2.0 * (n_levels - 1))

        elementary_effects: dict[str, list[float]] = {n: [] for n in names}

        for _ in range(n_trajectories):
            # generate base point
            base = self.rng.integers(0, n_levels, size=k) / (n_levels - 1)
            x = np.array([
                pr.lower + base[i] * (pr.upper - pr.lower)
                for i, pr in enumerate(param_ranges)
            ])
            params_base = {n: float(x[i]) for i, n in enumerate(names)}
            y_base = model_fn(params_base)

            # random permutation of dimensions
            order = self.rng.permutation(k)
            y_prev = y_base

            for idx in order:
                x_new = x.copy()
                direction = 1 if self.rng.random() > 0.5 else -1
                step = direction * delta * (param_ranges[idx].upper - param_ranges[idx].lower)
                x_new[idx] = np.clip(x[idx] + step, param_ranges[idx].lower, param_ranges[idx].upper)
                actual_step = x_new[idx] - x[idx]

                if abs(actual_step) < 1e-30:
                    continue

                params_new = {n: float(x_new[i]) for i, n in enumerate(names)}
                y_new = model_fn(params_new)
                ee = (y_new - y_prev) / actual_step
                elementary_effects[names[idx]].append(ee)

                x = x_new
                y_prev = y_new

        mu_star: dict[str, float] = {}
        sigma: dict[str, float] = {}
        mu: dict[str, float] = {}
        for n in names:
            ees = np.array(elementary_effects[n]) if elementary_effects[n] else np.array([0.0])
            mu_star[n] = float(np.mean(np.abs(ees)))
            sigma[n] = float(np.std(ees))
            mu[n] = float(np.mean(ees))

        return MorrisResult(
            parameter_names=names,
            mu_star=mu_star,
            sigma=sigma,
            mu=mu,
            n_trajectories=n_trajectories,
        )

    # -- PRCC ---------------------------------------------------------------

    def compute_prcc(
        self,
        model_fn: ModelFn,
        param_ranges: list[ParameterRange],
        n_samples: int = 500,
    ) -> PRCCResult:
        """Compute Partial Rank Correlation Coefficients via LHS + rank regression."""
        k = len(param_ranges)
        names = [pr.name for pr in param_ranges]

        # Latin Hypercube Sampling
        X = np.zeros((n_samples, k))
        for i, pr in enumerate(param_ranges):
            perms = self.rng.permutation(n_samples)
            segment = (perms + self.rng.random(n_samples)) / n_samples
            X[:, i] = pr.lower + segment * (pr.upper - pr.lower)

        Y = _eval_model(model_fn, names, X)

        # rank-transform
        X_ranked = np.column_stack([rankdata(X[:, i]) for i in range(k)])
        Y_ranked = rankdata(Y)

        prcc_vals: dict[str, float] = {}
        p_vals: dict[str, float] = {}

        for i in range(k):
            # partial correlation: regress out all other parameters
            other_cols = [j for j in range(k) if j != i]
            X_others = X_ranked[:, other_cols]

            # residuals of X_i ~ others
            X_others_pinv = np.linalg.pinv(X_others)
            beta_xi = X_others_pinv @ X_ranked[:, i]
            resid_xi = X_ranked[:, i] - X_others @ beta_xi

            # residuals of Y ~ others
            beta_y = X_others_pinv @ Y_ranked
            resid_y = Y_ranked - X_others @ beta_y

            corr, pval = spearmanr(resid_xi, resid_y)
            prcc_vals[names[i]] = float(corr)
            p_vals[names[i]] = float(pval)

        return PRCCResult(
            parameter_names=names,
            prcc_values=prcc_vals,
            p_values=p_vals,
            n_samples=n_samples,
        )

    # -- interpretation helpers ---------------------------------------------

    def identify_critical_parameters(
        self,
        sensitivity_results: SobolResult | MorrisResult | PRCCResult,
        threshold: float = 0.1,
    ) -> list[dict[str, Any]]:
        """Identify parameters whose sensitivity exceeds *threshold*."""
        critical: list[dict[str, Any]] = []

        if isinstance(sensitivity_results, SobolResult):
            for name in sensitivity_results.parameter_names:
                si = sensitivity_results.first_order.get(name, 0.0)
                sti = sensitivity_results.total_order.get(name, 0.0)
                if si > threshold or sti > threshold:
                    critical.append({
                        "parameter": name,
                        "first_order_index": si,
                        "total_order_index": sti,
                        "interaction_strength": sti - si,
                        "ci": sensitivity_results.confidence_intervals.get(name),
                    })

        elif isinstance(sensitivity_results, MorrisResult):
            max_mu = max(sensitivity_results.mu_star.values()) if sensitivity_results.mu_star else 1.0
            for name in sensitivity_results.parameter_names:
                normalised = sensitivity_results.mu_star.get(name, 0.0) / max(max_mu, 1e-30)
                if normalised > threshold:
                    critical.append({
                        "parameter": name,
                        "mu_star": sensitivity_results.mu_star[name],
                        "sigma": sensitivity_results.sigma[name],
                        "mu_star_normalised": normalised,
                        "nonlinear_or_interaction": sensitivity_results.sigma[name] > sensitivity_results.mu_star[name],
                    })

        elif isinstance(sensitivity_results, PRCCResult):
            for name in sensitivity_results.parameter_names:
                prcc = abs(sensitivity_results.prcc_values.get(name, 0.0))
                pval = sensitivity_results.p_values.get(name, 1.0)
                if prcc > threshold and pval < 0.05:
                    critical.append({
                        "parameter": name,
                        "prcc": sensitivity_results.prcc_values[name],
                        "abs_prcc": prcc,
                        "p_value": pval,
                        "direction": "positive" if sensitivity_results.prcc_values[name] > 0 else "negative",
                    })

        critical.sort(key=lambda x: abs(x.get("first_order_index", x.get("mu_star_normalised", x.get("abs_prcc", 0)))), reverse=True)
        return critical

    def prioritize_measurements(
        self,
        sensitivity_results: SobolResult | MorrisResult | PRCCResult,
        top_n: int = 5,
    ) -> list[dict[str, Any]]:
        """Rank parameters by importance to guide data-collection priorities."""
        critical = self.identify_critical_parameters(sensitivity_results, threshold=0.0)
        priorities: list[dict[str, Any]] = []
        for i, param in enumerate(critical[:top_n]):
            priorities.append({
                "rank": i + 1,
                "parameter": param["parameter"],
                "importance_score": abs(
                    param.get("first_order_index",
                    param.get("mu_star_normalised",
                    param.get("abs_prcc", 0.0)))
                ),
                "recommendation": f"Measure/refine '{param['parameter']}' — "
                                  f"high sensitivity, reducing uncertainty will most improve predictions",
                "details": param,
            })
        return priorities
