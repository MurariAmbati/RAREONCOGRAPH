"""
TwinCalibrator — Bayesian calibration of digital-twin parameters.

Provides three calibration strategies:
1. MCMC via affine-invariant ensemble sampler (emcee-style)
2. Approximate Bayesian Computation (ABC) for likelihood-free inference
3. Sequential particle filtering for incremental updates as new data arrive

All methods produce posterior distributions over model parameters that
can be used for uncertainty quantification and posterior predictive checks.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np
from scipy.stats import gaussian_kde, norm, uniform

from rareoncograph.exceptions import RareOncoGraphError

logger = logging.getLogger(__name__)

ModelFn = Callable[[dict[str, float]], np.ndarray]


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class Prior:
    """Prior distribution for a single parameter."""
    name: str
    distribution: str = "uniform"  # uniform, normal, lognormal
    loc: float = 0.0              # mean or lower bound
    scale: float = 1.0            # std or range width

    def sample(self, rng: np.random.Generator, n: int = 1) -> np.ndarray:
        if self.distribution == "uniform":
            return rng.uniform(self.loc, self.loc + self.scale, n)
        elif self.distribution == "normal":
            return rng.normal(self.loc, self.scale, n)
        elif self.distribution == "lognormal":
            return rng.lognormal(np.log(self.loc), self.scale, n)
        return rng.uniform(self.loc, self.loc + self.scale, n)

    def log_prob(self, value: float) -> float:
        if self.distribution == "uniform":
            if self.loc <= value <= self.loc + self.scale:
                return -np.log(self.scale)
            return -np.inf
        elif self.distribution == "normal":
            return float(norm.logpdf(value, self.loc, self.scale))
        elif self.distribution == "lognormal":
            if value <= 0:
                return -np.inf
            return float(norm.logpdf(np.log(value), np.log(self.loc), self.scale))
        return 0.0


@dataclass
class CalibrationResult:
    """Result from a calibration procedure."""
    method: str
    parameter_names: list[str]
    posterior_samples: np.ndarray    # (n_samples, n_params)
    map_estimate: dict[str, float]  # maximum a posteriori
    median_estimate: dict[str, float]
    credible_intervals: dict[str, tuple[float, float]]  # 95% CI
    acceptance_rate: float = 0.0
    log_evidence: float = 0.0
    diagnostics: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# MCMC (affine-invariant ensemble sampler, simplified emcee)
# ---------------------------------------------------------------------------

class _EnsembleSampler:
    """Affine-invariant ensemble MCMC (Goodman & Weare, 2010)."""

    def __init__(
        self,
        n_walkers: int,
        n_dim: int,
        log_posterior_fn: Callable[[np.ndarray], float],
        rng: np.random.Generator,
        a: float = 2.0,
    ) -> None:
        self.n_walkers = n_walkers
        self.n_dim = n_dim
        self.log_posterior_fn = log_posterior_fn
        self.rng = rng
        self.a = a
        self.chain: list[np.ndarray] = []
        self.log_probs: list[np.ndarray] = []

    def run(self, initial_positions: np.ndarray, n_steps: int) -> np.ndarray:
        """Run the sampler for n_steps.

        initial_positions: (n_walkers, n_dim)
        Returns chain of shape (n_steps, n_walkers, n_dim).
        """
        pos = initial_positions.copy()
        lp = np.array([self.log_posterior_fn(pos[i]) for i in range(self.n_walkers)])
        accepted = 0
        total = 0

        for step in range(n_steps):
            for i in range(self.n_walkers):
                # pick complementary walker
                j = i
                while j == i:
                    j = self.rng.integers(0, self.n_walkers)

                # stretch move
                z = ((self.a - 1.0) * self.rng.random() + 1.0) ** 2 / self.a
                proposal = pos[j] + z * (pos[i] - pos[j])
                lp_proposal = self.log_posterior_fn(proposal)

                # acceptance
                log_alpha = (self.n_dim - 1) * np.log(z) + lp_proposal - lp[i]
                total += 1
                if np.log(self.rng.random()) < log_alpha:
                    pos[i] = proposal
                    lp[i] = lp_proposal
                    accepted += 1

            self.chain.append(pos.copy())
            self.log_probs.append(lp.copy())

        self.acceptance_rate = accepted / max(total, 1)
        return np.array(self.chain)


# ---------------------------------------------------------------------------
# Calibrator
# ---------------------------------------------------------------------------

class TwinCalibrator:
    """Calibrate digital-twin parameters to patient-specific data."""

    def __init__(self, seed: Optional[int] = None) -> None:
        self.rng = np.random.default_rng(seed)

    # -- MCMC calibration ---------------------------------------------------

    def calibrate_mcmc(
        self,
        model_fn: ModelFn,
        observed_data: np.ndarray,
        priors: list[Prior],
        n_walkers: int = 32,
        n_steps: int = 500,
        burn_in: int = 100,
        sigma_obs: float = 0.1,
    ) -> CalibrationResult:
        """Bayesian calibration using affine-invariant ensemble MCMC.

        Parameters
        ----------
        model_fn : callable(params_dict) -> predicted_array
        observed_data : 1-D array of observations
        priors : list of Prior objects for each parameter
        sigma_obs : observation noise standard deviation
        """
        names = [p.name for p in priors]
        n_dim = len(priors)

        def log_posterior(theta: np.ndarray) -> float:
            # log prior
            lp = 0.0
            for i, prior in enumerate(priors):
                lp += prior.log_prob(theta[i])
            if not np.isfinite(lp):
                return -np.inf
            # log likelihood (Gaussian)
            params = {n: float(theta[i]) for i, n in enumerate(names)}
            try:
                predicted = model_fn(params)
            except Exception:
                return -np.inf
            residuals = observed_data - predicted
            ll = -0.5 * np.sum((residuals / sigma_obs) ** 2) - len(observed_data) * np.log(sigma_obs * np.sqrt(2 * np.pi))
            return lp + ll

        # initialise walkers near prior means
        init_pos = np.zeros((n_walkers, n_dim))
        for i, prior in enumerate(priors):
            init_pos[:, i] = prior.sample(self.rng, n_walkers)

        sampler = _EnsembleSampler(n_walkers, n_dim, log_posterior, self.rng)
        chain = sampler.run(init_pos, n_steps)  # (n_steps, n_walkers, n_dim)

        # discard burn-in and flatten
        samples = chain[burn_in:].reshape(-1, n_dim)

        # MAP from best log_prob
        all_lp = np.array(sampler.log_probs[burn_in:]).flatten()
        map_idx = np.argmax(all_lp)
        map_est = {n: float(samples[map_idx, i]) for i, n in enumerate(names)}

        median_est = {n: float(np.median(samples[:, i])) for i, n in enumerate(names)}
        ci = {n: (float(np.percentile(samples[:, i], 2.5)), float(np.percentile(samples[:, i], 97.5)))
              for i, n in enumerate(names)}

        # Gelman-Rubin diagnostic (simplified)
        chain_means = np.mean(chain[burn_in:], axis=1)  # (steps, n_dim)
        r_hat = {}
        for i, n in enumerate(names):
            grand_mean = np.mean(chain_means[:, i])
            B = np.var(chain_means[:, i]) * n_walkers
            W = np.mean(np.var(chain[burn_in:, :, i], axis=0))
            if W > 0:
                r_hat[n] = float(np.sqrt(((n_steps - burn_in - 1) / (n_steps - burn_in) * W + B / n_walkers) / W))
            else:
                r_hat[n] = float("inf")

        return CalibrationResult(
            method="mcmc",
            parameter_names=names,
            posterior_samples=samples,
            map_estimate=map_est,
            median_estimate=median_est,
            credible_intervals=ci,
            acceptance_rate=sampler.acceptance_rate,
            diagnostics={"r_hat": r_hat, "n_effective": len(samples)},
        )

    # -- ABC calibration ----------------------------------------------------

    def calibrate_abc(
        self,
        model_fn: ModelFn,
        observed_data: np.ndarray,
        priors: list[Prior],
        distance_metric: str = "euclidean",
        threshold: float = 1.0,
        n_samples: int = 10000,
        quantile: float = 0.01,
    ) -> CalibrationResult:
        """Approximate Bayesian Computation (rejection sampling).

        Samples parameters from priors, simulates, and accepts those
        within *threshold* distance of observed data.  If *quantile* is
        set, adaptively selects the top quantile fraction.
        """
        names = [p.name for p in priors]
        n_dim = len(priors)

        all_params = np.zeros((n_samples, n_dim))
        distances = np.full(n_samples, np.inf)

        for i in range(n_samples):
            theta = np.array([p.sample(self.rng, 1)[0] for p in priors])
            all_params[i] = theta
            params_dict = {n: float(theta[j]) for j, n in enumerate(names)}
            try:
                predicted = model_fn(params_dict)
            except Exception:
                continue

            if distance_metric == "euclidean":
                d = np.sqrt(np.sum((observed_data - predicted) ** 2))
            elif distance_metric == "mae":
                d = np.mean(np.abs(observed_data - predicted))
            elif distance_metric == "summary":
                # summary statistics: mean + var
                obs_stats = np.array([np.mean(observed_data), np.var(observed_data)])
                pred_stats = np.array([np.mean(predicted), np.var(predicted)])
                d = np.sqrt(np.sum((obs_stats - pred_stats) ** 2))
            else:
                d = np.sqrt(np.sum((observed_data - predicted) ** 2))

            distances[i] = d

        # adaptive threshold from quantile
        valid_mask = np.isfinite(distances)
        if np.sum(valid_mask) == 0:
            raise RareOncoGraphError("ABC: no valid simulations produced")

        effective_threshold = min(threshold, np.quantile(distances[valid_mask], quantile))
        accepted = valid_mask & (distances <= effective_threshold)
        n_accepted = int(np.sum(accepted))

        if n_accepted < 10:
            # relax threshold
            effective_threshold = np.quantile(distances[valid_mask], 0.05)
            accepted = valid_mask & (distances <= effective_threshold)
            n_accepted = int(np.sum(accepted))

        samples = all_params[accepted]
        map_idx = np.argmin(distances[accepted])
        map_est = {n: float(samples[map_idx, i]) for i, n in enumerate(names)}
        median_est = {n: float(np.median(samples[:, i])) for i, n in enumerate(names)}
        ci = {n: (float(np.percentile(samples[:, i], 2.5)), float(np.percentile(samples[:, i], 97.5)))
              for i, n in enumerate(names)}

        return CalibrationResult(
            method="abc",
            parameter_names=names,
            posterior_samples=samples,
            map_estimate=map_est,
            median_estimate=median_est,
            credible_intervals=ci,
            acceptance_rate=n_accepted / n_samples,
            diagnostics={
                "threshold": float(effective_threshold),
                "n_accepted": n_accepted,
                "n_total": n_samples,
            },
        )

    # -- Sequential particle filter -----------------------------------------

    def sequential_update(
        self,
        model_fn: ModelFn,
        prior_result: CalibrationResult,
        new_measurement: np.ndarray,
        sigma_obs: float = 0.1,
        n_particles: int = 500,
    ) -> CalibrationResult:
        """Update posterior with new data via sequential importance sampling.

        Uses particles from *prior_result* as importance distribution.
        """
        names = prior_result.parameter_names
        n_dim = len(names)

        # resample from prior posterior
        idx = self.rng.choice(len(prior_result.posterior_samples), n_particles, replace=True)
        particles = prior_result.posterior_samples[idx].copy()

        # add jitter (kernel smoothing)
        bw = np.std(prior_result.posterior_samples, axis=0) * 0.1
        particles += self.rng.normal(0, bw, particles.shape)

        # compute importance weights from new likelihood
        log_weights = np.zeros(n_particles)
        for i in range(n_particles):
            params = {n: float(particles[i, j]) for j, n in enumerate(names)}
            try:
                predicted = model_fn(params)
            except Exception:
                log_weights[i] = -np.inf
                continue
            residuals = new_measurement - predicted
            log_weights[i] = -0.5 * np.sum((residuals / sigma_obs) ** 2)

        # normalise
        max_lw = np.max(log_weights[np.isfinite(log_weights)]) if np.any(np.isfinite(log_weights)) else 0.0
        weights = np.exp(log_weights - max_lw)
        weights /= np.sum(weights) + 1e-30

        # resample
        ess = 1.0 / np.sum(weights ** 2)
        resampled_idx = self.rng.choice(n_particles, n_particles, replace=True, p=weights)
        posterior = particles[resampled_idx]

        map_idx = np.argmax(log_weights)
        map_est = {n: float(particles[map_idx, j]) for j, n in enumerate(names)}
        median_est = {n: float(np.median(posterior[:, j])) for j, n in enumerate(names)}
        ci = {n: (float(np.percentile(posterior[:, j], 2.5)), float(np.percentile(posterior[:, j], 97.5)))
              for j, n in enumerate(names)}

        return CalibrationResult(
            method="sequential_particle_filter",
            parameter_names=names,
            posterior_samples=posterior,
            map_estimate=map_est,
            median_estimate=median_est,
            credible_intervals=ci,
            diagnostics={
                "effective_sample_size": float(ess),
                "n_particles": n_particles,
            },
        )

    # -- posterior predictive check -----------------------------------------

    def posterior_predictive_check(
        self,
        model_fn: ModelFn,
        calibration_result: CalibrationResult,
        observed_data: np.ndarray,
        n_draws: int = 200,
    ) -> dict[str, Any]:
        """Posterior predictive check: sample from posterior, simulate, compare.

        Returns summary statistics, credible bands, and p-values.
        """
        names = calibration_result.parameter_names
        n_obs = len(observed_data)
        posterior = calibration_result.posterior_samples

        n_avail = len(posterior)
        draw_idx = self.rng.choice(n_avail, min(n_draws, n_avail), replace=n_draws > n_avail)

        simulated: list[np.ndarray] = []
        for idx in draw_idx:
            params = {n: float(posterior[idx, j]) for j, n in enumerate(names)}
            try:
                pred = model_fn(params)
                simulated.append(pred)
            except Exception:
                continue

        if not simulated:
            raise RareOncoGraphError("Posterior predictive check: no valid simulations")

        sim_matrix = np.array(simulated)  # (n_draws, n_obs)
        median_pred = np.median(sim_matrix, axis=0)
        ci_lower = np.percentile(sim_matrix, 2.5, axis=0)
        ci_upper = np.percentile(sim_matrix, 97.5, axis=0)

        # coverage: fraction of observations within 95% CI
        within = np.sum((observed_data >= ci_lower) & (observed_data <= ci_upper))
        coverage = float(within / n_obs)

        # Bayesian p-value: fraction of simulated means > observed mean
        sim_means = np.mean(sim_matrix, axis=1)
        pval = float(np.mean(sim_means >= np.mean(observed_data)))

        # RMSE
        rmse = float(np.sqrt(np.mean((median_pred - observed_data) ** 2)))

        return {
            "median_prediction": median_pred.tolist(),
            "ci_lower": ci_lower.tolist(),
            "ci_upper": ci_upper.tolist(),
            "coverage_95": coverage,
            "bayesian_p_value": pval,
            "rmse": rmse,
            "n_draws": len(simulated),
            "calibration_adequate": coverage > 0.80 and 0.05 < pval < 0.95,
        }
