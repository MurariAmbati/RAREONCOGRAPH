"""
Multi-Omics Factor Analysis (MOFA) implementation.

Bayesian group factor analysis for identifying latent factors that
explain coordinated variation across multiple omics views.  Uses
variational inference with automatic relevance determination (ARD)
priors on factor loadings for sparsity and interpretability.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from rareoncograph.exceptions import RareOncoGraphError

logger = logging.getLogger(__name__)


class MOFAError(RareOncoGraphError):
    """Errors specific to MOFA fitting."""


@dataclass
class _ViewState:
    """Internal state for a single view during variational inference."""
    name: str
    Y: NDArray                       # (N, D_m)  observed data
    W_mean: NDArray = field(init=False)   # (D_m, K)  loadings mean
    W_var: NDArray = field(init=False)    # (D_m, K)  loadings variance
    tau: NDArray = field(init=False)      # (D_m,)    feature precisions
    alpha: NDArray = field(init=False)    # (K,)      ARD precisions per factor

    def init_params(self, n_factors: int, rng: np.random.RandomState) -> None:
        D = self.Y.shape[1]
        self.W_mean = rng.randn(D, n_factors).astype(np.float64) * 0.01
        self.W_var = np.ones((D, n_factors), dtype=np.float64)
        self.tau = np.ones(D, dtype=np.float64)
        self.alpha = np.ones(n_factors, dtype=np.float64)


class MOFAIntegrator:
    """
    Multi-Omics Factor Analysis via variational Bayesian inference.

    Given a dictionary of views (``{view_name: array(N, D_m)}``), the model
    decomposes each view as ``Y_m ≈ Z W_m^T + ε_m`` where ``Z`` is a
    shared latent-factor matrix and ``W_m`` are view-specific loadings.

    Automatic relevance determination (ARD) priors encourage sparse
    loadings so that each factor loads only on a subset of features.

    Typical usage::

        mofa = MOFAIntegrator()
        mofa.fit({"rna": expr, "prot": protein}, n_factors=15)
        Z = mofa.get_factors()
        loadings = mofa.get_loadings("rna")
    """

    def __init__(
        self,
        *,
        max_iter: int = 1_000,
        tol: float = 1e-5,
        random_state: int = 42,
    ) -> None:
        self._max_iter = max_iter
        self._tol = tol
        self._rng = np.random.RandomState(random_state)

        self._views: dict[str, _ViewState] = {}
        self._Z_mean: NDArray | None = None  # (N, K)
        self._Z_var: NDArray | None = None   # (N, K)
        self._n_factors: int = 0
        self._n_samples: int = 0
        self._converged: bool = False
        self._elbo_history: list[float] = []

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(
        self,
        views_dict: dict[str, NDArray],
        n_factors: int = 10,
    ) -> "MOFAIntegrator":
        """
        Fit the MOFA model using coordinate-ascent variational inference.

        Parameters
        ----------
        views_dict : dict mapping view name → (N, D_m) array.
        n_factors  : number of latent factors K.

        Returns self for chaining.
        """
        if not views_dict:
            raise MOFAError("No views provided.")

        # Validate sample count consistency
        n_samples: int | None = None
        for name, data in views_dict.items():
            arr = np.asarray(data, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr.reshape(-1, 1)
            if n_samples is None:
                n_samples = arr.shape[0]
            elif arr.shape[0] != n_samples:
                raise MOFAError(
                    f"Sample count mismatch in view '{name}': "
                    f"{arr.shape[0]} vs {n_samples}"
                )
            vs = _ViewState(name=name, Y=arr)
            vs.init_params(n_factors, self._rng)
            self._views[name] = vs

        assert n_samples is not None
        self._n_samples = n_samples
        self._n_factors = n_factors

        # Initialise latent factors
        self._Z_mean = self._rng.randn(n_samples, n_factors).astype(np.float64) * 0.01
        self._Z_var = np.ones((n_samples, n_factors), dtype=np.float64)

        logger.info(
            "MOFA: fitting %d factors on %d views, %d samples.",
            n_factors, len(self._views), n_samples,
        )

        prev_elbo = -np.inf
        for iteration in range(1, self._max_iter + 1):
            # ---- E-step: update Z ----
            self._update_factors()

            # ---- M-step: update each view's W, tau, alpha ----
            for vs in self._views.values():
                self._update_loadings(vs)
                self._update_precision(vs)
                self._update_ard(vs)

            elbo = self._compute_elbo()
            self._elbo_history.append(elbo)

            delta = abs(elbo - prev_elbo) / (abs(prev_elbo) + 1e-12)
            if delta < self._tol and iteration > 5:
                logger.info("MOFA converged at iteration %d (ΔELBO=%.2e)", iteration, delta)
                self._converged = True
                break
            prev_elbo = elbo

        if not self._converged:
            logger.warning("MOFA did not converge within %d iterations.", self._max_iter)
        return self

    # ------------------------------------------------------------------
    # Variational updates
    # ------------------------------------------------------------------

    def _update_factors(self) -> None:
        """Update variational posterior q(Z)."""
        N, K = self._n_samples, self._n_factors
        precision = np.eye(K, dtype=np.float64)  # prior precision

        for vs in self._views.values():
            WtW = vs.W_mean.T @ (vs.W_mean * vs.tau[:, None])  # (K, K)
            # Add diagonal from W_var
            WtW += np.diag((vs.W_var * vs.tau[:, None]).sum(axis=0))
            precision = precision + WtW

        cov = np.linalg.inv(precision)  # shared across samples
        self._Z_var = np.tile(np.diag(cov), (N, 1))

        rhs = np.zeros((N, K), dtype=np.float64)
        for vs in self._views.values():
            rhs += (vs.Y * vs.tau[None, :]) @ vs.W_mean  # (N, K)

        self._Z_mean = rhs @ cov

    def _update_loadings(self, vs: _ViewState) -> None:
        """Update variational q(W_m) for a single view."""
        K = self._n_factors
        ZtZ = self._Z_mean.T @ self._Z_mean  # (K, K)
        ZtZ += np.diag(self._Z_var.sum(axis=0))

        for d in range(vs.Y.shape[1]):
            precision_d = vs.tau[d] * ZtZ + np.diag(vs.alpha)
            cov_d = np.linalg.inv(precision_d)
            vs.W_var[d, :] = np.diag(cov_d)
            vs.W_mean[d, :] = vs.tau[d] * cov_d @ (self._Z_mean.T @ vs.Y[:, d])

    def _update_precision(self, vs: _ViewState) -> None:
        """Update feature precisions tau."""
        N = self._n_samples
        for d in range(vs.Y.shape[1]):
            residual = vs.Y[:, d] - self._Z_mean @ vs.W_mean[d, :]
            sse = np.dot(residual, residual)
            # Add variance contributions
            sse += (self._Z_var * vs.W_var[d, :][None, :]).sum()
            vs.tau[d] = N / (sse + 1e-8)

    def _update_ard(self, vs: _ViewState) -> None:
        """Update ARD hyper-parameters alpha (one per factor per view)."""
        D = vs.Y.shape[1]
        for k in range(self._n_factors):
            ss = np.sum(vs.W_mean[:, k] ** 2 + vs.W_var[:, k])
            vs.alpha[k] = D / (ss + 1e-8)

    def _compute_elbo(self) -> float:
        """Approximate evidence lower bound (simplified)."""
        N, K = self._n_samples, self._n_factors
        elbo = -0.5 * N * K  # prior on Z

        for vs in self._views.values():
            D = vs.Y.shape[1]
            residual = vs.Y - self._Z_mean @ vs.W_mean.T
            sse = np.sum(residual ** 2)
            elbo -= 0.5 * np.sum(vs.tau) * sse / D
            elbo += 0.5 * D * np.sum(np.log(vs.tau + 1e-12))
            elbo += 0.5 * np.sum(np.log(vs.alpha + 1e-12)) * D
        return float(elbo)

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get_factors(self) -> NDArray:
        """Return the latent factor matrix Z of shape ``(N, K)``."""
        if self._Z_mean is None:
            raise MOFAError("Model has not been fitted yet.")
        return self._Z_mean.copy()

    def get_loadings(self, view: str) -> NDArray:
        """Return loadings W_m for a given view, shape ``(D_m, K)``."""
        if view not in self._views:
            raise MOFAError(f"Unknown view '{view}'. Available: {list(self._views)}")
        return self._views[view].W_mean.copy()

    def explained_variance_per_factor(self) -> NDArray:
        """
        Per-factor explained variance ratio aggregated across views.

        Returns array of shape ``(K,)``.
        """
        if self._Z_mean is None:
            raise MOFAError("Model has not been fitted yet.")

        total_var = sum(np.var(vs.Y) for vs in self._views.values())
        ev = np.zeros(self._n_factors, dtype=np.float64)

        for k in range(self._n_factors):
            explained = 0.0
            z_k = self._Z_mean[:, k]
            for vs in self._views.values():
                w_k = vs.W_mean[:, k]
                reconstruction_k = np.outer(z_k, w_k)
                explained += np.var(reconstruction_k)
            ev[k] = explained / (total_var + 1e-12)
        return ev

    def top_features_per_factor(
        self, view: str, n_top: int = 20
    ) -> list[list[int]]:
        """
        For each factor, return the indices of the top-weighted features
        in the given view (sorted by absolute loading magnitude).

        Returns a list of K lists, each of length min(n_top, D_m).
        """
        W = self.get_loadings(view)
        result: list[list[int]] = []
        for k in range(W.shape[1]):
            order = np.argsort(np.abs(W[:, k]))[::-1]
            result.append(order[: min(n_top, len(order))].tolist())
        return result

    def classify_factors_by_view(self) -> dict[int, list[str]]:
        """
        Classify each factor by which view(s) it predominantly explains.

        A factor is assigned to a view if its explained variance in that
        view exceeds 20 % of the total explained variance for the factor.

        Returns ``{factor_index: [view_names]}``.
        """
        if self._Z_mean is None:
            raise MOFAError("Model has not been fitted yet.")

        assignment: dict[int, list[str]] = {}
        for k in range(self._n_factors):
            z_k = self._Z_mean[:, k]
            per_view: dict[str, float] = {}
            for name, vs in self._views.items():
                w_k = vs.W_mean[:, k]
                per_view[name] = float(np.var(np.outer(z_k, w_k)))

            total = sum(per_view.values()) + 1e-12
            assignment[k] = [
                name for name, v in per_view.items() if v / total > 0.2
            ]
        return assignment
