"""
PrivacyEngine – differential privacy for federated rare cancer learning.

Gaussian mechanism, Rényi DP (RDP) accounting, per-sample gradient
clipping, privacy budget tracking across rounds, and composition
theorems. Accounts for the sensitivity of rare cancer data where
small N demands stronger privacy guarantees.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import torch

from rareoncograph.exceptions import RareOncoGraphError

logger = logging.getLogger(__name__)

# Default RDP orders for the Rényi-divergence-based accounting
_DEFAULT_RDP_ORDERS = [1.0 + x / 10.0 for x in range(1, 100)] + list(range(12, 64))


class PrivacyBudgetExhausted(RareOncoGraphError):
    """The cumulative privacy budget has been exhausted."""


@dataclass
class PrivacyLedgerEntry:
    """A single record of privacy expenditure."""
    round_number: int
    mechanism: str
    epsilon: float
    delta: float
    noise_sigma: float
    max_grad_norm: float
    sample_size: int
    timestamp: float = 0.0


@dataclass
class PrivacyBudget:
    """Tracks cumulative (epsilon, delta) spend."""
    total_epsilon: float = 0.0
    total_delta: float = 0.0
    max_epsilon: float = 10.0
    max_delta: float = 1e-4
    entries: list[PrivacyLedgerEntry] = field(default_factory=list)
    rdp_spent: list[float] = field(default_factory=list)  # per-alpha RDP spent


class PrivacyEngine:
    """Differential privacy engine for federated rare cancer learning."""

    def __init__(
        self,
        max_epsilon: float = 10.0,
        max_delta: float = 1e-4,
        rdp_orders: Optional[list[float]] = None,
        rare_cancer_mode: bool = True,
    ) -> None:
        self.rdp_orders = rdp_orders or list(_DEFAULT_RDP_ORDERS)
        self.rare_cancer_mode = rare_cancer_mode

        self._budget = PrivacyBudget(
            max_epsilon=max_epsilon,
            max_delta=max_delta,
            rdp_spent=[0.0] * len(self.rdp_orders),
        )
        self._round_counter: int = 0

        logger.info(
            "PrivacyEngine initialised — max_eps=%.2f, max_delta=%.2e, rare_mode=%s",
            max_epsilon,
            max_delta,
            rare_cancer_mode,
        )

    # ------------------------------------------------------------------
    # Noise addition
    # ------------------------------------------------------------------

    def add_noise(
        self,
        gradients: dict[str, torch.Tensor],
        epsilon: float,
        delta: float,
        max_norm: float = 1.0,
        sample_size: int = 1,
    ) -> dict[str, torch.Tensor]:
        """Add calibrated Gaussian noise to clipped gradients.

        If *rare_cancer_mode* is on and sample_size is very small
        (< 20), noise is scaled up to provide stronger per-individual
        protection.
        """
        effective_eps = epsilon
        if self.rare_cancer_mode and sample_size < 20:
            scale_factor = max(1.0, 20.0 / max(sample_size, 1))
            effective_eps = epsilon / scale_factor
            logger.info(
                "Rare cancer mode: scaling epsilon %.4f → %.4f (N=%d)",
                epsilon,
                effective_eps,
                sample_size,
            )

        sigma = self._calibrate_sigma(effective_eps, delta, max_norm)

        noisy: dict[str, torch.Tensor] = {}
        for key, grad in gradients.items():
            if grad.is_floating_point():
                noise = torch.randn_like(grad) * sigma
                noisy[key] = grad + noise
            else:
                noisy[key] = grad

        # Track via RDP accountant
        self._account_rdp(sigma=sigma, max_norm=max_norm, sample_size=sample_size)

        self._round_counter += 1
        self._budget.entries.append(PrivacyLedgerEntry(
            round_number=self._round_counter,
            mechanism="gaussian",
            epsilon=effective_eps,
            delta=delta,
            noise_sigma=sigma,
            max_grad_norm=max_norm,
            sample_size=sample_size,
        ))
        self._budget.total_delta = max(self._budget.total_delta, delta)

        # Convert accumulated RDP to (eps, delta)
        total_eps = self._rdp_to_epsilon(delta)
        self._budget.total_epsilon = total_eps

        logger.info(
            "Added Gaussian noise — sigma=%.6f, round_eps=%.4f, cumulative_eps=%.4f",
            sigma,
            effective_eps,
            total_eps,
        )

        if total_eps > self._budget.max_epsilon:
            raise PrivacyBudgetExhausted(
                f"Budget exhausted: total ε={total_eps:.4f} > max ε={self._budget.max_epsilon:.4f}",
            )

        return noisy

    # ------------------------------------------------------------------
    # Gradient clipping
    # ------------------------------------------------------------------

    def clip_gradients(
        self,
        gradients: dict[str, torch.Tensor],
        max_norm: float,
    ) -> dict[str, torch.Tensor]:
        """Clip the L2 norm of the gradient dictionary."""
        flat = torch.cat([g.flatten().float() for g in gradients.values()])
        total_norm = flat.norm(2).item()

        clip_coef = min(1.0, max_norm / (total_norm + 1e-8))
        clipped: dict[str, torch.Tensor] = {}
        for key, grad in gradients.items():
            if grad.is_floating_point():
                clipped[key] = grad * clip_coef
            else:
                clipped[key] = grad

        if clip_coef < 1.0:
            logger.debug(
                "Gradients clipped: ||g||=%.4f → max_norm=%.4f (coef=%.6f)",
                total_norm,
                max_norm,
                clip_coef,
            )
        return clipped

    def clip_per_sample(
        self,
        per_sample_grads: torch.Tensor,
        max_norm: float,
    ) -> torch.Tensor:
        """Clip each row (sample) of a [N, D] gradient matrix."""
        norms = per_sample_grads.norm(2, dim=1, keepdim=True)
        clip_coefs = torch.clamp(max_norm / (norms + 1e-8), max=1.0)
        return per_sample_grads * clip_coefs

    # ------------------------------------------------------------------
    # Privacy budget tracking
    # ------------------------------------------------------------------

    def track_privacy_budget(self, epsilon_spent: float, delta: float = 0.0) -> None:
        """Manually add external privacy expenditure to the ledger."""
        self._budget.total_epsilon += epsilon_spent
        self._budget.total_delta = max(self._budget.total_delta, delta)
        logger.info(
            "Manual budget track: +%.4f eps → total=%.4f",
            epsilon_spent,
            self._budget.total_epsilon,
        )

    def remaining_budget(self) -> dict[str, float]:
        """Return remaining (epsilon, delta) budget."""
        return {
            "epsilon_remaining": max(0.0, self._budget.max_epsilon - self._budget.total_epsilon),
            "delta_remaining": max(0.0, self._budget.max_delta - self._budget.total_delta),
            "epsilon_spent": self._budget.total_epsilon,
            "delta_spent": self._budget.total_delta,
            "fraction_used": min(1.0, self._budget.total_epsilon / self._budget.max_epsilon)
            if self._budget.max_epsilon > 0
            else 1.0,
        }

    # ------------------------------------------------------------------
    # Noise calibration
    # ------------------------------------------------------------------

    def calibrate_noise(
        self,
        target_epsilon: float,
        num_rounds: int,
        sample_size: int,
        delta: Optional[float] = None,
        max_norm: float = 1.0,
    ) -> dict[str, float]:
        """Determine per-round noise sigma to achieve a target total epsilon.

        Uses the RDP composition theorem to work backwards from the
        desired cumulative guarantee.
        """
        delta = delta or self._budget.max_delta

        if self.rare_cancer_mode and sample_size < 20:
            scale_factor = max(1.0, 20.0 / max(sample_size, 1))
            target_epsilon = target_epsilon / scale_factor
            logger.info(
                "Rare cancer calibration: effective target epsilon=%.4f (N=%d)",
                target_epsilon,
                sample_size,
            )

        # Binary search for the per-round sigma
        lo, hi = 1e-4, 500.0
        for _ in range(100):
            mid = (lo + hi) / 2.0
            eps_at_mid = self._compute_rdp_total_epsilon(
                sigma=mid,
                max_norm=max_norm,
                num_rounds=num_rounds,
                sample_size=sample_size,
                delta=delta,
            )
            if eps_at_mid > target_epsilon:
                lo = mid
            else:
                hi = mid
            if hi - lo < 1e-8:
                break

        sigma = hi
        achieved_eps = self._compute_rdp_total_epsilon(
            sigma=sigma, max_norm=max_norm,
            num_rounds=num_rounds, sample_size=sample_size, delta=delta,
        )

        result = {
            "sigma": sigma,
            "target_epsilon": target_epsilon,
            "achieved_epsilon": achieved_eps,
            "delta": delta,
            "num_rounds": float(num_rounds),
            "sample_size": float(sample_size),
            "max_norm": max_norm,
        }
        logger.info("Noise calibrated: sigma=%.6f for target eps=%.4f over %d rounds", sigma, target_epsilon, num_rounds)
        return result

    # ------------------------------------------------------------------
    # RDP accounting internals
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_rdp_single(alpha: float, sigma: float) -> float:
        """RDP of the Gaussian mechanism at order alpha."""
        if sigma <= 0:
            return float("inf")
        return alpha / (2.0 * sigma * sigma)

    def _account_rdp(
        self,
        sigma: float,
        max_norm: float,
        sample_size: int,
    ) -> None:
        """Accumulate one round of RDP spending (Poisson subsampling)."""
        q = min(1.0, max_norm * sample_size)  # rough subsampling probability proxy
        for i, alpha in enumerate(self.rdp_orders):
            raw_rdp = self._compute_rdp_single(alpha, sigma)
            if q < 1.0 and alpha > 1:
                # subsampled RDP bound (simplified)
                subsampled_rdp = (1.0 / (alpha - 1.0)) * math.log(
                    1 + q * q * (math.exp((alpha - 1) * raw_rdp) - 1)
                    + sum(
                        math.comb(int(alpha), j) * (q ** j) * ((1 - q) ** (alpha - j))
                        * math.exp((j - 1) * raw_rdp)
                        for j in range(2, min(int(alpha) + 1, 20))
                    )
                ) if alpha == int(alpha) and alpha <= 50 else raw_rdp
                self._budget.rdp_spent[i] += max(subsampled_rdp, 0.0)
            else:
                self._budget.rdp_spent[i] += raw_rdp

    def _rdp_to_epsilon(self, delta: float) -> float:
        """Convert accumulated RDP to (ε, δ) via the optimal conversion."""
        best_eps = float("inf")
        for i, alpha in enumerate(self.rdp_orders):
            if alpha <= 1:
                continue
            eps = self._budget.rdp_spent[i] - math.log(delta) / (alpha - 1.0)
            if eps < best_eps:
                best_eps = eps
        return max(0.0, best_eps)

    def _compute_rdp_total_epsilon(
        self,
        sigma: float,
        max_norm: float,
        num_rounds: int,
        sample_size: int,
        delta: float,
    ) -> float:
        """Estimate total epsilon after *num_rounds* with given sigma."""
        best_eps = float("inf")
        for alpha in self.rdp_orders:
            if alpha <= 1:
                continue
            single_rdp = self._compute_rdp_single(alpha, sigma / max_norm)
            total_rdp = single_rdp * num_rounds
            eps = total_rdp - math.log(delta) / (alpha - 1.0)
            if eps < best_eps:
                best_eps = eps
        return max(0.0, best_eps)

    def _calibrate_sigma(self, epsilon: float, delta: float, sensitivity: float) -> float:
        """Calibrate Gaussian noise σ for single-shot (ε,δ)-DP."""
        if epsilon <= 0:
            return float("inf")
        return float(sensitivity * math.sqrt(2.0 * math.log(1.25 / delta)) / epsilon)

    # ------------------------------------------------------------------
    # Reports
    # ------------------------------------------------------------------

    def get_ledger(self) -> list[dict[str, Any]]:
        """Return the privacy ledger as a list of dicts."""
        return [
            {
                "round": e.round_number,
                "mechanism": e.mechanism,
                "epsilon": e.epsilon,
                "delta": e.delta,
                "sigma": e.noise_sigma,
                "max_norm": e.max_grad_norm,
                "sample_size": e.sample_size,
            }
            for e in self._budget.entries
        ]

    def summary(self) -> dict[str, Any]:
        """Return a summary of current privacy accounting state."""
        remaining = self.remaining_budget()
        return {
            "total_rounds": self._round_counter,
            "total_epsilon": self._budget.total_epsilon,
            "total_delta": self._budget.total_delta,
            "max_epsilon": self._budget.max_epsilon,
            "max_delta": self._budget.max_delta,
            "remaining": remaining,
            "rare_cancer_mode": self.rare_cancer_mode,
            "ledger_entries": len(self._budget.entries),
        }
