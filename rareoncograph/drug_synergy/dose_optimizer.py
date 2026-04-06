"""
Multi-objective dose optimisation for drug combinations.

Finds dose schedules that maximise synergy and efficacy while keeping
toxicity within acceptable limits.  Uses Pareto-front exploration,
population PK–based dosing, and clinical schedule generation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum, unique
from typing import Any, Callable, Optional, Sequence

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import differential_evolution, minimize
from scipy.special import expit
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel

from rareoncograph.exceptions import ModelError, RareOncoGraphError
from rareoncograph.types import ConfidenceScore

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@unique
class ScheduleFrequency(str, Enum):
    QD = "QD"      # once daily
    BID = "BID"    # twice daily
    Q3D = "Q3D"    # every 3 days
    QW = "QW"      # once weekly
    Q2W = "Q2W"    # every 2 weeks
    Q3W = "Q3W"    # every 3 weeks (cycle-based)
    CONTINUOUS = "continuous"


@dataclass
class PKParameters:
    """Population pharmacokinetic parameters for one drug."""
    drug_id: str
    clearance: float  # L/h
    volume_central: float  # L
    volume_peripheral: float = 0.0  # L (2-compartment)
    inter_compartmental_cl: float = 0.0  # L/h
    bioavailability: float = 1.0
    half_life_hours: float = 12.0
    tmax_hours: float = 2.0
    protein_binding: float = 0.0  # fraction bound
    therapeutic_index: float = 3.0

    @property
    def ke(self) -> float:
        """Elimination rate constant."""
        return self.clearance / max(self.volume_central, 0.01)

    def steady_state_cmax(self, dose: float, interval_hours: float) -> float:
        """Approximate Cmax at steady state (1-compartment)."""
        ke = self.ke
        tau = interval_hours
        f = self.bioavailability
        accumulation = 1.0 / (1.0 - np.exp(-ke * tau) + 1e-12)
        return (f * dose / self.volume_central) * accumulation

    def auc_ss(self, dose: float, interval_hours: float) -> float:
        """Approximate AUC per interval at steady state."""
        f = self.bioavailability
        return (f * dose) / max(self.clearance, 1e-6)


@dataclass
class ToxicityModel:
    """Simple pharmacodynamic toxicity estimator."""
    drug_id: str
    max_tolerated_dose: float
    dose_limiting_toxicities: list[str] = field(default_factory=list)
    grade3_threshold: float = 0.0  # exposure at which ≥ grade 3 is 30 %
    hill_coefficient: float = 2.0

    def toxicity_probability(self, dose: float) -> float:
        """Sigmoid toxicity model: P(tox) = dose^h / (MTD^h + dose^h)."""
        d = max(dose, 0.0)
        mtd = max(self.max_tolerated_dose, 1e-6)
        h = self.hill_coefficient
        return float(d ** h / (mtd ** h + d ** h))


@dataclass
class DosePoint:
    """A specific dose combination with scores."""
    dose_drug1: float
    dose_drug2: float
    efficacy: float = 0.0
    synergy: float = 0.0
    toxicity_drug1: float = 0.0
    toxicity_drug2: float = 0.0
    combined_toxicity: float = 0.0
    utility: float = 0.0


@dataclass
class ClinicalSchedule:
    """Suggested clinical dosing schedule."""
    drug1_dose: float
    drug1_unit: str = "mg"
    drug1_frequency: ScheduleFrequency = ScheduleFrequency.QD
    drug2_dose: float = 0.0
    drug2_unit: str = "mg"
    drug2_frequency: ScheduleFrequency = ScheduleFrequency.QD
    cycle_length_days: int = 21
    rationale: str = ""
    predicted_efficacy: float = 0.0
    predicted_toxicity: float = 0.0
    utility: float = 0.0


# ---------------------------------------------------------------------------
# Dose optimizer
# ---------------------------------------------------------------------------

class DoseOptimizer:
    """Optimise combination doses for maximum synergy with acceptable toxicity.

    Multi-objective framework:
        maximise  w_eff · Efficacy(d1,d2) + w_syn · Synergy(d1,d2)
        minimise  w_tox · Toxicity(d1,d2)
    subject to  Toxicity(d1,d2) ≤ max_tox_threshold
    """

    def __init__(
        self,
        efficacy_weight: float = 0.5,
        synergy_weight: float = 0.3,
        toxicity_weight: float = 0.2,
        max_tox_threshold: float = 0.30,
        n_grid_points: int = 50,
        random_state: int = 42,
    ) -> None:
        self.w_eff = efficacy_weight
        self.w_syn = synergy_weight
        self.w_tox = toxicity_weight
        self.max_tox = max_tox_threshold
        self.n_grid = n_grid_points
        self._rng = np.random.default_rng(random_state)

    # ------------------------------------------------------------------
    # Core optimisation
    # ------------------------------------------------------------------

    def optimize_doses(
        self,
        drug1_pk: PKParameters,
        drug2_pk: PKParameters,
        synergy_model: Callable[[float, float], float],
        toxicity_model1: ToxicityModel,
        toxicity_model2: ToxicityModel,
        dose_range1: tuple[float, float] = (0.0, 1.0),
        dose_range2: tuple[float, float] = (0.0, 1.0),
    ) -> DosePoint:
        """Find the optimal dose combination.

        Parameters
        ----------
        synergy_model : callable (dose1, dose2) → synergy score.
        toxicity_model1, toxicity_model2 : per-drug toxicity models.
        dose_range1, dose_range2 : search bounds (fraction of MTD).
        """

        def neg_utility(x: np.ndarray) -> float:
            d1, d2 = float(x[0]), float(x[1])
            syn = synergy_model(d1 * toxicity_model1.max_tolerated_dose,
                                d2 * toxicity_model2.max_tolerated_dose)
            # Efficacy modelled as dose-response sigmoid
            eff1 = expit(4.0 * (d1 - 0.3))
            eff2 = expit(4.0 * (d2 - 0.3))
            efficacy = 1.0 - (1.0 - eff1) * (1.0 - eff2)

            tox1 = toxicity_model1.toxicity_probability(d1 * toxicity_model1.max_tolerated_dose)
            tox2 = toxicity_model2.toxicity_probability(d2 * toxicity_model2.max_tolerated_dose)
            combined_tox = 1.0 - (1.0 - tox1) * (1.0 - tox2)

            if combined_tox > self.max_tox:
                penalty = 10.0 * (combined_tox - self.max_tox) ** 2
            else:
                penalty = 0.0

            utility = (self.w_eff * efficacy + self.w_syn * syn - self.w_tox * combined_tox)
            return -(utility - penalty)

        result = differential_evolution(
            neg_utility,
            bounds=[dose_range1, dose_range2],
            seed=int(self._rng.integers(0, 2**31)),
            maxiter=200,
            tol=1e-6,
            popsize=20,
        )

        d1_frac, d2_frac = result.x
        d1_abs = d1_frac * toxicity_model1.max_tolerated_dose
        d2_abs = d2_frac * toxicity_model2.max_tolerated_dose

        syn = synergy_model(d1_abs, d2_abs)
        eff1 = expit(4.0 * (d1_frac - 0.3))
        eff2 = expit(4.0 * (d2_frac - 0.3))
        efficacy = 1.0 - (1.0 - eff1) * (1.0 - eff2)
        tox1 = toxicity_model1.toxicity_probability(d1_abs)
        tox2 = toxicity_model2.toxicity_probability(d2_abs)
        combined_tox = 1.0 - (1.0 - tox1) * (1.0 - tox2)

        optimal = DosePoint(
            dose_drug1=d1_abs,
            dose_drug2=d2_abs,
            efficacy=float(efficacy),
            synergy=float(syn),
            toxicity_drug1=float(tox1),
            toxicity_drug2=float(tox2),
            combined_toxicity=float(combined_tox),
            utility=float(-result.fun),
        )
        logger.info(
            "Optimal doses: D1=%.2f D2=%.2f  utility=%.3f  tox=%.3f",
            d1_abs, d2_abs, optimal.utility, optimal.combined_toxicity,
        )
        return optimal

    # ------------------------------------------------------------------
    # Pareto front
    # ------------------------------------------------------------------

    def pareto_front(
        self,
        dose_combinations: Sequence[tuple[float, float]],
        efficacy_scores: np.ndarray,
        toxicity_scores: np.ndarray,
    ) -> list[DosePoint]:
        """Identify the Pareto-optimal dose combinations.

        A point is Pareto-optimal if no other point is simultaneously
        better in efficacy and better (lower) in toxicity.

        Returns sorted list of DosePoints on the Pareto front.
        """
        eff = np.asarray(efficacy_scores, dtype=np.float64)
        tox = np.asarray(toxicity_scores, dtype=np.float64)
        n = len(dose_combinations)

        is_pareto = np.ones(n, dtype=bool)
        for i in range(n):
            if not is_pareto[i]:
                continue
            for j in range(n):
                if i == j or not is_pareto[j]:
                    continue
                # j dominates i if j has >= efficacy AND <= toxicity (strictly better in at least one)
                if eff[j] >= eff[i] and tox[j] <= tox[i]:
                    if eff[j] > eff[i] or tox[j] < tox[i]:
                        is_pareto[i] = False
                        break

        front: list[DosePoint] = []
        for idx in np.where(is_pareto)[0]:
            d1, d2 = dose_combinations[idx]
            front.append(DosePoint(
                dose_drug1=d1,
                dose_drug2=d2,
                efficacy=float(eff[idx]),
                combined_toxicity=float(tox[idx]),
                utility=float(eff[idx] - tox[idx]),
            ))

        front.sort(key=lambda p: p.efficacy, reverse=True)
        logger.info("Pareto front: %d/%d points are non-dominated", len(front), n)
        return front

    # ------------------------------------------------------------------
    # Bayesian dose exploration
    # ------------------------------------------------------------------

    def bayesian_explore(
        self,
        observed_doses: np.ndarray,
        observed_utility: np.ndarray,
        bounds: tuple[tuple[float, float], tuple[float, float]],
        n_suggestions: int = 5,
    ) -> list[tuple[float, float]]:
        """Bayesian optimisation step for adaptive dose exploration.

        Fits a Gaussian process to observed (dose → utility) and suggests
        the next dose combinations that maximise expected improvement.
        """
        kernel = Matern(nu=2.5) + WhiteKernel(noise_level=0.01)
        gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=5)
        gp.fit(observed_doses, observed_utility)

        best_util = np.max(observed_utility)

        def neg_ei(x: np.ndarray) -> float:
            mu, sigma = gp.predict(x.reshape(1, -1), return_std=True)
            sigma = max(float(sigma), 1e-8)
            z = (float(mu) - best_util) / sigma
            from scipy.stats import norm
            ei = sigma * (z * norm.cdf(z) + norm.pdf(z))
            return -ei

        suggestions: list[tuple[float, float]] = []
        for _ in range(n_suggestions):
            res = differential_evolution(
                neg_ei, bounds=list(bounds),
                seed=int(self._rng.integers(0, 2**31)),
                maxiter=50, tol=1e-4,
            )
            suggestions.append((float(res.x[0]), float(res.x[1])))

        return suggestions

    # ------------------------------------------------------------------
    # Clinical schedule generation
    # ------------------------------------------------------------------

    def suggest_clinical_schedule(
        self,
        optimal_doses: DosePoint,
        pk1: PKParameters,
        pk2: PKParameters,
    ) -> ClinicalSchedule:
        """Translate optimal doses into a practical clinical dosing schedule.

        Uses PK half-lives to determine frequency and rounds doses to
        convenient pill strengths.
        """
        freq1 = self._pk_to_frequency(pk1)
        freq2 = self._pk_to_frequency(pk2)

        # Round to nearest convenient dose
        dose1_rounded = self._round_dose(optimal_doses.dose_drug1)
        dose2_rounded = self._round_dose(optimal_doses.dose_drug2)

        # Determine cycle length (use longer-acting drug's schedule)
        cycle_days = 21  # default 3-week cycles
        if freq1 in (ScheduleFrequency.Q3W, ScheduleFrequency.Q2W) or \
           freq2 in (ScheduleFrequency.Q3W, ScheduleFrequency.Q2W):
            cycle_days = 21
        elif freq1 in (ScheduleFrequency.QW,) or freq2 in (ScheduleFrequency.QW,):
            cycle_days = 28

        # PK-based AUC check
        interval1_h = self._frequency_to_hours(freq1)
        interval2_h = self._frequency_to_hours(freq2)
        auc1 = pk1.auc_ss(dose1_rounded, interval1_h)
        auc2 = pk2.auc_ss(dose2_rounded, interval2_h)

        rationale_parts = [
            f"D1 {dose1_rounded}mg {freq1.value} (t½={pk1.half_life_hours:.1f}h, AUC_ss≈{auc1:.1f})",
            f"D2 {dose2_rounded}mg {freq2.value} (t½={pk2.half_life_hours:.1f}h, AUC_ss≈{auc2:.1f})",
            f"Predicted efficacy={optimal_doses.efficacy:.2f}, toxicity={optimal_doses.combined_toxicity:.2f}",
        ]

        return ClinicalSchedule(
            drug1_dose=dose1_rounded,
            drug1_frequency=freq1,
            drug2_dose=dose2_rounded,
            drug2_frequency=freq2,
            cycle_length_days=cycle_days,
            rationale="; ".join(rationale_parts),
            predicted_efficacy=optimal_doses.efficacy,
            predicted_toxicity=optimal_doses.combined_toxicity,
            utility=optimal_doses.utility,
        )

    # ------------------------------------------------------------------
    # Grid search helper
    # ------------------------------------------------------------------

    def grid_evaluate(
        self,
        synergy_model: Callable[[float, float], float],
        toxicity_model1: ToxicityModel,
        toxicity_model2: ToxicityModel,
        n_points: int | None = None,
    ) -> tuple[list[tuple[float, float]], np.ndarray, np.ndarray]:
        """Evaluate synergy/toxicity on an even grid of dose fractions.

        Returns (dose_combos, efficacy, toxicity) for Pareto analysis.
        """
        n = n_points or self.n_grid
        fracs = np.linspace(0.05, 1.0, n)
        combos: list[tuple[float, float]] = []
        effs: list[float] = []
        toxs: list[float] = []

        for f1 in fracs:
            for f2 in fracs:
                d1 = f1 * toxicity_model1.max_tolerated_dose
                d2 = f2 * toxicity_model2.max_tolerated_dose
                syn = synergy_model(d1, d2)
                eff1 = float(expit(4.0 * (f1 - 0.3)))
                eff2 = float(expit(4.0 * (f2 - 0.3)))
                efficacy = 1.0 - (1.0 - eff1) * (1.0 - eff2) + 0.3 * syn
                tox1 = toxicity_model1.toxicity_probability(d1)
                tox2 = toxicity_model2.toxicity_probability(d2)
                combined_tox = 1.0 - (1.0 - tox1) * (1.0 - tox2)

                combos.append((d1, d2))
                effs.append(efficacy)
                toxs.append(combined_tox)

        return combos, np.array(effs), np.array(toxs)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _pk_to_frequency(pk: PKParameters) -> ScheduleFrequency:
        """Map PK half-life to a dosing frequency."""
        hl = pk.half_life_hours
        if hl < 6:
            return ScheduleFrequency.BID
        if hl < 18:
            return ScheduleFrequency.QD
        if hl < 72:
            return ScheduleFrequency.Q3D
        if hl < 168:
            return ScheduleFrequency.QW
        if hl < 336:
            return ScheduleFrequency.Q2W
        return ScheduleFrequency.Q3W

    @staticmethod
    def _frequency_to_hours(freq: ScheduleFrequency) -> float:
        return {
            ScheduleFrequency.BID: 12.0,
            ScheduleFrequency.QD: 24.0,
            ScheduleFrequency.Q3D: 72.0,
            ScheduleFrequency.QW: 168.0,
            ScheduleFrequency.Q2W: 336.0,
            ScheduleFrequency.Q3W: 504.0,
            ScheduleFrequency.CONTINUOUS: 24.0,
        }.get(freq, 24.0)

    @staticmethod
    def _round_dose(dose: float) -> float:
        """Round dose to a convenient clinical pill strength."""
        if dose <= 0:
            return 0.0
        # Standard pill increments: 5, 10, 15, 20, 25, 50, 75, 100, 150, 200, ...
        strengths = [1, 2.5, 5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 80, 100,
                     120, 125, 150, 175, 200, 250, 300, 400, 500, 600, 750, 1000]
        best = min(strengths, key=lambda s: abs(s - dose))
        return float(best)
