"""
TumorModel — mathematical model of multi-clonal tumor dynamics.

Implements Lotka-Volterra inter-clonal competition, Gompertz / logistic
carrying-capacity growth, immune-interaction terms, and treatment
kill-rate coupling.  Each clone is tracked individually with its own
growth rate, drug-sensitivity profile, and competition coefficients.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
from scipy.integrate import solve_ivp

from rareoncograph.exceptions import RareOncoGraphError

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class Clone:
    """A single tumour sub-clone."""
    clone_id: str
    mutations: list[str] = field(default_factory=list)
    frequency: float = 0.0
    cell_count: float = 1e6
    growth_rate: float = 0.02          # per day
    carrying_capacity: float = 1e12    # cells
    death_rate: float = 0.005          # natural per day
    drug_sensitivity: dict[str, float] = field(default_factory=dict)
    fitness: float = 1.0
    is_resistant: bool = False
    parent_clone_id: Optional[str] = None


@dataclass
class TreatmentEffect:
    """Active treatment applied to the tumour."""
    drug: str
    dose: float            # mg
    kill_rate: float       # per day at reference concentration
    start_day: float = 0.0
    duration: float = 28.0  # days
    concentration_profile: Optional[np.ndarray] = None


@dataclass
class TumorState:
    """Snapshot of tumour state at a given time."""
    time: float
    total_cells: float
    clone_populations: dict[str, float]
    clone_frequencies: dict[str, float]
    growth_rates: dict[str, float]


# ---------------------------------------------------------------------------
# Tumor model
# ---------------------------------------------------------------------------

class TumorModel:
    """Multi-clonal tumour dynamics using Lotka-Volterra competition.

    The system of ODEs per clone *i* is:

        dN_i/dt = r_i * N_i * (1 - sum_j(a_ij * N_j) / K_i)
                  - d_i * N_i
                  - sum_drugs( kill_{drug,i} * C_drug * N_i )
                  - immune_kill_rate * N_i

    where *a_ij* is the competition coefficient, *K_i* the carrying
    capacity, *r_i* the intrinsic growth rate, and *C_drug* the local
    drug concentration at time *t*.
    """

    def __init__(
        self,
        growth_model: str = "logistic",
        immune_kill_rate: float = 0.0,
        stochastic_noise: float = 0.0,
    ) -> None:
        self.growth_model = growth_model  # "logistic" | "gompertz"
        self.immune_kill_rate = immune_kill_rate
        self.stochastic_noise = stochastic_noise

        self.clones: dict[str, Clone] = {}
        self.competition_matrix: dict[tuple[str, str], float] = {}
        self.treatments: list[TreatmentEffect] = []
        self._history: list[TumorState] = []

    # -- clone management ---------------------------------------------------

    def add_clone(
        self,
        clone_id: str,
        mutations: list[str],
        frequency: float,
        growth_rate: float = 0.02,
        carrying_capacity: float = 1e12,
        drug_sensitivity: Optional[dict[str, float]] = None,
        parent_clone_id: Optional[str] = None,
    ) -> Clone:
        """Register a new subclone."""
        clone = Clone(
            clone_id=clone_id,
            mutations=list(mutations),
            frequency=frequency,
            growth_rate=growth_rate,
            carrying_capacity=carrying_capacity,
            drug_sensitivity=drug_sensitivity or {},
            parent_clone_id=parent_clone_id,
        )
        self.clones[clone_id] = clone
        # default competition: every clone competes equally
        for other_id in self.clones:
            self.competition_matrix[(clone_id, other_id)] = 1.0
            self.competition_matrix[(other_id, clone_id)] = 1.0
        logger.info("Added clone %s (freq=%.3f, mutations=%s)", clone_id, frequency, mutations)
        return clone

    def set_competition(self, clone_a: str, clone_b: str, alpha: float) -> None:
        """Set asymmetric competition coefficient a_ij."""
        self.competition_matrix[(clone_a, clone_b)] = alpha

    def remove_clone(self, clone_id: str) -> None:
        self.clones.pop(clone_id, None)
        self.competition_matrix = {
            k: v for k, v in self.competition_matrix.items()
            if clone_id not in k
        }

    # -- treatment ----------------------------------------------------------

    def apply_treatment(
        self,
        drug: str,
        dose: float,
        duration: float = 28.0,
        kill_rate: float = 0.05,
        start_day: float = 0.0,
        concentration_profile: Optional[np.ndarray] = None,
    ) -> None:
        """Add an active treatment to the model."""
        self.treatments.append(TreatmentEffect(
            drug=drug,
            dose=dose,
            kill_rate=kill_rate,
            start_day=start_day,
            duration=duration,
            concentration_profile=concentration_profile,
        ))

    # -- ODE system ---------------------------------------------------------

    def _drug_concentration(self, treatment: TreatmentEffect, t: float) -> float:
        """Return normalised drug concentration at time *t*."""
        if t < treatment.start_day or t > treatment.start_day + treatment.duration:
            return 0.0
        if treatment.concentration_profile is not None:
            idx = int((t - treatment.start_day) / treatment.duration * (len(treatment.concentration_profile) - 1))
            idx = max(0, min(idx, len(treatment.concentration_profile) - 1))
            return float(treatment.concentration_profile[idx])
        # default: constant exposure normalised to 1
        return 1.0

    def _growth_term(self, clone: Clone, N_i: float, total_competition: float) -> float:
        """Growth term according to selected model."""
        if N_i <= 0:
            return 0.0
        if self.growth_model == "gompertz":
            ratio = max(total_competition / clone.carrying_capacity, 1e-30)
            return clone.growth_rate * N_i * np.log(clone.carrying_capacity / max(total_competition, 1.0))
        # logistic
        return clone.growth_rate * N_i * (1.0 - total_competition / clone.carrying_capacity)

    def _ode_rhs(self, t: float, y: np.ndarray, clone_ids: list[str]) -> np.ndarray:
        """Right-hand side of the ODE system."""
        n = len(clone_ids)
        dydt = np.zeros(n)

        for i, cid_i in enumerate(clone_ids):
            clone_i = self.clones[cid_i]
            N_i = max(y[i], 0.0)

            # competition sum
            comp_sum = 0.0
            for j, cid_j in enumerate(clone_ids):
                alpha = self.competition_matrix.get((cid_i, cid_j), 1.0)
                comp_sum += alpha * max(y[j], 0.0)

            # growth
            growth = self._growth_term(clone_i, N_i, comp_sum)

            # natural death
            death = clone_i.death_rate * N_i

            # drug kill
            drug_kill = 0.0
            for tx in self.treatments:
                conc = self._drug_concentration(tx, t)
                sensitivity = clone_i.drug_sensitivity.get(tx.drug, 1.0)
                drug_kill += tx.kill_rate * conc * sensitivity * N_i

            # immune kill
            immune = self.immune_kill_rate * N_i

            # noise
            noise = 0.0
            if self.stochastic_noise > 0:
                noise = self.stochastic_noise * N_i * np.random.normal(0, 1)

            dydt[i] = growth - death - drug_kill - immune + noise

        return dydt

    # -- simulation ---------------------------------------------------------

    def simulate_growth(
        self,
        timesteps: int = 365,
        dt: float = 1.0,
        method: str = "RK45",
    ) -> list[TumorState]:
        """Simulate tumour growth for *timesteps* days.

        Returns a list of TumorState snapshots.
        """
        if not self.clones:
            raise RareOncoGraphError("No clones registered in TumorModel")

        clone_ids = list(self.clones.keys())
        y0 = np.array([self.clones[c].cell_count for c in clone_ids], dtype=np.float64)
        t_span = (0.0, timesteps * dt)
        t_eval = np.linspace(0.0, timesteps * dt, timesteps + 1)

        sol = solve_ivp(
            fun=lambda t, y: self._ode_rhs(t, y, clone_ids),
            t_span=t_span,
            y0=y0,
            t_eval=t_eval,
            method=method,
            max_step=dt,
            rtol=1e-8,
            atol=1e-10,
        )

        if not sol.success:
            raise RareOncoGraphError(f"ODE integration failed: {sol.message}")

        states: list[TumorState] = []
        for k in range(sol.y.shape[1]):
            pops = {cid: max(float(sol.y[i, k]), 0.0) for i, cid in enumerate(clone_ids)}
            total = sum(pops.values())
            freqs = {cid: (pops[cid] / total if total > 0 else 0.0) for cid in clone_ids}
            rates = {cid: self.clones[cid].growth_rate for cid in clone_ids}
            states.append(TumorState(
                time=float(sol.t[k]),
                total_cells=total,
                clone_populations=pops,
                clone_frequencies=freqs,
                growth_rates=rates,
            ))

        self._history.extend(states)
        # update clone cell counts to final state
        final = states[-1]
        for cid in clone_ids:
            self.clones[cid].cell_count = final.clone_populations[cid]
            self.clones[cid].frequency = final.clone_frequencies[cid]

        return states

    def get_clone_dynamics(self) -> dict[str, list[dict[str, float]]]:
        """Return time-series data per clone from simulation history."""
        dynamics: dict[str, list[dict[str, float]]] = {}
        for cid in self.clones:
            dynamics[cid] = [
                {"time": s.time, "population": s.clone_populations.get(cid, 0.0),
                 "frequency": s.clone_frequencies.get(cid, 0.0)}
                for s in self._history
            ]
        return dynamics

    def predict_resistance_emergence(
        self,
        drug: str,
        resistance_threshold: float = 0.1,
    ) -> dict[str, Any]:
        """Predict when a resistant clone may overtake *resistance_threshold* frequency.

        Examines simulation history for clones with low drug sensitivity.
        """
        resistant_clones = [
            c for c in self.clones.values()
            if c.drug_sensitivity.get(drug, 1.0) < 0.3
        ]
        if not resistant_clones:
            return {"predicted": False, "message": "No resistant clones identified"}

        results: list[dict[str, Any]] = []
        for rc in resistant_clones:
            for state in self._history:
                freq = state.clone_frequencies.get(rc.clone_id, 0.0)
                if freq >= resistance_threshold:
                    results.append({
                        "clone_id": rc.clone_id,
                        "mutations": rc.mutations,
                        "time_to_resistance": state.time,
                        "frequency_at_detection": freq,
                    })
                    break

        if results:
            earliest = min(results, key=lambda r: r["time_to_resistance"])
            return {
                "predicted": True,
                "earliest_resistance_day": earliest["time_to_resistance"],
                "resistant_clones": results,
            }
        return {
            "predicted": False,
            "message": "Resistant clones present but below threshold in simulation window",
            "resistant_clone_ids": [c.clone_id for c in resistant_clones],
        }

    def get_total_burden(self) -> float:
        return sum(c.cell_count for c in self.clones.values())

    def get_state(self) -> TumorState:
        total = self.get_total_burden()
        pops = {c.clone_id: c.cell_count for c in self.clones.values()}
        freqs = {c.clone_id: (c.cell_count / total if total > 0 else 0.0) for c in self.clones.values()}
        rates = {c.clone_id: c.growth_rate for c in self.clones.values()}
        return TumorState(
            time=self._history[-1].time if self._history else 0.0,
            total_cells=total,
            clone_populations=pops,
            clone_frequencies=freqs,
            growth_rates=rates,
        )

    def reset(self) -> None:
        self._history.clear()
        self.treatments.clear()
