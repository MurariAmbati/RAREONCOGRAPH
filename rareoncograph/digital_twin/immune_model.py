"""
ImmuneModel — tumour-immune interaction dynamics.

Extends the Kuznetsov-Taylor (1994) model of CTL–tumour interactions
with T-cell exhaustion, checkpoint-blockade effects, neoantigen-load
modulation, and NK-cell innate killing.  The core system is:

    dE/dt  = s + ρ·T·N/(g+N) − δ·E − (k_exhaust)·E·N
    dN/dt  = r·N·(1−N/K) − k_kill·E·N / (1 + N/h)

where E = effector T cells, N = tumour cells, s = basal immune influx,
ρ = maximal T-cell proliferation, g = half-saturation, δ = T-cell
death rate, k_kill = CTL killing efficacy.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
from scipy.integrate import solve_ivp

from rareoncograph.exceptions import RareOncoGraphError

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Parameter containers
# ---------------------------------------------------------------------------

@dataclass
class ImmuneParameters:
    """Parameters for the Kuznetsov-Taylor immune model."""
    # effector T-cell dynamics
    basal_influx: float = 1.3e4        # s — cells/day basal CTL supply
    max_proliferation: float = 0.0125  # ρ — max T-cell recruitment rate
    half_saturation: float = 2.02e7    # g — tumour cells at half-max stim
    effector_death_rate: float = 0.0412  # δ — per day
    kill_rate: float = 1.101e-7        # k_kill — CTL killing rate constant
    kill_saturation: float = 1e8       # h — tumour density for kill saturation

    # exhaustion
    exhaustion_rate: float = 1e-10     # k_exhaust — exhaustion coefficient
    pd1_expression: float = 0.0        # 0..1, fraction of exhausted CTLs

    # tumour intrinsic (overridden by TumorModel when coupled)
    tumour_growth_rate: float = 0.018  # r — per day
    carrying_capacity: float = 1e12    # K

    # neoantigen modulation
    neoantigen_scaling: float = 1.0    # multiplier on kill_rate from neoantigen load

    # NK cells (simplified)
    nk_kill_rate: float = 5e-8         # background innate killing


@dataclass
class ImmunotherapyAgent:
    """An immunotherapy drug."""
    name: str
    agent_type: str = "anti_pd1"       # anti_pd1, anti_pdl1, anti_ctla4, combo
    efficacy: float = 0.5              # 0..1, relative potency
    exhaustion_reversal: float = 0.5   # fraction of exhaustion reversed
    proliferation_boost: float = 1.5   # multiplier on ρ
    start_day: float = 0.0
    duration: float = 365.0
    infusion_interval: float = 21.0    # days between infusions


@dataclass
class ImmuneState:
    """Snapshot of immune system state."""
    time: float
    effector_cells: float
    tumour_cells: float
    exhaustion_level: float
    kill_rate_effective: float
    nk_contribution: float


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class ImmuneModel:
    """Tumour-immune interaction model based on extended Kuznetsov-Taylor."""

    def __init__(self, params: Optional[ImmuneParameters] = None) -> None:
        self.params = params or ImmuneParameters()
        self.immunotherapies: list[ImmunotherapyAgent] = []
        self._history: list[ImmuneState] = []
        self._exhaustion_accumulator: float = 0.0

    # -- immunotherapy ------------------------------------------------------

    def apply_immunotherapy(self, agent: ImmunotherapyAgent) -> None:
        """Add an immunotherapy agent to the model."""
        self.immunotherapies.append(agent)
        logger.info("Applied immunotherapy: %s (%s)", agent.name, agent.agent_type)

    # -- modulation helpers -------------------------------------------------

    def _immunotherapy_active(self, agent: ImmunotherapyAgent, t: float) -> bool:
        if t < agent.start_day or t > agent.start_day + agent.duration:
            return False
        # pulsed dosing: active within 7 days of each infusion
        cycle_day = (t - agent.start_day) % agent.infusion_interval
        return cycle_day < 7.0

    def _effective_params(self, t: float) -> ImmuneParameters:
        """Compute time-dependent effective parameters."""
        p = ImmuneParameters(
            basal_influx=self.params.basal_influx,
            max_proliferation=self.params.max_proliferation,
            half_saturation=self.params.half_saturation,
            effector_death_rate=self.params.effector_death_rate,
            kill_rate=self.params.kill_rate,
            kill_saturation=self.params.kill_saturation,
            exhaustion_rate=self.params.exhaustion_rate,
            pd1_expression=self.params.pd1_expression,
            tumour_growth_rate=self.params.tumour_growth_rate,
            carrying_capacity=self.params.carrying_capacity,
            neoantigen_scaling=self.params.neoantigen_scaling,
            nk_kill_rate=self.params.nk_kill_rate,
        )
        for agent in self.immunotherapies:
            if not self._immunotherapy_active(agent, t):
                continue
            if agent.agent_type in ("anti_pd1", "anti_pdl1"):
                p.exhaustion_rate *= max(0.0, 1.0 - agent.exhaustion_reversal * agent.efficacy)
                p.pd1_expression *= max(0.0, 1.0 - agent.efficacy)
                p.max_proliferation *= agent.proliferation_boost
            elif agent.agent_type == "anti_ctla4":
                p.basal_influx *= (1.0 + agent.efficacy)
                p.max_proliferation *= agent.proliferation_boost * 0.8
            elif agent.agent_type == "combo":
                p.exhaustion_rate *= max(0.0, 1.0 - agent.exhaustion_reversal * agent.efficacy)
                p.pd1_expression *= max(0.0, 1.0 - agent.efficacy * 0.8)
                p.max_proliferation *= agent.proliferation_boost * 1.2
                p.basal_influx *= (1.0 + agent.efficacy * 0.5)
        return p

    # -- ODE ----------------------------------------------------------------

    def _ode_rhs(self, t: float, y: np.ndarray) -> np.ndarray:
        E, N, X = y[0], y[1], y[2]  # effectors, tumour, exhaustion marker
        E = max(E, 0.0)
        N = max(N, 0.0)
        X = max(X, 0.0)

        p = self._effective_params(t)

        # effective kill rate accounting for exhaustion and neoantigens
        exhaust_factor = max(0.0, 1.0 - X)
        k_eff = p.kill_rate * p.neoantigen_scaling * exhaust_factor

        # effector dynamics
        recruitment = p.max_proliferation * E * N / (p.half_saturation + N)
        dE = p.basal_influx + recruitment - p.effector_death_rate * E - p.exhaustion_rate * E * N

        # tumour dynamics
        growth = p.tumour_growth_rate * N * (1.0 - N / p.carrying_capacity)
        ctl_kill = k_eff * E * N / (1.0 + N / p.kill_saturation)
        nk_kill = p.nk_kill_rate * N
        dN = growth - ctl_kill - nk_kill

        # exhaustion accumulates with chronic antigen exposure
        dX = p.exhaustion_rate * E * N * 1e-6 - 0.01 * X  # slow decay

        return np.array([dE, dN, dX])

    # -- simulation ---------------------------------------------------------

    def simulate_immune_response(
        self,
        tumor_state: dict[str, float],
        time_horizon: float = 365.0,
        dt: float = 1.0,
        initial_effectors: Optional[float] = None,
    ) -> list[ImmuneState]:
        """Simulate immune response given initial tumour state.

        Parameters
        ----------
        tumor_state : dict with 'total_cells' and optionally 'growth_rate', 'carrying_capacity'
        time_horizon : simulation days
        """
        N0 = tumor_state.get("total_cells", 1e8)
        if "growth_rate" in tumor_state:
            self.params.tumour_growth_rate = tumor_state["growth_rate"]
        if "carrying_capacity" in tumor_state:
            self.params.carrying_capacity = tumor_state["carrying_capacity"]

        E0 = initial_effectors if initial_effectors is not None else self.params.basal_influx / self.params.effector_death_rate
        X0 = self._exhaustion_accumulator

        y0 = np.array([E0, N0, X0], dtype=np.float64)
        t_eval = np.linspace(0.0, time_horizon, int(time_horizon / dt) + 1)

        sol = solve_ivp(
            self._ode_rhs, (0.0, time_horizon), y0,
            t_eval=t_eval, method="RK45", rtol=1e-8, atol=1e-10,
        )
        if not sol.success:
            raise RareOncoGraphError(f"Immune ODE integration failed: {sol.message}")

        states: list[ImmuneState] = []
        for k in range(sol.y.shape[1]):
            E_k, N_k, X_k = sol.y[0, k], sol.y[1, k], sol.y[2, k]
            p = self._effective_params(sol.t[k])
            exhaust_factor = max(0.0, 1.0 - max(X_k, 0.0))
            k_eff = p.kill_rate * p.neoantigen_scaling * exhaust_factor
            states.append(ImmuneState(
                time=float(sol.t[k]),
                effector_cells=max(E_k, 0.0),
                tumour_cells=max(N_k, 0.0),
                exhaustion_level=max(X_k, 0.0),
                kill_rate_effective=k_eff,
                nk_contribution=p.nk_kill_rate * max(N_k, 0.0),
            ))

        self._history.extend(states)
        self._exhaustion_accumulator = states[-1].exhaustion_level
        return states

    # -- exhaustion modelling -----------------------------------------------

    def model_exhaustion(self, time: float) -> dict[str, float]:
        """Return exhaustion metrics at a given time from simulation history."""
        if not self._history:
            return {"exhaustion_level": 0.0, "effective_kill_fraction": 1.0}

        closest = min(self._history, key=lambda s: abs(s.time - time))
        return {
            "exhaustion_level": closest.exhaustion_level,
            "effective_kill_fraction": max(0.0, 1.0 - closest.exhaustion_level),
            "effector_cells": closest.effector_cells,
            "time": closest.time,
        }

    # -- prediction ---------------------------------------------------------

    def predict_immunotherapy_response(
        self,
        neoantigen_load: float,
        tmb: float,
        pd_l1: float,
        time_horizon: float = 365.0,
    ) -> dict[str, Any]:
        """Predict immunotherapy response using biomarker-parameterised simulation.

        Higher neoantigen_load & TMB → stronger immune recognition.
        Higher PD-L1 → more baseline exhaustion, but also more benefit from anti-PD1.
        """
        # modulate parameters based on biomarkers
        tmb_factor = np.clip(tmb / 10.0, 0.5, 3.0)  # 10 mut/Mb as reference
        neo_factor = np.clip(neoantigen_load / 100.0, 0.5, 3.0)
        self.params.neoantigen_scaling = float(tmb_factor * neo_factor)
        self.params.pd1_expression = float(np.clip(pd_l1 / 100.0, 0.0, 1.0))

        # baseline immune exhaustion from PD-L1
        self._exhaustion_accumulator = float(np.clip(pd_l1 / 200.0, 0.0, 0.5))

        # simulate without therapy
        baseline_states = self.simulate_immune_response(
            {"total_cells": 1e9}, time_horizon=time_horizon,
        )
        baseline_final = baseline_states[-1].tumour_cells

        # simulate with therapy if agents are registered
        treated_final = baseline_final
        treated_states: list[ImmuneState] = []
        if self.immunotherapies:
            self._exhaustion_accumulator = float(np.clip(pd_l1 / 200.0, 0.0, 0.5))
            self._history.clear()
            treated_states = self.simulate_immune_response(
                {"total_cells": 1e9}, time_horizon=time_horizon,
            )
            treated_final = treated_states[-1].tumour_cells

        # classify response
        if baseline_final > 0:
            reduction = 1.0 - treated_final / baseline_final
        else:
            reduction = 0.0

        if reduction >= 0.95:
            response = "CR"
        elif reduction >= 0.30:
            response = "PR"
        elif reduction >= -0.20:
            response = "SD"
        else:
            response = "PD"

        # compute immune score
        immune_score = float(np.clip(
            0.3 * tmb_factor + 0.3 * neo_factor + 0.2 * (1.0 - self.params.pd1_expression) + 0.2 * reduction,
            0.0, 1.0,
        ))

        return {
            "predicted_response": response,
            "tumour_reduction_fraction": float(reduction),
            "immune_score": immune_score,
            "baseline_final_tumour": float(baseline_final),
            "treated_final_tumour": float(treated_final),
            "neoantigen_scaling": self.params.neoantigen_scaling,
            "biomarkers": {
                "tmb": tmb,
                "neoantigen_load": neoantigen_load,
                "pd_l1": pd_l1,
            },
        }

    def get_history(self) -> list[ImmuneState]:
        return list(self._history)

    def reset(self) -> None:
        self._history.clear()
        self.immunotherapies.clear()
        self._exhaustion_accumulator = 0.0
