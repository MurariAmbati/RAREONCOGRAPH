"""
ScenarioEngine — run what-if scenarios at scale on digital twins.

Provides Monte Carlo ensemble simulation, a scenario library for
common clinical questions, virtual randomised controlled trials, and
comparative-effectiveness analysis.  Designed for both individual
patient counselling and population-level decision support.
"""

from __future__ import annotations

import copy
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

from rareoncograph.exceptions import RareOncoGraphError
from rareoncograph.digital_twin.patient_twin import PatientDigitalTwin, TrajectoryPoint
from rareoncograph.digital_twin.treatment_simulator import (
    TreatmentSimulator,
    TreatmentProtocol,
    DrugSchedule,
    ProtocolResult,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Scenario definitions
# ---------------------------------------------------------------------------

@dataclass
class ScenarioDef:
    """Definition of a single what-if scenario."""
    name: str
    description: str = ""
    actions: list[dict[str, Any]] = field(default_factory=list)
    # actions: list of dicts, each with 'type' and type-specific params
    #   type='apply_treatment'  → drug, dose, duration
    #   type='modify_parameter' → target, parameter, value
    #   type='wait'             → days
    #   type='protocol'         → TreatmentProtocol dict
    time_horizon_days: int = 365
    n_replicates: int = 1


@dataclass
class ScenarioResult:
    """Result of a single scenario run."""
    scenario_name: str
    final_tumor_burden: float
    nadir_tumor_burden: float
    final_tumor_cells: float
    trajectory: list[dict[str, float]]
    best_response: str
    time_to_progression: Optional[float]
    clonal_diversity: dict[str, float]
    execution_time_s: float


@dataclass
class EnsembleResult:
    """Aggregated results from a Monte Carlo ensemble."""
    scenario_name: str
    n_samples: int
    median_final_burden: float
    mean_final_burden: float
    ci_lower: float
    ci_upper: float
    response_distribution: dict[str, float]  # CR/PR/SD/PD → fraction
    median_ttp: float
    ttp_ci: tuple[float, float]
    individual_results: list[ScenarioResult]


@dataclass
class VirtualRCTResult:
    """Results from a virtual randomised controlled trial."""
    arms: list[str]
    n_per_arm: int
    arm_results: dict[str, EnsembleResult]
    hazard_ratios: dict[str, float]
    p_values: dict[str, float]
    recommended_arm: str
    effect_size: float


# ---------------------------------------------------------------------------
# Scenario library (pre-defined templates)
# ---------------------------------------------------------------------------

_SCENARIO_LIBRARY: dict[str, ScenarioDef] = {
    "best_case": ScenarioDef(
        name="best_case",
        description="Optimistic scenario: high drug sensitivity, strong immune response",
        actions=[
            {"type": "modify_parameter", "target": "immune", "parameter": "kill_rate", "multiplier": 2.0},
            {"type": "modify_parameter", "target": "immune", "parameter": "neoantigen_scaling", "multiplier": 1.5},
        ],
        time_horizon_days=365,
    ),
    "worst_case": ScenarioDef(
        name="worst_case",
        description="Pessimistic scenario: resistant tumour, immunosuppression",
        actions=[
            {"type": "modify_parameter", "target": "tumor", "parameter": "growth_rate", "multiplier": 1.5},
            {"type": "modify_parameter", "target": "immune", "parameter": "kill_rate", "multiplier": 0.3},
            {"type": "modify_parameter", "target": "immune", "parameter": "exhaustion_rate", "multiplier": 3.0},
        ],
        time_horizon_days=365,
    ),
    "treatment_switch": ScenarioDef(
        name="treatment_switch",
        description="Switch therapy at day 90",
        actions=[
            {"type": "apply_treatment", "drug": "drug_a", "dose": 100.0, "duration": 90.0},
            {"type": "wait", "days": 90},
            {"type": "apply_treatment", "drug": "drug_b", "dose": 80.0, "duration": 180.0},
        ],
        time_horizon_days=365,
    ),
    "dose_escalation": ScenarioDef(
        name="dose_escalation",
        description="Escalate dose by 25% every 2 cycles",
        actions=[
            {"type": "apply_treatment", "drug": "drug_a", "dose": 75.0, "duration": 42.0},
            {"type": "apply_treatment", "drug": "drug_a", "dose": 93.75, "duration": 42.0},
            {"type": "apply_treatment", "drug": "drug_a", "dose": 117.0, "duration": 42.0},
        ],
        time_horizon_days=180,
    ),
    "drug_holiday": ScenarioDef(
        name="drug_holiday",
        description="Treatment holiday for 4 weeks after 3 cycles",
        actions=[
            {"type": "apply_treatment", "drug": "drug_a", "dose": 100.0, "duration": 63.0},
            {"type": "wait", "days": 28},
            {"type": "apply_treatment", "drug": "drug_a", "dose": 100.0, "duration": 63.0},
        ],
        time_horizon_days=200,
    ),
}


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class ScenarioEngine:
    """Run what-if scenarios and virtual trials on digital twins."""

    def __init__(self, seed: Optional[int] = None) -> None:
        self.rng = np.random.default_rng(seed)
        self.treatment_sim = TreatmentSimulator()
        self.scenario_library = dict(_SCENARIO_LIBRARY)

    def register_scenario(self, scenario: ScenarioDef) -> None:
        self.scenario_library[scenario.name] = scenario

    # -- single scenario execution ------------------------------------------

    def run_scenario(
        self,
        twin: PatientDigitalTwin,
        scenario_def: ScenarioDef | str,
    ) -> ScenarioResult:
        """Execute a single scenario on a cloned twin."""
        if isinstance(scenario_def, str):
            if scenario_def not in self.scenario_library:
                raise RareOncoGraphError(f"Unknown scenario: {scenario_def}")
            scenario_def = self.scenario_library[scenario_def]

        t0 = time.monotonic()
        twin_copy = twin.clone()
        trajectory: list[dict[str, float]] = []
        day = 0.0

        for action in scenario_def.actions:
            atype = action.get("type", "")

            if atype == "apply_treatment":
                drug = action["drug"]
                dose = action["dose"]
                duration = action.get("duration", 28.0)
                twin_copy.tumor_model.apply_treatment(
                    drug=drug, dose=dose, duration=duration,
                    kill_rate=action.get("kill_rate", 0.04), start_day=day,
                )
                twin_copy.active_treatments.append(drug)

            elif atype == "modify_parameter":
                target = action.get("target", "tumor")
                param = action.get("parameter", "")
                multiplier = action.get("multiplier", 1.0)
                value = action.get("value", None)

                if target == "tumor":
                    for cid, clone in twin_copy.tumor_model.clones.items():
                        if param == "growth_rate":
                            clone.growth_rate *= multiplier
                        elif param == "carrying_capacity":
                            clone.carrying_capacity *= multiplier
                        elif param == "death_rate":
                            clone.death_rate *= multiplier
                elif target == "immune":
                    ip = twin_copy.immune_model.params
                    if hasattr(ip, param):
                        old = getattr(ip, param)
                        if value is not None:
                            setattr(ip, param, value)
                        else:
                            setattr(ip, param, old * multiplier)

            elif atype == "wait":
                wait_days = action.get("days", 28)
                try:
                    states = twin_copy.tumor_model.simulate_growth(timesteps=int(wait_days), dt=1.0)
                    for s in states[::7]:  # weekly snapshots
                        trajectory.append({"day": day + s.time, "cells": s.total_cells})
                except RareOncoGraphError:
                    pass
                day += wait_days

            elif atype == "protocol":
                proto = self._build_protocol(action)
                result = self.treatment_sim.simulate_protocol(twin_copy, proto)
                trajectory.extend(result.tumor_trajectory)
                day += result.days_on_treatment

        # final simulation to time horizon
        remaining = max(0, scenario_def.time_horizon_days - day)
        if remaining > 7:
            try:
                states = twin_copy.tumor_model.simulate_growth(timesteps=int(remaining), dt=1.0)
                for s in states[::7]:
                    trajectory.append({"day": day + s.time, "cells": s.total_cells})
            except RareOncoGraphError:
                pass

        # classify
        final_burden = twin_copy.tumor_burden_mm
        baseline = twin.tumor_burden_mm
        if trajectory:
            cell_series = [t.get("cells", 0) for t in trajectory]
            nadir_cells = min(cell_series) if cell_series else 1e9
            nadir_burden = baseline * (nadir_cells / 1e9) ** (1.0 / 3.0) if nadir_cells > 0 else 0.0
        else:
            nadir_burden = final_burden

        final_cells = twin_copy.tumor_model.get_total_burden()
        best_resp = self._classify(baseline, nadir_burden)

        # TTP
        ttp: Optional[float] = None
        for t in trajectory:
            burden_est = baseline * (t.get("cells", 1e9) / 1e9) ** (1.0 / 3.0)
            if burden_est > baseline * 1.20 and burden_est - nadir_burden > 5.0:
                ttp = t["day"]
                break

        diversity = twin_copy.clonal_sim.get_diversity_metrics() if twin_copy.clonal_sim.clones else {}

        return ScenarioResult(
            scenario_name=scenario_def.name,
            final_tumor_burden=final_burden,
            nadir_tumor_burden=nadir_burden,
            final_tumor_cells=final_cells,
            trajectory=trajectory,
            best_response=best_resp,
            time_to_progression=ttp,
            clonal_diversity=diversity,
            execution_time_s=time.monotonic() - t0,
        )

    # -- Monte Carlo ensemble -----------------------------------------------

    def monte_carlo_ensemble(
        self,
        twin: PatientDigitalTwin,
        scenario: ScenarioDef | str,
        n_samples: int = 100,
    ) -> EnsembleResult:
        """Run Monte Carlo ensemble with stochastic parameter perturbation."""
        if isinstance(scenario, str):
            if scenario not in self.scenario_library:
                raise RareOncoGraphError(f"Unknown scenario: {scenario}")
            scenario = self.scenario_library[scenario]

        results: list[ScenarioResult] = []

        for i in range(n_samples):
            perturbed = twin.clone()
            # stochastic perturbation of key parameters
            for cid, clone in perturbed.tumor_model.clones.items():
                clone.growth_rate *= max(0.3, 1.0 + self.rng.normal(0, 0.15))
                clone.death_rate *= max(0.3, 1.0 + self.rng.normal(0, 0.1))
            perturbed.immune_model.params.kill_rate *= max(0.3, 1.0 + self.rng.normal(0, 0.2))
            perturbed.immune_model.params.basal_influx *= max(0.3, 1.0 + self.rng.normal(0, 0.1))

            result = self.run_scenario(perturbed, scenario)
            results.append(result)

        burdens = np.array([r.final_tumor_burden for r in results])
        ttps = np.array([r.time_to_progression or scenario.time_horizon_days for r in results])
        responses = [r.best_response for r in results]

        resp_dist = {cat: responses.count(cat) / len(responses) for cat in ["CR", "PR", "SD", "PD"]}

        return EnsembleResult(
            scenario_name=scenario.name,
            n_samples=n_samples,
            median_final_burden=float(np.median(burdens)),
            mean_final_burden=float(np.mean(burdens)),
            ci_lower=float(np.percentile(burdens, 2.5)),
            ci_upper=float(np.percentile(burdens, 97.5)),
            response_distribution=resp_dist,
            median_ttp=float(np.median(ttps)),
            ttp_ci=(float(np.percentile(ttps, 2.5)), float(np.percentile(ttps, 97.5))),
            individual_results=results,
        )

    # -- virtual RCT --------------------------------------------------------

    def virtual_rct(
        self,
        twin: PatientDigitalTwin,
        arms: dict[str, ScenarioDef | str],
        n_per_arm: int = 100,
    ) -> VirtualRCTResult:
        """Simulate a virtual randomised controlled trial.

        Parameters
        ----------
        arms : {arm_name: ScenarioDef or library key}
        """
        arm_results: dict[str, EnsembleResult] = {}
        for arm_name, scenario in arms.items():
            arm_results[arm_name] = self.monte_carlo_ensemble(twin, scenario, n_per_arm)

        arm_names = list(arm_results.keys())
        if len(arm_names) < 2:
            raise RareOncoGraphError("Virtual RCT requires at least 2 arms")

        # compute hazard ratios relative to first arm (control)
        control = arm_names[0]
        control_ttps = np.array([
            r.time_to_progression or arm_results[control].individual_results[0].trajectory[-1].get("day", 365)
            if r.time_to_progression else 365 for r in arm_results[control].individual_results
        ])
        control_median = np.median(control_ttps)

        hazard_ratios: dict[str, float] = {}
        p_values: dict[str, float] = {}

        for arm_name in arm_names[1:]:
            arm_ttps = np.array([
                r.time_to_progression if r.time_to_progression else 365
                for r in arm_results[arm_name].individual_results
            ])
            arm_median = np.median(arm_ttps)
            hr = float(control_median / max(arm_median, 1.0))
            hazard_ratios[arm_name] = hr

            # log-rank-style p-value approximation
            pooled = np.concatenate([control_ttps, arm_ttps])
            n1, n2 = len(control_ttps), len(arm_ttps)
            z = (np.mean(control_ttps) - np.mean(arm_ttps)) / (
                np.sqrt(np.var(pooled) * (1.0 / n1 + 1.0 / n2)) + 1e-10
            )
            from scipy.stats import norm
            p_values[arm_name] = float(2 * (1 - norm.cdf(abs(z))))

        # recommend arm with best response rate
        best_arm = control
        best_rr = arm_results[control].response_distribution.get("CR", 0) + arm_results[control].response_distribution.get("PR", 0)
        for arm_name in arm_names[1:]:
            rr = arm_results[arm_name].response_distribution.get("CR", 0) + arm_results[arm_name].response_distribution.get("PR", 0)
            if rr > best_rr:
                best_rr = rr
                best_arm = arm_name

        return VirtualRCTResult(
            arms=arm_names,
            n_per_arm=n_per_arm,
            arm_results=arm_results,
            hazard_ratios=hazard_ratios,
            p_values=p_values,
            recommended_arm=best_arm,
            effect_size=float(best_rr),
        )

    # -- compare scenarios --------------------------------------------------

    def compare_scenarios(
        self,
        twin: PatientDigitalTwin,
        scenarios: list[ScenarioDef | str],
        n_samples: int = 50,
    ) -> list[dict[str, Any]]:
        """Compare multiple scenarios side-by-side."""
        comparisons: list[dict[str, Any]] = []
        for sc in scenarios:
            ensemble = self.monte_carlo_ensemble(twin, sc, n_samples)
            name = sc if isinstance(sc, str) else sc.name
            comparisons.append({
                "scenario": name,
                "median_burden": ensemble.median_final_burden,
                "burden_ci": (ensemble.ci_lower, ensemble.ci_upper),
                "response_distribution": ensemble.response_distribution,
                "median_ttp_days": ensemble.median_ttp,
                "response_rate": ensemble.response_distribution.get("CR", 0) + ensemble.response_distribution.get("PR", 0),
            })
        comparisons.sort(key=lambda c: c["median_burden"])
        return comparisons

    # -- report generation --------------------------------------------------

    def generate_scenario_report(
        self,
        results: list[dict[str, Any]] | EnsembleResult | VirtualRCTResult,
    ) -> dict[str, Any]:
        """Generate a structured report from scenario results."""
        if isinstance(results, VirtualRCTResult):
            sections: list[dict[str, Any]] = []
            for arm in results.arms:
                er = results.arm_results[arm]
                sections.append({
                    "arm": arm,
                    "n": er.n_samples,
                    "median_burden": er.median_final_burden,
                    "response_rate": er.response_distribution.get("CR", 0) + er.response_distribution.get("PR", 0),
                    "cr_rate": er.response_distribution.get("CR", 0),
                    "median_ttp": er.median_ttp,
                })
            return {
                "report_type": "virtual_rct",
                "arms": sections,
                "hazard_ratios": results.hazard_ratios,
                "p_values": results.p_values,
                "recommended_arm": results.recommended_arm,
                "conclusion": f"Recommended arm: {results.recommended_arm} (response rate {results.effect_size:.1%})",
            }

        elif isinstance(results, EnsembleResult):
            return {
                "report_type": "ensemble",
                "scenario": results.scenario_name,
                "n_samples": results.n_samples,
                "median_burden": results.median_final_burden,
                "burden_95ci": (results.ci_lower, results.ci_upper),
                "response_distribution": results.response_distribution,
                "median_ttp_days": results.median_ttp,
            }

        elif isinstance(results, list):
            return {
                "report_type": "comparison",
                "n_scenarios": len(results),
                "rankings": [
                    {"rank": i + 1, **r}
                    for i, r in enumerate(results)
                ],
                "best_scenario": results[0]["scenario"] if results else "none",
            }

        return {"report_type": "unknown", "raw": str(results)}

    # -- helpers ------------------------------------------------------------

    @staticmethod
    def _classify(baseline: float, nadir: float) -> str:
        if nadir <= 0.01:
            return "CR"
        change = (nadir - baseline) / baseline if baseline > 0 else 0.0
        if change <= -0.30:
            return "PR"
        if change <= 0.20:
            return "SD"
        return "PD"

    @staticmethod
    def _build_protocol(action: dict[str, Any]) -> TreatmentProtocol:
        drugs = action.get("drugs", [])
        schedules = []
        for d in drugs:
            schedules.append(DrugSchedule(
                drug=d.get("name", "drug"),
                dose_mg_m2=d.get("dose_mg_m2", 75.0),
                frequency_days=d.get("frequency_days", 21),
                n_cycles=d.get("n_cycles", 6),
            ))
        return TreatmentProtocol(
            name=action.get("name", "protocol"),
            drugs=schedules,
        )
