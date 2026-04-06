"""
TreatmentSimulator — simulate treatment protocols on a digital twin.

Supports standard oncology regimens: chemotherapy cycles, continuous
targeted therapy, immunotherapy schedules, and adaptive protocols.
Dose modifications based on simulated toxicity (haematologic, hepatic,
renal).  Schedule optimization via grid search with tumour-burden
minimisation.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from rareoncograph.exceptions import RareOncoGraphError
from rareoncograph.digital_twin.patient_twin import PatientDigitalTwin, PatientState

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Protocol definitions
# ---------------------------------------------------------------------------

@dataclass
class DrugSchedule:
    """Dosing schedule for a single drug."""
    drug: str
    dose_mg_m2: float          # dose per m² BSA
    route: str = "iv"          # iv, oral, sc
    frequency_days: int = 21   # cycle length
    infusion_days: list[int] = field(default_factory=lambda: [1])  # days within cycle
    n_cycles: int = 6
    dose_cap_mg: float = 0.0   # 0 = no cap


@dataclass
class TreatmentProtocol:
    """A complete treatment protocol (possibly multi-drug)."""
    name: str
    drugs: list[DrugSchedule] = field(default_factory=list)
    max_duration_days: int = 365
    dose_modification_rules: dict[str, Any] = field(default_factory=dict)
    restaging_interval_days: int = 42  # RECIST restaging
    stop_on_progression: bool = True


@dataclass
class ProtocolResult:
    """Result of simulating a treatment protocol."""
    protocol_name: str
    days_on_treatment: float
    final_tumor_burden: float
    nadir_tumor_burden: float
    best_response: str  # CR, PR, SD, PD
    time_to_progression: Optional[float]
    dose_reductions: int
    treatment_delays: int
    toxicity_events: list[dict[str, Any]]
    tumor_trajectory: list[dict[str, float]]
    cycle_details: list[dict[str, Any]]


# ---------------------------------------------------------------------------
# Toxicity model
# ---------------------------------------------------------------------------

class ToxicityModel:
    """Simplified organ-toxicity model for dose modification decisions."""

    def __init__(self, physiology: dict[str, float]) -> None:
        self.physiology = dict(physiology)
        self._cumulative_exposure: dict[str, float] = {}

    def assess_toxicity(
        self,
        drug: str,
        dose_mg: float,
        cycle: int,
    ) -> dict[str, Any]:
        """Evaluate haematologic and organ toxicity for a drug dose."""
        self._cumulative_exposure[drug] = self._cumulative_exposure.get(drug, 0.0) + dose_mg

        cumulative = self._cumulative_exposure[drug]
        tox_events: list[dict[str, Any]] = []

        # haematologic toxicity — neutrophil nadir
        neutrophil_baseline = self.physiology.get("neutrophil_k_ul", 4.5)
        neutrophil_factor = max(0.1, 1.0 - 0.15 * (dose_mg / 100.0) - 0.02 * cycle)
        nadir_anc = neutrophil_baseline * neutrophil_factor
        if nadir_anc < 0.5:
            tox_events.append({"type": "neutropenia", "grade": 4, "anc": nadir_anc})
        elif nadir_anc < 1.0:
            tox_events.append({"type": "neutropenia", "grade": 3, "anc": nadir_anc})

        # platelet toxicity
        plt_baseline = self.physiology.get("platelet_k_ul", 250.0)
        plt_nadir = plt_baseline * max(0.1, 1.0 - 0.1 * (dose_mg / 100.0) - 0.015 * cycle)
        if plt_nadir < 25:
            tox_events.append({"type": "thrombocytopenia", "grade": 4, "platelets": plt_nadir})
        elif plt_nadir < 50:
            tox_events.append({"type": "thrombocytopenia", "grade": 3, "platelets": plt_nadir})

        # hepatotoxicity
        alt_baseline = self.physiology.get("alt_u_l", 25.0)
        alt_rise = alt_baseline * (1.0 + 0.05 * cumulative / 500.0)
        if alt_rise > 5 * 40:  # 5× ULN
            tox_events.append({"type": "hepatotoxicity", "grade": 3, "alt": alt_rise})

        # nephrotoxicity
        gfr = self.physiology.get("gfr_ml_min", 90.0)
        gfr_decline = max(15.0, gfr - 0.1 * cumulative / 100.0)
        if gfr_decline < 30:
            tox_events.append({"type": "nephrotoxicity", "grade": 3, "gfr": gfr_decline})

        max_grade = max((e["grade"] for e in tox_events), default=0)

        return {
            "events": tox_events,
            "max_grade": max_grade,
            "dose_modify": max_grade >= 3,
            "delay_cycle": max_grade >= 4,
            "nadir_anc": nadir_anc,
            "nadir_platelets": plt_nadir,
        }


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------

class TreatmentSimulator:
    """Simulate treatment protocols on a PatientDigitalTwin."""

    def __init__(self) -> None:
        self._rng = np.random.default_rng(42)

    # -- single protocol simulation -----------------------------------------

    def simulate_protocol(
        self,
        twin: PatientDigitalTwin,
        protocol: TreatmentProtocol,
    ) -> ProtocolResult:
        """Simulate a full treatment protocol on the twin (mutates twin state)."""
        tox_model = ToxicityModel(twin.physiology)
        trajectory: list[dict[str, float]] = []
        cycle_details: list[dict[str, Any]] = []
        all_tox: list[dict[str, Any]] = []
        dose_reductions = 0
        delays = 0
        baseline_burden = twin.tumor_burden_mm
        nadir_burden = baseline_burden
        ttp: Optional[float] = None
        day = 0.0

        # determine max cycles
        max_cycles = max((ds.n_cycles for ds in protocol.drugs), default=6)
        cycle_length = max((ds.frequency_days for ds in protocol.drugs), default=21)

        current_dose_fractions: dict[str, float] = {ds.drug: 1.0 for ds in protocol.drugs}

        for cycle in range(1, max_cycles + 1):
            cycle_start = day

            # check for delay due to prior toxicity
            if cycle > 1 and all_tox:
                last_tox = all_tox[-1] if all_tox else {}
                if last_tox.get("delay_cycle", False):
                    day += 7  # 1-week delay
                    delays += 1

            # administer each drug on its scheduled days
            cycle_drugs_given: list[dict[str, Any]] = []
            for ds in protocol.drugs:
                bsa = twin.physiology.get("bsa_m2", 1.73)
                base_dose = ds.dose_mg_m2 * bsa
                if ds.dose_cap_mg > 0:
                    base_dose = min(base_dose, ds.dose_cap_mg)
                actual_dose = base_dose * current_dose_fractions.get(ds.drug, 1.0)

                # toxicity check
                tox = tox_model.assess_toxicity(ds.drug, actual_dose, cycle)
                all_tox.append(tox)

                if tox["dose_modify"]:
                    current_dose_fractions[ds.drug] *= 0.75
                    dose_reductions += 1
                    logger.info("Dose reduction for %s to %.0f%% at cycle %d",
                                ds.drug, current_dose_fractions[ds.drug] * 100, cycle)

                # apply to tumour model
                kill_rate = 0.03 + 0.02 * (actual_dose / base_dose)
                for inf_day in ds.infusion_days:
                    twin.tumor_model.apply_treatment(
                        drug=ds.drug,
                        dose=actual_dose,
                        duration=float(cycle_length),
                        kill_rate=kill_rate,
                        start_day=day + inf_day - 1,
                    )

                cycle_drugs_given.append({
                    "drug": ds.drug,
                    "dose_planned": base_dose,
                    "dose_actual": actual_dose,
                    "dose_fraction": current_dose_fractions[ds.drug],
                })

            # simulate tumour dynamics for this cycle
            try:
                states = twin.tumor_model.simulate_growth(timesteps=cycle_length, dt=1.0)
                end_cells = states[-1].total_cells
            except RareOncoGraphError:
                end_cells = twin.tumor_model.get_total_burden()

            # update burden estimate
            if end_cells > 0:
                twin.tumor_burden_mm = baseline_burden * (end_cells / 1e9) ** (1.0 / 3.0)
            twin.tumor_burden_mm = max(0.0, twin.tumor_burden_mm)
            nadir_burden = min(nadir_burden, twin.tumor_burden_mm)

            trajectory.append({"day": day, "burden_mm": twin.tumor_burden_mm, "cells": end_cells})

            cycle_details.append({
                "cycle": cycle,
                "day": day,
                "burden_mm": twin.tumor_burden_mm,
                "drugs": cycle_drugs_given,
                "toxicity": all_tox[-1] if all_tox else {},
            })

            day += cycle_length

            # check progression
            if (twin.tumor_burden_mm > baseline_burden * 1.20 and
                    twin.tumor_burden_mm - nadir_burden > 5.0 and
                    protocol.stop_on_progression):
                ttp = day
                break

            if day > protocol.max_duration_days:
                break

        # RECIST classification
        best_response = self._classify_response(baseline_burden, nadir_burden)

        # flatten tox events
        tox_flat = []
        for t in all_tox:
            tox_flat.extend(t.get("events", []))

        return ProtocolResult(
            protocol_name=protocol.name,
            days_on_treatment=day,
            final_tumor_burden=twin.tumor_burden_mm,
            nadir_tumor_burden=nadir_burden,
            best_response=best_response,
            time_to_progression=ttp,
            dose_reductions=dose_reductions,
            treatment_delays=delays,
            toxicity_events=tox_flat,
            tumor_trajectory=trajectory,
            cycle_details=cycle_details,
        )

    # -- compare protocols --------------------------------------------------

    def compare_protocols(
        self,
        twin: PatientDigitalTwin,
        protocols: list[TreatmentProtocol],
    ) -> list[ProtocolResult]:
        """Compare multiple protocols on cloned twins."""
        results: list[ProtocolResult] = []
        for proto in protocols:
            twin_copy = twin.clone()
            result = self.simulate_protocol(twin_copy, proto)
            results.append(result)
        results.sort(key=lambda r: r.nadir_tumor_burden)
        return results

    # -- schedule optimisation ----------------------------------------------

    def optimize_schedule(
        self,
        twin: PatientDigitalTwin,
        drugs: list[str],
        constraints: dict[str, Any],
    ) -> dict[str, Any]:
        """Grid-search cycle length and dose intensity to minimise tumour burden.

        constraints: {
            'min_cycle_days': int, 'max_cycle_days': int,
            'dose_levels': list[float],  # fraction multipliers
            'max_cycles': int,
            'max_grade3_toxicity': int,
        }
        """
        min_cd = constraints.get("min_cycle_days", 14)
        max_cd = constraints.get("max_cycle_days", 28)
        dose_levels = constraints.get("dose_levels", [0.75, 1.0, 1.25])
        max_cycles = constraints.get("max_cycles", 8)
        max_g3 = constraints.get("max_grade3_toxicity", 3)

        best_result: Optional[ProtocolResult] = None
        best_config: dict[str, Any] = {}

        for cycle_days in range(min_cd, max_cd + 1, 7):
            for dl in dose_levels:
                protocol = TreatmentProtocol(
                    name=f"opt_{cycle_days}d_{dl:.0%}",
                    drugs=[
                        DrugSchedule(drug=d, dose_mg_m2=75.0 * dl, frequency_days=cycle_days,
                                     n_cycles=max_cycles)
                        for d in drugs
                    ],
                )
                twin_copy = twin.clone()
                result = self.simulate_protocol(twin_copy, protocol)
                g3_count = sum(1 for t in result.toxicity_events if t.get("grade", 0) >= 3)

                if g3_count <= max_g3:
                    if best_result is None or result.nadir_tumor_burden < best_result.nadir_tumor_burden:
                        best_result = result
                        best_config = {
                            "cycle_days": cycle_days,
                            "dose_level": dl,
                            "drugs": drugs,
                        }

        return {
            "best_config": best_config,
            "best_result": best_result,
            "optimization_metric": "nadir_tumor_burden",
        }

    # -- adaptive therapy ---------------------------------------------------

    def simulate_adaptive_therapy(
        self,
        twin: PatientDigitalTwin,
        drugs: list[str],
        tumor_burden_threshold: float = 50.0,
        max_days: int = 730,
        cycle_length: int = 21,
    ) -> dict[str, Any]:
        """Simulate adaptive therapy: treat when burden > threshold, pause when below.

        Based on Zhang et al. adaptive therapy strategy.
        """
        twin_copy = twin.clone()
        trajectory: list[dict[str, float]] = []
        treatment_on = True
        on_off_log: list[dict[str, Any]] = []
        day = 0.0
        baseline = twin_copy.tumor_burden_mm
        initial_burden = baseline

        while day < max_days:
            current_burden = twin_copy.tumor_burden_mm

            # adaptive switching rule
            if treatment_on and current_burden < tumor_burden_threshold * 0.5:
                treatment_on = False
                on_off_log.append({"day": day, "action": "pause", "burden": current_burden})
            elif not treatment_on and current_burden > tumor_burden_threshold:
                treatment_on = True
                on_off_log.append({"day": day, "action": "resume", "burden": current_burden})

            if treatment_on:
                for d in drugs:
                    twin_copy.tumor_model.apply_treatment(
                        drug=d, dose=75.0 * twin_copy.physiology.get("bsa_m2", 1.73),
                        duration=float(cycle_length), kill_rate=0.04, start_day=day,
                    )

            try:
                states = twin_copy.tumor_model.simulate_growth(timesteps=cycle_length, dt=1.0)
                end_cells = states[-1].total_cells
            except RareOncoGraphError:
                end_cells = twin_copy.tumor_model.get_total_burden()

            if end_cells > 0:
                twin_copy.tumor_burden_mm = initial_burden * (end_cells / 1e9) ** (1.0 / 3.0)

            trajectory.append({
                "day": day,
                "burden_mm": twin_copy.tumor_burden_mm,
                "treatment_on": float(treatment_on),
            })

            day += cycle_length

        total_on = sum(1 for t in trajectory if t["treatment_on"] > 0.5) * cycle_length
        total_off = sum(1 for t in trajectory if t["treatment_on"] < 0.5) * cycle_length

        return {
            "trajectory": trajectory,
            "on_off_log": on_off_log,
            "total_treatment_days": total_on,
            "total_holiday_days": total_off,
            "treatment_fraction": total_on / (total_on + total_off) if (total_on + total_off) > 0 else 0,
            "final_burden": twin_copy.tumor_burden_mm,
        }

    # -- helpers ------------------------------------------------------------

    @staticmethod
    def _classify_response(baseline: float, nadir: float) -> str:
        if nadir <= 0.01:
            return "CR"
        change = (nadir - baseline) / baseline if baseline > 0 else 0.0
        if change <= -0.30:
            return "PR"
        if change <= 0.20:
            return "SD"
        return "PD"
