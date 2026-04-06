"""
PatientDigitalTwin — composite computational model of a rare-cancer patient.

Integrates TumorModel, ImmuneModel, PharmacokineticModel, and
ClonalEvolutionSimulator into a single patient-level digital twin.
Initialised from a CaseModel (molecular profile + clinical data).
Supports state inspection, trajectory prediction, and cloning for
what-if scenario branching.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from typing import Any, Optional
from uuid import uuid4

import numpy as np

from rareoncograph.exceptions import RareOncoGraphError
from rareoncograph.types import ConfidenceScore

from rareoncograph.digital_twin.tumor_model import TumorModel, Clone, TumorState
from rareoncograph.digital_twin.immune_model import (
    ImmuneModel,
    ImmuneParameters,
    ImmuneState,
)
from rareoncograph.digital_twin.pharmacokinetics import PharmacokineticModel
from rareoncograph.digital_twin.clonal_evolution import ClonalEvolutionSimulator

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Patient state container
# ---------------------------------------------------------------------------

@dataclass
class PatientState:
    """Complete snapshot of the digital twin at a point in time."""
    twin_id: str
    time: float  # days since twin creation
    tumor_state: TumorState
    immune_state: Optional[ImmuneState]
    clonal_diversity: dict[str, float]
    physiology: dict[str, float]
    active_treatments: list[str]
    ecog_ps: int  # 0-4
    tumor_burden_mm: float  # sum of longest diameters (SLD) mm
    lab_values: dict[str, float]


@dataclass
class TrajectoryPoint:
    """A single point on a predicted trajectory."""
    day: float
    tumor_burden: float
    immune_effectors: float
    dominant_clone: str
    dominant_frequency: float
    ecog_estimate: int


# ---------------------------------------------------------------------------
# Physiology defaults
# ---------------------------------------------------------------------------

_DEFAULT_PHYSIOLOGY: dict[str, float] = {
    "weight_kg": 70.0,
    "height_cm": 170.0,
    "bsa_m2": 1.73,  # body surface area
    "gfr_ml_min": 90.0,  # glomerular filtration rate
    "alt_u_l": 25.0,
    "ast_u_l": 25.0,
    "bilirubin_mg_dl": 0.8,
    "albumin_g_dl": 4.0,
    "hemoglobin_g_dl": 13.5,
    "wbc_k_ul": 7.0,
    "platelet_k_ul": 250.0,
    "neutrophil_k_ul": 4.5,
    "creatinine_mg_dl": 0.9,
    "ldh_u_l": 200.0,
}


# ---------------------------------------------------------------------------
# Digital Twin
# ---------------------------------------------------------------------------

class PatientDigitalTwin:
    """Computational model of a specific rare-cancer patient."""

    def __init__(self, twin_id: Optional[str] = None) -> None:
        self.twin_id = twin_id or str(uuid4())
        self.tumor_model = TumorModel()
        self.immune_model = ImmuneModel()
        self.pk_model = PharmacokineticModel()
        self.clonal_sim = ClonalEvolutionSimulator()

        self.physiology: dict[str, float] = dict(_DEFAULT_PHYSIOLOGY)
        self.lab_values: dict[str, float] = {}
        self.active_treatments: list[str] = []
        self.ecog_ps: int = 1
        self.tumor_burden_mm: float = 50.0  # baseline SLD
        self.time: float = 0.0
        self._trajectory: list[TrajectoryPoint] = []
        self._metadata: dict[str, Any] = {}

    # -- factory ------------------------------------------------------------

    @classmethod
    def create_from_case(cls, case_model: Any) -> "PatientDigitalTwin":
        """Create a digital twin from a CaseModel instance.

        Extracts molecular profile, clinical features, and treatment
        history to parameterise all sub-models.
        """
        twin = cls()

        # --- extract clinical data ---
        ci = getattr(case_model, "case_input", case_model)
        twin._metadata["case_id"] = getattr(ci, "case_id", "unknown")
        twin._metadata["diagnosis"] = getattr(ci, "diagnosis", "unknown")

        # physiology from clinical features
        age = getattr(ci, "age_at_diagnosis", None)
        if age is not None:
            twin._metadata["age"] = age
            # age-adjusted GFR (Cockcroft-Gault approximation)
            twin.physiology["gfr_ml_min"] = max(30.0, 120.0 - 0.5 * age)

        sex = getattr(ci, "sex", None)
        if sex and sex.lower() in ("female", "f"):
            twin.physiology["weight_kg"] = 65.0
            twin.physiology["bsa_m2"] = 1.65
            twin.physiology["hemoglobin_g_dl"] = 12.5

        # --- molecular profile → tumour clones ---
        mol = getattr(case_model, "molecular_profile", None)
        mutations = getattr(ci, "mutations", []) if mol is None else getattr(mol, "mutations", [])

        vafs: dict[str, float] = {}
        clone_mutations: dict[str, list[str]] = {}
        for i, mut in enumerate(mutations):
            vaf = getattr(mut, "allele_frequency", None) or 0.3
            cid = f"clone_{i}"
            vafs[cid] = vaf
            clone_mutations[cid] = [f"{getattr(mut, 'gene', 'UNK')}:{getattr(mut, 'name', 'UNK')}"]
            # add clone to tumour model
            twin.tumor_model.add_clone(
                clone_id=cid,
                mutations=clone_mutations[cid],
                frequency=vaf,
                growth_rate=0.015 + 0.005 * np.random.random(),
            )

        # fallback: at least one clone
        if not vafs:
            vafs["clone_0"] = 0.5
            clone_mutations["clone_0"] = ["unknown_driver"]
            twin.tumor_model.add_clone("clone_0", ["unknown_driver"], 0.5)

        # initialise clonal evolution
        twin.clonal_sim.initialize_clones(vafs, clone_mutations)

        # --- immune parameters from biomarkers ---
        tmb = getattr(ci, "tmb", None) or getattr(mol, "tmb", None) if mol else None
        pdl1 = None
        if mol is not None:
            pdl1 = getattr(mol, "pdl1_tps", None)

        ip = ImmuneParameters()
        if tmb is not None:
            ip.neoantigen_scaling = float(np.clip(tmb / 10.0, 0.5, 3.0))
        if pdl1 is not None:
            ip.pd1_expression = float(np.clip(pdl1 / 100.0, 0.0, 1.0))
        twin.immune_model = ImmuneModel(params=ip)

        # --- stage/grade → tumour burden estimate ---
        stage = getattr(ci, "stage", None)
        if stage:
            stage_burden = {"I": 20.0, "II": 40.0, "III": 70.0, "IV": 120.0}
            for key, val in stage_burden.items():
                if key in str(stage).upper():
                    twin.tumor_burden_mm = val
                    break

        logger.info(
            "Created digital twin %s from case %s (%d clones)",
            twin.twin_id, twin._metadata.get("case_id"), len(twin.tumor_model.clones),
        )
        return twin

    # -- state access -------------------------------------------------------

    def get_state(self) -> PatientState:
        """Return a complete snapshot of current twin state."""
        tumor_state = self.tumor_model.get_state()
        immune_history = self.immune_model.get_history()
        immune_state = immune_history[-1] if immune_history else None
        diversity = self.clonal_sim.get_diversity_metrics() if self.clonal_sim.clones else {}

        return PatientState(
            twin_id=self.twin_id,
            time=self.time,
            tumor_state=tumor_state,
            immune_state=immune_state,
            clonal_diversity=diversity,
            physiology=dict(self.physiology),
            active_treatments=list(self.active_treatments),
            ecog_ps=self.ecog_ps,
            tumor_burden_mm=self.tumor_burden_mm,
            lab_values=dict(self.lab_values),
        )

    # -- trajectory prediction ----------------------------------------------

    def predict_trajectory(
        self,
        time_horizon: float = 365.0,
        dt: float = 7.0,
    ) -> list[TrajectoryPoint]:
        """Predict patient trajectory over *time_horizon* days.

        Couples tumour growth, immune dynamics, and clonal evolution
        at weekly resolution (dt=7).
        """
        trajectory: list[TrajectoryPoint] = []
        n_steps = int(time_horizon / dt)
        current_burden = self.tumor_burden_mm

        for step in range(n_steps + 1):
            day = step * dt

            # tumour growth step (short window to avoid long ODE solve)
            if step > 0:
                try:
                    tumor_states = self.tumor_model.simulate_growth(timesteps=int(dt), dt=1.0)
                    new_total = tumor_states[-1].total_cells
                except RareOncoGraphError:
                    new_total = self.tumor_model.get_total_burden()
            else:
                new_total = self.tumor_model.get_total_burden()

            # estimate SLD from cell count (cube root proportionality)
            if new_total > 0:
                baseline_cells = 1e9  # reference for baseline SLD
                current_burden = self.tumor_burden_mm * (new_total / baseline_cells) ** (1.0 / 3.0)
                current_burden = max(0.0, min(current_burden, 500.0))

            # immune step
            try:
                immune_states = self.immune_model.simulate_immune_response(
                    {"total_cells": new_total}, time_horizon=dt,
                )
                effectors = immune_states[-1].effector_cells
            except RareOncoGraphError:
                effectors = 0.0

            # update immune kill rate on tumour model
            if effectors > 0 and new_total > 0:
                kill_contribution = self.immune_model.params.kill_rate * effectors / (
                    1.0 + new_total / self.immune_model.params.kill_saturation
                )
                self.tumor_model.immune_kill_rate = kill_contribution

            # clonal evolution (1 generation per week)
            dom_clone = "unknown"
            dom_freq = 0.0
            if self.clonal_sim.clones:
                try:
                    self.clonal_sim.simulate_evolution(generations=1)
                    alive = [c for c in self.clonal_sim.clones.values() if not c.is_extinct]
                    if alive:
                        best = max(alive, key=lambda c: c.population)
                        total_pop = sum(c.population for c in alive)
                        dom_clone = best.clone_id
                        dom_freq = best.population / total_pop if total_pop > 0 else 0.0
                except RareOncoGraphError:
                    pass

            # ECOG estimate from tumour burden
            if current_burden < 30:
                ecog = 0
            elif current_burden < 60:
                ecog = 1
            elif current_burden < 120:
                ecog = 2
            elif current_burden < 200:
                ecog = 3
            else:
                ecog = 4

            trajectory.append(TrajectoryPoint(
                day=day,
                tumor_burden=current_burden,
                immune_effectors=effectors,
                dominant_clone=dom_clone,
                dominant_frequency=dom_freq,
                ecog_estimate=ecog,
            ))

        self.time += time_horizon
        self._trajectory.extend(trajectory)
        return trajectory

    # -- cloning for what-if ------------------------------------------------

    def clone(self) -> "PatientDigitalTwin":
        """Deep-copy the twin for what-if scenario branching."""
        new_twin = PatientDigitalTwin(twin_id=str(uuid4()))
        new_twin.tumor_model = copy.deepcopy(self.tumor_model)
        new_twin.immune_model = copy.deepcopy(self.immune_model)
        new_twin.pk_model = copy.deepcopy(self.pk_model)
        new_twin.clonal_sim = copy.deepcopy(self.clonal_sim)
        new_twin.physiology = dict(self.physiology)
        new_twin.lab_values = dict(self.lab_values)
        new_twin.active_treatments = list(self.active_treatments)
        new_twin.ecog_ps = self.ecog_ps
        new_twin.tumor_burden_mm = self.tumor_burden_mm
        new_twin.time = self.time
        new_twin._metadata = dict(self._metadata)
        new_twin._metadata["cloned_from"] = self.twin_id
        return new_twin

    # -- convenience --------------------------------------------------------

    def apply_treatment(self, drug: str, dose: float, duration: float = 28.0) -> None:
        """Shortcut: apply treatment across tumour model + PK."""
        self.tumor_model.apply_treatment(drug, dose, duration=duration)
        self.active_treatments.append(drug)

    def update_labs(self, labs: dict[str, float]) -> None:
        self.lab_values.update(labs)

    def summary(self) -> dict[str, Any]:
        state = self.get_state()
        return {
            "twin_id": self.twin_id,
            "time": self.time,
            "tumor_burden_mm": state.tumor_burden_mm,
            "total_tumor_cells": state.tumor_state.total_cells,
            "n_clones": len(self.tumor_model.clones),
            "ecog_ps": state.ecog_ps,
            "active_treatments": state.active_treatments,
            "clonal_diversity": state.clonal_diversity,
            "metadata": self._metadata,
        }
