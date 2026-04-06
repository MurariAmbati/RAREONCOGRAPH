"""
PharmacokineticModel — multi-compartment PK/PD modelling via ODEs.

Supports one-, two-, and three-compartment models for arbitrary drugs.
Drug-specific parameters (clearance, volume-of-distribution, absorption
rate, inter-compartmental transfer) are loaded from a built-in table
or supplied at runtime.  Combination therapies account for drug–drug
interactions via CYP-enzyme inhibition/induction multipliers.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar

from rareoncograph.exceptions import RareOncoGraphError

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Drug parameter database (representative oncology drugs)
# ---------------------------------------------------------------------------

@dataclass
class DrugPKParams:
    """Pharmacokinetic parameters for a single drug."""
    name: str
    compartments: int = 2           # 1, 2, or 3
    bioavailability: float = 1.0    # F (IV=1.0)
    absorption_rate: float = 1.0    # ka (1/h), oral only
    clearance: float = 10.0         # CL (L/h)
    volume_central: float = 50.0    # V1 (L)
    volume_peripheral1: float = 70.0  # V2 (L)
    volume_peripheral2: float = 30.0  # V3 (L), 3-compartment only
    q12: float = 5.0               # inter-compartmental clearance V1↔V2 (L/h)
    q13: float = 2.0               # inter-compartmental clearance V1↔V3 (L/h)
    half_life: float = 24.0         # terminal half-life (h)
    protein_binding: float = 0.9    # fraction bound
    mw: float = 500.0              # molecular weight (Da)
    route: str = "iv"              # iv, oral, sc
    # PD parameters
    ec50: float = 1.0              # μg/mL for 50% effect
    emax: float = 1.0             # maximum effect (fraction tumour kill)
    hill_coefficient: float = 1.0   # Hill sigmoid steepness
    # drug-drug interaction CYP factors
    cyp3a4_inhibition: float = 0.0   # 0..1 fraction CYP3A4 inhibited
    cyp3a4_induction: float = 0.0    # 0..1 fraction CYP3A4 induced


# Default PK database for common oncology agents
_DEFAULT_PK_DB: dict[str, DrugPKParams] = {
    "pembrolizumab": DrugPKParams(
        name="pembrolizumab", compartments=2, clearance=0.22, volume_central=3.5,
        volume_peripheral1=4.1, q12=0.63, half_life=26 * 24, route="iv",
        ec50=5.0, emax=0.8, protein_binding=0.0, mw=149000,
    ),
    "nivolumab": DrugPKParams(
        name="nivolumab", compartments=2, clearance=0.23, volume_central=3.8,
        volume_peripheral1=3.0, q12=0.48, half_life=25 * 24, route="iv",
        ec50=4.0, emax=0.75, protein_binding=0.0, mw=146000,
    ),
    "imatinib": DrugPKParams(
        name="imatinib", compartments=2, clearance=14.0, volume_central=204.0,
        volume_peripheral1=119.0, q12=11.8, half_life=18.0, route="oral",
        absorption_rate=0.8, bioavailability=0.98, ec50=0.5, emax=0.9,
        protein_binding=0.95, mw=493.6, cyp3a4_inhibition=0.1,
    ),
    "doxorubicin": DrugPKParams(
        name="doxorubicin", compartments=3, clearance=45.0, volume_central=19.0,
        volume_peripheral1=230.0, volume_peripheral2=1070.0, q12=52.0, q13=2.9,
        half_life=30.0, route="iv", ec50=0.1, emax=0.95, protein_binding=0.75, mw=543.5,
    ),
    "cisplatin": DrugPKParams(
        name="cisplatin", compartments=2, clearance=33.0, volume_central=12.0,
        volume_peripheral1=50.0, q12=18.0, half_life=72.0, route="iv",
        ec50=0.5, emax=0.85, protein_binding=0.90, mw=300.0,
    ),
}


@dataclass
class PKProfile:
    """Result of a PK simulation."""
    drug: str
    times: np.ndarray                    # hours
    central_concentration: np.ndarray    # μg/mL
    peripheral1: Optional[np.ndarray] = None
    peripheral2: Optional[np.ndarray] = None
    auc: float = 0.0                     # area under curve (μg·h/mL)
    cmax: float = 0.0
    tmax: float = 0.0
    half_life_effective: float = 0.0
    steady_state_conc: float = 0.0


@dataclass
class DrugInteraction:
    """Drug-drug interaction descriptor."""
    drug_a: str
    drug_b: str
    interaction_type: str = "cyp3a4"  # cyp3a4, pgp, renal
    clearance_multiplier_a: float = 1.0
    clearance_multiplier_b: float = 1.0


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class PharmacokineticModel:
    """Multi-compartment PK/PD ODE model for oncology drugs."""

    def __init__(self, pk_database: Optional[dict[str, DrugPKParams]] = None) -> None:
        self.pk_db: dict[str, DrugPKParams] = dict(_DEFAULT_PK_DB)
        if pk_database:
            self.pk_db.update(pk_database)
        self.interactions: list[DrugInteraction] = []

    def register_drug(self, params: DrugPKParams) -> None:
        self.pk_db[params.name.lower()] = params

    def add_interaction(self, interaction: DrugInteraction) -> None:
        self.interactions.append(interaction)

    def _get_params(self, drug: str) -> DrugPKParams:
        key = drug.lower()
        if key not in self.pk_db:
            raise RareOncoGraphError(f"Unknown drug '{drug}'. Register with register_drug().")
        return self.pk_db[key]

    # -- ODE systems --------------------------------------------------------

    def _one_compartment_rhs(self, t: float, y: np.ndarray, p: DrugPKParams, dose_rate: float) -> np.ndarray:
        A_gut, A1 = y
        ke = p.clearance / p.volume_central
        dA_gut = -p.absorption_rate * A_gut if p.route == "oral" else 0.0
        absorption = p.absorption_rate * A_gut * p.bioavailability if p.route == "oral" else dose_rate
        dA1 = absorption - ke * A1
        return np.array([dA_gut, dA1])

    def _two_compartment_rhs(self, t: float, y: np.ndarray, p: DrugPKParams, dose_rate: float) -> np.ndarray:
        A_gut, A1, A2 = y
        ke = p.clearance / p.volume_central
        k12 = p.q12 / p.volume_central
        k21 = p.q12 / p.volume_peripheral1

        dA_gut = -p.absorption_rate * A_gut if p.route == "oral" else 0.0
        absorption = p.absorption_rate * A_gut * p.bioavailability if p.route == "oral" else dose_rate
        dA1 = absorption - ke * A1 - k12 * A1 + k21 * A2
        dA2 = k12 * A1 - k21 * A2
        return np.array([dA_gut, dA1, dA2])

    def _three_compartment_rhs(self, t: float, y: np.ndarray, p: DrugPKParams, dose_rate: float) -> np.ndarray:
        A_gut, A1, A2, A3 = y
        ke = p.clearance / p.volume_central
        k12 = p.q12 / p.volume_central
        k21 = p.q12 / p.volume_peripheral1
        k13 = p.q13 / p.volume_central
        k31 = p.q13 / p.volume_peripheral2

        dA_gut = -p.absorption_rate * A_gut if p.route == "oral" else 0.0
        absorption = p.absorption_rate * A_gut * p.bioavailability if p.route == "oral" else dose_rate
        dA1 = absorption - ke * A1 - k12 * A1 + k21 * A2 - k13 * A1 + k31 * A3
        dA2 = k12 * A1 - k21 * A2
        dA3 = k13 * A1 - k31 * A3
        return np.array([dA_gut, dA1, dA2, dA3])

    # -- single-drug PK -----------------------------------------------------

    def simulate_pk(
        self,
        drug: str,
        dose: float,
        route: Optional[str] = None,
        duration: float = 72.0,
        infusion_duration: float = 1.0,
        dt: float = 0.1,
    ) -> PKProfile:
        """Simulate PK for a single dose of *drug*.

        Parameters
        ----------
        dose : mg
        duration : total simulation hours
        infusion_duration : hours (IV)
        """
        p = self._get_params(drug)
        if route:
            p.route = route

        dose_mg = dose
        t_eval = np.arange(0.0, duration + dt, dt)

        if p.compartments == 1:
            y0 = np.array([dose_mg if p.route == "oral" else 0.0, 0.0])
            dose_rate = dose_mg / infusion_duration if p.route == "iv" else 0.0
            rhs = lambda t, y: self._one_compartment_rhs(t, y, p, dose_rate if t <= infusion_duration else 0.0)
            sol = solve_ivp(rhs, (0, duration), y0, t_eval=t_eval, method="RK45", rtol=1e-8, atol=1e-10)
            conc_central = sol.y[1] / p.volume_central
            return self._build_profile(drug, sol.t, conc_central, p)

        elif p.compartments == 2:
            y0 = np.array([dose_mg if p.route == "oral" else 0.0, 0.0, 0.0])
            dose_rate = dose_mg / infusion_duration if p.route == "iv" else 0.0
            rhs = lambda t, y: self._two_compartment_rhs(t, y, p, dose_rate if t <= infusion_duration else 0.0)
            sol = solve_ivp(rhs, (0, duration), y0, t_eval=t_eval, method="RK45", rtol=1e-8, atol=1e-10)
            conc_central = sol.y[1] / p.volume_central
            conc_p1 = sol.y[2] / p.volume_peripheral1
            return self._build_profile(drug, sol.t, conc_central, p, peripheral1=conc_p1)

        else:  # 3 compartments
            y0 = np.array([dose_mg if p.route == "oral" else 0.0, 0.0, 0.0, 0.0])
            dose_rate = dose_mg / infusion_duration if p.route == "iv" else 0.0
            rhs = lambda t, y: self._three_compartment_rhs(t, y, p, dose_rate if t <= infusion_duration else 0.0)
            sol = solve_ivp(rhs, (0, duration), y0, t_eval=t_eval, method="RK45", rtol=1e-8, atol=1e-10)
            conc_central = sol.y[1] / p.volume_central
            conc_p1 = sol.y[2] / p.volume_peripheral1
            conc_p2 = sol.y[3] / p.volume_peripheral2
            return self._build_profile(drug, sol.t, conc_central, p, conc_p1, conc_p2)

    def _build_profile(
        self, drug: str, times: np.ndarray, conc: np.ndarray, p: DrugPKParams,
        peripheral1: Optional[np.ndarray] = None, peripheral2: Optional[np.ndarray] = None,
    ) -> PKProfile:
        auc = float(np.trapz(conc, times))
        cmax = float(np.max(conc))
        tmax = float(times[np.argmax(conc)])
        # effective half-life from terminal slope
        peak_idx = np.argmax(conc)
        if peak_idx < len(conc) - 2:
            tail = conc[peak_idx:]
            pos = tail > 0.01 * cmax
            if np.sum(pos) > 2:
                log_tail = np.log(tail[pos] + 1e-30)
                slope = np.polyfit(times[peak_idx:][pos][-10:], log_tail[-10:], 1)[0]
                hl = -np.log(2) / slope if slope < 0 else p.half_life
            else:
                hl = p.half_life
        else:
            hl = p.half_life

        return PKProfile(
            drug=drug, times=times, central_concentration=conc,
            peripheral1=peripheral1, peripheral2=peripheral2,
            auc=auc, cmax=cmax, tmax=tmax, half_life_effective=float(hl),
        )

    # -- steady state -------------------------------------------------------

    def steady_state_concentration(
        self,
        drug: str,
        dose: float,
        interval: float = 24.0,
        n_doses: int = 20,
    ) -> dict[str, float]:
        """Estimate steady-state Cmin/Cmax via superposition of *n_doses*."""
        single = self.simulate_pk(drug, dose, duration=interval * (n_doses + 1))
        p = self._get_params(drug)
        n_pts = len(single.times)
        superposed = np.zeros(n_pts)
        dt = single.times[1] - single.times[0] if n_pts > 1 else 0.1

        for k in range(n_doses):
            shift = int(k * interval / dt)
            shifted = np.zeros(n_pts)
            if shift < n_pts:
                shifted[shift:] = single.central_concentration[:n_pts - shift]
            superposed += shifted

        last_interval_start = int((n_doses - 1) * interval / dt)
        last_interval_end = min(int(n_doses * interval / dt), n_pts)
        if last_interval_start < last_interval_end:
            segment = superposed[last_interval_start:last_interval_end]
            css_max = float(np.max(segment))
            css_min = float(np.min(segment))
            css_avg = float(np.mean(segment))
        else:
            css_max = css_min = css_avg = 0.0

        return {
            "css_max": css_max,
            "css_min": css_min,
            "css_avg": css_avg,
            "accumulation_ratio": css_max / single.cmax if single.cmax > 0 else 1.0,
        }

    # -- combination PK -----------------------------------------------------

    def combination_pk(
        self,
        drugs: list[str],
        doses: list[float],
        duration: float = 72.0,
    ) -> dict[str, PKProfile]:
        """Simulate PK for a drug combination accounting for interactions."""
        profiles: dict[str, PKProfile] = {}
        # build interaction map
        cl_mults: dict[str, float] = {d: 1.0 for d in drugs}
        for inter in self.interactions:
            if inter.drug_a in drugs and inter.drug_b in drugs:
                cl_mults[inter.drug_a] *= inter.clearance_multiplier_a
                cl_mults[inter.drug_b] *= inter.clearance_multiplier_b

        # CYP3A4-mediated interactions between all pairs
        for i, d_i in enumerate(drugs):
            p_i = self._get_params(d_i)
            for j, d_j in enumerate(drugs):
                if i == j:
                    continue
                p_j = self._get_params(d_j)
                if p_j.cyp3a4_inhibition > 0:
                    cl_mults[d_i] *= max(0.2, 1.0 - p_j.cyp3a4_inhibition)
                if p_j.cyp3a4_induction > 0:
                    cl_mults[d_i] *= (1.0 + p_j.cyp3a4_induction)

        for drug_name, dose_val in zip(drugs, doses):
            original_cl = self._get_params(drug_name).clearance
            self.pk_db[drug_name.lower()].clearance = original_cl * cl_mults[drug_name]
            profiles[drug_name] = self.simulate_pk(drug_name, dose_val, duration=duration)
            self.pk_db[drug_name.lower()].clearance = original_cl

        return profiles

    # -- tumour drug exposure -----------------------------------------------

    def tumor_drug_exposure(
        self,
        pk_profile: PKProfile,
        tumor_properties: dict[str, float],
    ) -> dict[str, float]:
        """Estimate effective drug exposure at tumour site.

        Parameters
        ----------
        tumor_properties : dict with keys:
            'perfusion_fraction' (0..1), 'permeability' (cm/s),
            'interstitial_fraction' (0..1)
        """
        perf = tumor_properties.get("perfusion_fraction", 0.05)
        perm = tumor_properties.get("permeability", 1e-6)
        isf = tumor_properties.get("interstitial_fraction", 0.3)

        p = self._get_params(pk_profile.drug)
        free_fraction = 1.0 - p.protein_binding

        # Kety-Schmidt-style tissue uptake: C_tissue ≈ perf * free * C_plasma
        tissue_conc = pk_profile.central_concentration * free_fraction * perf
        # permeability correction
        perm_factor = perm / (perm + 1e-6)
        effective_conc = tissue_conc * perm_factor * isf

        # PD effect via Hill equation
        effect = p.emax * (effective_conc ** p.hill_coefficient) / (
            p.ec50 ** p.hill_coefficient + effective_conc ** p.hill_coefficient + 1e-30
        )

        auc_tissue = float(np.trapz(effective_conc, pk_profile.times))
        auc_effect = float(np.trapz(effect, pk_profile.times))
        cmax_tissue = float(np.max(effective_conc))

        return {
            "auc_tissue": auc_tissue,
            "cmax_tissue": cmax_tissue,
            "auc_effect": auc_effect,
            "mean_effect": float(np.mean(effect)),
            "peak_effect": float(np.max(effect)),
            "free_fraction": free_fraction,
            "penetration_ratio": cmax_tissue / pk_profile.cmax if pk_profile.cmax > 0 else 0.0,
        }
