"""
Digital Twin Simulator for Rare Cancer Patients.

This package implements a computational digital twin framework for
simulating rare cancer tumor dynamics, immune interactions, pharmacokinetics,
clonal evolution, treatment protocols, and response prediction.

Core components:
- PatientDigitalTwin: composite patient model integrating all sub-models
- TumorModel: Lotka-Volterra / Gompertz tumor growth dynamics
- ImmuneModel: Kuznetsov-Taylor tumor-immune interaction model
- PharmacokineticModel: multi-compartment PK/PD ODE models
- ClonalEvolutionSimulator: clone fitness & mutation evolution
- TreatmentSimulator: protocol simulation and schedule optimization
- ResponsePredictor: ML + ODE hybrid response prediction
- ParameterSensitivityAnalyzer: Sobol / Morris / PRCC analysis
- TwinCalibrator: Bayesian MCMC / ABC calibration
- ScenarioEngine: Monte Carlo ensemble & virtual RCT engine
"""

from rareoncograph.digital_twin.patient_twin import PatientDigitalTwin
from rareoncograph.digital_twin.tumor_model import TumorModel
from rareoncograph.digital_twin.immune_model import ImmuneModel
from rareoncograph.digital_twin.pharmacokinetics import PharmacokineticModel
from rareoncograph.digital_twin.clonal_evolution import ClonalEvolutionSimulator
from rareoncograph.digital_twin.treatment_simulator import TreatmentSimulator
from rareoncograph.digital_twin.response_predictor import ResponsePredictor
from rareoncograph.digital_twin.sensitivity_analysis import ParameterSensitivityAnalyzer
from rareoncograph.digital_twin.calibration import TwinCalibrator
from rareoncograph.digital_twin.scenario_engine import ScenarioEngine

__all__ = [
    "PatientDigitalTwin",
    "TumorModel",
    "ImmuneModel",
    "PharmacokineticModel",
    "ClonalEvolutionSimulator",
    "TreatmentSimulator",
    "ResponsePredictor",
    "ParameterSensitivityAnalyzer",
    "TwinCalibrator",
    "ScenarioEngine",
]
