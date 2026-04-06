"""
Causal Inference Engine for RareOncoGraph.

This module provides causal reasoning capabilities for rare cancer biology,
enabling researchers to move beyond correlational associations to interventional
and counterfactual reasoning about molecular mechanisms and treatment effects.

Core components:
- StructuralCausalModel: DAG-based causal models with do-calculus
- CausalDiscovery: learn causal structure from genomic data
- CausalEffectEstimator: estimate causal effects from observational data
- CounterfactualReasoner: "what if" reasoning for rare cancers
- MediationAnalyzer: decompose effects into direct/indirect pathways
- TransportabilityAnalyzer: transport causal knowledge across cancer types
- MendelianRandomizer: use genetic instruments for causal inference
- CausalGraphIntegrator: bridge causal models with knowledge graphs
- InterventionPlanner: plan optimal interventions using causal models
"""

from rareoncograph.causal.counterfactual import CounterfactualReasoner
from rareoncograph.causal.discovery import CausalDiscovery
from rareoncograph.causal.effect_estimator import CausalEffectEstimator
from rareoncograph.causal.graph_integration import CausalGraphIntegrator
from rareoncograph.causal.intervention_planner import InterventionPlanner
from rareoncograph.causal.mediation import MediationAnalyzer
from rareoncograph.causal.mendelian_randomization import MendelianRandomizer
from rareoncograph.causal.structural_model import StructuralCausalModel
from rareoncograph.causal.transportability import TransportabilityAnalyzer

__all__ = [
    "StructuralCausalModel",
    "CausalDiscovery",
    "CausalEffectEstimator",
    "CounterfactualReasoner",
    "MediationAnalyzer",
    "TransportabilityAnalyzer",
    "MendelianRandomizer",
    "CausalGraphIntegrator",
    "InterventionPlanner",
]
