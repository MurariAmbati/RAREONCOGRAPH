"""
Variant Effect Predictor — Structural Biology Integration.

This package provides comprehensive variant effect prediction by integrating
protein 3D structure analysis, evolutionary conservation, functional impact
assessment, VUS reclassification, drug sensitivity prediction, and rare
variant aggregation across cancer cohorts.

Modules
-------
structure_predictor
    Protein structure-based variant effect prediction using AlphaFold DB.
evolutionary
    Evolutionary conservation analysis (MSA, SIFT, PSSM, co-evolution).
functional_impact
    Ensemble variant effect prediction with ACMG/AMP evidence assignment.
vus_reclassifier
    Bayesian reclassification of Variants of Uncertain Significance.
drug_sensitivity
    Variant-driven drug sensitivity and resistance prediction.
rare_variant_aggregator
    Gene-level and pathway-level rare variant burden testing.
"""

from rareoncograph.variant_effect.structure_predictor import StructureBasedPredictor
from rareoncograph.variant_effect.evolutionary import EvolutionaryAnalyzer
from rareoncograph.variant_effect.functional_impact import FunctionalImpactPredictor
from rareoncograph.variant_effect.vus_reclassifier import VUSReclassifier
from rareoncograph.variant_effect.drug_sensitivity import VariantDrugSensitivityPredictor
from rareoncograph.variant_effect.rare_variant_aggregator import RareVariantAggregator

__all__ = [
    "StructureBasedPredictor",
    "EvolutionaryAnalyzer",
    "FunctionalImpactPredictor",
    "VUSReclassifier",
    "VariantDrugSensitivityPredictor",
    "RareVariantAggregator",
]
