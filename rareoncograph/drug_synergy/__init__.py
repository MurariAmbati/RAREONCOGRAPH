"""
Drug Synergy Predictor package for RareOncoGraph.

Predicts synergistic drug combinations for rare cancers using GNN-based
models, dose-response scoring, mechanism analysis, transfer learning
from common cancers, and multi-objective dose optimization.

Modules
-------
predictor
    GNN-based drug synergy prediction from drug-target-pathway graphs.
scoring
    Synergy scoring from dose-response matrices (Bliss, Loewe, HSA, ZIP).
mechanism
    Pathway-level mechanistic explanation of drug synergy.
transfer_synergy
    Transfer synergy knowledge from common cancers to rare cancers.
dose_optimizer
    Multi-objective combination dose optimization.
"""

from __future__ import annotations

from rareoncograph.drug_synergy.dose_optimizer import DoseOptimizer
from rareoncograph.drug_synergy.mechanism import MechanismAnalyzer
from rareoncograph.drug_synergy.predictor import DrugSynergyPredictor
from rareoncograph.drug_synergy.scoring import SynergyScorer
from rareoncograph.drug_synergy.transfer_synergy import SynergyTransferLearner

__all__ = [
    "DrugSynergyPredictor",
    "SynergyScorer",
    "MechanismAnalyzer",
    "SynergyTransferLearner",
    "DoseOptimizer",
]
