"""
Transfer reasoning engine for RareOncoGraph.

This package implements the core knowledge-transfer logic that allows
rare-cancer cases to borrow strength from better-studied (common) cancers.
It provides:

- **Reasoner**: top-level orchestrator that coordinates donor selection,
  hypothesis generation, confidence estimation, and recommendation ranking.
- **Similarity**: multi-view similarity computation (molecular, clinical,
  pathway, composite) used to identify analog cohorts.
- **Models**: GNN-based neural architectures including heterogeneous message
  passing, few-shot prototypical networks, uncertainty estimation, and
  learned abstention.
- **Pretraining**: self-supervised pretraining objectives (masked node
  prediction, edge reconstruction, contrastive learning) for graph encoders.
- **Training**: training pipeline with episodic sampling, mixed-precision,
  evaluation metrics, and custom LR scheduling.
- **Inference**: prediction, explanation, and clinical recommendation
  ranking for production use.
"""

from rareoncograph.transfer.reasoner import TransferReasoner
from rareoncograph.transfer.donor_selector import DonorSelector
from rareoncograph.transfer.hypothesis_generator import HypothesisGenerator
from rareoncograph.transfer.confidence_estimator import ConfidenceEstimator

__all__ = [
    "TransferReasoner",
    "DonorSelector",
    "HypothesisGenerator",
    "ConfidenceEstimator",
]
