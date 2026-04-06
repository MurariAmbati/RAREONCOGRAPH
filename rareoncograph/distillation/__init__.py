"""
Knowledge Distillation & Model Compression.

This package provides tools for compressing large GNN ensembles into
smaller, deployable models while preserving predictive performance.
Supports knowledge distillation, structured/unstructured pruning,
quantization, and explainable surrogate model training.

Modules
-------
distiller
    Teacher-student knowledge distillation with soft labels and attention transfer.
pruning
    Magnitude, gradient-based, and lottery ticket pruning for GNN models.
quantization
    Post-training and quantization-aware training (INT8, FP16, mixed precision).
explainable_surrogate
    Interpretable surrogate models (decision trees, rule lists) with fidelity measurement.
"""

from rareoncograph.distillation.distiller import KnowledgeDistiller
from rareoncograph.distillation.pruning import ModelPruner
from rareoncograph.distillation.quantization import ModelQuantizer
from rareoncograph.distillation.explainable_surrogate import ExplainableSurrogate

__all__ = [
    "KnowledgeDistiller",
    "ModelPruner",
    "ModelQuantizer",
    "ExplainableSurrogate",
]

from rareoncograph.distillation.distiller import KnowledgeDistiller
from rareoncograph.distillation.pruning import ModelPruner
from rareoncograph.distillation.quantization import ModelQuantizer
from rareoncograph.distillation.explainable_surrogate import ExplainableSurrogate

__all__ = [
    "KnowledgeDistiller",
    "ModelPruner",
    "ModelQuantizer",
    "ExplainableSurrogate",
]
