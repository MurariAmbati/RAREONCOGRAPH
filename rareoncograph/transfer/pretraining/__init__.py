"""
Self-supervised pretraining objectives for graph encoders.

Masked node prediction, edge reconstruction, contrastive learning,
and a multi-task pretrainer that combines all objectives.
"""

from rareoncograph.transfer.pretraining.masked_node import MaskedNodePrediction
from rareoncograph.transfer.pretraining.edge_reconstruction import EdgeReconstruction
from rareoncograph.transfer.pretraining.contrastive import ContrastiveLearning
from rareoncograph.transfer.pretraining.pretrainer import PreTrainer

__all__ = [
    "MaskedNodePrediction",
    "EdgeReconstruction",
    "ContrastiveLearning",
    "PreTrainer",
]
