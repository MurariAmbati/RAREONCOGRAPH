"""
Benchmark dataset package.

Provides ground-truth and synthetic data management for the
RareOncoGraph benchmark suite.
"""

from rareoncograph.benchmarks.datasets.ground_truth import (
    GroundTruthDataset,
    GroundTruthManager,
)
from rareoncograph.benchmarks.datasets.synthetic import (
    SyntheticDataGenerator,
    SyntheticCase,
)

__all__ = [
    "GroundTruthDataset",
    "GroundTruthManager",
    "SyntheticCase",
    "SyntheticDataGenerator",
]
