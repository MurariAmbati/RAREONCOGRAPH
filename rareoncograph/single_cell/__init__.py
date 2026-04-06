"""
Single-Cell RNA-seq Integration module for RareOncoGraph.

Provides preprocessing, annotation, TME profiling, CNV inference,
trajectory analysis, gene program discovery, and knowledge-graph bridging
for single-cell transcriptomics data.
"""

from rareoncograph.single_cell.data_loader import SingleCellLoader
from rareoncograph.single_cell.preprocessor import SingleCellPreprocessor
from rareoncograph.single_cell.cell_type_annotator import CellTypeAnnotator
from rareoncograph.single_cell.tme_profiler import TMEProfiler
from rareoncograph.single_cell.cnv_inference import InferCNV
from rareoncograph.single_cell.trajectory import TrajectoryAnalysis
from rareoncograph.single_cell.gene_programs import GeneProgramDiscovery
from rareoncograph.single_cell.graph_bridge import SingleCellGraphBridge

__all__ = [
    "SingleCellLoader",
    "SingleCellPreprocessor",
    "CellTypeAnnotator",
    "TMEProfiler",
    "InferCNV",
    "TrajectoryAnalysis",
    "GeneProgramDiscovery",
    "SingleCellGraphBridge",
]
