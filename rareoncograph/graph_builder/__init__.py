"""
RareOncoGraph Graph Builder Package.

Provides the core graph construction, validation, and backend integration
for building the heterogeneous rare-cancer knowledge graph. Supports
Neo4j, NetworkX, and PyTorch Geometric backends.
"""

from rareoncograph.graph_builder.builder import GraphBuilder
from rareoncograph.graph_builder.edge_types import EdgeTypeRegistry
from rareoncograph.graph_builder.indexer import GraphIndexer
from rareoncograph.graph_builder.merger import GraphMerger
from rareoncograph.graph_builder.node_types import NodeTypeRegistry
from rareoncograph.graph_builder.schema import GraphSchema
from rareoncograph.graph_builder.statistics import GraphStatisticsCalculator
from rareoncograph.graph_builder.validator import GraphValidator

__all__ = [
    "GraphBuilder",
    "GraphSchema",
    "NodeTypeRegistry",
    "EdgeTypeRegistry",
    "GraphMerger",
    "GraphValidator",
    "GraphIndexer",
    "GraphStatisticsCalculator",
]
