"""
Visualization sub-package for RareOncoGraph.

Provides high-level classes that translate internal graph structures, evidence
landscapes, and patient molecular data into renderable visual artefacts
(JSON for D3/Cytoscape, SVG, HTML, PDF).

Core components:
- **AnalogConstellation** – 2D/3D star-map of analog cancers
- **GraphVisualization** – knowledge-graph subgraph rendering
- **EvidenceLandscape** – evidence tier heat-maps, bubble charts, timelines
- **PathwayMap** – patient-specific pathway overlays
- **VisualizationExporter** – multi-format export engine
- **ColorSchemeManager** – accessible, theme-aware palettes
- **LayoutEngine** – force-directed / hierarchical / radial layouts
"""

from __future__ import annotations

from rareoncograph.visualization.constellation import AnalogConstellation
from rareoncograph.visualization.graph_viz import GraphVisualization
from rareoncograph.visualization.evidence_landscape import EvidenceLandscape
from rareoncograph.visualization.pathway_map import PathwayMap
from rareoncograph.visualization.exporters import VisualizationExporter
from rareoncograph.visualization.color_schemes import ColorSchemeManager
from rareoncograph.visualization.layouts import LayoutEngine

__all__ = [
    "AnalogConstellation",
    "GraphVisualization",
    "EvidenceLandscape",
    "PathwayMap",
    "VisualizationExporter",
    "ColorSchemeManager",
    "LayoutEngine",
]
