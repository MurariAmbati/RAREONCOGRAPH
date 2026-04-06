"""
GraphVisualization — prepare knowledge-graph subgraphs for frontend rendering.

Supports vis.js and Cytoscape.js output formats with configurable:
- Node colouring by type
- Edge styling by relationship category
- Multiple layout algorithms (force-directed, hierarchical, circular)
- Depth/type filtering
- Interactive hover / click data
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Sequence

from rareoncograph.constants import EdgeType, NodeType
from rareoncograph.visualization.color_schemes import ColorSchemeManager
from rareoncograph.visualization.layouts import (
    LayoutEdge,
    LayoutEngine,
    LayoutNode,
    Position,
)

logger = logging.getLogger(__name__)


# ── lightweight graph representation ──────────────────────────────────────

@dataclass
class VizNode:
    id: str
    label: str
    node_type: NodeType
    properties: dict[str, Any] = field(default_factory=dict)
    depth: int = 0
    parent_id: str | None = None
    weight: float = 1.0


@dataclass
class VizEdge:
    source: str
    target: str
    edge_type: EdgeType
    weight: float = 1.0
    properties: dict[str, Any] = field(default_factory=dict)


@dataclass
class SubgraphFilter:
    max_depth: int | None = None
    node_types: set[NodeType] | None = None
    edge_types: set[EdgeType] | None = None
    min_weight: float = 0.0
    root_ids: list[str] | None = None
    max_nodes: int = 500


OutputFormat = Literal["visjs", "cytoscape", "raw"]
LayoutAlgorithm = Literal["force", "hierarchical", "radial", "grid"]


class GraphVisualization:
    """Build interactive visualization payloads from subgraphs."""

    def __init__(
        self,
        colors: ColorSchemeManager | None = None,
        layout: LayoutEngine | None = None,
    ) -> None:
        self._colors = colors or ColorSchemeManager()
        self._layout = layout or LayoutEngine()

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------

    def prepare(
        self,
        nodes: Sequence[VizNode],
        edges: Sequence[VizEdge],
        *,
        fmt: OutputFormat = "visjs",
        layout_algo: LayoutAlgorithm = "force",
        subgraph_filter: SubgraphFilter | None = None,
        centre_id: str | None = None,
        width: float = 1200.0,
        height: float = 900.0,
    ) -> dict[str, Any]:
        """Filter, lay out, and format a subgraph for frontend consumption."""
        filt = subgraph_filter or SubgraphFilter()
        fnodes, fedges = self._apply_filter(list(nodes), list(edges), filt)

        positions = self._compute_layout(fnodes, fedges, layout_algo, centre_id)
        positions = LayoutEngine.normalize_positions(positions, width, height)

        if fmt == "visjs":
            return self._to_visjs(fnodes, fedges, positions)
        if fmt == "cytoscape":
            return self._to_cytoscape(fnodes, fedges, positions)
        return self._to_raw(fnodes, fedges, positions)

    # ------------------------------------------------------------------
    # filtering
    # ------------------------------------------------------------------

    def _apply_filter(
        self,
        nodes: list[VizNode],
        edges: list[VizEdge],
        filt: SubgraphFilter,
    ) -> tuple[list[VizNode], list[VizEdge]]:
        node_set = {n.id for n in nodes}

        if filt.node_types:
            nodes = [n for n in nodes if n.node_type in filt.node_types]
            node_set = {n.id for n in nodes}

        if filt.edge_types:
            edges = [e for e in edges if e.edge_type in filt.edge_types]

        edges = [e for e in edges if e.weight >= filt.min_weight]

        if filt.root_ids and filt.max_depth is not None:
            reachable = self._bfs_reachable(filt.root_ids, edges, node_set, filt.max_depth)
            nodes = [n for n in nodes if n.id in reachable]
            node_set = reachable

        edges = [e for e in edges if e.source in node_set and e.target in node_set]

        # cap node count by weight
        if len(nodes) > filt.max_nodes:
            nodes.sort(key=lambda n: n.weight, reverse=True)
            nodes = nodes[: filt.max_nodes]
            node_set = {n.id for n in nodes}
            edges = [e for e in edges if e.source in node_set and e.target in node_set]

        return nodes, edges

    @staticmethod
    def _bfs_reachable(
        roots: list[str],
        edges: list[VizEdge],
        valid: set[str],
        max_depth: int,
    ) -> set[str]:
        adj: dict[str, list[str]] = {}
        for e in edges:
            adj.setdefault(e.source, []).append(e.target)
            adj.setdefault(e.target, []).append(e.source)

        visited: set[str] = set()
        frontier = [(r, 0) for r in roots if r in valid]
        while frontier:
            nid, d = frontier.pop(0)
            if nid in visited or d > max_depth:
                continue
            visited.add(nid)
            for nb in adj.get(nid, []):
                if nb in valid and nb not in visited:
                    frontier.append((nb, d + 1))
        return visited

    # ------------------------------------------------------------------
    # layout dispatch
    # ------------------------------------------------------------------

    def _compute_layout(
        self,
        nodes: list[VizNode],
        edges: list[VizEdge],
        algo: LayoutAlgorithm,
        centre_id: str | None,
    ) -> dict[str, Position]:
        ln = [
            LayoutNode(id=n.id, node_type=n.node_type.value, depth=n.depth,
                       parent_id=n.parent_id, weight=n.weight)
            for n in nodes
        ]
        le = [LayoutEdge(source=e.source, target=e.target, weight=e.weight) for e in edges]
        return self._layout.compute(algo, ln, le, centre_id=centre_id)

    # ------------------------------------------------------------------
    # vis.js format
    # ------------------------------------------------------------------

    def _to_visjs(
        self,
        nodes: list[VizNode],
        edges: list[VizEdge],
        positions: dict[str, Position],
    ) -> dict[str, Any]:
        palette = self._colors.node_type_palette()
        vis_nodes: list[dict[str, Any]] = []
        for n in nodes:
            x, y = positions.get(n.id, (0.0, 0.0))
            vis_nodes.append({
                "id": n.id,
                "label": n.label,
                "x": x,
                "y": y,
                "color": {"background": palette.get(n.node_type, "#888888"),
                           "border": self._colors.theme_colors.border},
                "shape": self._node_shape(n.node_type),
                "size": 10 + n.weight * 10,
                "title": self._tooltip(n),
                "group": n.node_type.value,
            })

        vis_edges: list[dict[str, Any]] = []
        for e in edges:
            vis_edges.append({
                "from": e.source,
                "to": e.target,
                "color": {"color": self._colors.edge_color(e.edge_type)},
                "width": max(1, e.weight * 3),
                "label": e.edge_type.value,
                "arrows": "to",
                "smooth": {"type": "curvedCW", "roundness": 0.2},
            })

        return {"format": "visjs", "nodes": vis_nodes, "edges": vis_edges}

    # ------------------------------------------------------------------
    # Cytoscape.js format
    # ------------------------------------------------------------------

    def _to_cytoscape(
        self,
        nodes: list[VizNode],
        edges: list[VizEdge],
        positions: dict[str, Position],
    ) -> dict[str, Any]:
        palette = self._colors.node_type_palette()
        elements: list[dict[str, Any]] = []

        for n in nodes:
            x, y = positions.get(n.id, (0.0, 0.0))
            elements.append({
                "group": "nodes",
                "data": {
                    "id": n.id,
                    "label": n.label,
                    "node_type": n.node_type.value,
                    "color": palette.get(n.node_type, "#888888"),
                    "weight": n.weight,
                    **{k: v for k, v in n.properties.items() if isinstance(v, (str, int, float, bool))},
                },
                "position": {"x": x, "y": y},
            })

        for i, e in enumerate(edges):
            elements.append({
                "group": "edges",
                "data": {
                    "id": f"e{i}",
                    "source": e.source,
                    "target": e.target,
                    "edge_type": e.edge_type.value,
                    "color": self._colors.edge_color(e.edge_type),
                    "weight": e.weight,
                },
            })

        return {"format": "cytoscape", "elements": elements}

    # ------------------------------------------------------------------
    # raw format
    # ------------------------------------------------------------------

    def _to_raw(
        self,
        nodes: list[VizNode],
        edges: list[VizEdge],
        positions: dict[str, Position],
    ) -> dict[str, Any]:
        return {
            "format": "raw",
            "nodes": [
                {"id": n.id, "label": n.label, "type": n.node_type.value,
                 "x": positions.get(n.id, (0, 0))[0],
                 "y": positions.get(n.id, (0, 0))[1],
                 "properties": n.properties}
                for n in nodes
            ],
            "edges": [
                {"source": e.source, "target": e.target, "type": e.edge_type.value,
                 "weight": e.weight, "properties": e.properties}
                for e in edges
            ],
        }

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _node_shape(nt: NodeType) -> str:
        shapes: dict[NodeType, str] = {
            NodeType.DISEASE: "dot",
            NodeType.GENE: "diamond",
            NodeType.VARIANT: "triangle",
            NodeType.DRUG: "square",
            NodeType.PATHWAY: "hexagon",
            NodeType.CLINICAL_TRIAL: "star",
            NodeType.PAPER: "text",
            NodeType.CELL_LINE: "triangleDown",
            NodeType.EVIDENCE_STATEMENT: "ellipse",
        }
        return shapes.get(nt, "dot")

    @staticmethod
    def _tooltip(node: VizNode) -> str:
        parts = [f"<b>{node.label}</b>", f"Type: {node.node_type.value}"]
        for k, v in list(node.properties.items())[:6]:
            parts.append(f"{k}: {v}")
        return "<br>".join(parts)
