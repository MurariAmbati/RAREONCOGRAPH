"""
Layout algorithms for RareOncoGraph graph visualizations.

Provides:
- Force-directed layout with type-aware repulsion
- Hierarchical layout for ontology trees
- Radial / ego-network layout
- Grid layout for side-by-side comparison views
"""

from __future__ import annotations

import logging
import math
import random
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import numpy as np

from rareoncograph.constants import NodeType

logger = logging.getLogger(__name__)

Position = tuple[float, float]


# ── configuration ─────────────────────────────────────────────────────────

@dataclass
class ForceDirectedConfig:
    iterations: int = 300
    repulsion_strength: float = 5000.0
    attraction_strength: float = 0.01
    damping: float = 0.9
    min_distance: float = 30.0
    type_repulsion_multiplier: float = 1.5
    gravity: float = 0.05
    cooling_factor: float = 0.97
    seed: int = 42


@dataclass
class HierarchicalConfig:
    level_gap: float = 120.0
    node_gap: float = 80.0
    direction: Literal["top-down", "bottom-up", "left-right"] = "top-down"
    compact: bool = True


@dataclass
class RadialConfig:
    ring_gap: float = 100.0
    start_angle: float = 0.0
    sweep: float = 2 * math.pi
    sort_by_type: bool = True


@dataclass
class GridConfig:
    cell_width: float = 200.0
    cell_height: float = 150.0
    columns: int = 6
    margin: float = 20.0


# ── graph element ─────────────────────────────────────────────────────────

@dataclass
class LayoutNode:
    id: str
    node_type: str = ""
    depth: int = 0
    parent_id: str | None = None
    weight: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class LayoutEdge:
    source: str
    target: str
    weight: float = 1.0


# ── engine ────────────────────────────────────────────────────────────────

class LayoutEngine:
    """Compute (x, y) positions for a set of nodes + edges."""

    # ------------------------------------------------------------------
    # force-directed
    # ------------------------------------------------------------------

    def force_directed(
        self,
        nodes: Sequence[LayoutNode],
        edges: Sequence[LayoutEdge],
        config: ForceDirectedConfig | None = None,
    ) -> dict[str, Position]:
        """Fruchterman–Reingold variant with type-aware repulsion."""
        cfg = config or ForceDirectedConfig()
        rng = random.Random(cfg.seed)
        n = len(nodes)
        if n == 0:
            return {}

        id_to_idx = {nd.id: i for i, nd in enumerate(nodes)}
        pos = np.array(
            [[rng.gauss(0, 100), rng.gauss(0, 100)] for _ in range(n)],
            dtype=np.float64,
        )
        vel = np.zeros_like(pos)

        adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
        for e in edges:
            si, ti = id_to_idx.get(e.source), id_to_idx.get(e.target)
            if si is not None and ti is not None:
                adj[si].append((ti, e.weight))
                adj[ti].append((si, e.weight))

        temp = cfg.repulsion_strength

        for iteration in range(cfg.iterations):
            force = np.zeros_like(pos)

            # repulsion (all pairs)
            for i in range(n):
                delta = pos[i] - pos  # (n, 2) broadcast
                dist = np.sqrt((delta ** 2).sum(axis=1)).clip(min=cfg.min_distance)
                direction = delta / dist[:, np.newaxis]
                rep = temp / dist
                # increase repulsion between same-type nodes
                for j in range(n):
                    multiplier = cfg.type_repulsion_multiplier if nodes[i].node_type == nodes[j].node_type else 1.0
                    force[i] += direction[j] * rep[j] * multiplier

            # attraction (connected pairs)
            for i in range(n):
                for j, w in adj[i]:
                    delta = pos[j] - pos[i]
                    dist = max(np.linalg.norm(delta), 1e-6)
                    force[i] += (delta / dist) * dist * cfg.attraction_strength * w

            # gravity toward centre
            for i in range(n):
                force[i] -= pos[i] * cfg.gravity

            vel = vel * cfg.damping + force
            pos += vel
            temp *= cfg.cooling_factor

        return {nodes[i].id: (float(pos[i][0]), float(pos[i][1])) for i in range(n)}

    # ------------------------------------------------------------------
    # hierarchical
    # ------------------------------------------------------------------

    def hierarchical(
        self,
        nodes: Sequence[LayoutNode],
        edges: Sequence[LayoutEdge],
        config: HierarchicalConfig | None = None,
    ) -> dict[str, Position]:
        """Layer-based layout for tree / DAG structures."""
        cfg = config or HierarchicalConfig()
        if not nodes:
            return {}

        id_to_node = {nd.id: nd for nd in nodes}
        children: dict[str, list[str]] = {nd.id: [] for nd in nodes}
        has_parent: set[str] = set()
        for e in edges:
            if e.source in children and e.target in id_to_node:
                children[e.source].append(e.target)
                has_parent.add(e.target)

        roots = [nd.id for nd in nodes if nd.id not in has_parent]
        if not roots:
            roots = [nodes[0].id]

        # BFS to assign layers
        layers: dict[str, int] = {}
        queue = list(roots)
        for r in roots:
            layers[r] = 0
        while queue:
            nid = queue.pop(0)
            for cid in children.get(nid, []):
                if cid not in layers:
                    layers[cid] = layers[nid] + 1
                    queue.append(cid)

        # nodes without layer get last + 1
        max_layer = max(layers.values()) if layers else 0
        for nd in nodes:
            if nd.id not in layers:
                layers[nd.id] = max_layer + 1

        # group by layer and assign x positions
        by_layer: dict[int, list[str]] = {}
        for nid, layer in layers.items():
            by_layer.setdefault(layer, []).append(nid)

        positions: dict[str, Position] = {}
        for layer, members in sorted(by_layer.items()):
            for idx, nid in enumerate(members):
                offset = idx - (len(members) - 1) / 2.0
                if cfg.direction == "top-down":
                    positions[nid] = (offset * cfg.node_gap, layer * cfg.level_gap)
                elif cfg.direction == "bottom-up":
                    positions[nid] = (offset * cfg.node_gap, -layer * cfg.level_gap)
                else:  # left-right
                    positions[nid] = (layer * cfg.level_gap, offset * cfg.node_gap)

        return positions

    # ------------------------------------------------------------------
    # radial / ego-network
    # ------------------------------------------------------------------

    def radial(
        self,
        centre_id: str,
        nodes: Sequence[LayoutNode],
        edges: Sequence[LayoutEdge],
        config: RadialConfig | None = None,
    ) -> dict[str, Position]:
        """Place *centre_id* at origin; others on concentric rings by BFS depth."""
        cfg = config or RadialConfig()
        if not nodes:
            return {}

        adj: dict[str, list[str]] = {nd.id: [] for nd in nodes}
        for e in edges:
            if e.source in adj and e.target in adj:
                adj[e.source].append(e.target)
                adj[e.target].append(e.source)

        # BFS from centre
        depth: dict[str, int] = {centre_id: 0}
        queue = [centre_id]
        while queue:
            nid = queue.pop(0)
            for nb in adj.get(nid, []):
                if nb not in depth:
                    depth[nb] = depth[nid] + 1
                    queue.append(nb)

        # fallback for disconnected nodes
        max_d = max(depth.values()) if depth else 0
        for nd in nodes:
            if nd.id not in depth:
                max_d += 1
                depth[nd.id] = max_d

        # ring assignment
        rings: dict[int, list[str]] = {}
        for nid, d in depth.items():
            rings.setdefault(d, []).append(nid)

        if cfg.sort_by_type:
            id_type = {nd.id: nd.node_type for nd in nodes}
            for members in rings.values():
                members.sort(key=lambda x: id_type.get(x, ""))

        positions: dict[str, Position] = {centre_id: (0.0, 0.0)}
        for ring_idx, members in sorted(rings.items()):
            if ring_idx == 0:
                continue
            radius = ring_idx * cfg.ring_gap
            n_members = len(members)
            for i, nid in enumerate(members):
                angle = cfg.start_angle + cfg.sweep * i / max(n_members, 1)
                positions[nid] = (radius * math.cos(angle), radius * math.sin(angle))

        return positions

    # ------------------------------------------------------------------
    # grid
    # ------------------------------------------------------------------

    def grid(
        self,
        nodes: Sequence[LayoutNode],
        config: GridConfig | None = None,
    ) -> dict[str, Position]:
        """Simple grid layout, useful for comparison panels."""
        cfg = config or GridConfig()
        positions: dict[str, Position] = {}
        for i, nd in enumerate(nodes):
            col = i % cfg.columns
            row = i // cfg.columns
            x = cfg.margin + col * cfg.cell_width
            y = cfg.margin + row * cfg.cell_height
            positions[nd.id] = (x, y)
        return positions

    # ------------------------------------------------------------------
    # public convenience
    # ------------------------------------------------------------------

    def compute(
        self,
        algorithm: Literal["force", "hierarchical", "radial", "grid"],
        nodes: Sequence[LayoutNode],
        edges: Sequence[LayoutEdge] = (),
        centre_id: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Position]:
        """Dispatch to the requested layout algorithm."""
        if algorithm == "force":
            return self.force_directed(nodes, edges, ForceDirectedConfig(**kwargs) if kwargs else None)
        if algorithm == "hierarchical":
            return self.hierarchical(nodes, edges, HierarchicalConfig(**kwargs) if kwargs else None)
        if algorithm == "radial":
            cid = centre_id or (nodes[0].id if nodes else "")
            return self.radial(cid, nodes, edges, RadialConfig(**kwargs) if kwargs else None)
        if algorithm == "grid":
            return self.grid(nodes, GridConfig(**kwargs) if kwargs else None)
        raise ValueError(f"Unknown layout algorithm: {algorithm}")

    @staticmethod
    def normalize_positions(
        positions: dict[str, Position],
        width: float = 1000.0,
        height: float = 800.0,
        padding: float = 50.0,
    ) -> dict[str, Position]:
        """Scale all positions into a [padding..width-padding] × [padding..height-padding] box."""
        if not positions:
            return {}
        xs = [p[0] for p in positions.values()]
        ys = [p[1] for p in positions.values()]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        rx = max_x - min_x or 1.0
        ry = max_y - min_y or 1.0
        w = width - 2 * padding
        h = height - 2 * padding
        return {
            nid: (
                padding + (x - min_x) / rx * w,
                padding + (y - min_y) / ry * h,
            )
            for nid, (x, y) in positions.items()
        }
