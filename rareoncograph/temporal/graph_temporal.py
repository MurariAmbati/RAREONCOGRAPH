"""
Temporal knowledge-graph management.

Maintains versioned graph snapshots, computes diffs between timepoints,
manages temporal edge properties, and provides historical queries.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional, Sequence

import numpy as np

from rareoncograph.exceptions import RareOncoGraphError

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class TemporalNode:
    """A node with temporal metadata."""
    node_id: str
    node_type: str = ""
    properties: dict[str, Any] = field(default_factory=dict)
    first_observed: Optional[datetime] = None
    last_confirmed: Optional[datetime] = None


@dataclass
class TemporalEdge:
    """An edge with temporal metadata."""
    edge_id: str
    source_id: str
    target_id: str
    edge_type: str = ""
    properties: dict[str, Any] = field(default_factory=dict)
    first_observed: Optional[datetime] = None
    last_confirmed: Optional[datetime] = None
    weight: float = 1.0
    active: bool = True


@dataclass
class GraphSnapshot:
    """An immutable snapshot of the graph at a point in time."""
    snapshot_id: str = ""
    timestamp: datetime = field(default_factory=datetime.utcnow)
    nodes: dict[str, TemporalNode] = field(default_factory=dict)
    edges: dict[str, TemporalEdge] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    checksum: str = ""


@dataclass
class GraphDiff:
    """Difference between two graph snapshots."""
    from_snapshot: str = ""
    to_snapshot: str = ""
    added_nodes: list[str] = field(default_factory=list)
    removed_nodes: list[str] = field(default_factory=list)
    modified_nodes: list[str] = field(default_factory=list)
    added_edges: list[str] = field(default_factory=list)
    removed_edges: list[str] = field(default_factory=list)
    modified_edges: list[str] = field(default_factory=list)
    node_property_changes: dict[str, dict[str, Any]] = field(default_factory=dict)
    edge_property_changes: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def total_changes(self) -> int:
        return (
            len(self.added_nodes) + len(self.removed_nodes) + len(self.modified_nodes)
            + len(self.added_edges) + len(self.removed_edges) + len(self.modified_edges)
        )


@dataclass
class NodeHistory:
    """Evolution of a single node over time."""
    node_id: str
    snapshots: list[str] = field(default_factory=list)
    timestamps: list[datetime] = field(default_factory=list)
    property_timeline: list[dict[str, Any]] = field(default_factory=list)
    edge_count_timeline: list[int] = field(default_factory=list)


# ---------------------------------------------------------------------------
# TemporalGraphUpdater
# ---------------------------------------------------------------------------

class TemporalGraphUpdater:
    """Maintain a temporal knowledge graph with versioned snapshots.

    Stores a history of graph states and provides diff computation,
    temporal edge management, and point-in-time queries.
    """

    def __init__(self) -> None:
        self._snapshots: dict[str, GraphSnapshot] = {}
        self._snapshot_order: list[str] = []   # ordered by creation time
        self._current_nodes: dict[str, TemporalNode] = {}
        self._current_edges: dict[str, TemporalEdge] = {}

    # -- snapshot management -----------------------------------------------

    def create_snapshot(
        self,
        graph: dict[str, Any],
        timestamp: Optional[datetime] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> GraphSnapshot:
        """Create an immutable snapshot of the current graph.

        Parameters
        ----------
        graph : dict
            Must contain ``"nodes"`` (dict of node dicts) and ``"edges"``
            (dict of edge dicts).
        timestamp : datetime, optional
            Snapshot time.  Defaults to now.
        metadata : dict, optional
            Arbitrary metadata to attach.
        """
        ts = timestamp or datetime.utcnow()

        nodes: dict[str, TemporalNode] = {}
        for nid, ndata in graph.get("nodes", {}).items():
            existing = self._current_nodes.get(nid)
            nodes[nid] = TemporalNode(
                node_id=nid,
                node_type=ndata.get("type", ""),
                properties=ndata.get("properties", {}),
                first_observed=existing.first_observed if existing else ts,
                last_confirmed=ts,
            )

        edges: dict[str, TemporalEdge] = {}
        for eid, edata in graph.get("edges", {}).items():
            existing = self._current_edges.get(eid)
            edges[eid] = TemporalEdge(
                edge_id=eid,
                source_id=edata.get("source", ""),
                target_id=edata.get("target", ""),
                edge_type=edata.get("type", ""),
                properties=edata.get("properties", {}),
                first_observed=existing.first_observed if existing else ts,
                last_confirmed=ts,
                weight=edata.get("weight", 1.0),
                active=True,
            )

        checksum = self._compute_checksum(nodes, edges)
        snap_id = f"snap_{ts.strftime('%Y%m%d%H%M%S')}_{checksum[:8]}"

        snapshot = GraphSnapshot(
            snapshot_id=snap_id,
            timestamp=ts,
            nodes=nodes,
            edges=edges,
            metadata=metadata or {},
            checksum=checksum,
        )

        self._snapshots[snap_id] = snapshot
        self._snapshot_order.append(snap_id)
        self._current_nodes = copy.deepcopy(nodes)
        self._current_edges = copy.deepcopy(edges)

        logger.info(
            "Snapshot created: %s  nodes=%d  edges=%d",
            snap_id, len(nodes), len(edges),
        )
        return snapshot

    # -- diff computation --------------------------------------------------

    def diff_snapshots(
        self,
        snapshot1: str | GraphSnapshot,
        snapshot2: str | GraphSnapshot,
    ) -> GraphDiff:
        """Compute the diff between two snapshots."""
        s1 = self._resolve_snapshot(snapshot1)
        s2 = self._resolve_snapshot(snapshot2)

        diff = GraphDiff(from_snapshot=s1.snapshot_id, to_snapshot=s2.snapshot_id)

        # node diffs
        s1_nids = set(s1.nodes.keys())
        s2_nids = set(s2.nodes.keys())
        diff.added_nodes = sorted(s2_nids - s1_nids)
        diff.removed_nodes = sorted(s1_nids - s2_nids)

        for nid in s1_nids & s2_nids:
            old_props = s1.nodes[nid].properties
            new_props = s2.nodes[nid].properties
            if old_props != new_props:
                diff.modified_nodes.append(nid)
                changes: dict[str, Any] = {}
                all_keys = set(old_props) | set(new_props)
                for k in all_keys:
                    old_v = old_props.get(k)
                    new_v = new_props.get(k)
                    if old_v != new_v:
                        changes[k] = {"old": old_v, "new": new_v}
                diff.node_property_changes[nid] = changes

        # edge diffs
        s1_eids = set(s1.edges.keys())
        s2_eids = set(s2.edges.keys())
        diff.added_edges = sorted(s2_eids - s1_eids)
        diff.removed_edges = sorted(s1_eids - s2_eids)

        for eid in s1_eids & s2_eids:
            old_props = s1.edges[eid].properties
            new_props = s2.edges[eid].properties
            old_w = s1.edges[eid].weight
            new_w = s2.edges[eid].weight
            if old_props != new_props or old_w != new_w:
                diff.modified_edges.append(eid)
                changes = {}
                if old_w != new_w:
                    changes["weight"] = {"old": old_w, "new": new_w}
                all_keys = set(old_props) | set(new_props)
                for k in all_keys:
                    ov = old_props.get(k)
                    nv = new_props.get(k)
                    if ov != nv:
                        changes[k] = {"old": ov, "new": nv}
                diff.edge_property_changes[eid] = changes

        logger.info(
            "Diff %s -> %s: +%d/-%d/~%d nodes  +%d/-%d/~%d edges",
            s1.snapshot_id, s2.snapshot_id,
            len(diff.added_nodes), len(diff.removed_nodes), len(diff.modified_nodes),
            len(diff.added_edges), len(diff.removed_edges), len(diff.modified_edges),
        )
        return diff

    # -- temporal edge management ------------------------------------------

    def add_temporal_edge(
        self,
        edge: dict[str, Any],
        timestamp: Optional[datetime] = None,
    ) -> TemporalEdge:
        """Add or update a temporal edge in the current graph state."""
        ts = timestamp or datetime.utcnow()
        eid = edge.get("edge_id", f"e_{edge.get('source', '')}_{edge.get('target', '')}")

        existing = self._current_edges.get(eid)
        te = TemporalEdge(
            edge_id=eid,
            source_id=edge.get("source", ""),
            target_id=edge.get("target", ""),
            edge_type=edge.get("type", ""),
            properties=edge.get("properties", {}),
            first_observed=existing.first_observed if existing else ts,
            last_confirmed=ts,
            weight=edge.get("weight", 1.0),
            active=True,
        )
        self._current_edges[eid] = te
        return te

    # -- point-in-time queries --------------------------------------------

    def query_at_time(
        self,
        graph_id: Optional[str] = None,
        timestamp: Optional[datetime] = None,
    ) -> GraphSnapshot:
        """Return the graph snapshot closest to (but not after) *timestamp*.

        If *graph_id* is given, return that exact snapshot.
        """
        if graph_id and graph_id in self._snapshots:
            return self._snapshots[graph_id]

        if timestamp is None:
            # return latest
            if not self._snapshot_order:
                raise RareOncoGraphError("No snapshots available.")
            return self._snapshots[self._snapshot_order[-1]]

        best: Optional[GraphSnapshot] = None
        for sid in self._snapshot_order:
            snap = self._snapshots[sid]
            if snap.timestamp <= timestamp:
                best = snap
            else:
                break

        if best is None:
            raise RareOncoGraphError(f"No snapshot found at or before {timestamp}.")
        return best

    # -- node history traversal -------------------------------------------

    def evolution_of_node(
        self,
        node_id: str,
        time_range: Optional[tuple[datetime, datetime]] = None,
    ) -> NodeHistory:
        """Trace the evolution of a single node across snapshots."""
        history = NodeHistory(node_id=node_id)

        for sid in self._snapshot_order:
            snap = self._snapshots[sid]
            if time_range:
                if snap.timestamp < time_range[0] or snap.timestamp > time_range[1]:
                    continue
            if node_id not in snap.nodes:
                continue

            node = snap.nodes[node_id]
            history.snapshots.append(sid)
            history.timestamps.append(snap.timestamp)
            history.property_timeline.append(copy.deepcopy(node.properties))
            edge_count = sum(
                1 for e in snap.edges.values()
                if e.source_id == node_id or e.target_id == node_id
            )
            history.edge_count_timeline.append(edge_count)

        logger.info(
            "Node %s history: %d snapshots in range", node_id, len(history.snapshots),
        )
        return history

    # -- utility -----------------------------------------------------------

    def list_snapshots(self) -> list[dict[str, Any]]:
        """List all snapshots with basic metadata."""
        return [
            {
                "snapshot_id": sid,
                "timestamp": self._snapshots[sid].timestamp.isoformat(),
                "n_nodes": len(self._snapshots[sid].nodes),
                "n_edges": len(self._snapshots[sid].edges),
                "checksum": self._snapshots[sid].checksum,
            }
            for sid in self._snapshot_order
        ]

    def get_snapshot(self, snapshot_id: str) -> GraphSnapshot:
        if snapshot_id not in self._snapshots:
            raise RareOncoGraphError(f"Snapshot not found: {snapshot_id}")
        return self._snapshots[snapshot_id]

    # -- internal helpers --------------------------------------------------

    def _resolve_snapshot(self, ref: str | GraphSnapshot) -> GraphSnapshot:
        if isinstance(ref, GraphSnapshot):
            return ref
        if ref in self._snapshots:
            return self._snapshots[ref]
        raise RareOncoGraphError(f"Snapshot not found: {ref}")

    @staticmethod
    def _compute_checksum(
        nodes: dict[str, TemporalNode],
        edges: dict[str, TemporalEdge],
    ) -> str:
        """Deterministic checksum of graph content."""
        parts: list[str] = []
        for nid in sorted(nodes):
            n = nodes[nid]
            parts.append(f"N:{nid}:{n.node_type}:{json.dumps(n.properties, sort_keys=True)}")
        for eid in sorted(edges):
            e = edges[eid]
            parts.append(
                f"E:{eid}:{e.source_id}:{e.target_id}:{e.edge_type}:"
                f"{json.dumps(e.properties, sort_keys=True)}:{e.weight}"
            )
        content = "\n".join(parts)
        return hashlib.sha256(content.encode()).hexdigest()
