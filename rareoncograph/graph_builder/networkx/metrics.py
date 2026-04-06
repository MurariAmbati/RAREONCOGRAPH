"""
Type-aware graph metrics for the RareOncoGraph NetworkX backend.
Computes structural, relational, and heterogeneous graph statistics
considering node/edge types.
"""

from __future__ import annotations

import logging
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

import networkx as nx

from rareoncograph.constants import EdgeType, NodeType

logger = logging.getLogger(__name__)


@dataclass
class TypeAwareDegreeStats:
    """Degree statistics broken down by edge type."""
    node_id: str
    total_in_degree: int = 0
    total_out_degree: int = 0
    in_degree_by_type: dict[str, int] = field(default_factory=dict)
    out_degree_by_type: dict[str, int] = field(default_factory=dict)

    @property
    def total_degree(self) -> int:
        return self.total_in_degree + self.total_out_degree


@dataclass
class TypePairDensity:
    """Density of edges between two node types."""
    source_type: str
    target_type: str
    edge_type: str
    edge_count: int
    source_count: int
    target_count: int
    density: float


@dataclass
class GraphHealthReport:
    """Comprehensive graph health metrics."""
    total_nodes: int = 0
    total_edges: int = 0
    node_types: int = 0
    edge_types: int = 0
    orphan_nodes: int = 0
    self_loops: int = 0
    connected_components: int = 0
    largest_component_ratio: float = 0.0
    avg_degree: float = 0.0
    max_degree: int = 0
    density: float = 0.0
    avg_clustering: float = 0.0
    issues: list[str] = field(default_factory=list)


class NetworkXMetrics:
    """
    Heterogeneous graph metrics on a NetworkX MultiDiGraph, respecting
    node and edge types for domain-aware analysis.
    """

    def __init__(self, graph: nx.MultiDiGraph) -> None:
        self._graph = graph

    # -- Type-aware degree stats ------------------------------------------

    def type_aware_degree(self, node_id: str) -> TypeAwareDegreeStats:
        """Compute degree statistics broken down by edge type."""
        if node_id not in self._graph:
            raise KeyError(f"Node not found: {node_id}")

        stats = TypeAwareDegreeStats(node_id=node_id)
        in_counts: dict[str, int] = defaultdict(int)
        out_counts: dict[str, int] = defaultdict(int)

        for u, _, data in self._graph.in_edges(node_id, data=True):
            et = data.get("edge_type", "unknown")
            in_counts[et] += 1
            stats.total_in_degree += 1

        for _, v, data in self._graph.out_edges(node_id, data=True):
            et = data.get("edge_type", "unknown")
            out_counts[et] += 1
            stats.total_out_degree += 1

        stats.in_degree_by_type = dict(in_counts)
        stats.out_degree_by_type = dict(out_counts)
        return stats

    def degree_distribution_by_type(self, node_type: NodeType) -> dict[int, int]:
        """Degree distribution for nodes of a specific type."""
        dist: dict[int, int] = defaultdict(int)
        for nid, data in self._graph.nodes(data=True):
            if data.get("node_type") == node_type.value:
                deg = self._graph.degree(nid)
                dist[deg] += 1
        return dict(sorted(dist.items()))

    def average_degree_by_type(self) -> dict[str, float]:
        """Average degree for each node type."""
        type_degrees: dict[str, list[int]] = defaultdict(list)
        for nid, data in self._graph.nodes(data=True):
            nt = data.get("node_type", "unknown")
            type_degrees[nt].append(self._graph.degree(nid))

        return {
            nt: (sum(degs) / len(degs)) if degs else 0.0
            for nt, degs in type_degrees.items()
        }

    # -- Type-pair density ------------------------------------------------

    def edge_density_by_type_pair(self) -> list[TypePairDensity]:
        """
        Compute edge density for each (source_type, target_type, edge_type)
        triple. Density = edge_count / (source_count * target_count).
        """
        # Count nodes per type
        type_counts: dict[str, int] = Counter(
            data.get("node_type", "unknown")
            for _, data in self._graph.nodes(data=True)
        )

        # Count edges per triple
        triple_counts: dict[tuple[str, str, str], int] = Counter()
        for u, v, data in self._graph.edges(data=True):
            src_type = self._graph.nodes[u].get("node_type", "unknown")
            tgt_type = self._graph.nodes[v].get("node_type", "unknown")
            et = data.get("edge_type", "unknown")
            triple_counts[(src_type, tgt_type, et)] += 1

        results = []
        for (st, tt, et), count in triple_counts.items():
            sc = type_counts.get(st, 1)
            tc = type_counts.get(tt, 1)
            max_edges = sc * tc
            density = count / max_edges if max_edges > 0 else 0.0
            results.append(TypePairDensity(
                source_type=st, target_type=tt, edge_type=et,
                edge_count=count, source_count=sc, target_count=tc,
                density=round(density, 6),
            ))
        results.sort(key=lambda x: x.density, reverse=True)
        return results

    # -- Weight statistics ------------------------------------------------

    def edge_weight_stats(self, edge_type: EdgeType | None = None) -> dict[str, float]:
        """Min, max, mean, median, std of edge weights."""
        weights = []
        for _, _, data in self._graph.edges(data=True):
            if edge_type and data.get("edge_type") != edge_type.value:
                continue
            w = data.get("weight", 1.0)
            if isinstance(w, (int, float)):
                weights.append(float(w))

        if not weights:
            return {"min": 0.0, "max": 0.0, "mean": 0.0, "median": 0.0, "std": 0.0, "count": 0}

        weights.sort()
        n = len(weights)
        mean = sum(weights) / n
        median = weights[n // 2] if n % 2 else (weights[n // 2 - 1] + weights[n // 2]) / 2
        variance = sum((w - mean) ** 2 for w in weights) / n
        return {
            "min": weights[0],
            "max": weights[-1],
            "mean": round(mean, 4),
            "median": round(median, 4),
            "std": round(math.sqrt(variance), 4),
            "count": n,
        }

    # -- Source coverage --------------------------------------------------

    def source_coverage(self) -> dict[str, dict[str, int]]:
        """Count nodes and edges per data source."""
        node_sources: dict[str, int] = Counter()
        edge_sources: dict[str, int] = Counter()

        for _, data in self._graph.nodes(data=True):
            for src in data.get("sources", []):
                node_sources[src] += 1

        for _, _, data in self._graph.edges(data=True):
            for src in data.get("sources", []):
                edge_sources[src] += 1

        return {"node_sources": dict(node_sources), "edge_sources": dict(edge_sources)}

    # -- Hub detection ----------------------------------------------------

    def hub_nodes(self, top_k: int = 20,
                  node_type: NodeType | None = None) -> list[tuple[str, int]]:
        """Find the highest-degree nodes (hubs), optionally by type."""
        degrees: list[tuple[str, int]] = []
        for nid, data in self._graph.nodes(data=True):
            if node_type and data.get("node_type") != node_type.value:
                continue
            degrees.append((nid, self._graph.degree(nid)))
        degrees.sort(key=lambda x: x[1], reverse=True)
        return degrees[:top_k]

    def bridge_nodes(self) -> list[str]:
        """Find articulation points (bridge nodes) in the undirected view."""
        ug = nx.Graph(self._graph.to_undirected())
        return list(nx.articulation_points(ug))

    # -- Clustering -------------------------------------------------------

    def clustering_by_type(self, node_type: NodeType) -> dict[str, float]:
        """Clustering coefficient for nodes of a specific type."""
        ug = nx.Graph(self._graph.to_undirected())
        result = {}
        for nid, data in self._graph.nodes(data=True):
            if data.get("node_type") == node_type.value:
                result[nid] = nx.clustering(ug, nid)
        return result

    def average_clustering_by_type(self) -> dict[str, float]:
        ug = nx.Graph(self._graph.to_undirected())
        type_coeffs: dict[str, list[float]] = defaultdict(list)
        for nid, data in self._graph.nodes(data=True):
            nt = data.get("node_type", "unknown")
            type_coeffs[nt].append(nx.clustering(ug, nid))
        return {
            nt: round(sum(cs) / len(cs), 4) if cs else 0.0
            for nt, cs in type_coeffs.items()
        }

    # -- Comprehensive health report --------------------------------------

    def health_report(self) -> GraphHealthReport:
        """Generate comprehensive graph health report."""
        g = self._graph
        ug = nx.Graph(g.to_undirected())
        n = g.number_of_nodes()
        m = g.number_of_edges()

        node_types = set(
            data.get("node_type", "unknown") for _, data in g.nodes(data=True)
        )
        edge_types = set(
            data.get("edge_type", "unknown") for _, _, data in g.edges(data=True)
        )

        orphan_count = sum(1 for nid in g.nodes if g.degree(nid) == 0)
        self_loops = nx.number_of_selfloops(g)
        ccs = list(nx.connected_components(ug))
        largest_cc_ratio = max(len(cc) for cc in ccs) / n if n > 0 else 0.0

        degrees = [d for _, d in g.degree()]
        avg_deg = (sum(degrees) / len(degrees)) if degrees else 0.0
        max_deg = max(degrees) if degrees else 0

        density = nx.density(g) if n > 1 else 0.0
        try:
            avg_cl = nx.average_clustering(ug)
        except Exception:
            avg_cl = 0.0

        report = GraphHealthReport(
            total_nodes=n,
            total_edges=m,
            node_types=len(node_types),
            edge_types=len(edge_types),
            orphan_nodes=orphan_count,
            self_loops=self_loops,
            connected_components=len(ccs),
            largest_component_ratio=round(largest_cc_ratio, 4),
            avg_degree=round(avg_deg, 2),
            max_degree=max_deg,
            density=round(density, 6),
            avg_clustering=round(avg_cl, 4),
        )

        # Flag issues
        if orphan_count > 0:
            report.issues.append(f"{orphan_count} orphan nodes without edges")
        if self_loops > 0:
            report.issues.append(f"{self_loops} self-loop edges detected")
        if len(ccs) > 1:
            report.issues.append(f"Graph has {len(ccs)} disconnected components")
        if density < 0.001 and n > 100:
            report.issues.append("Graph is extremely sparse")

        return report
