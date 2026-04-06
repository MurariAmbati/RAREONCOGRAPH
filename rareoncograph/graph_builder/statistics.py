"""
Graph statistics: node/edge counts by type, degree distribution,
clustering coefficient, connected components, betweenness centrality
for key nodes, and graph density by subgraph.
"""

from __future__ import annotations

import logging
import math
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

from rareoncograph.constants import EdgeType, NodeType
from rareoncograph.types import GraphEdge, GraphNode

logger = logging.getLogger(__name__)


@dataclass
class DegreeDistribution:
    """Degree distribution statistics."""
    min_degree: int = 0
    max_degree: int = 0
    mean_degree: float = 0.0
    median_degree: float = 0.0
    std_degree: float = 0.0
    histogram: dict[int, int] = field(default_factory=dict)


@dataclass
class SubgraphStats:
    """Statistics for a subgraph (by node type or edge type)."""
    name: str
    node_count: int = 0
    edge_count: int = 0
    density: float = 0.0
    avg_degree: float = 0.0
    connected_components: int = 0


@dataclass
class CentralityResult:
    """Centrality scores for key nodes."""
    node_id: str
    label: str
    node_type: str
    degree_centrality: float = 0.0
    betweenness_centrality: float = 0.0


class GraphStatisticsCalculator:
    """
    Computes comprehensive graph statistics including type-level counts,
    degree distributions, clustering, connectivity, and centrality measures.
    """

    def __init__(
        self,
        nodes: list[GraphNode],
        edges: list[GraphEdge],
    ) -> None:
        self._nodes = {n.node_id: n for n in nodes}
        self._edges = edges
        self._adj: dict[str, set[str]] = defaultdict(set)
        self._out_adj: dict[str, set[str]] = defaultdict(set)
        self._in_adj: dict[str, set[str]] = defaultdict(set)
        self._build_adjacency()

    def _build_adjacency(self) -> None:
        for edge in self._edges:
            self._adj[edge.source_id].add(edge.target_id)
            self._adj[edge.target_id].add(edge.source_id)
            self._out_adj[edge.source_id].add(edge.target_id)
            self._in_adj[edge.target_id].add(edge.source_id)

    # -- Basic counts --------------------------------------------------------

    def node_counts_by_type(self) -> dict[str, int]:
        counts: dict[str, int] = Counter()
        for n in self._nodes.values():
            counts[n.node_type.value] += 1
        return dict(counts)

    def edge_counts_by_type(self) -> dict[str, int]:
        counts: dict[str, int] = Counter()
        for e in self._edges:
            counts[e.edge_type.value] += 1
        return dict(counts)

    def total_nodes(self) -> int:
        return len(self._nodes)

    def total_edges(self) -> int:
        return len(self._edges)

    # -- Degree distribution -------------------------------------------------

    def degree_distribution(self, node_type: NodeType | None = None) -> DegreeDistribution:
        """Compute degree distribution optionally filtered by node type."""
        degrees: list[int] = []
        for nid, node in self._nodes.items():
            if node_type and node.node_type != node_type:
                continue
            degrees.append(len(self._adj.get(nid, set())))

        if not degrees:
            return DegreeDistribution()

        degrees.sort()
        n = len(degrees)
        mean = sum(degrees) / n
        median = degrees[n // 2] if n % 2 == 1 else (degrees[n // 2 - 1] + degrees[n // 2]) / 2.0
        variance = sum((d - mean) ** 2 for d in degrees) / n
        std = math.sqrt(variance)

        histogram: dict[int, int] = Counter(degrees)

        return DegreeDistribution(
            min_degree=degrees[0],
            max_degree=degrees[-1],
            mean_degree=round(mean, 3),
            median_degree=round(median, 1),
            std_degree=round(std, 3),
            histogram=dict(sorted(histogram.items())),
        )

    def type_aware_degree(self, node_id: str) -> dict[str, int]:
        """Degree broken down by neighbor node type."""
        counts: dict[str, int] = Counter()
        for neighbor_id in self._adj.get(node_id, set()):
            neighbor = self._nodes.get(neighbor_id)
            if neighbor:
                counts[neighbor.node_type.value] += 1
        return dict(counts)

    # -- Clustering ----------------------------------------------------------

    def clustering_coefficient(self, node_id: str) -> float:
        """Local clustering coefficient for a single node (undirected)."""
        neighbors = self._adj.get(node_id, set())
        k = len(neighbors)
        if k < 2:
            return 0.0
        neighbor_list = list(neighbors)
        links = 0
        for i in range(len(neighbor_list)):
            for j in range(i + 1, len(neighbor_list)):
                if neighbor_list[j] in self._adj.get(neighbor_list[i], set()):
                    links += 1
        return (2.0 * links) / (k * (k - 1))

    def average_clustering(self, node_type: NodeType | None = None) -> float:
        """Average clustering coefficient over all (or type-filtered) nodes."""
        total = 0.0
        count = 0
        for nid, node in self._nodes.items():
            if node_type and node.node_type != node_type:
                continue
            total += self.clustering_coefficient(nid)
            count += 1
        return round(total / count, 4) if count > 0 else 0.0

    # -- Connected components ------------------------------------------------

    def connected_components(self) -> list[set[str]]:
        """Find all connected components via BFS (undirected)."""
        visited: set[str] = set()
        components: list[set[str]] = []

        for nid in self._nodes:
            if nid in visited:
                continue
            component: set[str] = set()
            queue = deque([nid])
            while queue:
                current = queue.popleft()
                if current in visited:
                    continue
                visited.add(current)
                component.add(current)
                for neighbor in self._adj.get(current, set()):
                    if neighbor not in visited and neighbor in self._nodes:
                        queue.append(neighbor)
            components.append(component)

        components.sort(key=len, reverse=True)
        return components

    def num_components(self) -> int:
        return len(self.connected_components())

    def largest_component_size(self) -> int:
        comps = self.connected_components()
        return len(comps[0]) if comps else 0

    # -- Density -------------------------------------------------------------

    def graph_density(self) -> float:
        """Global graph density."""
        n = len(self._nodes)
        m = len(self._edges)
        if n < 2:
            return 0.0
        return m / (n * (n - 1))

    def subgraph_density(self, node_type: NodeType) -> float:
        """Density of the subgraph induced by nodes of a single type."""
        sub_ids = {nid for nid, n in self._nodes.items() if n.node_type == node_type}
        if len(sub_ids) < 2:
            return 0.0
        edge_count = 0
        for e in self._edges:
            if e.source_id in sub_ids and e.target_id in sub_ids:
                edge_count += 1
        n = len(sub_ids)
        return edge_count / (n * (n - 1))

    def density_by_type_pair(self) -> dict[str, float]:
        """Density for each (source_type, edge_type, target_type) combination."""
        type_pair_counts: dict[str, tuple[int, int]] = {}  # key -> (edges, possible)
        for e in self._edges:
            src = self._nodes.get(e.source_id)
            tgt = self._nodes.get(e.target_id)
            if not src or not tgt:
                continue
            key = f"{src.node_type.value}-[{e.edge_type.value}]->{tgt.node_type.value}"
            edges_so_far, _ = type_pair_counts.get(key, (0, 0))
            type_pair_counts[key] = (edges_so_far + 1, 0)

        # Count possible edges per type pair
        type_node_counts: dict[str, int] = Counter()
        for n in self._nodes.values():
            type_node_counts[n.node_type.value] += 1

        result: dict[str, float] = {}
        for key, (edge_count, _) in type_pair_counts.items():
            parts = key.replace("-[", "|").replace("]->", "|").split("|")
            if len(parts) == 3:
                src_type, _, tgt_type = parts
                ns = type_node_counts.get(src_type, 0)
                nt = type_node_counts.get(tgt_type, 0)
                possible = ns * nt if src_type != tgt_type else ns * (ns - 1)
                result[key] = round(edge_count / possible, 6) if possible > 0 else 0.0
            else:
                result[key] = 0.0
        return result

    # -- Centrality ----------------------------------------------------------

    def degree_centrality(self, top_k: int = 20) -> list[CentralityResult]:
        """Top-k nodes by degree centrality."""
        n = len(self._nodes)
        if n < 2:
            return []
        results = []
        for nid, node in self._nodes.items():
            deg = len(self._adj.get(nid, set()))
            dc = deg / (n - 1)
            results.append(CentralityResult(
                node_id=nid,
                label=node.label,
                node_type=node.node_type.value,
                degree_centrality=round(dc, 6),
            ))
        results.sort(key=lambda x: x.degree_centrality, reverse=True)
        return results[:top_k]

    def betweenness_centrality(self, top_k: int = 20, sample_size: int = 200) -> list[CentralityResult]:
        """
        Approximate betweenness centrality using sampled BFS.
        For large graphs, samples a subset of source nodes.
        """
        all_ids = list(self._nodes.keys())
        n = len(all_ids)
        if n < 3:
            return []

        # Sample source nodes for efficiency
        import random
        sources = random.sample(all_ids, min(sample_size, n))

        bc: dict[str, float] = defaultdict(float)

        for s in sources:
            # BFS from s
            stack: list[str] = []
            pred: dict[str, list[str]] = defaultdict(list)
            sigma: dict[str, int] = defaultdict(int)
            sigma[s] = 1
            dist: dict[str, int] = {s: 0}
            queue = deque([s])

            while queue:
                v = queue.popleft()
                stack.append(v)
                for w in self._adj.get(v, set()):
                    if w not in dist:
                        dist[w] = dist[v] + 1
                        queue.append(w)
                    if dist.get(w) == dist[v] + 1:
                        sigma[w] += sigma[v]
                        pred[w].append(v)

            delta: dict[str, float] = defaultdict(float)
            while stack:
                w = stack.pop()
                if sigma[w] > 0:
                    for v in pred[w]:
                        delta[v] += (sigma[v] / sigma[w]) * (1.0 + delta[w])
                if w != s:
                    bc[w] += delta[w]

        # Normalize
        scale = 1.0 / (len(sources) * (n - 1) * (n - 2)) if n > 2 else 0.0
        for nid in bc:
            bc[nid] *= scale

        results = []
        for nid, score in bc.items():
            node = self._nodes.get(nid)
            if node:
                results.append(CentralityResult(
                    node_id=nid,
                    label=node.label,
                    node_type=node.node_type.value,
                    betweenness_centrality=round(score, 8),
                ))
        results.sort(key=lambda x: x.betweenness_centrality, reverse=True)
        return results[:top_k]

    # -- Subgraph statistics -------------------------------------------------

    def subgraph_stats_by_type(self) -> list[SubgraphStats]:
        """Compute statistics for each node-type induced subgraph."""
        stats: list[SubgraphStats] = []
        for nt in set(n.node_type for n in self._nodes.values()):
            sub_ids = {nid for nid, n in self._nodes.items() if n.node_type == nt}
            edge_count = sum(
                1 for e in self._edges
                if e.source_id in sub_ids and e.target_id in sub_ids
            )
            n_count = len(sub_ids)
            density = edge_count / (n_count * (n_count - 1)) if n_count > 1 else 0.0
            avg_deg = (2 * edge_count / n_count) if n_count > 0 else 0.0

            # Count components in subgraph
            visited: set[str] = set()
            comp_count = 0
            sub_adj: dict[str, set[str]] = defaultdict(set)
            for e in self._edges:
                if e.source_id in sub_ids and e.target_id in sub_ids:
                    sub_adj[e.source_id].add(e.target_id)
                    sub_adj[e.target_id].add(e.source_id)
            for nid in sub_ids:
                if nid in visited:
                    continue
                comp_count += 1
                q = deque([nid])
                while q:
                    c = q.popleft()
                    if c in visited:
                        continue
                    visited.add(c)
                    for nb in sub_adj.get(c, set()):
                        if nb not in visited:
                            q.append(nb)

            stats.append(SubgraphStats(
                name=nt.value,
                node_count=n_count,
                edge_count=edge_count,
                density=round(density, 6),
                avg_degree=round(avg_deg, 3),
                connected_components=comp_count,
            ))
        stats.sort(key=lambda x: x.node_count, reverse=True)
        return stats

    # -- Summary -------------------------------------------------------------

    def full_summary(self) -> dict[str, Any]:
        """Compute a complete statistical summary of the graph."""
        dd = self.degree_distribution()
        components = self.connected_components()
        return {
            "total_nodes": self.total_nodes(),
            "total_edges": self.total_edges(),
            "node_counts": self.node_counts_by_type(),
            "edge_counts": self.edge_counts_by_type(),
            "density": round(self.graph_density(), 6),
            "connected_components": len(components),
            "largest_component_size": len(components[0]) if components else 0,
            "degree_distribution": {
                "min": dd.min_degree,
                "max": dd.max_degree,
                "mean": dd.mean_degree,
                "median": dd.median_degree,
                "std": dd.std_degree,
            },
            "average_clustering": self.average_clustering(),
            "subgraphs": [
                {
                    "type": s.name,
                    "nodes": s.node_count,
                    "edges": s.edge_count,
                    "density": s.density,
                }
                for s in self.subgraph_stats_by_type()
            ],
        }
