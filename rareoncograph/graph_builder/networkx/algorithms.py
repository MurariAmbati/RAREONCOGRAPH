"""
Graph algorithms on NetworkX: shortest paths, community detection (Louvain),
centrality measures, influence propagation, and disease similarity from
graph topology.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from typing import Any, Optional

import networkx as nx

from rareoncograph.constants import EdgeType, NodeType

logger = logging.getLogger(__name__)


class NetworkXAlgorithms:
    """
    Graph algorithms operating on the NetworkX representation of the
    RareOncoGraph knowledge graph. All methods accept a MultiDiGraph
    or operate on stored reference.
    """

    def __init__(self, graph: nx.MultiDiGraph) -> None:
        self._graph = graph
        self._undirected: nx.Graph | None = None

    @property
    def undirected(self) -> nx.Graph:
        """Cached simple undirected view for algorithms."""
        if self._undirected is None:
            self._undirected = nx.Graph(self._graph.to_undirected())
        return self._undirected

    def invalidate_cache(self) -> None:
        self._undirected = None

    # -- Shortest paths ------------------------------------------------------

    def shortest_path(self, source: str, target: str,
                      weight: str | None = None) -> list[str]:
        """Find the shortest path between two nodes."""
        try:
            return nx.shortest_path(self._graph, source, target, weight=weight)
        except nx.NetworkXNoPath:
            return []
        except nx.NodeNotFound:
            return []

    def shortest_path_length(self, source: str, target: str,
                             weight: str | None = None) -> float:
        try:
            return nx.shortest_path_length(self._graph, source, target, weight=weight)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return float("inf")

    def all_shortest_paths(self, source: str, target: str,
                           weight: str | None = None) -> list[list[str]]:
        try:
            return list(nx.all_shortest_paths(self._graph, source, target, weight=weight))
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return []

    def weighted_shortest_path(self, source: str, target: str) -> tuple[list[str], float]:
        """Dijkstra shortest path weighted by inverse edge weight."""
        def weight_fn(u: str, v: str, data: dict) -> float:
            w = data.get("weight", 1.0)
            return 1.0 / max(w, 0.001)  # Invert: higher weight = shorter distance

        try:
            path = nx.dijkstra_path(self._graph, source, target, weight=weight_fn)
            cost = nx.dijkstra_path_length(self._graph, source, target, weight=weight_fn)
            return path, cost
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return [], float("inf")

    # -- Community detection -------------------------------------------------

    def louvain_communities(self, resolution: float = 1.0,
                            seed: int | None = 42) -> list[set[str]]:
        """Detect communities using the Louvain algorithm on the undirected graph."""
        try:
            communities = nx.community.louvain_communities(
                self.undirected, resolution=resolution, seed=seed,
            )
            communities = sorted(communities, key=len, reverse=True)
            logger.info("Louvain found %d communities", len(communities))
            return communities
        except Exception as exc:
            logger.warning("Louvain community detection failed: %s", exc)
            return []

    def label_propagation_communities(self) -> list[set[str]]:
        """Detect communities using asynchronous label propagation."""
        try:
            communities = list(
                nx.community.asyn_lpa_communities(self.undirected, seed=42)
            )
            return sorted(communities, key=len, reverse=True)
        except Exception as exc:
            logger.warning("Label propagation failed: %s", exc)
            return []

    def modularity(self, communities: list[set[str]]) -> float:
        """Compute modularity of a partition."""
        try:
            return nx.community.modularity(self.undirected, communities)
        except Exception:
            return 0.0

    # -- Centrality measures -------------------------------------------------

    def degree_centrality(self) -> dict[str, float]:
        return nx.degree_centrality(self._graph)

    def betweenness_centrality(self, k: int | None = 200,
                               seed: int = 42) -> dict[str, float]:
        """Approximate betweenness centrality using k random samples."""
        sample = min(k, self._graph.number_of_nodes()) if k else None
        return nx.betweenness_centrality(self._graph, k=sample, seed=seed)

    def closeness_centrality(self) -> dict[str, float]:
        return nx.closeness_centrality(self._graph)

    def pagerank(self, alpha: float = 0.85, max_iter: int = 100) -> dict[str, float]:
        return nx.pagerank(self._graph, alpha=alpha, max_iter=max_iter)

    def eigenvector_centrality(self, max_iter: int = 300) -> dict[str, float]:
        try:
            return nx.eigenvector_centrality(self._graph, max_iter=max_iter)
        except nx.PowerIterationFailedConvergence:
            logger.warning("Eigenvector centrality did not converge")
            return {}

    def top_central_nodes(self, centrality_type: str = "degree",
                          top_k: int = 20,
                          node_type: NodeType | None = None) -> list[tuple[str, float]]:
        """Get top-k most central nodes, optionally filtered by type."""
        methods = {
            "degree": self.degree_centrality,
            "betweenness": self.betweenness_centrality,
            "closeness": self.closeness_centrality,
            "pagerank": self.pagerank,
        }
        calc = methods.get(centrality_type, self.degree_centrality)
        scores = calc()

        if node_type:
            scores = {
                nid: s for nid, s in scores.items()
                if self._graph.nodes.get(nid, {}).get("node_type") == node_type.value
            }

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    # -- Influence propagation -----------------------------------------------

    def influence_propagation(self, seed_nodes: list[str],
                              steps: int = 3,
                              decay: float = 0.5) -> dict[str, float]:
        """
        Simple influence propagation from seed nodes through the graph.
        At each step, influence is propagated to neighbors with decay.
        """
        influence: dict[str, float] = {nid: 1.0 for nid in seed_nodes}
        frontier = set(seed_nodes)

        for step in range(steps):
            next_frontier: set[str] = set()
            for nid in frontier:
                current = influence[nid]
                propagated = current * decay
                if propagated < 0.001:
                    continue
                for neighbor in self._graph.successors(nid):
                    edge_data = self._graph.get_edge_data(nid, neighbor)
                    if edge_data:
                        # Use max weight across multi-edges
                        max_weight = max(
                            d.get("weight", 1.0) for d in edge_data.values()
                        )
                        new_influence = propagated * max_weight
                        existing = influence.get(neighbor, 0.0)
                        if new_influence > existing:
                            influence[neighbor] = new_influence
                            next_frontier.add(neighbor)
            frontier = next_frontier

        return dict(sorted(influence.items(), key=lambda x: x[1], reverse=True))

    # -- Disease similarity from topology ------------------------------------

    def disease_similarity_jaccard(self, disease_a: str, disease_b: str) -> float:
        """
        Compute topological similarity between two disease nodes using
        Jaccard index over their 1-hop neighborhoods.
        """
        neighbors_a = set(self.undirected.neighbors(disease_a)) if disease_a in self.undirected else set()
        neighbors_b = set(self.undirected.neighbors(disease_b)) if disease_b in self.undirected else set()
        if not neighbors_a and not neighbors_b:
            return 0.0
        intersection = neighbors_a & neighbors_b
        union = neighbors_a | neighbors_b
        return len(intersection) / len(union)

    def disease_similarity_adamic_adar(self, disease_a: str, disease_b: str) -> float:
        """Adamic-Adar similarity between two nodes."""
        try:
            preds = nx.adamic_adar_index(self.undirected, [(disease_a, disease_b)])
            for _, _, score in preds:
                return score
        except Exception:
            pass
        return 0.0

    def all_disease_similarities(self, method: str = "jaccard",
                                 min_score: float = 0.01) -> list[tuple[str, str, float]]:
        """Compute pairwise similarity among all disease nodes."""
        disease_nodes = [
            nid for nid, data in self._graph.nodes(data=True)
            if data.get("node_type") == NodeType.DISEASE.value
        ]
        results: list[tuple[str, str, float]] = []
        for i in range(len(disease_nodes)):
            for j in range(i + 1, len(disease_nodes)):
                a, b = disease_nodes[i], disease_nodes[j]
                if method == "jaccard":
                    score = self.disease_similarity_jaccard(a, b)
                elif method == "adamic_adar":
                    score = self.disease_similarity_adamic_adar(a, b)
                else:
                    score = self.disease_similarity_jaccard(a, b)
                if score >= min_score:
                    results.append((a, b, round(score, 4)))
        results.sort(key=lambda x: x[2], reverse=True)
        return results

    def wu_palmer_similarity(self, node_a: str, node_b: str,
                             root: str | None = None) -> float:
        """
        Wu-Palmer similarity using shortest paths in the IS_A hierarchy.
        sim(a,b) = 2 * depth(LCA) / (depth(a) + depth(b))
        """
        hierarchy = nx.DiGraph()
        for u, v, data in self._graph.edges(data=True):
            if data.get("edge_type") in (EdgeType.IS_A.value, EdgeType.SUBTYPE_OF.value):
                hierarchy.add_edge(u, v)

        if node_a not in hierarchy or node_b not in hierarchy:
            return 0.0

        # Find root if not specified
        if root is None:
            roots = [n for n in hierarchy if hierarchy.in_degree(n) == 0]
            if not roots:
                return 0.0
            root = roots[0]

        hierarchy_rev = hierarchy.reverse()

        try:
            depth_a = nx.shortest_path_length(hierarchy_rev, root, node_a)
        except nx.NetworkXNoPath:
            return 0.0
        try:
            depth_b = nx.shortest_path_length(hierarchy_rev, root, node_b)
        except nx.NetworkXNoPath:
            return 0.0

        # LCA via ancestors
        ancestors_a = nx.ancestors(hierarchy, node_a) | {node_a}
        ancestors_b = nx.ancestors(hierarchy, node_b) | {node_b}
        common = ancestors_a & ancestors_b
        if not common:
            return 0.0

        lca_depth = max(
            nx.shortest_path_length(hierarchy_rev, root, anc)
            for anc in common
            if nx.has_path(hierarchy_rev, root, anc)
        )

        denom = depth_a + depth_b
        return (2.0 * lca_depth) / denom if denom > 0 else 0.0

    # -- Utility -------------------------------------------------------------

    def connected_components(self) -> list[set[str]]:
        return sorted(nx.connected_components(self.undirected), key=len, reverse=True)

    def is_connected(self) -> bool:
        return nx.is_connected(self.undirected)

    def diameter(self) -> int:
        """Graph diameter (of the largest connected component)."""
        if not self.undirected:
            return 0
        largest_cc = max(nx.connected_components(self.undirected), key=len)
        subg = self.undirected.subgraph(largest_cc)
        return nx.diameter(subg)
