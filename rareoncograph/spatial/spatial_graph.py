"""
SpatialGraph — build a spatial neighbourhood graph from spot coordinates.

Supports k-NN graph, Delaunay triangulation, and distance-weighted edges.
Integrates with the RareOncoGraph knowledge graph as a spatial context layer.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
from scipy.spatial import Delaunay
from scipy.spatial.distance import cdist

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class SpatialEdge:
    """An edge in the spatial neighbourhood graph."""
    source_idx: int
    target_idx: int
    distance: float
    weight: float = 1.0
    edge_type: str = "spatial_neighbour"


@dataclass
class SpatialGraphData:
    """Container for a spatial neighbourhood graph."""
    n_nodes: int = 0
    edges: list[SpatialEdge] = field(default_factory=list)
    adjacency: np.ndarray = field(default_factory=lambda: np.array([]))
    node_features: np.ndarray | None = None
    coords: np.ndarray = field(default_factory=lambda: np.array([]))
    method: str = ""


# ---------------------------------------------------------------------------
# SpatialGraph
# ---------------------------------------------------------------------------

class SpatialGraph:
    """Build spatial neighbourhood graphs from spot coordinates."""

    def __init__(
        self,
        *,
        k: int = 6,
        distance_threshold: float | None = None,
        weight_decay: float = 1.0,
    ) -> None:
        self._k = k
        self._dist_threshold = distance_threshold
        self._weight_decay = weight_decay

    # -- k-NN graph ----------------------------------------------------------

    def build_knn(
        self,
        coords: np.ndarray,
        k: int | None = None,
        features: np.ndarray | None = None,
    ) -> SpatialGraphData:
        """Build a k-nearest-neighbour spatial graph."""
        k = k or self._k
        n = coords.shape[0]
        dist_matrix = cdist(coords, coords, metric="euclidean")
        edges: list[SpatialEdge] = []
        adj = np.zeros((n, n), dtype=np.float32)

        for i in range(n):
            dists = dist_matrix[i]
            # Exclude self
            neighbours = np.argsort(dists)[1: k + 1]
            for j in neighbours:
                d = float(dists[j])
                w = np.exp(-self._weight_decay * d)
                edges.append(SpatialEdge(
                    source_idx=i, target_idx=int(j), distance=d, weight=w,
                ))
                adj[i, j] = w
                adj[j, i] = w  # undirected

        logger.info("Built k-NN graph: %d nodes, %d edges (k=%d)", n, len(edges), k)
        return SpatialGraphData(
            n_nodes=n, edges=edges, adjacency=adj,
            node_features=features, coords=coords, method=f"knn_k{k}",
        )

    # -- Delaunay triangulation ----------------------------------------------

    def build_delaunay(
        self,
        coords: np.ndarray,
        features: np.ndarray | None = None,
    ) -> SpatialGraphData:
        """Build a Delaunay triangulation graph."""
        n = coords.shape[0]
        tri = Delaunay(coords)
        edge_set: set[tuple[int, int]] = set()

        for simplex in tri.simplices:
            for i in range(len(simplex)):
                for j in range(i + 1, len(simplex)):
                    a, b = int(simplex[i]), int(simplex[j])
                    edge_set.add((min(a, b), max(a, b)))

        edges: list[SpatialEdge] = []
        adj = np.zeros((n, n), dtype=np.float32)
        for a, b in edge_set:
            d = float(np.linalg.norm(coords[a] - coords[b]))
            if self._dist_threshold and d > self._dist_threshold:
                continue
            w = np.exp(-self._weight_decay * d)
            edges.append(SpatialEdge(source_idx=a, target_idx=b, distance=d, weight=w))
            adj[a, b] = w
            adj[b, a] = w

        logger.info("Built Delaunay graph: %d nodes, %d edges", n, len(edges))
        return SpatialGraphData(
            n_nodes=n, edges=edges, adjacency=adj,
            node_features=features, coords=coords, method="delaunay",
        )

    # -- distance-threshold graph --------------------------------------------

    def build_radius(
        self,
        coords: np.ndarray,
        radius: float,
        features: np.ndarray | None = None,
    ) -> SpatialGraphData:
        """Build a graph by connecting all spots within *radius*."""
        n = coords.shape[0]
        dist_matrix = cdist(coords, coords, metric="euclidean")
        edges: list[SpatialEdge] = []
        adj = np.zeros((n, n), dtype=np.float32)

        for i in range(n):
            for j in range(i + 1, n):
                d = float(dist_matrix[i, j])
                if d <= radius:
                    w = np.exp(-self._weight_decay * d)
                    edges.append(SpatialEdge(source_idx=i, target_idx=j, distance=d, weight=w))
                    adj[i, j] = w
                    adj[j, i] = w

        logger.info("Built radius graph: %d nodes, %d edges (r=%.3f)", n, len(edges), radius)
        return SpatialGraphData(
            n_nodes=n, edges=edges, adjacency=adj,
            node_features=features, coords=coords, method=f"radius_{radius:.3f}",
        )

    # -- from AnnData --------------------------------------------------------

    def from_adata(
        self,
        adata: Any,
        method: str = "knn",
        **kwargs: Any,
    ) -> SpatialGraphData:
        """Build a spatial graph from an AnnData object."""
        coords = np.asarray(adata.obsm.get("spatial", np.zeros((adata.n_obs, 2))))
        # Use PCA features if available
        features = None
        if "X_pca" in adata.obsm:
            features = np.asarray(adata.obsm["X_pca"])

        if method == "knn":
            return self.build_knn(coords, features=features, **kwargs)
        if method == "delaunay":
            return self.build_delaunay(coords, features=features)
        if method == "radius":
            return self.build_radius(coords, features=features, **kwargs)
        raise ValueError(f"Unknown method: {method}")

    # -- PyG conversion ------------------------------------------------------

    def to_pyg(self, graph: SpatialGraphData) -> Any:
        """Convert to a PyTorch Geometric Data object."""
        import torch
        from torch_geometric.data import Data

        src = [e.source_idx for e in graph.edges]
        tgt = [e.target_idx for e in graph.edges]
        # Undirected: add reverse edges
        edge_index = torch.tensor([src + tgt, tgt + src], dtype=torch.long)
        edge_weight = torch.tensor(
            [e.weight for e in graph.edges] * 2, dtype=torch.float,
        )

        x = None
        if graph.node_features is not None:
            x = torch.tensor(graph.node_features, dtype=torch.float)

        pos = torch.tensor(graph.coords, dtype=torch.float)

        return Data(x=x, edge_index=edge_index, edge_attr=edge_weight, pos=pos)

    # -- NetworkX conversion -------------------------------------------------

    def to_networkx(self, graph: SpatialGraphData) -> Any:
        """Convert to a NetworkX graph."""
        import networkx as nx

        G = nx.Graph()
        for i in range(graph.n_nodes):
            attrs: dict[str, Any] = {"pos": tuple(graph.coords[i].tolist())}
            if graph.node_features is not None:
                attrs["features"] = graph.node_features[i].tolist()
            G.add_node(i, **attrs)
        for e in graph.edges:
            G.add_edge(e.source_idx, e.target_idx, weight=e.weight, distance=e.distance)
        return G

    # -- integration with knowledge graph ------------------------------------

    def create_knowledge_graph_edges(
        self,
        graph: SpatialGraphData,
        spot_to_node_id: dict[int, str],
    ) -> list[dict[str, Any]]:
        """Generate edge dicts suitable for adding to the RareOncoGraph knowledge graph."""
        kg_edges: list[dict[str, Any]] = []
        for e in graph.edges:
            src_id = spot_to_node_id.get(e.source_idx)
            tgt_id = spot_to_node_id.get(e.target_idx)
            if src_id and tgt_id:
                kg_edges.append({
                    "source_id": src_id,
                    "target_id": tgt_id,
                    "edge_type": "spatial_neighbour",
                    "properties": {
                        "distance": e.distance,
                        "weight": e.weight,
                        "method": graph.method,
                    },
                })
        return kg_edges
