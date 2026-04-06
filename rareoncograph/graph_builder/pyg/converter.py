"""
Convert the RareOncoGraph internal representation into PyTorch Geometric
HeteroData objects for use in heterogeneous GNN training and inference.
"""

from __future__ import annotations

import hashlib
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Optional

import torch

from rareoncograph.constants import EdgeType, NodeType
from rareoncograph.types import GraphEdge, GraphNode

logger = logging.getLogger(__name__)


@dataclass
class ConversionConfig:
    """Configuration for graph → HeteroData conversion."""
    embedding_dim: int = 128
    default_feature_dim: int = 64
    include_edge_weights: bool = True
    include_edge_features: bool = False
    normalize_features: bool = True
    node_types: set[NodeType] | None = None
    edge_types: set[EdgeType] | None = None
    device: str = "cpu"


@dataclass
class NodeMapping:
    """Maintains the mapping between string node IDs and integer indices."""
    node_type: NodeType
    id_to_idx: dict[str, int] = field(default_factory=dict)
    idx_to_id: list[str] = field(default_factory=list)

    def add(self, node_id: str) -> int:
        if node_id in self.id_to_idx:
            return self.id_to_idx[node_id]
        idx = len(self.idx_to_id)
        self.id_to_idx[node_id] = idx
        self.idx_to_id.append(node_id)
        return idx

    def __len__(self) -> int:
        return len(self.idx_to_id)


class PyGConverter:
    """
    Converts the internal graph representation (nodes, edges) into a
    PyTorch Geometric HeteroData object for heterogeneous GNN workflows.
    """

    def __init__(self, config: ConversionConfig | None = None) -> None:
        self._config = config or ConversionConfig()
        self._node_mappings: dict[NodeType, NodeMapping] = {}
        self._node_features: dict[NodeType, list[torch.Tensor]] = defaultdict(list)
        self._edge_indices: dict[tuple[str, str, str], list[list[int]]] = {}
        self._edge_weights: dict[tuple[str, str, str], list[float]] = {}
        self._edge_attrs: dict[tuple[str, str, str], list[torch.Tensor]] = {}

    @property
    def node_mappings(self) -> dict[NodeType, NodeMapping]:
        return self._node_mappings

    # -- Node processing -------------------------------------------------

    def _get_mapping(self, node_type: NodeType) -> NodeMapping:
        if node_type not in self._node_mappings:
            self._node_mappings[node_type] = NodeMapping(node_type=node_type)
        return self._node_mappings[node_type]

    def _node_to_feature(self, node: GraphNode) -> torch.Tensor:
        """Convert a GraphNode to a feature tensor."""
        # Use pre-computed embedding if available
        if node.embedding and len(node.embedding) > 0:
            vec = node.embedding
            if len(vec) < self._config.embedding_dim:
                vec = vec + [0.0] * (self._config.embedding_dim - len(vec))
            elif len(vec) > self._config.embedding_dim:
                vec = vec[: self._config.embedding_dim]
            return torch.tensor(vec, dtype=torch.float)

        # Generate deterministic feature from node properties
        return self._properties_to_feature(node.node_id, node.properties)

    def _properties_to_feature(self, node_id: str,
                               properties: dict[str, Any]) -> torch.Tensor:
        """Generate a deterministic feature vector from properties."""
        dim = self._config.default_feature_dim
        h = hashlib.sha256(node_id.encode()).digest()
        seed = int.from_bytes(h[:4], "big")
        gen = torch.Generator().manual_seed(seed)
        features = torch.randn(dim, generator=gen)

        # Encode known numeric properties as signals
        prop_slots = [
            "evidence_count", "frequency", "score", "weight",
            "sample_count", "citation_count", "year",
        ]
        for i, prop in enumerate(prop_slots):
            if prop in properties and i < dim:
                val = properties[prop]
                if isinstance(val, (int, float)):
                    features[i] = float(val)

        return features

    def add_node(self, node: GraphNode) -> int:
        """Register a node and return its integer index."""
        if self._config.node_types and node.node_type not in self._config.node_types:
            return -1

        mapping = self._get_mapping(node.node_type)
        idx = mapping.add(node.node_id)
        feature = self._node_to_feature(node)
        self._node_features[node.node_type].append(feature)
        return idx

    # -- Edge processing -------------------------------------------------

    def _edge_type_key(self, source_type: NodeType, edge_type: EdgeType,
                       target_type: NodeType) -> tuple[str, str, str]:
        return (source_type.value, edge_type.value, target_type.value)

    def add_edge(self, edge: GraphEdge,
                 source_type: NodeType, target_type: NodeType) -> None:
        """Register an edge. Source and target nodes must already be added."""
        if self._config.edge_types and edge.edge_type not in self._config.edge_types:
            return

        src_mapping = self._node_mappings.get(source_type)
        tgt_mapping = self._node_mappings.get(target_type)
        if not src_mapping or not tgt_mapping:
            return
        if edge.source_id not in src_mapping.id_to_idx:
            return
        if edge.target_id not in tgt_mapping.id_to_idx:
            return

        src_idx = src_mapping.id_to_idx[edge.source_id]
        tgt_idx = tgt_mapping.id_to_idx[edge.target_id]
        key = self._edge_type_key(source_type, edge.edge_type, target_type)

        if key not in self._edge_indices:
            self._edge_indices[key] = [[], []]
            self._edge_weights[key] = []

        self._edge_indices[key][0].append(src_idx)
        self._edge_indices[key][1].append(tgt_idx)
        self._edge_weights[key].append(edge.weight)

    # -- Build HeteroData ------------------------------------------------

    def build(self) -> Any:
        """Build and return a PyG HeteroData object."""
        try:
            from torch_geometric.data import HeteroData
        except ImportError:
            raise ImportError(
                "torch_geometric is required. Install with: "
                "pip install torch_geometric"
            )

        data = HeteroData()
        device = torch.device(self._config.device)

        # Assign node features
        for node_type, feat_list in self._node_features.items():
            if not feat_list:
                continue
            x = torch.stack(feat_list).to(device)
            if self._config.normalize_features and x.shape[0] > 1:
                mean = x.mean(dim=0, keepdim=True)
                std = x.std(dim=0, keepdim=True).clamp(min=1e-8)
                x = (x - mean) / std
            data[node_type.value].x = x
            data[node_type.value].num_nodes = x.shape[0]
            logger.debug("Node type %s: %d nodes, feature dim %d",
                         node_type.value, x.shape[0], x.shape[1])

        # Assign edge indices and weights
        for key, indices in self._edge_indices.items():
            src_type, rel_type, tgt_type = key
            edge_index = torch.tensor(indices, dtype=torch.long).to(device)
            data[src_type, rel_type, tgt_type].edge_index = edge_index

            if self._config.include_edge_weights and key in self._edge_weights:
                weights = torch.tensor(
                    self._edge_weights[key], dtype=torch.float,
                ).to(device)
                data[src_type, rel_type, tgt_type].edge_weight = weights

            logger.debug("Edge type (%s, %s, %s): %d edges",
                         src_type, rel_type, tgt_type, edge_index.shape[1])

        return data

    # -- Convert from internal graph directly ----------------------------

    def convert_from_nodes_edges(
        self,
        nodes: dict[str, GraphNode],
        edges: dict[str, GraphEdge],
        node_type_lookup: dict[str, NodeType] | None = None,
    ) -> Any:
        """
        Convenience method: convert internal node/edge dicts directly
        to HeteroData.
        """
        # First pass: add all nodes
        for node in nodes.values():
            self.add_node(node)

        # Second pass: add all edges (infer types from node registry)
        for edge in edges.values():
            source_node = nodes.get(edge.source_id)
            target_node = nodes.get(edge.target_id)
            if not source_node or not target_node:
                continue
            self.add_edge(edge, source_node.node_type, target_node.node_type)

        return self.build()

    # -- Reverse mapping -------------------------------------------------

    def idx_to_node_id(self, node_type: NodeType, idx: int) -> str | None:
        mapping = self._node_mappings.get(node_type)
        if mapping and 0 <= idx < len(mapping.idx_to_id):
            return mapping.idx_to_id[idx]
        return None

    def node_id_to_idx(self, node_type: NodeType, node_id: str) -> int | None:
        mapping = self._node_mappings.get(node_type)
        if mapping:
            return mapping.id_to_idx.get(node_id)
        return None

    def summary(self) -> dict[str, Any]:
        node_counts = {
            nt.value: len(m) for nt, m in self._node_mappings.items()
        }
        edge_counts = {
            f"({s},{r},{t})": len(idx[0])
            for (s, r, t), idx in self._edge_indices.items()
        }
        return {
            "node_types": len(self._node_mappings),
            "edge_types": len(self._edge_indices),
            "node_counts": node_counts,
            "edge_counts": edge_counts,
        }
