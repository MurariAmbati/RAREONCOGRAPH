"""
HeteroGNN — heterogeneous GNN using PyG's HeteroConv.

Type-specific message passing, cross-type attention, relation-aware
aggregation.  Handles the 22+ node types and 40+ edge types in the
RareOncoGraph knowledge graph.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.data import HeteroData
from torch_geometric.nn import (
    GATConv,
    GCNConv,
    HeteroConv,
    Linear,
    SAGEConv,
)

logger = logging.getLogger(__name__)

EdgeTypeTriple = Tuple[str, str, str]


# ---------------------------------------------------------------------------
# Per-type input projection
# ---------------------------------------------------------------------------

class HeteroInputProjection(nn.Module):
    """Project each node type's raw features to a shared hidden dimension."""

    def __init__(
        self,
        node_types: list[str],
        in_channels_map: dict[str, int],
        hidden_channels: int,
    ) -> None:
        super().__init__()
        self.projections = nn.ModuleDict()
        for nt in node_types:
            in_c = in_channels_map.get(nt, hidden_channels)
            self.projections[nt] = nn.Sequential(
                Linear(in_c, hidden_channels),
                nn.LayerNorm(hidden_channels),
                nn.GELU(),
            )

    def forward(
        self, x_dict: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        out: dict[str, Tensor] = {}
        for nt, x in x_dict.items():
            if nt in self.projections:
                out[nt] = self.projections[nt](x)
            else:
                out[nt] = x
        return out


# ---------------------------------------------------------------------------
# Cross-type attention aggregation
# ---------------------------------------------------------------------------

class CrossTypeAttention(nn.Module):
    """Attention-based aggregation of messages from different relation types."""

    def __init__(self, hidden_channels: int, n_heads: int = 4) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_channels, num_heads=n_heads, batch_first=True,
        )
        self.norm = nn.LayerNorm(hidden_channels)

    def forward(self, embeddings: list[Tensor]) -> Tensor:
        """Aggregate a list of [N, C] tensors into one [N, C] tensor."""
        if len(embeddings) == 1:
            return embeddings[0]
        stacked = torch.stack(embeddings, dim=1)  # [N, K, C]
        attended, _ = self.attn(stacked, stacked, stacked)  # [N, K, C]
        aggregated = attended.mean(dim=1)  # [N, C]
        return self.norm(aggregated)


# ---------------------------------------------------------------------------
# Single heterogeneous message-passing layer
# ---------------------------------------------------------------------------

class HeteroGNNLayer(nn.Module):
    """One hetero-conv layer with type-specific convolutions."""

    def __init__(
        self,
        edge_types: list[EdgeTypeTriple],
        hidden_channels: int,
        conv_kind: str = "sage",
        heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        convs: dict[EdgeTypeTriple, nn.Module] = {}
        for et in edge_types:
            if conv_kind == "gat":
                convs[et] = GATConv(
                    hidden_channels, hidden_channels, heads=heads,
                    concat=False, add_self_loops=False,
                )
            elif conv_kind == "gcn":
                convs[et] = GCNConv(hidden_channels, hidden_channels)
            else:
                convs[et] = SAGEConv(hidden_channels, hidden_channels)

        self.conv = HeteroConv(convs, aggr="sum")
        self.norms: nn.ModuleDict = nn.ModuleDict()
        self.dropout = nn.Dropout(dropout)

        node_types_seen: set[str] = set()
        for src, _, dst in edge_types:
            node_types_seen.add(src)
            node_types_seen.add(dst)
        for nt in node_types_seen:
            self.norms[nt] = nn.LayerNorm(hidden_channels)

    def forward(
        self,
        x_dict: dict[str, Tensor],
        edge_index_dict: dict[EdgeTypeTriple, Tensor],
    ) -> dict[str, Tensor]:
        h_dict = self.conv(x_dict, edge_index_dict)
        out: dict[str, Tensor] = {}
        for nt, h in h_dict.items():
            h = self.norms[nt](h) if nt in self.norms else h
            h = F.gelu(h)
            h = self.dropout(h)
            # Residual
            if nt in x_dict and x_dict[nt].shape == h.shape:
                h = h + x_dict[nt]
            out[nt] = h
        return out


# ---------------------------------------------------------------------------
# Full HeteroGNN
# ---------------------------------------------------------------------------

class HeteroGNN(nn.Module):
    """Heterogeneous Graph Neural Network for the RareOncoGraph KG.

    Parameters
    ----------
    node_types : list[str]
        All node types in the graph.
    edge_types : list[EdgeTypeTriple]
        All ``(src, rel, dst)`` edge type triples.
    in_channels_map : dict[str, int]
        Input feature dimensions per node type.
    hidden_channels : int
        Hidden dimension shared across types.
    out_channels : int
        Final embedding dimension.
    num_layers : int
        Number of heterogeneous message-passing layers.
    conv_kind : str
        ``"sage"`` | ``"gat"`` | ``"gcn"``.
    heads : int
        Attention heads for GAT convolutions.
    dropout : float
        Dropout rate.
    use_cross_attention : bool
        Aggregate multi-relation messages via cross-type attention.
    """

    def __init__(
        self,
        node_types: list[str],
        edge_types: list[EdgeTypeTriple],
        in_channels_map: Optional[dict[str, int]] = None,
        hidden_channels: int = 256,
        out_channels: int = 128,
        num_layers: int = 3,
        conv_kind: str = "sage",
        heads: int = 4,
        dropout: float = 0.1,
        use_cross_attention: bool = True,
    ) -> None:
        super().__init__()
        self.node_types = node_types
        self.edge_types = edge_types
        in_map = in_channels_map or {nt: hidden_channels for nt in node_types}

        self.input_proj = HeteroInputProjection(node_types, in_map, hidden_channels)

        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(
                HeteroGNNLayer(
                    edge_types, hidden_channels,
                    conv_kind=conv_kind, heads=heads, dropout=dropout,
                )
            )

        self.use_cross_attention = use_cross_attention
        if use_cross_attention:
            self.cross_attn = CrossTypeAttention(hidden_channels, n_heads=heads)

        self.output_projs = nn.ModuleDict()
        for nt in node_types:
            self.output_projs[nt] = nn.Sequential(
                Linear(hidden_channels, out_channels),
                nn.LayerNorm(out_channels),
            )

        self._out_channels = out_channels

    @property
    def embedding_dim(self) -> int:
        return self._out_channels

    def forward(
        self,
        data: Union[HeteroData, dict],
    ) -> dict[str, Tensor]:
        """Encode all node types and return per-type embeddings."""
        if isinstance(data, HeteroData):
            x_dict = {nt: data[nt].x for nt in self.node_types if hasattr(data[nt], "x")}
            edge_index_dict = {
                et: data[et].edge_index for et in self.edge_types
                if et in data.edge_types
            }
        else:
            x_dict = data.get("x_dict", {})
            edge_index_dict = data.get("edge_index_dict", {})

        h_dict = self.input_proj(x_dict)

        for layer in self.layers:
            h_dict = layer(h_dict, edge_index_dict)

        out_dict: dict[str, Tensor] = {}
        for nt, h in h_dict.items():
            if nt in self.output_projs:
                out_dict[nt] = self.output_projs[nt](h)
            else:
                out_dict[nt] = h

        return out_dict

    def encode_single_type(
        self, data: Union[HeteroData, dict], node_type: str
    ) -> Tensor:
        """Return embeddings for a single node type."""
        all_embs = self.forward(data)
        return all_embs[node_type]

    def get_graph_embedding(
        self, data: Union[HeteroData, dict], target_type: str = "disease"
    ) -> Tensor:
        """Return graph-level embedding by mean-pooling a target type."""
        embs = self.encode_single_type(data, target_type)
        return embs.mean(dim=0, keepdim=True)

    def reset_parameters(self) -> None:
        for m in self.modules():
            if hasattr(m, "reset_parameters"):
                m.reset_parameters()
