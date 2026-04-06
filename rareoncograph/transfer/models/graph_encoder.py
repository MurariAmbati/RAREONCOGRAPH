"""
GraphEncoder — base GNN encoder using PyTorch Geometric.

Configurable message-passing layers (GCN, GAT, GraphSAGE), skip connections,
layer normalisation, dropout.  Produces node embeddings from a homogeneous
or heterogeneous input graph.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn import GATConv, GCNConv, SAGEConv, global_mean_pool

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Layer factory
# ---------------------------------------------------------------------------

def _make_conv(
    kind: str, in_channels: int, out_channels: int, heads: int = 1, **kwargs
) -> nn.Module:
    if kind == "gcn":
        return GCNConv(in_channels, out_channels, **kwargs)
    if kind == "gat":
        return GATConv(in_channels, out_channels, heads=heads, concat=False, **kwargs)
    if kind == "sage":
        return SAGEConv(in_channels, out_channels, **kwargs)
    raise ValueError(f"Unknown conv kind: {kind}")


# ---------------------------------------------------------------------------
# Single-layer wrapper (conv + norm + act + dropout + skip)
# ---------------------------------------------------------------------------

class GNNLayer(nn.Module):
    """One message-passing layer with residual connection."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        conv_kind: str = "gcn",
        heads: int = 1,
        dropout: float = 0.1,
        use_skip: bool = True,
    ) -> None:
        super().__init__()
        self.conv = _make_conv(conv_kind, in_channels, out_channels, heads=heads)
        self.norm = nn.LayerNorm(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.use_skip = use_skip
        self.skip_proj: Optional[nn.Linear] = None
        if use_skip and in_channels != out_channels:
            self.skip_proj = nn.Linear(in_channels, out_channels)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        residual = x
        h = self.conv(x, edge_index)
        h = self.norm(h)
        h = F.gelu(h)
        h = self.dropout(h)

        if self.use_skip:
            if self.skip_proj is not None:
                residual = self.skip_proj(residual)
            h = h + residual

        return h


# ---------------------------------------------------------------------------
# Full encoder
# ---------------------------------------------------------------------------

class GraphEncoder(nn.Module):
    """Stacked GNN encoder producing node-level embeddings.

    Parameters
    ----------
    in_channels : int
        Input feature dimension.
    hidden_channels : int
        Hidden layer dimension.
    out_channels : int
        Output embedding dimension.
    num_layers : int
        Number of message-passing layers.
    conv_kind : str
        ``"gcn"`` | ``"gat"`` | ``"sage"``.
    heads : int
        Number of attention heads (GAT only).
    dropout : float
        Dropout probability.
    use_skip : bool
        Enable residual / skip connections.
    pool : str | None
        If set (``"mean"``), produce a graph-level embedding via pooling.
    """

    def __init__(
        self,
        in_channels: int = 128,
        hidden_channels: int = 256,
        out_channels: int = 128,
        num_layers: int = 3,
        conv_kind: str = "gcn",
        heads: int = 4,
        dropout: float = 0.1,
        use_skip: bool = True,
        pool: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(in_channels, hidden_channels)
        self.input_norm = nn.LayerNorm(hidden_channels)

        self.layers = nn.ModuleList()
        for i in range(num_layers):
            c_in = hidden_channels
            c_out = hidden_channels if i < num_layers - 1 else out_channels
            self.layers.append(
                GNNLayer(c_in, c_out, conv_kind=conv_kind, heads=heads,
                         dropout=dropout, use_skip=use_skip)
            )

        self.output_norm = nn.LayerNorm(out_channels)
        self.pool_type = pool
        self._out_channels = out_channels

    @property
    def embedding_dim(self) -> int:
        return self._out_channels

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        batch: Optional[Tensor] = None,
    ) -> Tensor:
        """Encode nodes and optionally pool to graph-level.

        Returns
        -------
        Tensor
            Node embeddings ``[N, out_channels]`` or graph embedding
            ``[B, out_channels]`` when pooling is enabled.
        """
        h = self.input_proj(x)
        h = self.input_norm(h)
        h = F.gelu(h)

        for layer in self.layers:
            h = layer(h, edge_index)

        h = self.output_norm(h)

        if self.pool_type == "mean" and batch is not None:
            h = global_mean_pool(h, batch)

        return h

    def encode_with_intermediates(
        self, x: Tensor, edge_index: Tensor
    ) -> list[Tensor]:
        """Return per-layer embeddings (for visualisation / explanation)."""
        intermediates: list[Tensor] = []
        h = self.input_proj(x)
        h = self.input_norm(h)
        h = F.gelu(h)
        intermediates.append(h)

        for layer in self.layers:
            h = layer(h, edge_index)
            intermediates.append(h)

        return intermediates

    def reset_parameters(self) -> None:
        self.input_proj.reset_parameters()
        self.input_norm.reset_parameters()
        for layer in self.layers:
            if hasattr(layer.conv, "reset_parameters"):
                layer.conv.reset_parameters()
            layer.norm.reset_parameters()
            if layer.skip_proj is not None:
                layer.skip_proj.reset_parameters()
        self.output_norm.reset_parameters()
