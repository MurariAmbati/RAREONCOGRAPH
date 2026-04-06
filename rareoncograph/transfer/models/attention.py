"""
MultiHeadCrossAttention — cross-attention between a rare-cancer embedding
and donor embeddings with positional encoding for graph structure.

Computes transfer relevance scores to weight how much each donor
contributes to the final prediction.
"""

from __future__ import annotations

import logging
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Positional encoding for graph structure
# ---------------------------------------------------------------------------

class GraphPositionalEncoding(nn.Module):
    """Learnable + sinusoidal positional encoding for graph nodes.

    Each node receives a position embedding derived from its degree,
    shortest-path distance to a reference node, and a learnable component.
    """

    def __init__(self, embed_dim: int, max_nodes: int = 4096) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.learnable = nn.Embedding(max_nodes, embed_dim)

        # Fixed sinusoidal table
        pe = torch.zeros(max_nodes, embed_dim)
        position = torch.arange(0, max_nodes, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, embed_dim, 2, dtype=torch.float) * (-math.log(10000.0) / embed_dim)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: embed_dim // 2])
        self.register_buffer("sinusoidal", pe)

    def forward(self, node_indices: Tensor) -> Tensor:
        """Return positional encoding for given node indices [N]."""
        idx = node_indices.clamp(max=self.sinusoidal.size(0) - 1)
        sin_pe = self.sinusoidal[idx]
        learn_pe = self.learnable(idx)
        return sin_pe + learn_pe


# ---------------------------------------------------------------------------
# Single attention head
# ---------------------------------------------------------------------------

class _AttentionHead(nn.Module):
    def __init__(self, d_model: int, d_head: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_head)
        self.k_proj = nn.Linear(d_model, d_head)
        self.v_proj = nn.Linear(d_model, d_head)
        self.scale = math.sqrt(d_head)

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        mask: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor]:
        q = self.q_proj(query)
        k = self.k_proj(key)
        v = self.v_proj(value)

        scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))
        attn_weights = F.softmax(scores, dim=-1)
        context = torch.matmul(attn_weights, v)
        return context, attn_weights


# ---------------------------------------------------------------------------
# Multi-head cross attention
# ---------------------------------------------------------------------------

class MultiHeadCrossAttention(nn.Module):
    """Cross-attention between a rare-cancer query and donor key/values.

    The query is the rare-cancer node embedding (or an aggregated case
    embedding), while keys and values come from donor disease embeddings.
    The attention weights serve as *transfer relevance scores*.

    Parameters
    ----------
    d_model : int
        Model dimension (embedding size).
    n_heads : int
        Number of parallel attention heads.
    dropout : float
        Dropout on attention weights.
    use_positional : bool
        Add graph-positional encoding to queries and keys.
    max_nodes : int
        Maximum number of nodes (for positional encoding table).
    """

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        dropout: float = 0.1,
        use_positional: bool = True,
        max_nodes: int = 4096,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.heads = nn.ModuleList(
            [_AttentionHead(d_model, self.d_head) for _ in range(n_heads)]
        )
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        self.use_positional = use_positional
        self.pos_enc: Optional[GraphPositionalEncoding] = None
        if use_positional:
            self.pos_enc = GraphPositionalEncoding(d_model, max_nodes)

        # Feed-forward block
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
        )
        self.ffn_norm = nn.LayerNorm(d_model)

    # ------------------------------------------------------------------ #
    # Forward
    # ------------------------------------------------------------------ #

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Optional[Tensor] = None,
        mask: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None,
        key_pos: Optional[Tensor] = None,
    ) -> dict[str, Tensor]:
        """Cross-attention forward.

        Parameters
        ----------
        query : Tensor [B, Lq, D] or [Lq, D]
            Rare-cancer embedding(s).
        key : Tensor [B, Lk, D] or [Lk, D]
            Donor embeddings.
        value : Tensor, optional
            Defaults to *key*.
        mask : Tensor, optional
            Attention mask [B, Lq, Lk] or [Lq, Lk].
        query_pos, key_pos : Tensor
            Node indices for positional encoding.

        Returns
        -------
        dict with ``output`` [B, Lq, D], ``attention_weights`` [B, H, Lq, Lk].
        """
        if value is None:
            value = key

        # Add batch dim if needed
        if query.dim() == 2:
            query = query.unsqueeze(0)
        if key.dim() == 2:
            key = key.unsqueeze(0)
        if value.dim() == 2:
            value = value.unsqueeze(0)

        # Positional encoding
        if self.pos_enc is not None:
            if query_pos is not None:
                query = query + self.pos_enc(query_pos).unsqueeze(0)
            if key_pos is not None:
                pe = self.pos_enc(key_pos).unsqueeze(0)
                key = key + pe
                value = value + pe

        # Multi-head attention
        head_outputs: list[Tensor] = []
        all_weights: list[Tensor] = []
        for head in self.heads:
            ctx, w = head(query, key, value, mask)
            head_outputs.append(ctx)
            all_weights.append(w)

        concat = torch.cat(head_outputs, dim=-1)  # [B, Lq, D]
        out = self.out_proj(concat)
        out = self.dropout(out)
        out = self.norm(out + query)

        # FFN
        ffn_out = self.ffn(out)
        out = self.ffn_norm(out + ffn_out)

        weights = torch.stack(all_weights, dim=1)  # [B, H, Lq, Lk]

        return {"output": out, "attention_weights": weights}

    # ------------------------------------------------------------------ #
    # Transfer relevance scores
    # ------------------------------------------------------------------ #

    def transfer_relevance(
        self,
        query: Tensor,
        donor_embeddings: Tensor,
        query_pos: Optional[Tensor] = None,
        donor_pos: Optional[Tensor] = None,
    ) -> Tensor:
        """Compute transfer relevance scores [B, Lk].

        Returns per-donor relevance by averaging attention weights across
        heads and query positions.
        """
        out = self.forward(
            query, donor_embeddings, query_pos=query_pos, key_pos=donor_pos,
        )
        weights = out["attention_weights"]  # [B, H, Lq, Lk]
        relevance = weights.mean(dim=(1, 2))  # [B, Lk]
        return relevance

    def top_k_donors(
        self,
        query: Tensor,
        donor_embeddings: Tensor,
        k: int = 5,
    ) -> tuple[Tensor, Tensor]:
        """Return indices and scores of top-k most relevant donors."""
        relevance = self.transfer_relevance(query, donor_embeddings)  # [B, Lk]
        scores, indices = relevance.topk(min(k, relevance.size(-1)), dim=-1)
        return indices, scores
