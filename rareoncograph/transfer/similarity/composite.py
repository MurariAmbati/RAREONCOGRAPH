"""
CompositeSimilarity — weighted multi-view similarity combining molecular,
clinical, pathway, and evidence views with learnable attention weights.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rareoncograph.types import CaseInput, DonorCandidate

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class CompositeConfig:
    """Parameters for composite similarity."""
    view_names: list[str] = field(default_factory=lambda: [
        "molecular", "clinical", "pathway", "evidence",
    ])
    static_weights: dict[str, float] = field(default_factory=lambda: {
        "molecular": 0.30, "clinical": 0.20, "pathway": 0.25, "evidence": 0.25,
    })
    learnable: bool = False
    attention_dim: int = 64
    temperature: float = 1.0


# ---------------------------------------------------------------------------
# Attention weight module
# ---------------------------------------------------------------------------

class ViewAttention(nn.Module):
    """Learnable attention weights over similarity views.

    Given a query embedding (the rare-cancer case) and per-view similarity
    scores, outputs normalised attention weights that replace the static
    weight vector.
    """

    def __init__(self, n_views: int, query_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.n_views = n_views
        self.query_proj = nn.Linear(query_dim, hidden_dim)
        self.view_proj = nn.Linear(n_views, hidden_dim)
        self.attn_out = nn.Linear(hidden_dim, n_views)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.temperature = 1.0

    def forward(
        self,
        query: torch.Tensor,
        view_scores: torch.Tensor,
    ) -> torch.Tensor:
        """Return attention weights [batch, n_views]."""
        q = self.query_proj(query)                   # [B, H]
        v = self.view_proj(view_scores)              # [B, H]
        combined = self.layer_norm(F.gelu(q + v))    # [B, H]
        logits = self.attn_out(combined)             # [B, n_views]
        weights = F.softmax(logits / self.temperature, dim=-1)
        return weights


# ---------------------------------------------------------------------------
# Composite similarity
# ---------------------------------------------------------------------------

class CompositeSimilarity:
    """Weighted multi-view similarity.

    In static mode, the composite score is a simple weighted sum of
    per-view similarities.  In learnable mode, a small attention module
    predicts view weights conditioned on the query embedding.
    """

    def __init__(
        self,
        config: Optional[CompositeConfig] = None,
        molecular_sim: Any = None,
        clinical_sim: Any = None,
        pathway_sim: Any = None,
        evidence_scorer: Any = None,
    ) -> None:
        self.cfg = config or CompositeConfig()
        self._mol = molecular_sim
        self._clin = clinical_sim
        self._pw = pathway_sim
        self._ev = evidence_scorer

        self._attention: Optional[ViewAttention] = None
        if self.cfg.learnable:
            self._attention = ViewAttention(
                n_views=len(self.cfg.view_names),
                query_dim=self.cfg.attention_dim,
                hidden_dim=self.cfg.attention_dim,
            )

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def compute(
        self,
        case: CaseInput,
        donor: DonorCandidate,
        query_embedding: Optional[torch.Tensor] = None,
    ) -> float:
        """Return composite similarity in [0, 1]."""
        view_scores = self._collect_view_scores(case, donor)
        weights = self._get_weights(view_scores, query_embedding)

        s = np.array([view_scores.get(v, 0.0) for v in self.cfg.view_names], dtype=np.float64)
        w = np.array([weights.get(v, 0.0) for v in self.cfg.view_names], dtype=np.float64)

        composite = float(np.dot(w, s))
        return float(np.clip(composite, 0.0, 1.0))

    def compute_batch(
        self,
        case: CaseInput,
        donors: Sequence[DonorCandidate],
        query_embedding: Optional[torch.Tensor] = None,
    ) -> np.ndarray:
        """Return composite scores for a batch of donors."""
        return np.array([self.compute(case, d, query_embedding) for d in donors])

    def compute_matrix(
        self,
        cases: Sequence[CaseInput],
        donors: Sequence[DonorCandidate],
    ) -> np.ndarray:
        """Return a |cases| × |donors| composite similarity matrix."""
        n, m = len(cases), len(donors)
        mat = np.zeros((n, m), dtype=np.float64)
        for i, case in enumerate(cases):
            for j, donor in enumerate(donors):
                mat[i, j] = self.compute(case, donor)
        return mat

    # ------------------------------------------------------------------ #
    # Training support
    # ------------------------------------------------------------------ #

    def parameters(self):
        """Yield learnable parameters (for the optimizer)."""
        if self._attention is not None:
            yield from self._attention.parameters()

    def train(self) -> None:
        if self._attention is not None:
            self._attention.train()

    def eval(self) -> None:
        if self._attention is not None:
            self._attention.eval()

    def forward_attention(
        self,
        view_score_tensor: torch.Tensor,
        query_embedding: torch.Tensor,
    ) -> torch.Tensor:
        """Differentiable forward pass for training."""
        if self._attention is None:
            raise RuntimeError("Attention module not configured (learnable=False)")
        weights = self._attention(query_embedding, view_score_tensor)
        composite = (weights * view_score_tensor).sum(dim=-1)
        return composite

    # ------------------------------------------------------------------ #
    # View score collection
    # ------------------------------------------------------------------ #

    def _collect_view_scores(
        self, case: CaseInput, donor: DonorCandidate
    ) -> dict[str, float]:
        scores: dict[str, float] = {}

        # Use pre-computed donor similarity scores if available
        for v in self.cfg.view_names:
            if v in donor.similarity_scores:
                scores[v] = donor.similarity_scores[v]

        # Fall back to compute from sub-modules
        if "molecular" not in scores and self._mol is not None:
            scores["molecular"] = float(self._mol.compute_from_gene_sets(
                {v.gene for v in case.mutations},
                set(donor.shared_biomarkers),
            ))

        if "clinical" not in scores and self._clin is not None:
            scores.setdefault("clinical", 0.0)

        if "pathway" not in scores and self._pw is not None:
            genes_a = {v.gene for v in case.mutations}
            genes_b = set(donor.shared_biomarkers)
            scores["pathway"] = float(self._pw.compute(genes_a, genes_b))

        if "evidence" not in scores:
            scores["evidence"] = donor.confidence

        # Ensure all views have a value
        for v in self.cfg.view_names:
            scores.setdefault(v, 0.0)

        return scores

    # ------------------------------------------------------------------ #
    # Weight computation
    # ------------------------------------------------------------------ #

    def _get_weights(
        self,
        view_scores: dict[str, float],
        query_embedding: Optional[torch.Tensor],
    ) -> dict[str, float]:
        if self._attention is not None and query_embedding is not None:
            return self._attention_weights(view_scores, query_embedding)
        return dict(self.cfg.static_weights)

    def _attention_weights(
        self,
        view_scores: dict[str, float],
        query_embedding: torch.Tensor,
    ) -> dict[str, float]:
        assert self._attention is not None
        scores_t = torch.tensor(
            [view_scores.get(v, 0.0) for v in self.cfg.view_names],
            dtype=torch.float32,
        ).unsqueeze(0)

        q = query_embedding.unsqueeze(0) if query_embedding.dim() == 1 else query_embedding

        # Ensure query dim matches
        if q.size(-1) != self._attention.query_proj.in_features:
            pad_or_trunc = self._attention.query_proj.in_features
            if q.size(-1) < pad_or_trunc:
                q = F.pad(q, (0, pad_or_trunc - q.size(-1)))
            else:
                q = q[..., :pad_or_trunc]

        with torch.no_grad():
            w = self._attention(q, scores_t).squeeze(0)

        return {v: float(w[i]) for i, v in enumerate(self.cfg.view_names)}

    # ------------------------------------------------------------------ #
    # Diagnostics
    # ------------------------------------------------------------------ #

    def explain_weights(
        self,
        case: CaseInput,
        donor: DonorCandidate,
        query_embedding: Optional[torch.Tensor] = None,
    ) -> dict[str, Any]:
        """Return a diagnostic dict showing per-view scores and weights."""
        scores = self._collect_view_scores(case, donor)
        weights = self._get_weights(scores, query_embedding)
        contributions = {
            v: scores.get(v, 0.0) * weights.get(v, 0.0) for v in self.cfg.view_names
        }
        return {
            "view_scores": scores,
            "weights": weights,
            "contributions": contributions,
            "composite": sum(contributions.values()),
        }
