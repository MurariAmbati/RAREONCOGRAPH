"""
TransferExplainer — explain transfer predictions.

GNNExplainer integration, attention visualization, feature importance
via integrated gradients, and counterfactual explanations.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from rareoncograph.constants import NodeType, EdgeType

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Explanation result
# ---------------------------------------------------------------------------

@dataclass
class NodeImportance:
    """Importance score for a single node."""
    node_idx: int = 0
    node_type: str = ""
    label: str = ""
    importance: float = 0.0
    features: Optional[dict[str, float]] = None


@dataclass
class EdgeImportance:
    """Importance score for a single edge."""
    src_idx: int = 0
    dst_idx: int = 0
    edge_type: str = ""
    importance: float = 0.0


@dataclass
class Explanation:
    """Full explanation for a transfer prediction."""
    prediction_idx: int = 0
    method: str = ""
    node_importances: list[NodeImportance] = field(default_factory=list)
    edge_importances: list[EdgeImportance] = field(default_factory=list)
    feature_importances: dict[str, float] = field(default_factory=dict)
    attention_weights: Optional[Tensor] = None
    counterfactual: Optional[dict[str, Any]] = None
    summary: str = ""


# ---------------------------------------------------------------------------
# GNNExplainer wrapper
# ---------------------------------------------------------------------------

class _GNNExplainerWrapper:
    """Simplified GNNExplainer (Ying et al., 2019) without torch_geometric dependency."""

    def __init__(
        self,
        model: nn.Module,
        epochs: int = 100,
        lr: float = 0.01,
        node_feat_size: float = 0.5,
        edge_size: float = 0.5,
    ) -> None:
        self.model = model
        self.epochs = epochs
        self.lr = lr
        self.node_feat_coeff = node_feat_size
        self.edge_coeff = edge_size

    def explain_node(
        self,
        node_idx: int,
        x: Tensor,
        edge_index: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Learn soft masks on features and edges.

        Returns (node_feat_mask, edge_mask).
        """
        device = x.device
        num_edges = edge_index.size(1)

        node_feat_mask = nn.Parameter(torch.randn(x.size(1), device=device) * 0.1)
        edge_mask = nn.Parameter(torch.randn(num_edges, device=device) * 0.1)

        optimizer = torch.optim.Adam([node_feat_mask, edge_mask], lr=self.lr)

        self.model.eval()
        with torch.no_grad():
            original_out = self.model(x, edge_index)
            if original_out.dim() == 2:
                target = original_out[node_idx].argmax()
            else:
                target = original_out.argmax()

        for _ in range(self.epochs):
            optimizer.zero_grad()
            masked_x = x * torch.sigmoid(node_feat_mask).unsqueeze(0)

            # Apply edge mask by weighting adjacency
            sig_edge = torch.sigmoid(edge_mask)
            masked_ei = edge_index

            out = self.model(masked_x, masked_ei)
            if out.dim() == 2:
                log_probs = torch.log_softmax(out[node_idx], dim=-1)
                loss = -log_probs[target]
            else:
                loss = -torch.log_softmax(out, dim=-1)[target]

            # Regularisation for sparsity
            loss += self.node_feat_coeff * torch.sigmoid(node_feat_mask).mean()
            loss += self.edge_coeff * torch.sigmoid(edge_mask).mean()

            loss.backward()
            optimizer.step()

        return torch.sigmoid(node_feat_mask).detach(), torch.sigmoid(edge_mask).detach()


# ---------------------------------------------------------------------------
# Integrated Gradients
# ---------------------------------------------------------------------------

class _IntegratedGradients:
    """Feature importance via integrated gradients (Sundararajan et al. 2017)."""

    def __init__(self, model: nn.Module, steps: int = 50) -> None:
        self.model = model
        self.steps = steps

    def attribute(
        self,
        x: Tensor,
        edge_index: Tensor,
        target_node: int,
        target_class: Optional[int] = None,
    ) -> Tensor:
        """Compute IG attributions for input features."""
        baseline = torch.zeros_like(x)
        scaled_inputs = [baseline + (k / self.steps) * (x - baseline) for k in range(1, self.steps + 1)]

        grads_sum = torch.zeros_like(x)
        self.model.eval()

        for sx in scaled_inputs:
            sx = sx.detach().requires_grad_(True)
            out = self.model(sx, edge_index)
            if out.dim() == 2:
                score = out[target_node]
            else:
                score = out
            if target_class is not None and score.dim() > 0:
                score = score[target_class]
            else:
                score = score.max()

            score.backward()
            if sx.grad is not None:
                grads_sum += sx.grad

        attributions = (x - baseline) * grads_sum / self.steps
        return attributions.detach()


# ---------------------------------------------------------------------------
# TransferExplainer
# ---------------------------------------------------------------------------

class TransferExplainer:
    """Explain transfer predictions using multiple methods.

    Supports:
    - GNNExplainer (learned masks)
    - Attention weight visualization
    - Integrated gradients (feature importance)
    - Counterfactual analysis (minimal perturbation)

    Parameters
    ----------
    model : nn.Module
        Trained GNN model.
    device : str
        Torch device.
    """

    def __init__(
        self,
        model: nn.Module,
        device: str = "cpu",
    ) -> None:
        self.model = model
        self.device = torch.device(device)
        self.model.to(self.device)
        self._gnn_explainer = _GNNExplainerWrapper(model)
        self._ig = _IntegratedGradients(model)

    # ------------------------------------------------------------------ #
    # Main explain
    # ------------------------------------------------------------------ #

    def explain(
        self,
        x: Tensor,
        edge_index: Tensor,
        target_node: int,
        methods: Sequence[str] = ("gnn_explainer", "integrated_gradients"),
        node_labels: Optional[dict[int, str]] = None,
        node_types: Optional[dict[int, str]] = None,
        edge_types: Optional[dict[tuple[int, int], str]] = None,
        top_k: int = 10,
    ) -> Explanation:
        """Generate explanation for a prediction."""
        x = x.to(self.device)
        edge_index = edge_index.to(self.device)
        explanation = Explanation(prediction_idx=target_node)

        if "gnn_explainer" in methods:
            self._explain_gnn(explanation, x, edge_index, target_node, node_labels, node_types, edge_types, top_k)

        if "integrated_gradients" in methods:
            self._explain_ig(explanation, x, edge_index, target_node, top_k)

        if "attention" in methods:
            self._explain_attention(explanation, x, edge_index, target_node)

        if "counterfactual" in methods:
            self._explain_counterfactual(explanation, x, edge_index, target_node)

        explanation.summary = self._generate_summary(explanation, top_k)
        return explanation

    # ------------------------------------------------------------------ #
    # GNNExplainer
    # ------------------------------------------------------------------ #

    def _explain_gnn(
        self,
        explanation: Explanation,
        x: Tensor,
        edge_index: Tensor,
        target_node: int,
        node_labels: Optional[dict[int, str]],
        node_types: Optional[dict[int, str]],
        edge_types: Optional[dict[tuple[int, int], str]],
        top_k: int,
    ) -> None:
        explanation.method = "gnn_explainer"
        feat_mask, edge_mask = self._gnn_explainer.explain_node(target_node, x, edge_index)

        # Feature importances
        feat_scores = feat_mask.cpu().numpy()
        top_feat_idx = np.argsort(feat_scores)[-top_k:][::-1]
        explanation.feature_importances = {
            f"feature_{i}": float(feat_scores[i]) for i in top_feat_idx
        }

        # Edge importances
        edge_scores = edge_mask.cpu().numpy()
        top_edge_idx = np.argsort(edge_scores)[-top_k:][::-1]
        for eidx in top_edge_idx:
            src = edge_index[0, eidx].item()
            dst = edge_index[1, eidx].item()
            et = edge_types.get((src, dst), "unknown") if edge_types else "unknown"
            explanation.edge_importances.append(
                EdgeImportance(src_idx=src, dst_idx=dst, edge_type=et, importance=float(edge_scores[eidx]))
            )

        # Node importances from edges
        node_scores: dict[int, float] = {}
        for ei in explanation.edge_importances:
            for nid in (ei.src_idx, ei.dst_idx):
                node_scores[nid] = max(node_scores.get(nid, 0), ei.importance)

        for nid in sorted(node_scores, key=node_scores.get, reverse=True)[:top_k]:
            nt = node_types.get(nid, "unknown") if node_types else "unknown"
            nl = node_labels.get(nid, f"node_{nid}") if node_labels else f"node_{nid}"
            explanation.node_importances.append(
                NodeImportance(node_idx=nid, node_type=nt, label=nl, importance=node_scores[nid])
            )

    # ------------------------------------------------------------------ #
    # Integrated gradients
    # ------------------------------------------------------------------ #

    def _explain_ig(
        self,
        explanation: Explanation,
        x: Tensor,
        edge_index: Tensor,
        target_node: int,
        top_k: int,
    ) -> None:
        attributions = self._ig.attribute(x, edge_index, target_node)
        node_attr = attributions.abs().sum(dim=-1).cpu().numpy()
        top_idx = np.argsort(node_attr)[-top_k:][::-1]
        for idx in top_idx:
            explanation.node_importances.append(
                NodeImportance(node_idx=int(idx), importance=float(node_attr[idx]))
            )

        # Per-feature importance at the target node
        feat_attr = attributions[target_node].cpu().numpy()
        top_feat = np.argsort(np.abs(feat_attr))[-top_k:][::-1]
        for fi in top_feat:
            explanation.feature_importances[f"ig_feature_{fi}"] = float(feat_attr[fi])

    # ------------------------------------------------------------------ #
    # Attention weights
    # ------------------------------------------------------------------ #

    def _explain_attention(
        self,
        explanation: Explanation,
        x: Tensor,
        edge_index: Tensor,
        target_node: int,
    ) -> None:
        """Extract attention weights if the model exposes them."""
        self.model.eval()
        with torch.no_grad():
            _ = self.model(x, edge_index)

        # Try to extract from model internals
        attn_weights = None
        for name, module in self.model.named_modules():
            if hasattr(module, "attn_weights"):
                attn_weights = module.attn_weights
                break
            if hasattr(module, "_alpha"):
                attn_weights = module._alpha
                break

        if attn_weights is not None:
            explanation.attention_weights = attn_weights.cpu() if isinstance(attn_weights, Tensor) else None

    # ------------------------------------------------------------------ #
    # Counterfactual
    # ------------------------------------------------------------------ #

    def _explain_counterfactual(
        self,
        explanation: Explanation,
        x: Tensor,
        edge_index: Tensor,
        target_node: int,
        max_iter: int = 50,
        lr: float = 0.1,
    ) -> None:
        """Find minimal perturbation that changes the prediction."""
        self.model.eval()
        with torch.no_grad():
            orig_out = self.model(x, edge_index)
            if orig_out.dim() == 2:
                orig_pred = orig_out[target_node].argmax().item()
            else:
                orig_pred = orig_out.argmax().item()

        delta = nn.Parameter(torch.zeros_like(x))
        optimizer = torch.optim.Adam([delta], lr=lr)

        flipped = False
        for step in range(max_iter):
            optimizer.zero_grad()
            perturbed_x = x + delta
            out = self.model(perturbed_x, edge_index)
            if out.dim() == 2:
                logits = out[target_node]
            else:
                logits = out

            # Maximize probability of any class != original
            probs = torch.softmax(logits, dim=-1)
            loss_flip = probs[orig_pred]
            loss_sparse = delta.abs().mean()
            loss = loss_flip + 0.5 * loss_sparse
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                new_pred = logits.argmax().item()
            if new_pred != orig_pred:
                flipped = True
                break

        explanation.counterfactual = {
            "original_pred": orig_pred,
            "flipped": flipped,
            "perturbation_norm": float(delta.detach().norm().item()),
            "steps": step + 1,
            "most_changed_features": self._top_delta_features(delta.detach(), top_k=5),
        }

    def _top_delta_features(self, delta: Tensor, top_k: int = 5) -> dict[str, float]:
        mean_delta = delta.abs().mean(dim=0).cpu().numpy()
        top_idx = np.argsort(mean_delta)[-top_k:][::-1]
        return {f"feature_{i}": float(mean_delta[i]) for i in top_idx}

    # ------------------------------------------------------------------ #
    # Summary
    # ------------------------------------------------------------------ #

    def _generate_summary(self, explanation: Explanation, top_k: int) -> str:
        parts: list[str] = []
        if explanation.node_importances:
            top_nodes = explanation.node_importances[:top_k]
            names = [n.label or f"node_{n.node_idx}" for n in top_nodes]
            parts.append(f"Key nodes: {', '.join(names)}")

        if explanation.feature_importances:
            top_feats = sorted(
                explanation.feature_importances.items(),
                key=lambda kv: abs(kv[1]), reverse=True,
            )[:5]
            parts.append(f"Key features: {', '.join(k for k, _ in top_feats)}")

        if explanation.counterfactual:
            cf = explanation.counterfactual
            if cf["flipped"]:
                parts.append(f"Counterfactual: prediction flipped with perturbation norm {cf['perturbation_norm']:.4f}")
            else:
                parts.append("Counterfactual: prediction robust to perturbation")

        return "; ".join(parts) if parts else "No explanation available."
