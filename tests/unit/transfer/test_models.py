"""
Tests for rareoncograph.transfer.models — HeteroGNN, prototype network, uncertainty.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import torch

from rareoncograph.transfer.models.hetero_gnn import (
    CrossTypeAttention,
    HeteroGNNLayer,
    HeteroInputProjection,
)


# ═══════════════════════════════════════════════════════════════════════════
# HeteroInputProjection
# ═══════════════════════════════════════════════════════════════════════════

class TestHeteroInputProjection:
    def test_forward(self):
        node_types = ["disease", "gene"]
        in_channels = {"disease": 64, "gene": 32}
        proj = HeteroInputProjection(node_types, in_channels, hidden_channels=128)

        x_dict = {
            "disease": torch.randn(5, 64),
            "gene": torch.randn(10, 32),
        }
        out = proj(x_dict)
        assert out["disease"].shape == (5, 128)
        assert out["gene"].shape == (10, 128)

    def test_missing_type_passthrough(self):
        proj = HeteroInputProjection(["disease"], {"disease": 64}, 128)
        x_dict = {
            "disease": torch.randn(5, 64),
            "gene": torch.randn(3, 128),  # not in projection
        }
        out = proj(x_dict)
        assert out["gene"].shape == (3, 128)


# ═══════════════════════════════════════════════════════════════════════════
# CrossTypeAttention
# ═══════════════════════════════════════════════════════════════════════════

class TestCrossTypeAttention:
    def test_single_embedding(self):
        attn = CrossTypeAttention(hidden_channels=64, n_heads=4)
        x = torch.randn(5, 64)
        out = attn([x])
        assert out.shape == (5, 64)

    def test_multiple_embeddings(self):
        attn = CrossTypeAttention(hidden_channels=64, n_heads=4)
        embeddings = [torch.randn(5, 64) for _ in range(3)]
        out = attn(embeddings)
        assert out.shape == (5, 64)


# ═══════════════════════════════════════════════════════════════════════════
# HeteroGNNLayer (mocked conv)
# ═══════════════════════════════════════════════════════════════════════════

class TestHeteroGNNLayer:
    def test_construction(self):
        edge_types = [("gene", "has_variant", "variant")]
        layer = HeteroGNNLayer(edge_types, hidden_channels=64)
        assert layer is not None

    def test_forward(self):
        edge_types = [("gene", "has_variant", "variant")]
        layer = HeteroGNNLayer(edge_types, hidden_channels=64)

        x_dict = {
            "gene": torch.randn(10, 64),
            "variant": torch.randn(5, 64),
        }
        edge_index_dict = {
            ("gene", "has_variant", "variant"): torch.tensor([[0, 1, 2], [0, 1, 2]]),
        }
        out = layer(x_dict, edge_index_dict)
        assert "gene" in out or "variant" in out


# ═══════════════════════════════════════════════════════════════════════════
# Prototype Network
# ═══════════════════════════════════════════════════════════════════════════

class TestPrototypeNetwork:
    def test_compute_prototypes(self):
        from rareoncograph.transfer.models.prototype_network import PrototypeNetwork

        model = PrototypeNetwork(embedding_dim=64, n_classes=3)
        support_embeds = torch.randn(9, 64)
        support_labels = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2])

        prototypes = model.compute_prototypes(support_embeds, support_labels)
        assert prototypes.shape == (3, 64)

    def test_classify_query(self):
        from rareoncograph.transfer.models.prototype_network import PrototypeNetwork

        model = PrototypeNetwork(embedding_dim=64, n_classes=3)
        prototypes = torch.randn(3, 64)
        query = torch.randn(5, 64)

        logits = model.classify(query, prototypes)
        assert logits.shape[0] == 5
        assert logits.shape[1] == 3


# ═══════════════════════════════════════════════════════════════════════════
# Uncertainty estimation
# ═══════════════════════════════════════════════════════════════════════════

class TestUncertaintyEstimation:
    def test_mc_dropout(self):
        from rareoncograph.transfer.models.uncertainty import MCDropoutEstimator

        base_model = MagicMock()
        base_model.return_value = torch.randn(5, 3)
        estimator = MCDropoutEstimator(base_model, n_samples=10)

        x = torch.randn(5, 64)
        mean, std = estimator.estimate(x)
        assert mean.shape == (5, 3)
        assert std.shape == (5, 3)
        assert (std >= 0).all()

    def test_ensemble(self):
        from rareoncograph.transfer.models.uncertainty import EnsembleEstimator

        models = [MagicMock(return_value=torch.randn(5, 3)) for _ in range(5)]
        estimator = EnsembleEstimator(models)

        x = torch.randn(5, 64)
        mean, std = estimator.estimate(x)
        assert mean.shape == (5, 3)
        assert (std >= 0).all()

    def test_predictive_entropy(self):
        from rareoncograph.transfer.models.uncertainty import predictive_entropy

        probs = torch.tensor([[0.7, 0.2, 0.1], [0.33, 0.33, 0.34]])
        entropy = predictive_entropy(probs)
        assert entropy.shape == (2,)
        assert entropy[0] < entropy[1]  # first more confident
