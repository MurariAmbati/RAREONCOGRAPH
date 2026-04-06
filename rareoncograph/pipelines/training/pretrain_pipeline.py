"""
PretrainingPipeline — GNN pretraining workflow.

Steps:
1. prepare_graph_data  — Build PyG HeteroData from the knowledge graph
2. encode_features     — Encode node/edge features into tensors
3. masked_node_pretrain — Masked-node-attribute prediction objective
4. edge_reconstruction  — Link prediction / edge reconstruction objective
5. contrastive          — Contrastive learning across graph augmentations
6. save_checkpoint      — Persist model weights + optimizer state
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import numpy as np

from rareoncograph.pipelines.base_pipeline import BasePipeline

logger = logging.getLogger(__name__)


class PretrainingPipeline(BasePipeline):
    """GNN self-supervised pretraining on the heterogeneous knowledge graph."""

    def __init__(
        self,
        *,
        hidden_dim: int = 128,
        num_layers: int = 3,
        learning_rate: float = 1e-3,
        epochs_per_objective: int = 50,
        mask_ratio: float = 0.15,
        model_dir: str | Path = "models/pretrained",
        checkpoint_dir: str | None = "checkpoints/pretrain",
        **kw: Any,
    ) -> None:
        self._hidden_dim = hidden_dim
        self._num_layers = num_layers
        self._lr = learning_rate
        self._epochs = epochs_per_objective
        self._mask_ratio = mask_ratio
        self._model_dir = Path(model_dir)
        self._model_dir.mkdir(parents=True, exist_ok=True)
        super().__init__(name="gnn_pretraining", checkpoint_dir=checkpoint_dir, **kw)

    def register_steps(self) -> None:
        self.add_step("prepare_graph_data", self._prepare_graph_data)
        self.add_step("encode_features", self._encode_features, depends_on=["prepare_graph_data"])
        self.add_step("masked_node_pretrain", self._masked_node_pretrain, depends_on=["encode_features"])
        self.add_step("edge_reconstruction", self._edge_reconstruction, depends_on=["encode_features"])
        self.add_step("contrastive", self._contrastive,
                       depends_on=["masked_node_pretrain", "edge_reconstruction"])
        self.add_step("save_checkpoint", self._save_checkpoint, depends_on=["contrastive"])

    # ------------------------------------------------------------------

    async def _prepare_graph_data(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Build graph data tensors from nodes/edges."""
        import torch

        rng = np.random.RandomState(42)

        # Simulate a heterogeneous graph
        node_types = {"disease": 100, "gene": 200, "drug": 50, "variant": 150}
        features: dict[str, torch.Tensor] = {}
        for ntype, count in node_types.items():
            features[ntype] = torch.tensor(rng.randn(count, 64), dtype=torch.float32)

        edge_types = [
            ("disease", "harbors", "gene"),
            ("gene", "interacts_with", "gene"),
            ("drug", "sensitive_to", "gene"),
            ("gene", "has_variant", "variant"),
        ]
        edge_indices: dict[tuple[str, str, str], torch.Tensor] = {}
        for src_type, rel, dst_type in edge_types:
            n_src = node_types[src_type]
            n_dst = node_types[dst_type]
            n_edges = rng.randint(n_src, n_src * 3)
            src_idx = torch.tensor(rng.randint(0, n_src, size=n_edges), dtype=torch.long)
            dst_idx = torch.tensor(rng.randint(0, n_dst, size=n_edges), dtype=torch.long)
            edge_indices[(src_type, rel, dst_type)] = torch.stack([src_idx, dst_idx])

        ctx["node_features"] = features
        ctx["edge_indices"] = edge_indices
        ctx["node_types"] = node_types
        logger.info("Prepared graph: %d node types, %d edge types",
                     len(node_types), len(edge_types))
        return {"node_types": dict(node_types), "edge_types": len(edge_types)}

    async def _encode_features(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Project heterogeneous features to shared hidden space."""
        import torch
        import torch.nn as nn

        features = ctx["node_features"]
        encoders: dict[str, nn.Linear] = {}
        encoded: dict[str, torch.Tensor] = {}

        for ntype, feat in features.items():
            in_dim = feat.shape[1]
            encoder = nn.Linear(in_dim, self._hidden_dim)
            nn.init.xavier_uniform_(encoder.weight)
            encoded[ntype] = torch.relu(encoder(feat))
            encoders[ntype] = encoder

        ctx["encoded_features"] = encoded
        ctx["feature_encoders"] = encoders
        logger.info("Encoded features to dim=%d for %d node types",
                     self._hidden_dim, len(encoded))
        return {"hidden_dim": self._hidden_dim}

    async def _masked_node_pretrain(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Masked node attribute prediction pretraining objective."""
        import torch
        import torch.nn as nn

        encoded = ctx["encoded_features"]
        node_features = ctx["node_features"]
        rng = np.random.RandomState(42)

        total_loss = 0.0
        steps = 0

        for ntype, feats in encoded.items():
            n_nodes = feats.shape[0]
            n_mask = max(1, int(n_nodes * self._mask_ratio))
            decoder = nn.Linear(self._hidden_dim, node_features[ntype].shape[1])
            optimizer = torch.optim.Adam(decoder.parameters(), lr=self._lr)

            for epoch in range(self._epochs):
                mask_idx = torch.tensor(rng.choice(n_nodes, size=n_mask, replace=False), dtype=torch.long)
                masked_input = feats.clone()
                masked_input[mask_idx] = 0.0  # zero-out masked nodes

                predictions = decoder(masked_input[mask_idx])
                targets = node_features[ntype][mask_idx]
                loss = nn.functional.mse_loss(predictions, targets)

                optimizer.zero_grad()
                loss.backward(retain_graph=True)
                optimizer.step()

                total_loss += loss.item()
                steps += 1

            ctx[f"masked_decoder_{ntype}"] = decoder

        avg_loss = total_loss / max(steps, 1)
        logger.info("Masked node pretraining avg loss: %.6f", avg_loss)
        return {"avg_masked_loss": round(avg_loss, 6), "total_steps": steps}

    async def _edge_reconstruction(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Edge reconstruction / link prediction objective."""
        import torch
        import torch.nn as nn

        encoded = ctx["encoded_features"]
        edge_indices = ctx["edge_indices"]
        rng = np.random.RandomState(99)

        total_loss = 0.0
        steps = 0

        for (src_type, rel, dst_type), ei in edge_indices.items():
            src_feats = encoded[src_type]
            dst_feats = encoded[dst_type]
            n_src = src_feats.shape[0]
            n_dst = dst_feats.shape[0]

            edge_scorer = nn.Bilinear(self._hidden_dim, self._hidden_dim, 1)
            optimizer = torch.optim.Adam(edge_scorer.parameters(), lr=self._lr)

            for epoch in range(self._epochs):
                # positive edges
                pos_src = src_feats[ei[0]]
                pos_dst = dst_feats[ei[1]]
                pos_scores = edge_scorer(pos_src, pos_dst).squeeze()

                # negative edges (random)
                neg_src_idx = torch.tensor(rng.randint(0, n_src, size=ei.shape[1]), dtype=torch.long)
                neg_dst_idx = torch.tensor(rng.randint(0, n_dst, size=ei.shape[1]), dtype=torch.long)
                neg_scores = edge_scorer(src_feats[neg_src_idx], dst_feats[neg_dst_idx]).squeeze()

                labels_pos = torch.ones_like(pos_scores)
                labels_neg = torch.zeros_like(neg_scores)
                scores = torch.cat([pos_scores, neg_scores])
                labels = torch.cat([labels_pos, labels_neg])
                loss = nn.functional.binary_cross_entropy_with_logits(scores, labels)

                optimizer.zero_grad()
                loss.backward(retain_graph=True)
                optimizer.step()

                total_loss += loss.item()
                steps += 1

        avg_loss = total_loss / max(steps, 1)
        logger.info("Edge reconstruction avg loss: %.6f", avg_loss)
        return {"avg_edge_loss": round(avg_loss, 6)}

    async def _contrastive(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Contrastive learning across two augmented graph views."""
        import torch
        import torch.nn as nn

        encoded = ctx["encoded_features"]
        rng = np.random.RandomState(77)

        projector = nn.Sequential(
            nn.Linear(self._hidden_dim, self._hidden_dim),
            nn.ReLU(),
            nn.Linear(self._hidden_dim, self._hidden_dim),
        )
        optimizer = torch.optim.Adam(projector.parameters(), lr=self._lr)
        temperature = 0.07

        total_loss = 0.0
        steps = 0

        for ntype, feats in encoded.items():
            n = feats.shape[0]
            for epoch in range(self._epochs):
                # augment: drop features
                mask1 = torch.tensor(rng.binomial(1, 0.8, size=feats.shape), dtype=torch.float32)
                mask2 = torch.tensor(rng.binomial(1, 0.8, size=feats.shape), dtype=torch.float32)
                view1 = projector(feats * mask1)
                view2 = projector(feats * mask2)

                # NT-Xent loss (simplified batch)
                batch_size = min(64, n)
                idx = torch.tensor(rng.choice(n, size=batch_size, replace=False))
                z1 = nn.functional.normalize(view1[idx], dim=1)
                z2 = nn.functional.normalize(view2[idx], dim=1)
                sim = torch.mm(z1, z2.t()) / temperature
                labels = torch.arange(batch_size)
                loss = nn.functional.cross_entropy(sim, labels)

                optimizer.zero_grad()
                loss.backward(retain_graph=True)
                optimizer.step()

                total_loss += loss.item()
                steps += 1

        ctx["contrastive_projector"] = projector
        avg_loss = total_loss / max(steps, 1)
        logger.info("Contrastive avg loss: %.6f", avg_loss)
        return {"avg_contrastive_loss": round(avg_loss, 6)}

    async def _save_checkpoint(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Persist pretrained model components."""
        import torch

        checkpoint = {
            "hidden_dim": self._hidden_dim,
            "num_layers": self._num_layers,
        }
        # save encoders
        encoders = ctx.get("feature_encoders", {})
        for ntype, enc in encoders.items():
            checkpoint[f"encoder_{ntype}"] = enc.state_dict()

        # save contrastive projector
        proj = ctx.get("contrastive_projector")
        if proj is not None:
            checkpoint["contrastive_projector"] = proj.state_dict()

        path = self._model_dir / "pretrained_checkpoint.pt"
        torch.save(checkpoint, path)
        logger.info("Saved pretrained checkpoint to %s", path)
        return {"checkpoint_path": str(path)}
