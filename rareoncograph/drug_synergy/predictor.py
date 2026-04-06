"""
GNN-based drug synergy predictor for rare cancers.

Uses a heterogeneous graph neural network over the drug-target-pathway
graph to predict synergistic drug combinations.  Drug nodes carry Morgan
fingerprint features, gene/target nodes carry expression and dependency
features, and pathway nodes carry enrichment scores.  The model predicts
a continuous synergy score for any (drug1, drug2, cancer_context) triple.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.distance import cosine as cosine_dist
from sklearn.preprocessing import StandardScaler

from rareoncograph.constants import NodeType, EdgeType
from rareoncograph.exceptions import ModelError, ModelNotTrainedError
from rareoncograph.types import GeneSymbol, PathwayId, ConfidenceScore

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class DrugFeatures:
    """Chemical and pharmacological features of a drug."""
    drug_id: str
    name: str
    morgan_fp: np.ndarray  # binary fingerprint, e.g. 2048-bit
    target_genes: list[GeneSymbol] = field(default_factory=list)
    pathway_ids: list[PathwayId] = field(default_factory=list)
    smiles: str = ""
    atc_codes: list[str] = field(default_factory=list)
    is_approved: bool = False


@dataclass
class CancerContext:
    """Molecular context of a specific rare cancer for synergy prediction."""
    cancer_type: str
    expression_vector: np.ndarray | None = None
    mutated_genes: list[GeneSymbol] = field(default_factory=list)
    active_pathways: list[PathwayId] = field(default_factory=list)
    cell_line_ids: list[str] = field(default_factory=list)
    dependency_scores: dict[GeneSymbol, float] = field(default_factory=dict)


@dataclass
class SynergyPrediction:
    """Result of a synergy prediction."""
    drug1_id: str
    drug2_id: str
    cancer_type: str
    synergy_score: float
    confidence: ConfidenceScore
    contribuing_pathways: list[str] = field(default_factory=list)
    mechanism_hint: str = ""


# ---------------------------------------------------------------------------
# GNN layers
# ---------------------------------------------------------------------------

class HeteroMessagePassingLayer(nn.Module):
    """Single message-passing layer on a heterogeneous graph."""

    def __init__(self, in_dim: int, out_dim: int, edge_types: int = 4, dropout: float = 0.1):
        super().__init__()
        self.edge_transforms = nn.ModuleList([
            nn.Linear(in_dim, out_dim) for _ in range(edge_types)
        ])
        self.self_loop = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        node_feats: torch.Tensor,
        adjacency: dict[int, torch.Tensor],
    ) -> torch.Tensor:
        agg = self.self_loop(node_feats)
        for etype_idx, adj in adjacency.items():
            if etype_idx < len(self.edge_transforms):
                msg = self.edge_transforms[etype_idx](node_feats)
                agg = agg + torch.sparse.mm(adj, msg) if adj.is_sparse else agg + adj @ msg
        out = self.norm(F.elu(agg))
        return self.dropout(out)


class DrugSynergyGNN(nn.Module):
    """Graph Neural Network for synergy prediction.

    Architecture:
        1. Node-type-specific input projections
        2. K message-passing layers on the heterogeneous graph
        3. Readout: concatenation of drug-pair embeddings + cancer context
        4. MLP decoder → synergy score
    """

    def __init__(
        self,
        drug_dim: int = 2048,
        gene_dim: int = 128,
        pathway_dim: int = 64,
        hidden_dim: int = 256,
        n_layers: int = 3,
        edge_types: int = 4,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.drug_proj = nn.Sequential(nn.Linear(drug_dim, hidden_dim), nn.ReLU())
        self.gene_proj = nn.Sequential(nn.Linear(gene_dim, hidden_dim), nn.ReLU())
        self.pathway_proj = nn.Sequential(nn.Linear(pathway_dim, hidden_dim), nn.ReLU())

        self.gnn_layers = nn.ModuleList([
            HeteroMessagePassingLayer(hidden_dim, hidden_dim, edge_types, dropout)
            for _ in range(n_layers)
        ])

        # Decoder: takes concatenated (drug1_emb || drug2_emb || cancer_emb)
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        drug1_feat: torch.Tensor,
        drug2_feat: torch.Tensor,
        cancer_feat: torch.Tensor,
        node_feats: torch.Tensor,
        adjacency: dict[int, torch.Tensor],
        drug1_idx: int,
        drug2_idx: int,
    ) -> torch.Tensor:
        h = node_feats
        for layer in self.gnn_layers:
            h = h + layer(h, adjacency)  # residual

        d1_emb = h[drug1_idx]
        d2_emb = h[drug2_idx]
        combined = torch.cat([d1_emb, d2_emb, cancer_feat], dim=-1)
        return self.decoder(combined).squeeze(-1)


# ---------------------------------------------------------------------------
# Main predictor
# ---------------------------------------------------------------------------

class DrugSynergyPredictor:
    """Predict synergistic drug combinations for rare cancers using a GNN.

    The predictor builds a heterogeneous graph from drug features (Morgan
    fingerprints), target genes, and pathway context, then runs message
    passing to learn interaction-aware embeddings.  Synergy is predicted
    as a continuous value from a decoder MLP.
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        n_gnn_layers: int = 3,
        device: str | None = None,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.n_gnn_layers = n_gnn_layers
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.lr = learning_rate
        self.weight_decay = weight_decay

        self._model: DrugSynergyGNN | None = None
        self._drug_registry: dict[str, DrugFeatures] = {}
        self._node_index: dict[str, int] = {}
        self._scaler = StandardScaler()
        self._is_trained = False
        logger.info("DrugSynergyPredictor initialised (device=%s)", self.device)

    # ------------------------------------------------------------------
    # Drug registry helpers
    # ------------------------------------------------------------------

    def register_drug(self, drug: DrugFeatures) -> None:
        self._drug_registry[drug.drug_id] = drug
        logger.debug("Registered drug %s (%s)", drug.drug_id, drug.name)

    def register_drugs(self, drugs: Sequence[DrugFeatures]) -> None:
        for d in drugs:
            self.register_drug(d)

    # ------------------------------------------------------------------
    # Graph construction
    # ------------------------------------------------------------------

    def _build_graph_tensors(
        self,
        cancer_ctx: CancerContext,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor], dict[str, int]]:
        """Build node feature matrix and typed adjacency from registry + context."""
        node_list: list[np.ndarray] = []
        node_idx: dict[str, int] = {}

        # Add drug nodes
        for drug in self._drug_registry.values():
            idx = len(node_list)
            node_idx[f"drug:{drug.drug_id}"] = idx
            fp = drug.morgan_fp.astype(np.float32)
            if fp.shape[0] < self.hidden_dim:
                fp = np.pad(fp, (0, self.hidden_dim - fp.shape[0]))
            else:
                fp = fp[: self.hidden_dim]
            node_list.append(fp)

        # Add gene nodes for all targets
        all_genes: set[GeneSymbol] = set()
        for drug in self._drug_registry.values():
            all_genes.update(drug.target_genes)
        all_genes.update(cancer_ctx.mutated_genes)

        for gene in sorted(all_genes):
            idx = len(node_list)
            node_idx[f"gene:{gene}"] = idx
            vec = np.random.default_rng(
                int(hashlib.md5(gene.encode()).hexdigest()[:8], 16)
            ).standard_normal(self.hidden_dim).astype(np.float32)
            dep = cancer_ctx.dependency_scores.get(gene, 0.0)
            vec[0] = dep
            node_list.append(vec)

        # Add pathway nodes
        all_pathways: set[str] = set()
        for drug in self._drug_registry.values():
            all_pathways.update(drug.pathway_ids)
        all_pathways.update(cancer_ctx.active_pathways)

        for pw in sorted(all_pathways):
            idx = len(node_list)
            node_idx[f"pathway:{pw}"] = idx
            vec = np.random.default_rng(
                int(hashlib.md5(pw.encode()).hexdigest()[:8], 16)
            ).standard_normal(self.hidden_dim).astype(np.float32)
            node_list.append(vec)

        n = len(node_list)
        node_matrix = np.stack(node_list)
        node_matrix = self._scaler.fit_transform(node_matrix)
        node_tensor = torch.tensor(node_matrix, dtype=torch.float32, device=self.device)

        # Build typed adjacency (sparse COO)
        adjacency: dict[int, torch.Tensor] = {}
        etype_drug_target = 0
        etype_gene_pathway = 1
        etype_drug_drug = 2
        etype_pathway_pathway = 3

        def make_sparse(edges: list[tuple[int, int]]) -> torch.Tensor:
            if not edges:
                return torch.sparse_coo_tensor(
                    torch.zeros(2, 0, dtype=torch.long),
                    torch.zeros(0),
                    (n, n),
                    device=self.device,
                )
            rows, cols = zip(*edges)
            indices = torch.tensor([rows, cols], dtype=torch.long, device=self.device)
            values = torch.ones(len(edges), device=self.device)
            return torch.sparse_coo_tensor(indices, values, (n, n))

        drug_target_edges: list[tuple[int, int]] = []
        for drug in self._drug_registry.values():
            d_idx = node_idx.get(f"drug:{drug.drug_id}")
            if d_idx is None:
                continue
            for gene in drug.target_genes:
                g_idx = node_idx.get(f"gene:{gene}")
                if g_idx is not None:
                    drug_target_edges.append((d_idx, g_idx))
                    drug_target_edges.append((g_idx, d_idx))

        gene_pathway_edges: list[tuple[int, int]] = []
        for drug in self._drug_registry.values():
            for gene in drug.target_genes:
                g_idx = node_idx.get(f"gene:{gene}")
                if g_idx is None:
                    continue
                for pw in drug.pathway_ids:
                    p_idx = node_idx.get(f"pathway:{pw}")
                    if p_idx is not None:
                        gene_pathway_edges.append((g_idx, p_idx))
                        gene_pathway_edges.append((p_idx, g_idx))

        adjacency[etype_drug_target] = make_sparse(drug_target_edges)
        adjacency[etype_gene_pathway] = make_sparse(gene_pathway_edges)
        adjacency[etype_drug_drug] = make_sparse([])
        adjacency[etype_pathway_pathway] = make_sparse([])

        self._node_index = node_idx
        return node_tensor, adjacency, node_idx

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(
        self,
        synergy_labels: list[dict[str, Any]],
        cancer_ctx: CancerContext,
        epochs: int = 50,
        batch_size: int = 32,
    ) -> dict[str, float]:
        """Train the GNN on labelled synergy data.

        Parameters
        ----------
        synergy_labels : list of dicts
            Each dict has keys ``drug1_id``, ``drug2_id``, ``synergy_score``.
        cancer_ctx : CancerContext
        epochs, batch_size : training hyper-parameters.

        Returns
        -------
        dict with ``final_loss`` and ``epoch`` keys.
        """
        node_feats, adjacency, node_idx = self._build_graph_tensors(cancer_ctx)
        cancer_feat = torch.zeros(self.hidden_dim, device=self.device)
        if cancer_ctx.expression_vector is not None:
            evec = cancer_ctx.expression_vector.astype(np.float32)
            if evec.shape[0] >= self.hidden_dim:
                evec = evec[: self.hidden_dim]
            else:
                evec = np.pad(evec, (0, self.hidden_dim - evec.shape[0]))
            cancer_feat = torch.tensor(evec, device=self.device)

        self._model = DrugSynergyGNN(
            drug_dim=self.hidden_dim,
            gene_dim=self.hidden_dim,
            pathway_dim=self.hidden_dim,
            hidden_dim=self.hidden_dim,
            n_layers=self.n_gnn_layers,
        ).to(self.device)

        optimizer = torch.optim.AdamW(
            self._model.parameters(), lr=self.lr, weight_decay=self.weight_decay,
        )
        loss_fn = nn.MSELoss()

        self._model.train()
        final_loss = float("inf")
        for epoch in range(epochs):
            np.random.shuffle(synergy_labels)
            epoch_loss = 0.0
            n_batch = 0
            for i in range(0, len(synergy_labels), batch_size):
                batch = synergy_labels[i : i + batch_size]
                batch_loss = torch.tensor(0.0, device=self.device, requires_grad=True)
                for rec in batch:
                    d1_key = f"drug:{rec['drug1_id']}"
                    d2_key = f"drug:{rec['drug2_id']}"
                    if d1_key not in node_idx or d2_key not in node_idx:
                        continue
                    pred = self._model(
                        node_feats[node_idx[d1_key]],
                        node_feats[node_idx[d2_key]],
                        cancer_feat,
                        node_feats,
                        adjacency,
                        node_idx[d1_key],
                        node_idx[d2_key],
                    )
                    target = torch.tensor(rec["synergy_score"], dtype=torch.float32, device=self.device)
                    batch_loss = batch_loss + loss_fn(pred, target)

                optimizer.zero_grad()
                batch_loss.backward()
                torch.nn.utils.clip_grad_norm_(self._model.parameters(), 1.0)
                optimizer.step()
                epoch_loss += batch_loss.item()
                n_batch += 1

            final_loss = epoch_loss / max(n_batch, 1)
            if (epoch + 1) % 10 == 0:
                logger.info("Epoch %d/%d  loss=%.4f", epoch + 1, epochs, final_loss)

        self._is_trained = True
        logger.info("Training complete. Final loss=%.4f", final_loss)
        return {"final_loss": final_loss, "epoch": epochs}

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    @torch.no_grad()
    def predict_synergy(
        self,
        drug1: DrugFeatures,
        drug2: DrugFeatures,
        cancer_context: CancerContext,
    ) -> SynergyPrediction:
        """Predict synergy score for a drug pair in a cancer context."""
        if not self._is_trained or self._model is None:
            raise ModelNotTrainedError("DrugSynergyPredictor has not been trained.")

        self.register_drug(drug1)
        self.register_drug(drug2)
        node_feats, adjacency, node_idx = self._build_graph_tensors(cancer_context)

        cancer_feat = torch.zeros(self.hidden_dim, device=self.device)
        if cancer_context.expression_vector is not None:
            evec = cancer_context.expression_vector.astype(np.float32)
            evec = evec[: self.hidden_dim] if evec.shape[0] >= self.hidden_dim else np.pad(
                evec, (0, self.hidden_dim - evec.shape[0])
            )
            cancer_feat = torch.tensor(evec, device=self.device)

        self._model.eval()
        d1_key = f"drug:{drug1.drug_id}"
        d2_key = f"drug:{drug2.drug_id}"
        score = self._model(
            node_feats[node_idx[d1_key]],
            node_feats[node_idx[d2_key]],
            cancer_feat,
            node_feats,
            adjacency,
            node_idx[d1_key],
            node_idx[d2_key],
        ).item()

        shared_pw = set(drug1.pathway_ids) & set(drug2.pathway_ids) & set(cancer_context.active_pathways)
        confidence = min(1.0, 0.5 + 0.1 * len(shared_pw) + 0.1 * len(drug1.target_genes & set(drug2.target_genes) if isinstance(drug1.target_genes, set) else set(drug1.target_genes) & set(drug2.target_genes)))

        return SynergyPrediction(
            drug1_id=drug1.drug_id,
            drug2_id=drug2.drug_id,
            cancer_type=cancer_context.cancer_type,
            synergy_score=float(score),
            confidence=confidence,
            contribuing_pathways=sorted(shared_pw),
        )

    @torch.no_grad()
    def rank_combinations(
        self,
        drugs: Sequence[DrugFeatures],
        cancer_context: CancerContext,
        top_k: int = 20,
    ) -> list[SynergyPrediction]:
        """Rank all pair-wise drug combinations by predicted synergy."""
        if not self._is_trained or self._model is None:
            raise ModelNotTrainedError("DrugSynergyPredictor has not been trained.")

        self.register_drugs(drugs)
        predictions: list[SynergyPrediction] = []
        for i, d1 in enumerate(drugs):
            for d2 in drugs[i + 1 :]:
                pred = self.predict_synergy(d1, d2, cancer_context)
                predictions.append(pred)

        predictions.sort(key=lambda p: p.synergy_score, reverse=True)
        return predictions[:top_k]

    @torch.no_grad()
    def suggest_novel_combinations(
        self,
        cancer_profile: CancerContext,
        approved_drugs: Sequence[DrugFeatures],
        min_confidence: float = 0.4,
        top_k: int = 10,
    ) -> list[SynergyPrediction]:
        """Suggest novel synergistic combinations from approved drugs."""
        if not self._is_trained or self._model is None:
            raise ModelNotTrainedError("DrugSynergyPredictor has not been trained.")

        ranked = self.rank_combinations(approved_drugs, cancer_profile, top_k=len(approved_drugs) * (len(approved_drugs) - 1) // 2)

        novel: list[SynergyPrediction] = []
        for pred in ranked:
            if pred.confidence >= min_confidence and pred.synergy_score > 0.0:
                d1 = self._drug_registry.get(pred.drug1_id)
                d2 = self._drug_registry.get(pred.drug2_id)
                if d1 and d2:
                    shared_targets = set(d1.target_genes) & set(d2.target_genes)
                    if len(shared_targets) == 0:
                        pred.mechanism_hint = "complementary_targets"
                    else:
                        pred.mechanism_hint = "shared_target_sensitization"
                novel.append(pred)
            if len(novel) >= top_k:
                break

        logger.info(
            "Suggested %d novel combinations for %s (from %d approved drugs)",
            len(novel), cancer_profile.cancer_type, len(approved_drugs),
        )
        return novel
