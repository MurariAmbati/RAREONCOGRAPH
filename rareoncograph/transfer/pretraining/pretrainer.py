"""
PreTrainer — orchestrates multi-task pretraining combining masked-node
prediction, edge reconstruction, and contrastive learning objectives
with weighted losses.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch import Tensor

from rareoncograph.transfer.pretraining.masked_node import MaskedNodePrediction
from rareoncograph.transfer.pretraining.edge_reconstruction import EdgeReconstruction
from rareoncograph.transfer.pretraining.contrastive import ContrastiveLearning

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class PreTrainConfig:
    """Configuration for multi-task pretraining."""
    epochs: int = 100
    lr: float = 1e-3
    weight_decay: float = 1e-5
    warmup_epochs: int = 10
    loss_weights: dict[str, float] = field(default_factory=lambda: {
        "masked_node": 1.0,
        "edge_recon": 1.0,
        "contrastive": 0.5,
    })
    grad_clip: float = 1.0
    log_every: int = 10
    eval_every: int = 20
    patience: int = 20
    device: str = "cpu"
    use_amp: bool = False


@dataclass
class PreTrainMetrics:
    """Metrics collected during pretraining."""
    epoch: int = 0
    masked_node_loss: float = 0.0
    edge_recon_loss: float = 0.0
    contrastive_loss: float = 0.0
    total_loss: float = 0.0
    edge_accuracy: float = 0.0
    alignment: float = 0.0
    lr: float = 0.0
    time_s: float = 0.0


# ---------------------------------------------------------------------------
# PreTrainer
# ---------------------------------------------------------------------------

class PreTrainer:
    """Multi-task self-supervised pretrainer.

    Combines three objectives:

    1. **Masked node prediction** — reconstruct masked gene/variant features.
    2. **Edge reconstruction** — predict masked edges (link prediction).
    3. **Contrastive learning** — graph-level InfoNCE across augmented views.

    The total loss is a weighted combination:

    ``L = w_mn * L_mn + w_er * L_er + w_cl * L_cl``
    """

    def __init__(
        self,
        encoder: nn.Module,
        masked_node: Optional[MaskedNodePrediction] = None,
        edge_recon: Optional[EdgeReconstruction] = None,
        contrastive: Optional[ContrastiveLearning] = None,
        config: Optional[PreTrainConfig] = None,
    ) -> None:
        self.config = config or PreTrainConfig()
        self.encoder = encoder
        self.masked_node = masked_node
        self.edge_recon = edge_recon
        self.contrastive = contrastive
        self.device = torch.device(self.config.device)
        self.history: list[PreTrainMetrics] = []

        self._modules_to_device()

    # ------------------------------------------------------------------ #
    # Training loop
    # ------------------------------------------------------------------ #

    def pretrain(
        self,
        data_list: Sequence[dict[str, Tensor]],
        val_data: Optional[dict[str, Tensor]] = None,
    ) -> list[PreTrainMetrics]:
        """Run multi-task pretraining.

        Parameters
        ----------
        data_list : sequence of dicts
            Each dict has ``x`` [N, D] and ``edge_index`` [2, E] (and
            optionally ``edge_types``, ``batch``).
        val_data : dict, optional
            Validation graph for early stopping.
        """
        params = self._collect_parameters()
        optimizer = optim.AdamW(params, lr=self.config.lr, weight_decay=self.config.weight_decay)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.config.epochs)
        scaler = torch.amp.GradScaler("cuda") if self.config.use_amp and self.device.type == "cuda" else None

        best_loss = float("inf")
        patience_counter = 0

        for epoch in range(1, self.config.epochs + 1):
            t0 = time.perf_counter()

            # Warmup LR
            if epoch <= self.config.warmup_epochs:
                warmup_factor = epoch / self.config.warmup_epochs
                for pg in optimizer.param_groups:
                    pg["lr"] = self.config.lr * warmup_factor

            epoch_metrics = self._train_one_epoch(
                data_list, optimizer, scaler, epoch,
            )
            epoch_metrics.lr = optimizer.param_groups[0]["lr"]
            epoch_metrics.time_s = time.perf_counter() - t0

            if epoch > self.config.warmup_epochs:
                scheduler.step()

            self.history.append(epoch_metrics)

            if epoch % self.config.log_every == 0:
                logger.info(
                    "Epoch %d/%d — total=%.4f  mn=%.4f  er=%.4f  cl=%.4f  lr=%.2e  (%.1fs)",
                    epoch, self.config.epochs,
                    epoch_metrics.total_loss,
                    epoch_metrics.masked_node_loss,
                    epoch_metrics.edge_recon_loss,
                    epoch_metrics.contrastive_loss,
                    epoch_metrics.lr,
                    epoch_metrics.time_s,
                )

            # Validation / early stopping
            if val_data is not None and epoch % self.config.eval_every == 0:
                val_loss = self._evaluate(val_data)
                logger.info("  val_loss=%.4f", val_loss)
                if val_loss < best_loss:
                    best_loss = val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= self.config.patience:
                        logger.info("Early stopping at epoch %d", epoch)
                        break

        return self.history

    # ------------------------------------------------------------------ #
    # One epoch
    # ------------------------------------------------------------------ #

    def _train_one_epoch(
        self,
        data_list: Sequence[dict[str, Tensor]],
        optimizer: optim.Optimizer,
        scaler: Any,
        epoch: int,
    ) -> PreTrainMetrics:
        self._set_train()
        metrics = PreTrainMetrics(epoch=epoch)
        w = self.config.loss_weights
        n_batches = 0

        for data in data_list:
            x = data["x"].to(self.device)
            ei = data["edge_index"].to(self.device)
            et = data.get("edge_types")
            if et is not None:
                et = et.to(self.device)
            batch = data.get("batch")
            if batch is not None:
                batch = batch.to(self.device)

            optimizer.zero_grad()
            total_loss = torch.tensor(0.0, device=self.device)

            # Masked node
            if self.masked_node is not None:
                mn_out = self.masked_node(x, ei)
                mn_loss = mn_out["loss"] * w.get("masked_node", 1.0)
                total_loss = total_loss + mn_loss
                metrics.masked_node_loss += mn_loss.item()

            # Edge reconstruction
            if self.edge_recon is not None:
                er_out = self.edge_recon(x, ei, et)
                er_loss = er_out["loss"] * w.get("edge_recon", 1.0)
                total_loss = total_loss + er_loss
                metrics.edge_recon_loss += er_loss.item()
                metrics.edge_accuracy += er_out["accuracy"].item()

            # Contrastive
            if self.contrastive is not None:
                cl_out = self.contrastive.forward_node_level(x, ei)
                cl_loss = cl_out["loss"] * w.get("contrastive", 0.5)
                total_loss = total_loss + cl_loss
                metrics.contrastive_loss += cl_loss.item()

            if scaler is not None:
                scaler.scale(total_loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(self._collect_parameters(), self.config.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                total_loss.backward()
                nn.utils.clip_grad_norm_(self._collect_parameters(), self.config.grad_clip)
                optimizer.step()

            metrics.total_loss += total_loss.item()
            n_batches += 1

        # Average over batches
        if n_batches > 0:
            for attr in ("masked_node_loss", "edge_recon_loss", "contrastive_loss", "total_loss", "edge_accuracy"):
                setattr(metrics, attr, getattr(metrics, attr) / n_batches)

        return metrics

    # ------------------------------------------------------------------ #
    # Evaluation
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def _evaluate(self, data: dict[str, Tensor]) -> float:
        self._set_eval()
        x = data["x"].to(self.device)
        ei = data["edge_index"].to(self.device)
        total = 0.0
        w = self.config.loss_weights

        if self.masked_node is not None:
            out = self.masked_node(x, ei)
            total += out["loss"].item() * w.get("masked_node", 1.0)

        if self.edge_recon is not None:
            out = self.edge_recon(x, ei)
            total += out["loss"].item() * w.get("edge_recon", 1.0)

        if self.contrastive is not None:
            out = self.contrastive.forward_node_level(x, ei)
            total += out["loss"].item() * w.get("contrastive", 0.5)

        return total

    def evaluate_all(self, data: dict[str, Tensor]) -> dict[str, float]:
        """Run all objectives and return per-objective metrics."""
        self._set_eval()
        x = data["x"].to(self.device)
        ei = data["edge_index"].to(self.device)
        results: dict[str, float] = {}

        if self.masked_node is not None:
            out = self.masked_node(x, ei)
            results["masked_node_loss"] = out["loss"].item()

        if self.edge_recon is not None:
            out = self.edge_recon(x, ei)
            results["edge_recon_loss"] = out["loss"].item()
            results["edge_accuracy"] = out["accuracy"].item()

        if self.contrastive is not None:
            results["alignment"] = self.contrastive.evaluate_alignment(x, ei)

        return results

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    def _collect_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = list(self.encoder.parameters())
        if self.masked_node is not None:
            params.extend(self.masked_node.parameters())
        if self.edge_recon is not None:
            params.extend(self.edge_recon.parameters())
        if self.contrastive is not None:
            params.extend(self.contrastive.parameters())
        return params

    def _modules_to_device(self) -> None:
        self.encoder.to(self.device)
        if self.masked_node is not None:
            self.masked_node.to(self.device)
        if self.edge_recon is not None:
            self.edge_recon.to(self.device)
        if self.contrastive is not None:
            self.contrastive.to(self.device)

    def _set_train(self) -> None:
        self.encoder.train()
        for m in (self.masked_node, self.edge_recon, self.contrastive):
            if m is not None:
                m.train()

    def _set_eval(self) -> None:
        self.encoder.eval()
        for m in (self.masked_node, self.edge_recon, self.contrastive):
            if m is not None:
                m.eval()
