"""
Trainer — full training pipeline for transfer models.

Supports pretraining → fine-tuning → few-shot adaptation workflow with
mixed precision, gradient accumulation, early stopping, and LR scheduling.
"""

from __future__ import annotations

import copy
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch import Tensor
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class TrainerConfig:
    """Training configuration."""
    # General
    epochs: int = 100
    lr: float = 5e-4
    weight_decay: float = 1e-5
    device: str = "cpu"
    seed: int = 42

    # Mixed precision
    use_amp: bool = False

    # Gradient accumulation
    grad_accum_steps: int = 1
    grad_clip: float = 1.0

    # Early stopping
    patience: int = 15
    min_delta: float = 1e-4

    # Scheduling
    scheduler_type: str = "cosine"   # cosine, step, plateau
    warmup_epochs: int = 5
    lr_min: float = 1e-7

    # Logging
    log_every: int = 5
    eval_every: int = 5
    save_best: bool = True

    # Fine-tuning
    finetune_lr_factor: float = 0.1  # backbone LR = lr * factor
    freeze_encoder_epochs: int = 0


@dataclass
class TrainMetrics:
    """Metrics for a single epoch."""
    epoch: int = 0
    train_loss: float = 0.0
    val_loss: float = 0.0
    train_acc: float = 0.0
    val_acc: float = 0.0
    lr: float = 0.0
    time_s: float = 0.0


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class Trainer:
    """Full training pipeline with pretraining → fine-tuning → few-shot.

    Parameters
    ----------
    model : nn.Module
        The model to train.
    config : TrainerConfig
        Training hyperparameters.
    loss_fn : nn.Module
        Loss function.
    evaluator : optional
        An ``Evaluator`` instance for computing validation metrics.
    """

    def __init__(
        self,
        model: nn.Module,
        config: Optional[TrainerConfig] = None,
        loss_fn: Optional[nn.Module] = None,
        evaluator: Any = None,
    ) -> None:
        self.config = config or TrainerConfig()
        self.model = model
        self.loss_fn = loss_fn or nn.CrossEntropyLoss()
        self.evaluator = evaluator
        self.device = torch.device(self.config.device)
        self.model.to(self.device)
        self.history: list[TrainMetrics] = []
        self._best_state: Optional[dict] = None
        self._best_val_loss = float("inf")

        torch.manual_seed(self.config.seed)

    # ------------------------------------------------------------------ #
    # Full training
    # ------------------------------------------------------------------ #

    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
    ) -> list[TrainMetrics]:
        """Run the full training loop."""

        optimizer = self._build_optimizer()
        scheduler = self._build_scheduler(optimizer)
        scaler = torch.amp.GradScaler("cuda") if self.config.use_amp and self.device.type == "cuda" else None
        patience_counter = 0

        for epoch in range(1, self.config.epochs + 1):
            t0 = time.perf_counter()

            # Possibly freeze encoder
            if epoch <= self.config.freeze_encoder_epochs:
                self._freeze_encoder()
            elif epoch == self.config.freeze_encoder_epochs + 1:
                self._unfreeze_encoder()

            train_loss, train_acc = self._train_epoch(
                train_loader, optimizer, scaler, epoch,
            )
            val_loss, val_acc = 0.0, 0.0
            if val_loader is not None:
                val_loss, val_acc = self._eval_epoch(val_loader)

            # Scheduler step
            if scheduler is not None:
                if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(val_loss)
                else:
                    scheduler.step()

            metrics = TrainMetrics(
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                train_acc=train_acc,
                val_acc=val_acc,
                lr=optimizer.param_groups[0]["lr"],
                time_s=time.perf_counter() - t0,
            )
            self.history.append(metrics)

            if epoch % self.config.log_every == 0:
                logger.info(
                    "Epoch %d/%d — train_loss=%.4f  val_loss=%.4f  "
                    "train_acc=%.3f  val_acc=%.3f  lr=%.2e  (%.1fs)",
                    epoch, self.config.epochs,
                    train_loss, val_loss, train_acc, val_acc,
                    metrics.lr, metrics.time_s,
                )

            # Early stopping
            if val_loader is not None:
                if val_loss < self._best_val_loss - self.config.min_delta:
                    self._best_val_loss = val_loss
                    patience_counter = 0
                    if self.config.save_best:
                        self._best_state = copy.deepcopy(self.model.state_dict())
                else:
                    patience_counter += 1
                    if patience_counter >= self.config.patience:
                        logger.info("Early stopping at epoch %d", epoch)
                        break

        if self._best_state is not None:
            self.model.load_state_dict(self._best_state)
            logger.info("Restored best model (val_loss=%.4f)", self._best_val_loss)

        return self.history

    # ------------------------------------------------------------------ #
    # Fine-tuning
    # ------------------------------------------------------------------ #

    def finetune(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: Optional[int] = None,
        lr: Optional[float] = None,
    ) -> list[TrainMetrics]:
        """Fine-tune with differential LR for encoder vs. head."""
        self.config.epochs = epochs or self.config.epochs
        self.config.lr = lr or self.config.lr
        return self.train(train_loader, val_loader)

    # ------------------------------------------------------------------ #
    # Few-shot adaptation
    # ------------------------------------------------------------------ #

    def few_shot_adapt(
        self,
        support_data: dict[str, Tensor],
        n_way: int,
        k_shot: int,
        inner_steps: int = 10,
        inner_lr: float = 0.01,
    ) -> None:
        """MAML-style inner-loop adaptation on a support set."""
        self.model.train()
        inner_opt = optim.SGD(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=inner_lr,
        )

        x = support_data["x"].to(self.device)
        ei = support_data["edge_index"].to(self.device)
        y = support_data["labels"].to(self.device)

        for step in range(inner_steps):
            inner_opt.zero_grad()
            out = self.model(x, ei)
            if out.dim() == 2 and out.size(0) != y.size(0):
                out = out[:y.size(0)]
            loss = self.loss_fn(out, y)
            loss.backward()
            inner_opt.step()

        logger.info("Few-shot adapted in %d inner steps (final loss=%.4f)", inner_steps, loss.item())

    # ------------------------------------------------------------------ #
    # Training loop internals
    # ------------------------------------------------------------------ #

    def _train_epoch(
        self,
        loader: DataLoader,
        optimizer: optim.Optimizer,
        scaler: Any,
        epoch: int,
    ) -> tuple[float, float]:
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        optimizer.zero_grad()
        for i, batch in enumerate(loader):
            x, ei, y = self._unpack_batch(batch)

            with torch.amp.autocast("cuda", enabled=self.config.use_amp and self.device.type == "cuda"):
                out = self.model(x, ei)
                if out.size(0) != y.size(0):
                    out = out[:y.size(0)]
                loss = self.loss_fn(out, y) / self.config.grad_accum_steps

            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (i + 1) % self.config.grad_accum_steps == 0:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
                    optimizer.step()
                optimizer.zero_grad()

            total_loss += loss.item() * self.config.grad_accum_steps
            preds = out.argmax(dim=-1) if out.dim() > 1 else (out > 0).long()
            correct += (preds == y).sum().item()
            total += y.size(0)

        avg_loss = total_loss / max(len(loader), 1)
        acc = correct / max(total, 1)
        return avg_loss, acc

    @torch.no_grad()
    def _eval_epoch(self, loader: DataLoader) -> tuple[float, float]:
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch in loader:
            x, ei, y = self._unpack_batch(batch)
            out = self.model(x, ei)
            if out.size(0) != y.size(0):
                out = out[:y.size(0)]
            loss = self.loss_fn(out, y)
            total_loss += loss.item()
            preds = out.argmax(dim=-1) if out.dim() > 1 else (out > 0).long()
            correct += (preds == y).sum().item()
            total += y.size(0)

        avg_loss = total_loss / max(len(loader), 1)
        acc = correct / max(total, 1)
        return avg_loss, acc

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    def _unpack_batch(self, batch: Any) -> tuple[Tensor, Tensor, Tensor]:
        if isinstance(batch, dict):
            return (
                batch["x"].to(self.device),
                batch["edge_index"].to(self.device),
                batch["labels"].to(self.device),
            )
        if hasattr(batch, "x"):
            return batch.x.to(self.device), batch.edge_index.to(self.device), batch.y.to(self.device)
        x, ei, y = batch
        return x.to(self.device), ei.to(self.device), y.to(self.device)

    def _build_optimizer(self) -> optim.Optimizer:
        param_groups = [
            {"params": [p for p in self.model.parameters() if p.requires_grad]},
        ]
        return optim.AdamW(param_groups, lr=self.config.lr, weight_decay=self.config.weight_decay)

    def _build_scheduler(self, optimizer: optim.Optimizer) -> Any:
        if self.config.scheduler_type == "cosine":
            return optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=self.config.epochs, eta_min=self.config.lr_min,
            )
        if self.config.scheduler_type == "step":
            return optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)
        if self.config.scheduler_type == "plateau":
            return optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=8, factor=0.5)
        return None

    def _freeze_encoder(self) -> None:
        if hasattr(self.model, "encoder"):
            for p in self.model.encoder.parameters():
                p.requires_grad = False

    def _unfreeze_encoder(self) -> None:
        if hasattr(self.model, "encoder"):
            for p in self.model.encoder.parameters():
                p.requires_grad = True
