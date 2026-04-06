"""
FineTuningPipeline — fine-tune pretrained GNN models for downstream tasks.

Steps:
1. load_checkpoint   — Load pretrained model weights
2. prepare_task_data — Build task-specific labelled examples
3. fine_tune         — Train with early stopping
4. evaluate          — Compute task metrics on held-out set
5. save_best_model   — Persist best model weights
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from rareoncograph.pipelines.base_pipeline import BasePipeline

logger = logging.getLogger(__name__)


class FineTuningPipeline(BasePipeline):
    """Fine-tune a pretrained GNN for a specific downstream task."""

    def __init__(
        self,
        *,
        pretrained_path: str | Path = "models/pretrained/pretrained_checkpoint.pt",
        task: str = "analog_classification",
        learning_rate: float = 5e-4,
        epochs: int = 100,
        patience: int = 10,
        batch_size: int = 64,
        model_dir: str | Path = "models/finetuned",
        checkpoint_dir: str | None = "checkpoints/finetune",
        **kw: Any,
    ) -> None:
        self._pretrained_path = Path(pretrained_path)
        self._task = task
        self._lr = learning_rate
        self._epochs = epochs
        self._patience = patience
        self._batch_size = batch_size
        self._model_dir = Path(model_dir)
        self._model_dir.mkdir(parents=True, exist_ok=True)
        super().__init__(name=f"finetune_{task}", checkpoint_dir=checkpoint_dir, **kw)

    def register_steps(self) -> None:
        self.add_step("load_checkpoint", self._load_checkpoint)
        self.add_step("prepare_task_data", self._prepare_task_data, depends_on=["load_checkpoint"])
        self.add_step("fine_tune", self._fine_tune, depends_on=["prepare_task_data"])
        self.add_step("evaluate", self._evaluate, depends_on=["fine_tune"])
        self.add_step("save_best_model", self._save_best_model, depends_on=["evaluate"])

    # ------------------------------------------------------------------

    async def _load_checkpoint(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Load pretrained weights."""
        import torch

        if self._pretrained_path.exists():
            ckpt = torch.load(self._pretrained_path, map_location="cpu", weights_only=False)
            ctx["pretrained_checkpoint"] = ckpt
            hidden_dim = ckpt.get("hidden_dim", 128)
            logger.info("Loaded pretrained checkpoint (hidden_dim=%d)", hidden_dim)
            return {"hidden_dim": hidden_dim, "loaded": True}
        else:
            logger.warning("No pretrained checkpoint found at %s — training from scratch",
                           self._pretrained_path)
            ctx["pretrained_checkpoint"] = {"hidden_dim": 128}
            return {"hidden_dim": 128, "loaded": False}

    async def _prepare_task_data(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Generate task-specific labelled data."""
        import torch

        rng = np.random.RandomState(42)
        hidden_dim = ctx.get("pretrained_checkpoint", {}).get("hidden_dim", 128)

        # Simulate labelled examples
        n_train, n_val, n_test = 800, 100, 100
        n_total = n_train + n_val + n_test

        if self._task == "analog_classification":
            n_classes = 5
            X = torch.tensor(rng.randn(n_total, hidden_dim), dtype=torch.float32)
            y = torch.tensor(rng.randint(0, n_classes, size=n_total), dtype=torch.long)
        elif self._task == "evidence_tier_prediction":
            n_classes = 4
            X = torch.tensor(rng.randn(n_total, hidden_dim), dtype=torch.float32)
            y = torch.tensor(rng.randint(0, n_classes, size=n_total), dtype=torch.long)
        else:
            n_classes = 2
            X = torch.tensor(rng.randn(n_total, hidden_dim), dtype=torch.float32)
            y = torch.tensor(rng.randint(0, 2, size=n_total), dtype=torch.long)

        ctx["train_X"], ctx["train_y"] = X[:n_train], y[:n_train]
        ctx["val_X"], ctx["val_y"] = X[n_train:n_train + n_val], y[n_train:n_train + n_val]
        ctx["test_X"], ctx["test_y"] = X[n_train + n_val:], y[n_train + n_val:]
        ctx["n_classes"] = n_classes
        logger.info("Prepared %d train, %d val, %d test for task '%s'",
                     n_train, n_val, n_test, self._task)
        return {"train": n_train, "val": n_val, "test": n_test, "n_classes": n_classes}

    async def _fine_tune(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Fine-tune with early stopping on validation loss."""
        import torch
        import torch.nn as nn

        hidden_dim = ctx.get("pretrained_checkpoint", {}).get("hidden_dim", 128)
        n_classes = ctx["n_classes"]

        model = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, n_classes),
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=self._lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

        train_X, train_y = ctx["train_X"], ctx["train_y"]
        val_X, val_y = ctx["val_X"], ctx["val_y"]

        best_val_loss = float("inf")
        best_state = None
        patience_counter = 0
        history: list[dict[str, float]] = []

        for epoch in range(self._epochs):
            # training
            model.train()
            perm = torch.randperm(train_X.shape[0])
            epoch_loss = 0.0
            n_batches = 0
            for start in range(0, train_X.shape[0], self._batch_size):
                idx = perm[start : start + self._batch_size]
                logits = model(train_X[idx])
                loss = nn.functional.cross_entropy(logits, train_y[idx])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                n_batches += 1

            avg_train = epoch_loss / max(n_batches, 1)

            # validation
            model.eval()
            with torch.no_grad():
                val_logits = model(val_X)
                val_loss = nn.functional.cross_entropy(val_logits, val_y).item()
                val_pred = val_logits.argmax(dim=1)
                val_acc = (val_pred == val_y).float().mean().item()

            scheduler.step(val_loss)
            history.append({"epoch": epoch, "train_loss": round(avg_train, 6),
                            "val_loss": round(val_loss, 6), "val_acc": round(val_acc, 4)})

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= self._patience:
                logger.info("Early stopping at epoch %d", epoch)
                break

        if best_state:
            model.load_state_dict(best_state)

        ctx["finetuned_model"] = model
        ctx["training_history"] = history
        logger.info("Fine-tuning complete: best val_loss=%.6f", best_val_loss)
        return {"best_val_loss": round(best_val_loss, 6), "epochs_trained": len(history)}

    async def _evaluate(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Evaluate on held-out test set."""
        import torch

        model = ctx["finetuned_model"]
        test_X, test_y = ctx["test_X"], ctx["test_y"]
        n_classes = ctx["n_classes"]

        model.eval()
        with torch.no_grad():
            logits = model(test_X)
            pred = logits.argmax(dim=1)
            accuracy = (pred == test_y).float().mean().item()

            # per-class metrics
            per_class: dict[int, dict[str, float]] = {}
            for c in range(n_classes):
                tp = ((pred == c) & (test_y == c)).sum().item()
                fp = ((pred == c) & (test_y != c)).sum().item()
                fn = ((pred != c) & (test_y == c)).sum().item()
                precision = tp / max(tp + fp, 1)
                recall = tp / max(tp + fn, 1)
                f1 = 2 * precision * recall / max(precision + recall, 1e-9)
                per_class[c] = {"precision": round(precision, 4),
                                "recall": round(recall, 4), "f1": round(f1, 4)}

        macro_f1 = np.mean([v["f1"] for v in per_class.values()])

        metrics = {
            "accuracy": round(accuracy, 4),
            "macro_f1": round(float(macro_f1), 4),
            "per_class": per_class,
        }
        ctx["test_metrics"] = metrics
        logger.info("Test accuracy=%.4f, macro_f1=%.4f", accuracy, macro_f1)
        return metrics

    async def _save_best_model(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Save the best fine-tuned model."""
        import torch

        model = ctx["finetuned_model"]
        metrics = ctx.get("test_metrics", {})
        path = self._model_dir / f"{self._task}_best.pt"
        torch.save({
            "model_state_dict": model.state_dict(),
            "task": self._task,
            "metrics": metrics,
        }, path)
        logger.info("Saved best model to %s", path)
        return {"model_path": str(path)}
