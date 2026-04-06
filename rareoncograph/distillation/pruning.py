"""
Structured and unstructured model pruning.

Implements magnitude-based pruning, gradient-based importance scoring,
gradual pruning schedules, and the Lottery Ticket Hypothesis workflow
for GNN and deep-learning models.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.prune as prune
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset

from rareoncograph.exceptions import RareOncoGraphError

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------

@dataclass
class PruningResult:
    """Outcome of a pruning operation."""
    model: nn.Module
    original_params: int = 0
    remaining_params: int = 0
    sparsity: float = 0.0
    accuracy_before: float = 0.0
    accuracy_after: float = 0.0
    accuracy_retrained: float = 0.0


@dataclass
class LotteryTicketResult:
    """Outcome of lottery ticket hypothesis iterations."""
    winning_ticket: nn.Module | None = None
    masks: dict[str, torch.Tensor] = field(default_factory=dict)
    iteration_results: list[PruningResult] = field(default_factory=list)
    best_iteration: int = 0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _count_nonzero(model: nn.Module) -> int:
    total = 0
    for p in model.parameters():
        total += p.data.nonzero().size(0)
    return total


def _count_total(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def _accuracy(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    with torch.no_grad():
        logits = model(x)
        preds = logits.argmax(dim=-1)
    return (preds == y).float().mean().item()


def _retrain(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    epochs: int = 20,
    lr: float = 1e-3,
    batch_size: int = 64,
) -> nn.Module:
    """Retrain (fine-tune) model after pruning."""
    model.train()
    dataset = TensorDataset(x, y)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optimiser = Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)

    for _ in range(epochs):
        for xb, yb in loader:
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
    return model


# ---------------------------------------------------------------------------
# ModelPruner
# ---------------------------------------------------------------------------

class ModelPruner:
    """Model pruning toolkit with multiple strategies.

    Parameters
    ----------
    device : str
        Torch device identifier.
    retrain_epochs : int
        Default number of fine-tuning epochs after pruning.
    learning_rate : float
        Optimiser LR for retraining.
    """

    def __init__(
        self,
        device: str = "cpu",
        retrain_epochs: int = 20,
        learning_rate: float = 1e-3,
    ) -> None:
        self.device = torch.device(device)
        self.retrain_epochs = retrain_epochs
        self.lr = learning_rate

    # -- magnitude pruning --------------------------------------------------

    def magnitude_prune(
        self,
        model: nn.Module,
        sparsity: float,
        data: Optional[dict[str, torch.Tensor]] = None,
        retrain: bool = True,
    ) -> PruningResult:
        """Global unstructured magnitude pruning.

        Removes the lowest-magnitude weights globally across all layers.
        """
        model = copy.deepcopy(model).to(self.device)
        result = PruningResult(model=model, original_params=_count_total(model))

        if data is not None:
            x, y = data["x"].to(self.device), data["y"].to(self.device)
            result.accuracy_before = _accuracy(model, x, y)

        # collect (module, "weight") pairs for all Linear / Conv layers
        params_to_prune: list[tuple[nn.Module, str]] = []
        for mod in model.modules():
            if isinstance(mod, (nn.Linear, nn.Conv1d, nn.Conv2d)):
                params_to_prune.append((mod, "weight"))

        if not params_to_prune:
            logger.warning("No prunable layers found in model.")
            return result

        prune.global_unstructured(
            params_to_prune,
            pruning_method=prune.L1Unstructured,
            amount=sparsity,
        )

        # make pruning permanent
        for mod, name in params_to_prune:
            prune.remove(mod, name)

        result.remaining_params = _count_nonzero(model)
        result.sparsity = 1.0 - result.remaining_params / max(result.original_params, 1)
        logger.info(
            "Magnitude pruning: sparsity=%.2f%%  params %d -> %d",
            result.sparsity * 100, result.original_params, result.remaining_params,
        )

        if data is not None:
            result.accuracy_after = _accuracy(model, x, y)
            if retrain:
                _retrain(model, x, y, epochs=self.retrain_epochs, lr=self.lr)
                result.accuracy_retrained = _accuracy(model, x, y)

        result.model = model
        return result

    # -- structured pruning ------------------------------------------------

    def structured_prune(
        self,
        model: nn.Module,
        sparsity: float,
        dim: int = 0,
        norm: int = 2,
        data: Optional[dict[str, torch.Tensor]] = None,
        retrain: bool = True,
    ) -> PruningResult:
        """Per-layer structured (channel / neuron) pruning.

        Removes entire output channels / neurons based on their Ln norm.
        """
        model = copy.deepcopy(model).to(self.device)
        result = PruningResult(model=model, original_params=_count_total(model))

        if data is not None:
            x, y = data["x"].to(self.device), data["y"].to(self.device)
            result.accuracy_before = _accuracy(model, x, y)

        for mod in model.modules():
            if isinstance(mod, (nn.Linear, nn.Conv1d, nn.Conv2d)):
                prune.ln_structured(mod, name="weight", amount=sparsity, n=norm, dim=dim)
                prune.remove(mod, "weight")

        result.remaining_params = _count_nonzero(model)
        result.sparsity = 1.0 - result.remaining_params / max(result.original_params, 1)
        logger.info(
            "Structured pruning: sparsity=%.2f%%  params %d -> %d",
            result.sparsity * 100, result.original_params, result.remaining_params,
        )

        if data is not None:
            result.accuracy_after = _accuracy(model, x, y)
            if retrain:
                _retrain(model, x, y, epochs=self.retrain_epochs, lr=self.lr)
                result.accuracy_retrained = _accuracy(model, x, y)

        result.model = model
        return result

    # -- gradual pruning schedule ------------------------------------------

    def gradual_pruning_schedule(
        self,
        model: nn.Module,
        data: dict[str, torch.Tensor],
        initial_sparsity: float = 0.0,
        final_sparsity: float = 0.9,
        steps: int = 10,
        retrain_epochs_per_step: int = 10,
    ) -> list[PruningResult]:
        """Cubic gradual pruning schedule (Zhu & Gupta 2017).

        Prunes in *steps* increments with retraining between each.
        """
        x = data["x"].to(self.device)
        y = data["y"].to(self.device)
        model = copy.deepcopy(model).to(self.device)
        results: list[PruningResult] = []

        for step in range(steps):
            t = step / max(steps - 1, 1)
            # cubic schedule
            current_sparsity = final_sparsity + (initial_sparsity - final_sparsity) * ((1 - t) ** 3)
            logger.info("Gradual pruning step %d/%d  target_sparsity=%.3f", step + 1, steps, current_sparsity)

            params_to_prune: list[tuple[nn.Module, str]] = []
            for mod in model.modules():
                if isinstance(mod, (nn.Linear, nn.Conv1d, nn.Conv2d)):
                    params_to_prune.append((mod, "weight"))

            if params_to_prune:
                prune.global_unstructured(
                    params_to_prune,
                    pruning_method=prune.L1Unstructured,
                    amount=current_sparsity,
                )
                for mod, name in params_to_prune:
                    prune.remove(mod, name)

            _retrain(model, x, y, epochs=retrain_epochs_per_step, lr=self.lr)

            acc = _accuracy(model, x, y)
            res = PruningResult(
                model=model,
                original_params=_count_total(model),
                remaining_params=_count_nonzero(model),
                sparsity=current_sparsity,
                accuracy_retrained=acc,
            )
            results.append(res)

        return results

    # -- lottery ticket hypothesis -----------------------------------------

    def lottery_ticket(
        self,
        model: nn.Module,
        data: dict[str, torch.Tensor],
        iterations: int = 5,
        prune_rate: float = 0.2,
        train_epochs: int = 30,
    ) -> LotteryTicketResult:
        """Iterative magnitude pruning with weight rewinding.

        Each iteration prunes *prune_rate* of surviving weights, rewinds
        to initial weights, and retrains from scratch with the current mask.
        """
        x = data["x"].to(self.device)
        y = data["y"].to(self.device)

        # snapshot initial weights
        initial_state = copy.deepcopy(model.state_dict())
        model = model.to(self.device)

        lt_result = LotteryTicketResult()
        masks: dict[str, torch.Tensor] = {}

        # initialise masks to all-ones
        for name, param in model.named_parameters():
            if "weight" in name:
                masks[name] = torch.ones_like(param, dtype=torch.bool)

        best_acc = 0.0

        for it in range(iterations):
            # rewind to initial weights and apply current mask
            model.load_state_dict(initial_state, strict=False)
            model = model.to(self.device)
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name in masks:
                        param.mul_(masks[name].float())

            # train from scratch (masked)
            model.train()
            dataset = TensorDataset(x, y)
            loader = DataLoader(dataset, batch_size=64, shuffle=True)
            optimiser = Adam(model.parameters(), lr=self.lr)

            for _ep in range(train_epochs):
                for xb, yb in loader:
                    logits = model(xb)
                    loss = F.cross_entropy(logits, yb)
                    optimiser.zero_grad()
                    loss.backward()
                    # zero grad on pruned weights
                    with torch.no_grad():
                        for name, param in model.named_parameters():
                            if name in masks:
                                param.grad.mul_(masks[name].float())
                    optimiser.step()
                    # re-zero pruned weights
                    with torch.no_grad():
                        for name, param in model.named_parameters():
                            if name in masks:
                                param.mul_(masks[name].float())

            acc = _accuracy(model, x, y)
            n_alive = sum(m.sum().item() for m in masks.values())
            n_total = sum(m.numel() for m in masks.values())
            sparsity = 1.0 - n_alive / max(n_total, 1)

            res = PruningResult(
                model=copy.deepcopy(model),
                original_params=int(n_total),
                remaining_params=int(n_alive),
                sparsity=sparsity,
                accuracy_retrained=acc,
            )
            lt_result.iteration_results.append(res)
            logger.info(
                "Lottery ticket iter %d/%d  sparsity=%.2f%%  acc=%.4f",
                it + 1, iterations, sparsity * 100, acc,
            )

            if acc >= best_acc:
                best_acc = acc
                lt_result.best_iteration = it
                lt_result.winning_ticket = copy.deepcopy(model)
                lt_result.masks = copy.deepcopy(masks)

            # prune lowest-magnitude surviving weights
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name not in masks:
                        continue
                    alive = masks[name]
                    weight_mag = param.abs() * alive.float()
                    alive_vals = weight_mag[alive]
                    if alive_vals.numel() == 0:
                        continue
                    n_to_prune = int(alive_vals.numel() * prune_rate)
                    if n_to_prune == 0:
                        continue
                    threshold = alive_vals.kthvalue(n_to_prune).values.item()
                    new_mask = (weight_mag > threshold) | (~alive)
                    masks[name] = alive & new_mask

        return lt_result

    # -- evaluation helper -------------------------------------------------

    def evaluate_pruned(
        self,
        original_model: nn.Module,
        pruned_model: nn.Module,
        data: dict[str, torch.Tensor],
    ) -> dict[str, Any]:
        """Compare original and pruned models on accuracy and size."""
        x = data["x"].to(self.device)
        y = data["y"].to(self.device)

        orig_acc = _accuracy(original_model.to(self.device), x, y)
        pruned_acc = _accuracy(pruned_model.to(self.device), x, y)
        orig_params = _count_total(original_model)
        pruned_nonzero = _count_nonzero(pruned_model)

        return {
            "original_accuracy": orig_acc,
            "pruned_accuracy": pruned_acc,
            "accuracy_drop": orig_acc - pruned_acc,
            "original_params": orig_params,
            "pruned_nonzero_params": pruned_nonzero,
            "sparsity": 1.0 - pruned_nonzero / max(orig_params, 1),
            "compression_ratio": orig_params / max(pruned_nonzero, 1),
        }
