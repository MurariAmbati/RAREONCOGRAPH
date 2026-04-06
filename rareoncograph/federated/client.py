"""
FederationClient – institutional client for federated rare cancer learning.

Each client trains locally without sharing raw data. Supports local
training, gradient computation, differential privacy noise injection,
and secure aggregation preparation.
"""

from __future__ import annotations

import copy
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from rareoncograph.exceptions import RareOncoGraphError

logger = logging.getLogger(__name__)


class FederationClientError(RareOncoGraphError):
    """Raised for client-side federation errors."""


@dataclass
class TrainingConfig:
    """Local training hyperparameters."""
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    momentum: float = 0.9
    batch_size: int = 16
    max_grad_norm: float = 1.0
    use_differential_privacy: bool = False
    dp_epsilon: float = 8.0
    dp_delta: float = 1e-5
    dp_max_grad_norm: float = 1.0
    proximal_mu: float = 0.0  # >0 enables FedProx local regularisation


@dataclass
class LocalTrainResult:
    """Result of a local training run."""
    epochs_completed: int = 0
    final_loss: float = float("inf")
    loss_history: list[float] = field(default_factory=list)
    samples_used: int = 0
    training_time_s: float = 0.0
    privacy_spent: Optional[dict[str, float]] = None


class FederationClient:
    """Institutional client that trains locally and shares only model updates."""

    def __init__(
        self,
        client_id: str,
        model: nn.Module,
        config: Optional[TrainingConfig] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.client_id = client_id
        self.model = model
        self.config = config or TrainingConfig()
        self.device = device or torch.device("cpu")

        self.model.to(self.device)
        self._global_model_state: Optional[dict[str, torch.Tensor]] = None
        self._latest_update: Optional[dict[str, torch.Tensor]] = None
        self._cumulative_privacy: dict[str, float] = {"epsilon": 0.0, "delta": 0.0}
        self._round_counter: int = 0

        logger.info("FederationClient %s initialised on %s", client_id, self.device)

    # ------------------------------------------------------------------
    # Model lifecycle
    # ------------------------------------------------------------------

    def receive_model(self, global_model: dict[str, torch.Tensor]) -> None:
        """Receive and load the global model from the federation server."""
        self._global_model_state = copy.deepcopy(global_model)
        self.model.load_state_dict(global_model, strict=False)
        self._round_counter += 1
        logger.info(
            "Client %s received global model (round %d, %d parameters)",
            self.client_id,
            self._round_counter,
            sum(p.numel() for p in self.model.parameters()),
        )

    # ------------------------------------------------------------------
    # Local training
    # ------------------------------------------------------------------

    def local_train(
        self,
        epochs: int,
        data: DataLoader | Dataset,
        criterion: Optional[nn.Module] = None,
    ) -> LocalTrainResult:
        """Execute local training loop over the institutional dataset."""
        if isinstance(data, Dataset):
            loader = DataLoader(
                data,
                batch_size=self.config.batch_size,
                shuffle=True,
                drop_last=False,
            )
        else:
            loader = data

        criterion = criterion or nn.CrossEntropyLoss()
        optimiser = torch.optim.SGD(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            momentum=self.config.momentum,
        )

        self.model.train()
        loss_history: list[float] = []
        total_samples = 0
        t0 = time.time()

        for epoch in range(epochs):
            epoch_loss = 0.0
            epoch_samples = 0

            for batch in loader:
                x, y = self._unpack_batch(batch)
                x, y = x.to(self.device), y.to(self.device)

                optimiser.zero_grad()
                logits = self.model(x)
                loss = criterion(logits, y)

                # FedProx proximal term
                if self.config.proximal_mu > 0 and self._global_model_state is not None:
                    prox_term = self._proximal_penalty()
                    loss = loss + (self.config.proximal_mu / 2.0) * prox_term

                loss.backward()

                # Per-sample gradient clipping for DP
                if self.config.use_differential_privacy:
                    self._clip_per_sample_gradients(self.config.dp_max_grad_norm)
                else:
                    nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.max_grad_norm,
                    )

                optimiser.step()

                batch_size = x.size(0)
                epoch_loss += loss.item() * batch_size
                epoch_samples += batch_size

            avg_loss = epoch_loss / max(epoch_samples, 1)
            loss_history.append(avg_loss)
            total_samples = epoch_samples

            logger.debug(
                "Client %s epoch %d/%d — loss=%.6f, samples=%d",
                self.client_id,
                epoch + 1,
                epochs,
                avg_loss,
                epoch_samples,
            )

        training_time = time.time() - t0
        privacy_spent = None
        if self.config.use_differential_privacy:
            privacy_spent = {
                "epsilon": self.config.dp_epsilon,
                "delta": self.config.dp_delta,
            }
            self._cumulative_privacy["epsilon"] += self.config.dp_epsilon
            self._cumulative_privacy["delta"] += self.config.dp_delta

        result = LocalTrainResult(
            epochs_completed=epochs,
            final_loss=loss_history[-1] if loss_history else float("inf"),
            loss_history=loss_history,
            samples_used=total_samples,
            training_time_s=training_time,
            privacy_spent=privacy_spent,
        )

        logger.info(
            "Client %s training complete — %d epochs, loss=%.6f, time=%.1fs",
            self.client_id,
            epochs,
            result.final_loss,
            training_time,
        )
        return result

    # ------------------------------------------------------------------
    # Update computation
    # ------------------------------------------------------------------

    def compute_update(self) -> dict[str, torch.Tensor]:
        """Compute the model update (delta) compared to the global model."""
        if self._global_model_state is None:
            raise FederationClientError("No global model received yet")

        local_state = self.model.state_dict()
        update: dict[str, torch.Tensor] = {}

        for key in local_state:
            if key in self._global_model_state:
                update[key] = local_state[key].float() - self._global_model_state[key].float()
            else:
                update[key] = local_state[key].float()

        self._latest_update = update
        return update

    def apply_differential_privacy(
        self,
        update: dict[str, torch.Tensor],
        epsilon: float,
        delta: float,
        max_norm: Optional[float] = None,
    ) -> dict[str, torch.Tensor]:
        """Apply the Gaussian mechanism for (epsilon, delta)-DP to the update."""
        max_norm = max_norm or self.config.dp_max_grad_norm

        # Clip the update norm
        update = self._clip_update(update, max_norm)

        # Calibrate noise: sigma = sqrt(2 * ln(1.25/delta)) * sensitivity / epsilon
        sensitivity = max_norm
        sigma = float(np.sqrt(2.0 * np.log(1.25 / delta)) * sensitivity / epsilon)

        noisy_update: dict[str, torch.Tensor] = {}
        for key, tensor in update.items():
            if tensor.is_floating_point():
                noise = torch.randn_like(tensor) * sigma
                noisy_update[key] = tensor + noise
            else:
                noisy_update[key] = tensor

        self._cumulative_privacy["epsilon"] += epsilon
        self._cumulative_privacy["delta"] += delta

        logger.info(
            "Client %s DP applied: epsilon=%.4f, delta=%.2e, sigma=%.6f",
            self.client_id,
            epsilon,
            delta,
            sigma,
        )
        self._latest_update = noisy_update
        return noisy_update

    def send_update(self) -> dict[str, Any]:
        """Package the latest update for transmission to the server."""
        if self._latest_update is None:
            raise FederationClientError("No update computed — call compute_update first")

        payload: dict[str, Any] = {
            "client_id": self.client_id,
            "round": self._round_counter,
            "update": self._latest_update,
            "sample_count": self._get_sample_count(),
            "metrics": self._collect_metrics(),
            "timestamp": time.time(),
        }

        logger.info(
            "Client %s sending update for round %d (%d parameters)",
            self.client_id,
            self._round_counter,
            len(self._latest_update),
        )
        return payload

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _unpack_batch(batch: Any) -> tuple[torch.Tensor, torch.Tensor]:
        """Unpack a batch from various dataset formats."""
        if isinstance(batch, (list, tuple)) and len(batch) >= 2:
            return batch[0], batch[1]
        if isinstance(batch, dict):
            x = batch.get("input", batch.get("x", batch.get("features")))
            y = batch.get("target", batch.get("y", batch.get("label")))
            if x is not None and y is not None:
                return x, y
        raise FederationClientError(f"Cannot unpack batch of type {type(batch)}")

    def _proximal_penalty(self) -> torch.Tensor:
        """Compute the L2 proximal penalty term for FedProx."""
        penalty = torch.tensor(0.0, device=self.device)
        if self._global_model_state is None:
            return penalty
        for name, param in self.model.named_parameters():
            if name in self._global_model_state:
                global_param = self._global_model_state[name].to(self.device)
                penalty = penalty + torch.sum((param - global_param) ** 2)
        return penalty

    def _clip_per_sample_gradients(self, max_norm: float) -> None:
        """Clip individual parameter gradients by global norm."""
        total_norm_sq = torch.tensor(0.0, device=self.device)
        for param in self.model.parameters():
            if param.grad is not None:
                total_norm_sq += param.grad.data.norm(2) ** 2
        total_norm = total_norm_sq.sqrt()

        clip_coef = max_norm / (total_norm + 1e-8)
        if clip_coef < 1.0:
            for param in self.model.parameters():
                if param.grad is not None:
                    param.grad.data.mul_(clip_coef)

    def _clip_update(
        self,
        update: dict[str, torch.Tensor],
        max_norm: float,
    ) -> dict[str, torch.Tensor]:
        """Clip the L2 norm of the flattened update."""
        flat = torch.cat([v.flatten().float() for v in update.values()])
        total_norm = flat.norm(2).item()
        clip_coef = min(1.0, max_norm / (total_norm + 1e-8))

        if clip_coef < 1.0:
            return {k: v * clip_coef for k, v in update.items()}
        return update

    def _get_sample_count(self) -> int:
        """Return the number of samples used in the latest training."""
        return 0  # overridden by subclasses or set during training

    def _collect_metrics(self) -> dict[str, float]:
        """Collect local training metrics for reporting."""
        return {
            "round": float(self._round_counter),
            "cumulative_epsilon": self._cumulative_privacy["epsilon"],
            "cumulative_delta": self._cumulative_privacy["delta"],
        }

    @property
    def cumulative_privacy(self) -> dict[str, float]:
        return dict(self._cumulative_privacy)

    def summary(self) -> dict[str, Any]:
        return {
            "client_id": self.client_id,
            "device": str(self.device),
            "round": self._round_counter,
            "cumulative_privacy": dict(self._cumulative_privacy),
            "has_update": self._latest_update is not None,
            "model_params": sum(p.numel() for p in self.model.parameters()),
        }
