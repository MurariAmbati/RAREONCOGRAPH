"""
FederationServer – central aggregation server for federated learning.

Manages client registration, round orchestration, model distribution,
gradient aggregation. Implements FedAvg, FedProx, FedBN (batch norm
personalisation). Handles heterogeneous data (non-IID rare cancer
distributions).
"""

from __future__ import annotations

import copy
import logging
import time
from dataclasses import dataclass, field
from enum import Enum, unique
from typing import Any, Optional
from uuid import uuid4

import numpy as np
import torch
import torch.nn as nn

from rareoncograph.exceptions import RareOncoGraphError

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Supporting types
# ---------------------------------------------------------------------------

@unique
class AggregationStrategy(str, Enum):
    FEDAVG = "fedavg"
    FEDPROX = "fedprox"
    FEDBN = "fedbn"


@dataclass
class ClientMetadata:
    client_id: str
    institution_name: str = ""
    sample_count: int = 0
    class_distribution: dict[str, int] = field(default_factory=dict)
    device_capabilities: dict[str, Any] = field(default_factory=dict)
    registered_at: float = field(default_factory=time.time)
    last_heartbeat: float = field(default_factory=time.time)
    rounds_participated: int = 0
    is_active: bool = True


@dataclass
class RoundState:
    round_id: str = field(default_factory=lambda: uuid4().hex[:12])
    round_number: int = 0
    started_at: float = field(default_factory=time.time)
    participants: list[str] = field(default_factory=list)
    received_updates: dict[str, dict[str, torch.Tensor]] = field(default_factory=dict)
    sample_counts: dict[str, int] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    is_complete: bool = False


@dataclass
class ConvergenceState:
    loss_history: list[float] = field(default_factory=list)
    metric_history: list[float] = field(default_factory=list)
    best_metric: float = float("inf")
    patience_counter: int = 0


class FederationServerError(RareOncoGraphError):
    """Raised for federation server errors."""


# ---------------------------------------------------------------------------
# FederationServer
# ---------------------------------------------------------------------------

class FederationServer:
    """Central aggregation server for federated rare cancer learning."""

    def __init__(
        self,
        global_model: nn.Module,
        strategy: AggregationStrategy = AggregationStrategy.FEDAVG,
        min_clients: int = 2,
        max_rounds: int = 200,
        fraction_fit: float = 1.0,
        mu: float = 0.01,
        convergence_patience: int = 10,
        convergence_tol: float = 1e-4,
    ) -> None:
        self.global_model = global_model
        self.strategy = strategy
        self.min_clients = min_clients
        self.max_rounds = max_rounds
        self.fraction_fit = fraction_fit
        self.mu = mu
        self.convergence_patience = convergence_patience
        self.convergence_tol = convergence_tol

        self._clients: dict[str, ClientMetadata] = {}
        self._current_round: Optional[RoundState] = None
        self._round_counter: int = 0
        self._convergence = ConvergenceState()
        self._round_history: list[dict[str, Any]] = []
        self._bn_layers: dict[str, dict[str, torch.Tensor]] = {}

        logger.info(
            "FederationServer initialised – strategy=%s, min_clients=%d, max_rounds=%d",
            strategy.value,
            min_clients,
            max_rounds,
        )

    # ------------------------------------------------------------------
    # Client management
    # ------------------------------------------------------------------

    def register_client(self, client_id: str, metadata: dict[str, Any]) -> ClientMetadata:
        """Register a new institutional client with the federation."""
        if client_id in self._clients:
            logger.warning("Client %s already registered – updating metadata", client_id)
            existing = self._clients[client_id]
            existing.sample_count = metadata.get("sample_count", existing.sample_count)
            existing.class_distribution = metadata.get("class_distribution", existing.class_distribution)
            existing.device_capabilities = metadata.get("device_capabilities", existing.device_capabilities)
            existing.last_heartbeat = time.time()
            return existing

        cm = ClientMetadata(
            client_id=client_id,
            institution_name=metadata.get("institution_name", ""),
            sample_count=metadata.get("sample_count", 0),
            class_distribution=metadata.get("class_distribution", {}),
            device_capabilities=metadata.get("device_capabilities", {}),
        )
        self._clients[client_id] = cm
        logger.info("Client %s registered (samples=%d)", client_id, cm.sample_count)
        return cm

    def deregister_client(self, client_id: str) -> None:
        if client_id in self._clients:
            self._clients[client_id].is_active = False
            logger.info("Client %s deregistered", client_id)

    def active_clients(self) -> list[ClientMetadata]:
        return [c for c in self._clients.values() if c.is_active]

    # ------------------------------------------------------------------
    # Round orchestration
    # ------------------------------------------------------------------

    def _select_participants(self) -> list[str]:
        """Select a subset of active clients for the current round."""
        active = self.active_clients()
        if len(active) < self.min_clients:
            raise FederationServerError(
                f"Not enough active clients: {len(active)} < {self.min_clients}",
            )
        n_select = max(self.min_clients, int(len(active) * self.fraction_fit))
        rng = np.random.default_rng()
        indices = rng.choice(len(active), size=min(n_select, len(active)), replace=False)
        return [active[i].client_id for i in indices]

    def start_round(self) -> RoundState:
        """Initiate a new federated learning round."""
        if self._current_round is not None and not self._current_round.is_complete:
            raise FederationServerError("Previous round still in progress")

        self._round_counter += 1
        participants = self._select_participants()

        self._current_round = RoundState(
            round_number=self._round_counter,
            participants=participants,
        )
        for pid in participants:
            self._clients[pid].rounds_participated += 1

        logger.info(
            "Round %d started — %d participants: %s",
            self._round_counter,
            len(participants),
            participants,
        )
        return self._current_round

    def broadcast_model(self) -> dict[str, torch.Tensor]:
        """Return the current global model state dict for distribution to clients."""
        state = copy.deepcopy(self.global_model.state_dict())

        if self.strategy == AggregationStrategy.FEDBN:
            bn_keys = {
                k for k in state
                if "bn" in k.lower() or "batch_norm" in k.lower()
                or "running_mean" in k or "running_var" in k or "num_batches_tracked" in k
            }
            state = {k: v for k, v in state.items() if k not in bn_keys}
            logger.debug("FedBN: excluded %d batch-norm keys from broadcast", len(bn_keys))

        return state

    # ------------------------------------------------------------------
    # Aggregation
    # ------------------------------------------------------------------

    def receive_update(
        self,
        client_id: str,
        update: dict[str, torch.Tensor],
        sample_count: int,
        metrics: Optional[dict[str, float]] = None,
    ) -> None:
        """Receive a model update from one client."""
        if self._current_round is None:
            raise FederationServerError("No round in progress")
        if client_id not in self._current_round.participants:
            raise FederationServerError(f"Client {client_id} not a participant this round")

        self._current_round.received_updates[client_id] = update
        self._current_round.sample_counts[client_id] = sample_count
        if metrics:
            for k, v in metrics.items():
                self._current_round.metrics[f"{client_id}/{k}"] = v

        logger.info(
            "Round %d: received update from %s (samples=%d, %d/%d collected)",
            self._current_round.round_number,
            client_id,
            sample_count,
            len(self._current_round.received_updates),
            len(self._current_round.participants),
        )

    def aggregate_updates(
        self,
        client_updates: Optional[dict[str, dict[str, torch.Tensor]]] = None,
    ) -> dict[str, torch.Tensor]:
        """Aggregate client updates using the configured strategy."""
        if self._current_round is None:
            raise FederationServerError("No round in progress")

        updates = client_updates or self._current_round.received_updates
        sample_counts = self._current_round.sample_counts

        if not updates:
            raise FederationServerError("No updates to aggregate")

        if self.strategy == AggregationStrategy.FEDAVG:
            aggregated = self._fedavg(updates, sample_counts)
        elif self.strategy == AggregationStrategy.FEDPROX:
            aggregated = self._fedprox(updates, sample_counts)
        elif self.strategy == AggregationStrategy.FEDBN:
            aggregated = self._fedbn(updates, sample_counts)
        else:
            raise FederationServerError(f"Unknown strategy: {self.strategy}")

        self.global_model.load_state_dict(aggregated, strict=False)

        round_loss = float(np.mean([
            v for k, v in self._current_round.metrics.items() if "loss" in k
        ])) if any("loss" in k for k in self._current_round.metrics) else 0.0
        self._convergence.loss_history.append(round_loss)

        self._current_round.is_complete = True
        self._round_history.append({
            "round": self._current_round.round_number,
            "participants": list(self._current_round.participants),
            "metrics": dict(self._current_round.metrics),
            "loss": round_loss,
        })

        logger.info("Round %d aggregation complete (loss=%.6f)", self._round_counter, round_loss)
        return aggregated

    # ------------------------------------------------------------------
    # Strategy implementations
    # ------------------------------------------------------------------

    def _fedavg(
        self,
        updates: dict[str, dict[str, torch.Tensor]],
        sample_counts: dict[str, int],
    ) -> dict[str, torch.Tensor]:
        """Federated Averaging weighted by sample count."""
        total_samples = sum(sample_counts.get(cid, 1) for cid in updates)
        if total_samples == 0:
            total_samples = len(updates)

        keys = list(next(iter(updates.values())).keys())
        aggregated: dict[str, torch.Tensor] = {}

        for key in keys:
            weighted_sum = torch.zeros_like(next(iter(updates.values()))[key], dtype=torch.float64)
            for cid, upd in updates.items():
                w = sample_counts.get(cid, 1) / total_samples
                weighted_sum += upd[key].double() * w
            aggregated[key] = weighted_sum.to(next(iter(updates.values()))[key].dtype)

        return aggregated

    def _fedprox(
        self,
        updates: dict[str, dict[str, torch.Tensor]],
        sample_counts: dict[str, int],
    ) -> dict[str, torch.Tensor]:
        """FedProx: FedAvg + proximal regularisation penalty tracked per client."""
        aggregated = self._fedavg(updates, sample_counts)
        global_state = self.global_model.state_dict()

        for key in aggregated:
            if key in global_state and aggregated[key].is_floating_point():
                diff = aggregated[key].float() - global_state[key].float()
                aggregated[key] = (
                    aggregated[key].float() - self.mu * diff
                ).to(aggregated[key].dtype)

        return aggregated

    def _fedbn(
        self,
        updates: dict[str, dict[str, torch.Tensor]],
        sample_counts: dict[str, int],
    ) -> dict[str, torch.Tensor]:
        """FedBN: aggregate everything except batch-norm statistics."""
        non_bn_updates: dict[str, dict[str, torch.Tensor]] = {}
        for cid, upd in updates.items():
            non_bn: dict[str, torch.Tensor] = {}
            bn_local: dict[str, torch.Tensor] = {}
            for k, v in upd.items():
                is_bn = (
                    "bn" in k.lower()
                    or "batch_norm" in k.lower()
                    or "running_mean" in k
                    or "running_var" in k
                    or "num_batches_tracked" in k
                )
                if is_bn:
                    bn_local[k] = v
                else:
                    non_bn[k] = v
            non_bn_updates[cid] = non_bn
            self._bn_layers[cid] = bn_local

        aggregated = self._fedavg(non_bn_updates, sample_counts)

        current_state = self.global_model.state_dict()
        for k, v in current_state.items():
            if k not in aggregated:
                aggregated[k] = v

        return aggregated

    def get_client_bn(self, client_id: str) -> dict[str, torch.Tensor]:
        """Retrieve personalised batch-norm statistics for a specific client."""
        return self._bn_layers.get(client_id, {})

    # ------------------------------------------------------------------
    # Convergence
    # ------------------------------------------------------------------

    def check_convergence(self) -> bool:
        """Check whether federated training has converged."""
        history = self._convergence.loss_history
        if len(history) < 2:
            return False

        improvement = history[-2] - history[-1]
        if improvement < self.convergence_tol:
            self._convergence.patience_counter += 1
        else:
            self._convergence.patience_counter = 0
            if history[-1] < self._convergence.best_metric:
                self._convergence.best_metric = history[-1]

        converged = self._convergence.patience_counter >= self.convergence_patience
        if converged:
            logger.info(
                "Convergence detected after %d rounds (patience=%d, tol=%.2e)",
                self._round_counter,
                self.convergence_patience,
                self.convergence_tol,
            )
        return converged

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    @property
    def round_number(self) -> int:
        return self._round_counter

    @property
    def num_registered_clients(self) -> int:
        return len(self._clients)

    def get_round_history(self) -> list[dict[str, Any]]:
        return list(self._round_history)

    def get_global_state(self) -> dict[str, torch.Tensor]:
        return copy.deepcopy(self.global_model.state_dict())

    def summary(self) -> dict[str, Any]:
        """Return a summary of the server state."""
        return {
            "strategy": self.strategy.value,
            "round": self._round_counter,
            "max_rounds": self.max_rounds,
            "registered_clients": len(self._clients),
            "active_clients": len(self.active_clients()),
            "total_samples": sum(c.sample_count for c in self._clients.values()),
            "converged": self.check_convergence() if self._round_counter > 1 else False,
            "best_loss": self._convergence.best_metric,
        }
