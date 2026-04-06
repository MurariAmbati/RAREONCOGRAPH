"""
FederatedAggregator – pluggable aggregation strategies.

Implements FedAvg, FedProx, FedMA (matched averaging), SCAFFOLD
(control variates for variance reduction), robust aggregation,
and personalized FL via meta-learning (Reptile-style).
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn

from rareoncograph.exceptions import RareOncoGraphError

logger = logging.getLogger(__name__)


class AggregationError(RareOncoGraphError):
    """Raised when aggregation fails."""


@dataclass
class ScaffoldState:
    """Persistent SCAFFOLD control variates for each client."""
    server_control: dict[str, torch.Tensor] = field(default_factory=dict)
    client_controls: dict[str, dict[str, torch.Tensor]] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# FederatedAggregator
# ---------------------------------------------------------------------------


class FederatedAggregator:
    """Pluggable aggregation engine with multiple FL strategies."""

    def __init__(self, device: Optional[torch.device] = None) -> None:
        self.device = device or torch.device("cpu")
        self._scaffold_state = ScaffoldState()
        self._round_counter: int = 0
        logger.info("FederatedAggregator initialised on %s", self.device)

    # ------------------------------------------------------------------
    # FedAvg
    # ------------------------------------------------------------------

    def fedavg(
        self,
        updates: dict[str, dict[str, torch.Tensor]],
        weights: Optional[dict[str, float]] = None,
    ) -> dict[str, torch.Tensor]:
        """Weighted average of client model updates (FedAvg).

        Parameters
        ----------
        updates : mapping client_id -> state_dict
        weights : mapping client_id -> weight (e.g. sample count).
                  If *None*, uniform weighting is used.
        """
        if not updates:
            raise AggregationError("No updates provided for FedAvg")

        client_ids = list(updates.keys())
        if weights is None:
            weights = {cid: 1.0 for cid in client_ids}

        total_weight = sum(weights.get(cid, 1.0) for cid in client_ids)
        if total_weight == 0:
            total_weight = float(len(client_ids))

        keys = list(updates[client_ids[0]].keys())
        aggregated: dict[str, torch.Tensor] = {}

        for key in keys:
            stacked = torch.zeros_like(
                updates[client_ids[0]][key], dtype=torch.float64, device=self.device,
            )
            for cid in client_ids:
                w = weights.get(cid, 1.0) / total_weight
                stacked += updates[cid][key].to(self.device).double() * w
            aggregated[key] = stacked.to(updates[client_ids[0]][key].dtype)

        self._round_counter += 1
        logger.info("FedAvg aggregation — %d clients, %d params", len(client_ids), len(keys))
        return aggregated

    # ------------------------------------------------------------------
    # FedProx (proximal term)
    # ------------------------------------------------------------------

    def fedprox(
        self,
        updates: dict[str, dict[str, torch.Tensor]],
        global_model: dict[str, torch.Tensor],
        mu: float = 0.01,
        weights: Optional[dict[str, float]] = None,
    ) -> dict[str, torch.Tensor]:
        """FedProx: FedAvg + server-side proximal correction.

        Adds ``-mu * (aggregated - global)`` to pull the aggregated
        model back toward the global model, reducing client drift.
        """
        aggregated = self.fedavg(updates, weights)

        corrected: dict[str, torch.Tensor] = {}
        for key in aggregated:
            agg = aggregated[key].float()
            if key in global_model and agg.is_floating_point():
                glob = global_model[key].to(self.device).float()
                corrected[key] = (agg - mu * (agg - glob)).to(aggregated[key].dtype)
            else:
                corrected[key] = aggregated[key]

        logger.info("FedProx aggregation — mu=%.4f", mu)
        return corrected

    # ------------------------------------------------------------------
    # SCAFFOLD (control variates for variance reduction)
    # ------------------------------------------------------------------

    def scaffold(
        self,
        updates: dict[str, dict[str, torch.Tensor]],
        control_variates: dict[str, dict[str, torch.Tensor]],
        global_model: dict[str, torch.Tensor],
        server_lr: float = 1.0,
        weights: Optional[dict[str, float]] = None,
    ) -> dict[str, torch.Tensor]:
        """SCAFFOLD aggregation with control variates.

        Each client sends its model delta *and* a control variate delta.
        The server applies the aggregated control variate correction.

        Parameters
        ----------
        updates : client_id -> model delta
        control_variates : client_id -> new client control variate c_i
        global_model : current global model state_dict
        server_lr : step size for applying the aggregated delta
        """
        if not updates:
            raise AggregationError("No updates for SCAFFOLD")

        client_ids = list(updates.keys())
        n = len(client_ids)
        if weights is None:
            weights = {cid: 1.0 / n for cid in client_ids}

        total_w = sum(weights.get(cid, 1.0 / n) for cid in client_ids)
        keys = list(updates[client_ids[0]].keys())

        # Aggregate model deltas
        agg_delta: dict[str, torch.Tensor] = {}
        for key in keys:
            delta = torch.zeros_like(
                updates[client_ids[0]][key], dtype=torch.float64, device=self.device,
            )
            for cid in client_ids:
                w = weights.get(cid, 1.0 / n) / total_w
                delta += updates[cid][key].to(self.device).double() * w
            agg_delta[key] = delta

        # Update server control variate
        if not self._scaffold_state.server_control:
            self._scaffold_state.server_control = {
                k: torch.zeros_like(v) for k, v in agg_delta.items()
            }

        for key in keys:
            old_sc = self._scaffold_state.server_control.get(
                key, torch.zeros_like(agg_delta[key]),
            )
            cv_delta = torch.zeros_like(agg_delta[key])
            for cid in client_ids:
                new_ci = control_variates.get(cid, {}).get(key)
                old_ci = self._scaffold_state.client_controls.get(cid, {}).get(key)
                if new_ci is not None and old_ci is not None:
                    cv_delta += (new_ci.to(self.device).double() - old_ci.to(self.device).double()) / n
                elif new_ci is not None:
                    cv_delta += new_ci.to(self.device).double() / n
            self._scaffold_state.server_control[key] = old_sc + cv_delta

        # Store new client controls
        for cid in client_ids:
            if cid in control_variates:
                self._scaffold_state.client_controls[cid] = {
                    k: v.to(self.device) for k, v in control_variates[cid].items()
                }

        # Apply correction: new_global = global + lr * agg_delta
        new_global: dict[str, torch.Tensor] = {}
        for key in keys:
            g = global_model[key].to(self.device).double()
            new_global[key] = (g + server_lr * agg_delta[key]).to(global_model[key].dtype)

        logger.info("SCAFFOLD aggregation — %d clients, server_lr=%.4f", n, server_lr)
        return new_global

    # ------------------------------------------------------------------
    # Robust aggregation (trimmed mean / coordinate-wise median)
    # ------------------------------------------------------------------

    def robust_aggregate(
        self,
        updates: dict[str, dict[str, torch.Tensor]],
        trim_fraction: float = 0.1,
        method: str = "trimmed_mean",
    ) -> dict[str, torch.Tensor]:
        """Byzantine-robust aggregation.

        Supports:
          * ``trimmed_mean`` – trim the top/bottom *trim_fraction* of
            values in each coordinate before averaging.
          * ``median`` – coordinate-wise median.
        """
        if not updates:
            raise AggregationError("No updates for robust aggregation")
        if method not in ("trimmed_mean", "median"):
            raise AggregationError(f"Unknown robust method: {method}")

        client_ids = list(updates.keys())
        keys = list(updates[client_ids[0]].keys())
        n = len(client_ids)

        aggregated: dict[str, torch.Tensor] = {}
        for key in keys:
            tensors = torch.stack([
                updates[cid][key].to(self.device).float() for cid in client_ids
            ], dim=0)

            if method == "median":
                aggregated[key] = tensors.median(dim=0).values
            else:
                # Trimmed mean
                k_trim = max(1, int(n * trim_fraction))
                if n - 2 * k_trim < 1:
                    aggregated[key] = tensors.mean(dim=0)
                else:
                    sorted_t, _ = tensors.sort(dim=0)
                    trimmed = sorted_t[k_trim: n - k_trim]
                    aggregated[key] = trimmed.mean(dim=0)

            aggregated[key] = aggregated[key].to(updates[client_ids[0]][key].dtype)

        logger.info(
            "Robust aggregation (%s) — %d clients, trim=%.2f",
            method,
            n,
            trim_fraction,
        )
        return aggregated

    # ------------------------------------------------------------------
    # Federated Matched Averaging (FedMA)
    # ------------------------------------------------------------------

    def fedma(
        self,
        updates: dict[str, dict[str, torch.Tensor]],
        layer_matching: Optional[dict[str, list[list[int]]]] = None,
        weights: Optional[dict[str, float]] = None,
    ) -> dict[str, torch.Tensor]:
        """Federated Matched Averaging (FedMA).

        For layers with neuron permutation symmetry, first align
        neurons across clients using greedy matching, then average.
        Falls back to FedAvg for layers without matching info.
        """
        if layer_matching is None:
            logger.info("FedMA: no layer matching provided – falling back to FedAvg")
            return self.fedavg(updates, weights)

        client_ids = list(updates.keys())
        if weights is None:
            weights = {cid: 1.0 for cid in client_ids}
        total_w = sum(weights.get(cid, 1.0) for cid in client_ids)

        aggregated: dict[str, torch.Tensor] = {}
        all_keys = list(updates[client_ids[0]].keys())

        for key in all_keys:
            if key in layer_matching:
                permutations = layer_matching[key]
                aligned: list[torch.Tensor] = []
                for idx, cid in enumerate(client_ids):
                    perm = permutations[idx] if idx < len(permutations) else list(range(updates[cid][key].size(0)))
                    perm_idx = torch.tensor(perm, dtype=torch.long, device=self.device)
                    t = updates[cid][key].to(self.device).float()
                    if t.dim() >= 1 and perm_idx.max() < t.size(0):
                        aligned.append(t.index_select(0, perm_idx))
                    else:
                        aligned.append(t)
                avg = torch.zeros_like(aligned[0])
                for idx, cid in enumerate(client_ids):
                    w = weights.get(cid, 1.0) / total_w
                    avg += aligned[idx] * w
                aggregated[key] = avg.to(updates[client_ids[0]][key].dtype)
            else:
                stacked = torch.zeros_like(
                    updates[client_ids[0]][key], dtype=torch.float64, device=self.device,
                )
                for cid in client_ids:
                    w = weights.get(cid, 1.0) / total_w
                    stacked += updates[cid][key].to(self.device).double() * w
                aggregated[key] = stacked.to(updates[client_ids[0]][key].dtype)

        logger.info("FedMA aggregation — %d clients, %d matched layers", len(client_ids), len(layer_matching))
        return aggregated

    # ------------------------------------------------------------------
    # Personalised FL via meta-learning (Reptile-style)
    # ------------------------------------------------------------------

    def meta_aggregate(
        self,
        global_model: dict[str, torch.Tensor],
        client_models: dict[str, dict[str, torch.Tensor]],
        outer_lr: float = 0.1,
        weights: Optional[dict[str, float]] = None,
    ) -> dict[str, torch.Tensor]:
        """Reptile-style meta-learning aggregation.

        Computes the average displacement from the global model
        across clients and applies an outer gradient step.
        """
        client_ids = list(client_models.keys())
        if not client_ids:
            raise AggregationError("No client models for meta-aggregation")
        if weights is None:
            weights = {cid: 1.0 for cid in client_ids}
        total_w = sum(weights.get(cid, 1.0) for cid in client_ids)

        keys = list(global_model.keys())
        meta_grad: dict[str, torch.Tensor] = {
            k: torch.zeros_like(v, dtype=torch.float64, device=self.device)
            for k, v in global_model.items()
        }

        for cid in client_ids:
            w = weights.get(cid, 1.0) / total_w
            for key in keys:
                if key in client_models[cid]:
                    delta = client_models[cid][key].to(self.device).double() - global_model[key].to(self.device).double()
                    meta_grad[key] += delta * w

        new_global: dict[str, torch.Tensor] = {}
        for key in keys:
            new_global[key] = (
                global_model[key].to(self.device).double() + outer_lr * meta_grad[key]
            ).to(global_model[key].dtype)

        logger.info(
            "Meta-aggregate (Reptile) — %d clients, outer_lr=%.4f",
            len(client_ids),
            outer_lr,
        )
        return new_global

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def reset_scaffold(self) -> None:
        """Reset SCAFFOLD control variate state."""
        self._scaffold_state = ScaffoldState()
        logger.info("SCAFFOLD state reset")

    @property
    def round_counter(self) -> int:
        return self._round_counter
