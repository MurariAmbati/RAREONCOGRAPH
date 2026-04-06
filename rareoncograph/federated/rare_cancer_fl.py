"""
RareCancerFederatedLearner – specialised FL for rare cancers.

Handles extreme class imbalance across institutions (each site may
have only 5-20 cases), few-shot federated learning that combines
federated pretraining with local few-shot adaptation, and cross-silo
FL where each silo is a rare-cancer centre.
"""

from __future__ import annotations

import copy
import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from rareoncograph.constants import NCI_RARE_INCIDENCE_THRESHOLD
from rareoncograph.exceptions import RareOncoGraphError

logger = logging.getLogger(__name__)


class RareCancerFLError(RareOncoGraphError):
    """Raised on rare-cancer FL errors."""


@dataclass
class InstitutionProfile:
    """Metadata for a single rare-cancer institution."""
    institution_id: str
    institution_name: str = ""
    cancer_types: list[str] = field(default_factory=list)
    class_counts: dict[str, int] = field(default_factory=dict)
    total_samples: int = 0
    is_pediatric_centre: bool = False
    capabilities: dict[str, Any] = field(default_factory=dict)


@dataclass
class FederationState:
    """Tracks the state of a rare-cancer federation."""
    federation_id: str = ""
    institutions: dict[str, InstitutionProfile] = field(default_factory=dict)
    global_class_counts: dict[str, int] = field(default_factory=dict)
    round_number: int = 0
    created_at: float = field(default_factory=time.time)


@dataclass
class FewShotResult:
    """Result from few-shot local adaptation."""
    support_classes: list[str]
    k_shot: int
    final_loss: float
    accuracy: float
    training_time_s: float
    adapted_layers: list[str]


# ---------------------------------------------------------------------------
# RareCancerFederatedLearner
# ---------------------------------------------------------------------------


class RareCancerFederatedLearner:
    """Federated learner specialised for rare and ultra-rare cancers."""

    def __init__(
        self,
        base_model: nn.Module,
        device: Optional[torch.device] = None,
        few_shot_inner_lr: float = 1e-2,
        few_shot_inner_steps: int = 10,
        class_balance_beta: float = 0.99,
        min_samples_per_class: int = 2,
    ) -> None:
        self.base_model = base_model
        self.device = device or torch.device("cpu")
        self.few_shot_inner_lr = few_shot_inner_lr
        self.few_shot_inner_steps = few_shot_inner_steps
        self.class_balance_beta = class_balance_beta
        self.min_samples_per_class = min_samples_per_class

        self.base_model.to(self.device)
        self._federation: Optional[FederationState] = None

        logger.info("RareCancerFederatedLearner initialised on %s", self.device)

    # ------------------------------------------------------------------
    # Federation setup
    # ------------------------------------------------------------------

    def create_federation(
        self,
        institutions: list[dict[str, Any]],
        federation_id: Optional[str] = None,
    ) -> FederationState:
        """Create a new federation from a list of institution descriptors.

        Each descriptor should contain at least ``institution_id``,
        ``class_counts``, and optionally ``cancer_types``,
        ``institution_name``, ``is_pediatric_centre``.
        """
        fed_id = federation_id or f"fed_{int(time.time())}"
        profiles: dict[str, InstitutionProfile] = {}
        global_counts: dict[str, int] = {}

        for inst in institutions:
            iid = inst["institution_id"]
            class_counts = inst.get("class_counts", {})
            total = sum(class_counts.values())

            profile = InstitutionProfile(
                institution_id=iid,
                institution_name=inst.get("institution_name", iid),
                cancer_types=inst.get("cancer_types", list(class_counts.keys())),
                class_counts=class_counts,
                total_samples=total,
                is_pediatric_centre=inst.get("is_pediatric_centre", False),
                capabilities=inst.get("capabilities", {}),
            )
            profiles[iid] = profile

            for cls, cnt in class_counts.items():
                global_counts[cls] = global_counts.get(cls, 0) + cnt

        self._federation = FederationState(
            federation_id=fed_id,
            institutions=profiles,
            global_class_counts=global_counts,
        )

        logger.info(
            "Federation '%s' created — %d institutions, %d total classes, %d total samples",
            fed_id,
            len(profiles),
            len(global_counts),
            sum(global_counts.values()),
        )
        return self._federation

    # ------------------------------------------------------------------
    # Weighted sampling strategy
    # ------------------------------------------------------------------

    def weighted_sampling_strategy(
        self,
        class_counts: dict[str, int],
        strategy: str = "effective_number",
    ) -> dict[str, float]:
        """Compute per-class sampling weights for imbalanced rare-cancer data.

        Strategies:
          * ``inverse`` – weight ∝ 1/count
          * ``sqrt_inverse`` – weight ∝ 1/√count
          * ``effective_number`` – Class-Balanced Loss (Cui et al. 2019)
        """
        weights: dict[str, float] = {}

        if strategy == "inverse":
            for cls, cnt in class_counts.items():
                weights[cls] = 1.0 / max(cnt, 1)

        elif strategy == "sqrt_inverse":
            for cls, cnt in class_counts.items():
                weights[cls] = 1.0 / math.sqrt(max(cnt, 1))

        elif strategy == "effective_number":
            beta = self.class_balance_beta
            for cls, cnt in class_counts.items():
                effective = (1.0 - beta ** cnt) / (1.0 - beta) if beta < 1.0 else float(cnt)
                weights[cls] = 1.0 / max(effective, 1e-8)

        else:
            raise RareCancerFLError(f"Unknown sampling strategy: {strategy}")

        # Normalise so weights sum to num_classes
        total = sum(weights.values())
        n_classes = len(weights)
        for cls in weights:
            weights[cls] = weights[cls] / total * n_classes

        logger.info(
            "Sampling weights (%s): %s",
            strategy,
            {k: f"{v:.3f}" for k, v in sorted(weights.items(), key=lambda x: -x[1])[:10]},
        )
        return weights

    def build_weighted_sampler(
        self,
        labels: list[int | str],
        class_counts: dict[str, int],
    ) -> WeightedRandomSampler:
        """Build a PyTorch WeightedRandomSampler from class weights."""
        class_weights = self.weighted_sampling_strategy(class_counts)
        sample_weights = [class_weights.get(str(lbl), 1.0) for lbl in labels]
        return WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
        )

    # ------------------------------------------------------------------
    # Few-shot local adaptation
    # ------------------------------------------------------------------

    def few_shot_local_adapt(
        self,
        global_model: dict[str, torch.Tensor],
        local_data: DataLoader | Dataset,
        k_shot: int = 5,
        adapt_head_only: bool = False,
        inner_lr: Optional[float] = None,
        inner_steps: Optional[int] = None,
    ) -> FewShotResult:
        """Few-shot adaptation: fine-tune a global model on k examples.

        Uses MAML-style inner-loop optimisation on the institution's
        small support set. Optionally freezes the backbone and only
        adapts the classification head.
        """
        inner_lr = inner_lr or self.few_shot_inner_lr
        inner_steps = inner_steps or self.few_shot_inner_steps

        model = copy.deepcopy(self.base_model)
        model.load_state_dict(global_model, strict=False)
        model.to(self.device)
        model.train()

        # Determine which parameters to adapt
        adapted_names: list[str] = []
        if adapt_head_only:
            for name, param in model.named_parameters():
                is_head = any(kw in name.lower() for kw in ("head", "classifier", "fc", "linear", "output"))
                param.requires_grad = is_head
                if is_head:
                    adapted_names.append(name)
        else:
            adapted_names = [n for n, _ in model.named_parameters()]

        params_to_optimise = [p for p in model.parameters() if p.requires_grad]
        if not params_to_optimise:
            params_to_optimise = list(model.parameters())
            adapted_names = [n for n, _ in model.named_parameters()]

        optimiser = torch.optim.Adam(params_to_optimise, lr=inner_lr)
        criterion = nn.CrossEntropyLoss()

        if isinstance(local_data, Dataset):
            loader = DataLoader(local_data, batch_size=min(k_shot, 16), shuffle=True)
        else:
            loader = local_data

        # Build a support set of k_shot per class
        support_x_list: list[torch.Tensor] = []
        support_y_list: list[torch.Tensor] = []
        class_counter: dict[int, int] = {}

        for batch in loader:
            x, y = self._unpack_batch(batch)
            for i in range(x.size(0)):
                label = y[i].item() if isinstance(y[i], torch.Tensor) else int(y[i])
                used = class_counter.get(label, 0)
                if used < k_shot:
                    support_x_list.append(x[i].unsqueeze(0))
                    support_y_list.append(y[i].unsqueeze(0) if y[i].dim() == 0 else y[i].unsqueeze(0))
                    class_counter[label] = used + 1

        if not support_x_list:
            raise RareCancerFLError("No support data collected – is the DataLoader empty?")

        support_x = torch.cat(support_x_list, dim=0).to(self.device)
        support_y = torch.cat(support_y_list, dim=0).to(self.device)

        t0 = time.time()
        loss_val = 0.0
        for step in range(inner_steps):
            optimiser.zero_grad()
            logits = model(support_x)
            loss = criterion(logits, support_y)
            loss.backward()
            nn.utils.clip_grad_norm_(params_to_optimise, 1.0)
            optimiser.step()
            loss_val = loss.item()

        # Compute accuracy on support set (few-shot evaluation)
        model.eval()
        with torch.no_grad():
            logits = model(support_x)
            preds = logits.argmax(dim=1)
            targets = support_y if support_y.dim() == 1 else support_y.argmax(dim=1)
            accuracy = (preds == targets).float().mean().item()

        elapsed = time.time() - t0
        result = FewShotResult(
            support_classes=list(str(c) for c in class_counter.keys()),
            k_shot=k_shot,
            final_loss=loss_val,
            accuracy=accuracy,
            training_time_s=elapsed,
            adapted_layers=adapted_names,
        )

        logger.info(
            "Few-shot adapt: k=%d, %d classes, loss=%.4f, acc=%.3f, time=%.1fs",
            k_shot,
            len(class_counter),
            loss_val,
            accuracy,
            elapsed,
        )
        return result

    # ------------------------------------------------------------------
    # Cross-institution transfer
    # ------------------------------------------------------------------

    def cross_institution_transfer(
        self,
        source_models: dict[str, dict[str, torch.Tensor]],
        target_data: DataLoader | Dataset,
        target_institution_id: str = "target",
        top_k_sources: int = 3,
        transfer_lr: float = 1e-3,
        transfer_steps: int = 50,
    ) -> dict[str, Any]:
        """Transfer knowledge from multiple source institutions to a target.

        1. Score source models by their predicted loss on target data.
        2. Weight-average the best *top_k_sources*.
        3. Fine-tune the averaged model on the target data.
        """
        if isinstance(target_data, Dataset):
            loader = DataLoader(target_data, batch_size=16, shuffle=True)
        else:
            loader = target_data

        # Collect a probe batch for scoring
        probe_x, probe_y = None, None
        for batch in loader:
            probe_x, probe_y = self._unpack_batch(batch)
            break
        if probe_x is None:
            raise RareCancerFLError("Target data is empty")
        probe_x = probe_x.to(self.device)
        probe_y = probe_y.to(self.device)

        # Score each source model
        scores: dict[str, float] = {}
        criterion = nn.CrossEntropyLoss()
        for src_id, src_state in source_models.items():
            model_copy = copy.deepcopy(self.base_model)
            model_copy.load_state_dict(src_state, strict=False)
            model_copy.to(self.device)
            model_copy.eval()
            with torch.no_grad():
                logits = model_copy(probe_x)
                loss = criterion(logits, probe_y).item()
            scores[src_id] = loss

        # Select top-k
        ranked = sorted(scores.items(), key=lambda x: x[1])
        selected = ranked[:top_k_sources]
        logger.info(
            "Cross-institution transfer: selected %s (of %d sources)",
            [s[0] for s in selected],
            len(source_models),
        )

        # Weighted average of selected sources (inverse-loss weights)
        total_inv_loss = sum(1.0 / max(s[1], 1e-6) for s in selected)
        keys = list(source_models[selected[0][0]].keys())
        merged: dict[str, torch.Tensor] = {
            k: torch.zeros_like(source_models[selected[0][0]][k], dtype=torch.float64, device=self.device)
            for k in keys
        }
        for src_id, src_loss in selected:
            w = (1.0 / max(src_loss, 1e-6)) / total_inv_loss
            for k in keys:
                merged[k] += source_models[src_id][k].to(self.device).double() * w
        merged = {k: v.to(source_models[selected[0][0]][k].dtype) for k, v in merged.items()}

        # Fine-tune on target
        ft_model = copy.deepcopy(self.base_model)
        ft_model.load_state_dict(merged, strict=False)
        ft_model.to(self.device)
        ft_model.train()

        optimiser = torch.optim.Adam(ft_model.parameters(), lr=transfer_lr)

        losses: list[float] = []
        for step in range(transfer_steps):
            for batch in loader:
                x, y = self._unpack_batch(batch)
                x, y = x.to(self.device), y.to(self.device)
                optimiser.zero_grad()
                logits = ft_model(x)
                loss = criterion(logits, y)
                loss.backward()
                nn.utils.clip_grad_norm_(ft_model.parameters(), 1.0)
                optimiser.step()
                losses.append(loss.item())

        return {
            "target_institution": target_institution_id,
            "source_rankings": ranked,
            "selected_sources": [s[0] for s in selected],
            "final_state_dict": ft_model.state_dict(),
            "final_loss": losses[-1] if losses else float("inf"),
            "loss_history": losses,
        }

    # ------------------------------------------------------------------
    # Cross-silo utilities
    # ------------------------------------------------------------------

    def compute_silo_similarity(
        self,
        silo_models: dict[str, dict[str, torch.Tensor]],
    ) -> dict[tuple[str, str], float]:
        """Compute pairwise cosine similarity between institution models."""
        ids = list(silo_models.keys())
        similarities: dict[tuple[str, str], float] = {}

        flat_models: dict[str, torch.Tensor] = {}
        for sid in ids:
            flat_models[sid] = torch.cat([
                v.flatten().float() for v in silo_models[sid].values()
            ])

        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                cos = F.cosine_similarity(
                    flat_models[a].unsqueeze(0),
                    flat_models[b].unsqueeze(0),
                ).item()
                similarities[(a, b)] = cos
                similarities[(b, a)] = cos

        return similarities

    def institution_contribution_scores(
        self,
    ) -> dict[str, float]:
        """Estimate each institution's contribution to the federation.

        Uses a Shapley-value-like heuristic based on sample count
        and class diversity.
        """
        if self._federation is None:
            raise RareCancerFLError("No federation created")

        scores: dict[str, float] = {}
        total_samples = sum(p.total_samples for p in self._federation.institutions.values())
        total_classes = len(self._federation.global_class_counts)

        for iid, profile in self._federation.institutions.items():
            sample_frac = profile.total_samples / max(total_samples, 1)
            class_coverage = len(profile.class_counts) / max(total_classes, 1)
            # Bonus for rare classes only this institution has
            unique_bonus = sum(
                1.0
                for cls in profile.class_counts
                if self._federation.global_class_counts.get(cls, 0) == profile.class_counts[cls]
            ) / max(total_classes, 1)
            scores[iid] = 0.4 * sample_frac + 0.3 * class_coverage + 0.3 * unique_bonus

        return scores

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _unpack_batch(batch: Any) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(batch, (list, tuple)) and len(batch) >= 2:
            return batch[0], batch[1]
        if isinstance(batch, dict):
            x = batch.get("input", batch.get("x", batch.get("features")))
            y = batch.get("target", batch.get("y", batch.get("label")))
            if x is not None and y is not None:
                return x, y
        raise RareCancerFLError(f"Cannot unpack batch of type {type(batch)}")
