"""
FewShotAdapter — adapter layers for rapid adaptation to new rare cancers.

Feature-wise Linear Modulation (FiLM), task-specific batch normalisation,
and Low-Rank Adaptation (LoRA) for efficient few-shot transfer.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Feature-wise Linear Modulation (FiLM)
# ---------------------------------------------------------------------------

class FiLMLayer(nn.Module):
    """Feature-wise Linear Modulation.

    Given a conditioning vector *z*, predicts per-feature scale and shift
    that are applied to the input:  ``y = gamma(z) * x + beta(z)``.
    """

    def __init__(self, feature_dim: int, cond_dim: int) -> None:
        super().__init__()
        self.gamma_net = nn.Linear(cond_dim, feature_dim)
        self.beta_net = nn.Linear(cond_dim, feature_dim)
        nn.init.ones_(self.gamma_net.bias)
        nn.init.zeros_(self.beta_net.bias)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        """Apply FiLM:  x is [B, D], cond is [B, C] or [1, C]."""
        gamma = self.gamma_net(cond)  # [B, D]
        beta = self.beta_net(cond)    # [B, D]
        return gamma * x + beta


class FiLMBlock(nn.Module):
    """FiLM-modulated feed-forward block."""

    def __init__(self, feature_dim: int, cond_dim: int, hidden_dim: Optional[int] = None) -> None:
        super().__init__()
        h = hidden_dim or feature_dim
        self.fc1 = nn.Linear(feature_dim, h)
        self.film = FiLMLayer(h, cond_dim)
        self.fc2 = nn.Linear(h, feature_dim)
        self.norm = nn.LayerNorm(feature_dim)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        residual = x
        h = self.fc1(x)
        h = self.film(h, cond)
        h = F.gelu(h)
        h = self.fc2(h)
        return self.norm(h + residual)


# ---------------------------------------------------------------------------
# Task-specific batch normalisation
# ---------------------------------------------------------------------------

class TaskSpecificBatchNorm(nn.Module):
    """Maintains per-task running statistics for batch normalisation.

    Each task gets its own set of running mean/var, while affine parameters
    (gamma/beta) can optionally be shared.
    """

    def __init__(
        self, num_features: int, max_tasks: int = 128, share_affine: bool = True,
    ) -> None:
        super().__init__()
        self.num_features = num_features
        self.max_tasks = max_tasks
        self.share_affine = share_affine

        self.register_buffer(
            "running_means", torch.zeros(max_tasks, num_features),
        )
        self.register_buffer(
            "running_vars", torch.ones(max_tasks, num_features),
        )
        self.register_buffer("task_counts", torch.zeros(max_tasks))

        if share_affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.weight = nn.Parameter(torch.ones(max_tasks, num_features))
            self.bias = nn.Parameter(torch.zeros(max_tasks, num_features))

        self._current_task: int = 0
        self.momentum = 0.1
        self.eps = 1e-5

    def set_task(self, task_id: int) -> None:
        self._current_task = min(task_id, self.max_tasks - 1)

    def forward(self, x: Tensor) -> Tensor:
        tid = self._current_task
        if self.training:
            mean = x.mean(dim=0)
            var = x.var(dim=0, unbiased=False)
            self.running_means[tid] = (
                (1 - self.momentum) * self.running_means[tid] + self.momentum * mean
            )
            self.running_vars[tid] = (
                (1 - self.momentum) * self.running_vars[tid] + self.momentum * var
            )
            self.task_counts[tid] += 1
        else:
            mean = self.running_means[tid]
            var = self.running_vars[tid]

        x_norm = (x - mean) / (var + self.eps).sqrt()

        if self.share_affine:
            return self.weight * x_norm + self.bias
        return self.weight[tid] * x_norm + self.bias[tid]


# ---------------------------------------------------------------------------
# Low-Rank Adaptation (LoRA)
# ---------------------------------------------------------------------------

class LoRALinear(nn.Module):
    """Low-rank adaptation injected into a frozen linear layer."""

    def __init__(
        self, in_features: int, out_features: int, rank: int = 8, alpha: float = 16.0,
    ) -> None:
        super().__init__()
        self.frozen_weight = nn.Parameter(
            torch.empty(out_features, in_features), requires_grad=False,
        )
        self.frozen_bias = nn.Parameter(
            torch.zeros(out_features), requires_grad=False,
        )
        nn.init.kaiming_uniform_(self.frozen_weight)

        self.lora_A = nn.Parameter(torch.randn(rank, in_features) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        self.scale = alpha / rank

    def forward(self, x: Tensor) -> Tensor:
        base = F.linear(x, self.frozen_weight, self.frozen_bias)
        lora = F.linear(F.linear(x, self.lora_A), self.lora_B)
        return base + self.scale * lora

    def merge_weights(self) -> None:
        """Merge LoRA weights into the frozen weight (for inference)."""
        with torch.no_grad():
            self.frozen_weight.add_(self.scale * self.lora_B @ self.lora_A)
            self.lora_A.zero_()
            self.lora_B.zero_()


# ---------------------------------------------------------------------------
# Composite adapter
# ---------------------------------------------------------------------------

class FewShotAdapter(nn.Module):
    """Composite few-shot adapter combining FiLM, task-BN, and LoRA.

    Wraps a frozen backbone and adds lightweight, task-specific parameters
    that allow rapid adaptation with very few labelled examples.

    Parameters
    ----------
    backbone : nn.Module
        Frozen (or partially frozen) encoder.
    feature_dim : int
        Dimension of features produced by the backbone.
    cond_dim : int
        Dimension of the task-conditioning vector.
    lora_rank : int
        Rank for LoRA adaptation layers.
    num_film_blocks : int
        Number of stacked FiLM blocks.
    max_tasks : int
        Maximum distinct tasks for task-specific BN.
    """

    def __init__(
        self,
        backbone: nn.Module,
        feature_dim: int = 128,
        cond_dim: int = 64,
        lora_rank: int = 8,
        num_film_blocks: int = 2,
        max_tasks: int = 128,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        # Freeze backbone by default
        for p in self.backbone.parameters():
            p.requires_grad = False

        self.cond_proj = nn.Linear(feature_dim, cond_dim)

        self.film_blocks = nn.ModuleList(
            [FiLMBlock(feature_dim, cond_dim) for _ in range(num_film_blocks)]
        )

        self.task_bn = TaskSpecificBatchNorm(feature_dim, max_tasks=max_tasks)

        self.lora_head = LoRALinear(feature_dim, feature_dim, rank=lora_rank)

        self.output_head = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.GELU(),
            nn.Linear(feature_dim, feature_dim),
        )

    def set_task(self, task_id: int) -> None:
        self.task_bn.set_task(task_id)

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        task_cond: Optional[Tensor] = None,
    ) -> Tensor:
        """Adapted forward pass.

        Parameters
        ----------
        x : Tensor
            Node features.
        edge_index : Tensor
            Graph connectivity.
        task_cond : Tensor, optional
            Task-conditioning vector [B, cond_dim].  If None, a
            conditioning vector is derived from the mean of backbone
            embeddings.
        """
        with torch.no_grad():
            h = self.backbone(x, edge_index)  # [N, D]

        # Derive conditioning
        if task_cond is None:
            task_cond = self.cond_proj(h.mean(dim=0, keepdim=True))  # [1, C]

        if task_cond.dim() == 1:
            task_cond = task_cond.unsqueeze(0)
        if task_cond.size(0) == 1 and h.size(0) > 1:
            task_cond = task_cond.expand(h.size(0), -1)

        # FiLM blocks
        for film in self.film_blocks:
            h = film(h, task_cond)

        # Task-specific BN
        h = self.task_bn(h)

        # LoRA head
        h = self.lora_head(h)

        # Output
        h = self.output_head(h)
        return h

    def adaptation_parameters(self):
        """Yield only the parameters that require adaptation (not backbone)."""
        for name, param in self.named_parameters():
            if param.requires_grad:
                yield param

    def num_adaptation_params(self) -> int:
        return sum(p.numel() for p in self.adaptation_parameters())
