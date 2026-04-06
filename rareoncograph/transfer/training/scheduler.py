"""
Custom LR schedulers: warmup + cosine decay, cyclical learning rates,
and per-parameter-group scheduling for pretrained / new parameters.
"""

from __future__ import annotations

import math
import logging
from typing import Any, Optional, Sequence

import torch.optim as optim
from torch.optim.lr_scheduler import LRScheduler

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Warmup + Cosine Decay
# ---------------------------------------------------------------------------

class WarmupCosineScheduler(LRScheduler):
    """Linear warmup followed by cosine decay to ``eta_min``.

    ``lr(t) = eta_min + 0.5 * (base_lr - eta_min) * (1 + cos(π * t' / T'))``

    where ``t' = t - warmup_steps`` and ``T' = total_steps - warmup_steps``.

    Parameters
    ----------
    optimizer : Optimizer
    warmup_steps : int
        Number of warmup steps (linear ramp from 0 to base LR).
    total_steps : int
        Total scheduler steps (warmup + cosine).
    eta_min : float
        Minimum learning rate at the end of cosine decay.
    """

    def __init__(
        self,
        optimizer: optim.Optimizer,
        warmup_steps: int = 500,
        total_steps: int = 10000,
        eta_min: float = 1e-7,
        last_epoch: int = -1,
    ) -> None:
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.eta_min = eta_min
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> list[float]:
        step = self.last_epoch
        if step < self.warmup_steps:
            alpha = step / max(self.warmup_steps, 1)
            return [base_lr * alpha for base_lr in self.base_lrs]

        progress = (step - self.warmup_steps) / max(self.total_steps - self.warmup_steps, 1)
        progress = min(progress, 1.0)
        return [
            self.eta_min + 0.5 * (base_lr - self.eta_min) * (1 + math.cos(math.pi * progress))
            for base_lr in self.base_lrs
        ]


# ---------------------------------------------------------------------------
# Cyclical LR
# ---------------------------------------------------------------------------

class CyclicalLRScheduler(LRScheduler):
    """Triangular cyclical learning rate (Smith 2017).

    LR oscillates between ``base_lr`` and ``max_lr`` with period
    ``2 * step_size``.

    Parameters
    ----------
    optimizer : Optimizer
    base_lr : float
        Lower LR bound.
    max_lr : float
        Upper LR bound.
    step_size : int
        Half-cycle length in steps.
    mode : str
        ``"triangular"`` (fixed amplitude) or ``"exp_range"``
        (exponentially decaying amplitude).
    gamma : float
        Decay factor per cycle (only for ``exp_range``).
    """

    def __init__(
        self,
        optimizer: optim.Optimizer,
        base_lr: float = 1e-5,
        max_lr: float = 1e-3,
        step_size: int = 2000,
        mode: str = "triangular",
        gamma: float = 0.9999,
        last_epoch: int = -1,
    ) -> None:
        self._base_lr = base_lr
        self.max_lr = max_lr
        self.step_size = step_size
        self.mode = mode
        self.gamma = gamma
        # Set base_lrs before super().__init__
        for group in optimizer.param_groups:
            group.setdefault("initial_lr", base_lr)
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> list[float]:
        step = self.last_epoch
        cycle = step // (2 * self.step_size)
        x = abs(step / self.step_size - 2 * cycle - 1)
        scale = max(0.0, 1 - x)

        if self.mode == "exp_range":
            scale *= self.gamma ** step

        return [
            self._base_lr + (self.max_lr - self._base_lr) * scale
            for _ in self.base_lrs
        ]


# ---------------------------------------------------------------------------
# Per-parameter-group scheduler
# ---------------------------------------------------------------------------

class PerGroupScheduler:
    """Wraps multiple LR schedulers, one per parameter group.

    Useful for differential learning rates between a pretrained encoder
    and newly initialised classification / adaptation heads.

    Parameters
    ----------
    optimizer : Optimizer
        Must have named parameter groups (via ``param_groups``).
    schedulers : dict[int, LRScheduler]
        Mapping from param-group index to its scheduler.
    """

    def __init__(
        self,
        optimizer: optim.Optimizer,
        group_configs: Optional[dict[int, dict[str, Any]]] = None,
    ) -> None:
        self.optimizer = optimizer
        self.schedulers: dict[int, LRScheduler] = {}

        configs = group_configs or {}
        for gid, cfg in configs.items():
            stype = cfg.get("type", "cosine")
            if stype == "cosine":
                self.schedulers[gid] = WarmupCosineScheduler(
                    _ParamGroupProxy(optimizer, gid),
                    warmup_steps=cfg.get("warmup_steps", 500),
                    total_steps=cfg.get("total_steps", 10000),
                    eta_min=cfg.get("eta_min", 1e-7),
                )
            elif stype == "cyclical":
                self.schedulers[gid] = CyclicalLRScheduler(
                    _ParamGroupProxy(optimizer, gid),
                    base_lr=cfg.get("base_lr", 1e-5),
                    max_lr=cfg.get("max_lr", 1e-3),
                    step_size=cfg.get("step_size", 2000),
                )
            elif stype == "step":
                self.schedulers[gid] = optim.lr_scheduler.StepLR(
                    _ParamGroupProxy(optimizer, gid),
                    step_size=cfg.get("step_size", 30),
                    gamma=cfg.get("gamma", 0.5),
                )

    def step(self) -> None:
        for gid, sched in self.schedulers.items():
            sched.step()
            new_lr = self.optimizer.param_groups[gid]["lr"]
            logger.debug("Group %d LR → %.2e", gid, new_lr)

    def get_lrs(self) -> dict[int, float]:
        return {gid: self.optimizer.param_groups[gid]["lr"] for gid in self.schedulers}


# ---------------------------------------------------------------------------
# Param group proxy
# ---------------------------------------------------------------------------

class _ParamGroupProxy:
    """Proxy optimizer that exposes a single param group to a scheduler.

    PyTorch schedulers iterate over ``optimizer.param_groups``; this
    proxy exposes only one group so the scheduler adjusts only that
    group's LR.
    """

    def __init__(self, optimizer: optim.Optimizer, group_idx: int) -> None:
        self._optimizer = optimizer
        self._group_idx = group_idx
        # Mirror attributes that schedulers access
        self.defaults = dict(optimizer.defaults)

    @property
    def param_groups(self) -> list[dict]:
        return [self._optimizer.param_groups[self._group_idx]]

    def step(self, closure: Any = None) -> None:
        self._optimizer.step(closure)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_scheduler(
    optimizer: optim.Optimizer,
    scheduler_type: str = "warmup_cosine",
    **kwargs: Any,
) -> Any:
    """Build a scheduler from a type string."""
    if scheduler_type == "warmup_cosine":
        return WarmupCosineScheduler(optimizer, **kwargs)
    if scheduler_type == "cyclical":
        return CyclicalLRScheduler(optimizer, **kwargs)
    if scheduler_type == "step":
        return optim.lr_scheduler.StepLR(
            optimizer,
            step_size=kwargs.get("step_size", 30),
            gamma=kwargs.get("gamma", 0.5),
        )
    if scheduler_type == "plateau":
        return optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            patience=kwargs.get("patience", 8),
            factor=kwargs.get("factor", 0.5),
        )
    if scheduler_type == "cosine":
        return optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=kwargs.get("total_steps", 10000),
            eta_min=kwargs.get("eta_min", 1e-7),
        )
    raise ValueError(f"Unknown scheduler type: {scheduler_type}")
