"""
Knowledge distillation for GNN models.

Implements teacher-student training with soft label distillation,
intermediate layer matching, attention transfer, and progressive
distillation across decreasing model sizes.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset

from rareoncograph.exceptions import RareOncoGraphError

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------

@dataclass
class DistillationResult:
    """Outcome of a single distillation run."""
    student: nn.Module
    epoch_losses: list[float] = field(default_factory=list)
    final_kd_loss: float = 0.0
    final_ce_loss: float = 0.0
    teacher_accuracy: float = 0.0
    student_accuracy: float = 0.0
    compression_ratio: float = 0.0


@dataclass
class ProgressiveResult:
    """Outcome of progressive distillation across multiple student sizes."""
    students: list[nn.Module] = field(default_factory=list)
    results: list[DistillationResult] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def _accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    preds = logits.argmax(dim=-1)
    return (preds == labels).float().mean().item()


def _extract_hidden_states(model: nn.Module, x: torch.Tensor) -> list[torch.Tensor]:
    """Run *x* through *model* and collect intermediate hidden states.

    Works by temporarily registering forward hooks on every child module
    that is a ``nn.Linear`` or ``nn.Conv1d`` / ``nn.Conv2d``.
    """
    hidden: list[torch.Tensor] = []
    handles: list[torch.utils.hooks.RemovableHook] = []

    def _hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
        hidden.append(out.detach())

    for mod in model.modules():
        if isinstance(mod, (nn.Linear, nn.Conv1d, nn.Conv2d)):
            handles.append(mod.register_forward_hook(_hook))

    with torch.no_grad():
        model(x)

    for h in handles:
        h.remove()
    return hidden


def _extract_attention_maps(model: nn.Module, x: torch.Tensor) -> list[torch.Tensor]:
    """Collect attention weight tensors from ``MultiheadAttention`` layers."""
    attn_maps: list[torch.Tensor] = []
    handles: list[torch.utils.hooks.RemovableHook] = []

    def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
        # MultiheadAttention returns (attn_output, attn_weights)
        if isinstance(out, tuple) and len(out) >= 2 and out[1] is not None:
            attn_maps.append(out[1].detach())

    for mod in model.modules():
        if isinstance(mod, nn.MultiheadAttention):
            handles.append(mod.register_forward_hook(_hook))

    with torch.no_grad():
        model(x)

    for h in handles:
        h.remove()
    return attn_maps


# ---------------------------------------------------------------------------
# KnowledgeDistiller
# ---------------------------------------------------------------------------

class KnowledgeDistiller:
    """Teacher-student knowledge distillation for GNN / deep models.

    Parameters
    ----------
    alpha : float
        Weight of the soft-label (KD) loss.  ``1 - alpha`` weights the
        hard-label cross-entropy loss.
    temperature : float
        Default softmax temperature for soft-label generation.
    hidden_match_weight : float
        Coefficient for the intermediate-layer MSE matching loss.
    attention_transfer_weight : float
        Coefficient for the attention-transfer loss.
    learning_rate : float
        Optimiser learning rate for student training.
    device : str
        Torch device identifier (``"cpu"`` or ``"cuda"``).
    """

    def __init__(
        self,
        alpha: float = 0.7,
        temperature: float = 3.0,
        hidden_match_weight: float = 0.5,
        attention_transfer_weight: float = 0.3,
        learning_rate: float = 1e-3,
        device: str = "cpu",
    ) -> None:
        self.alpha = alpha
        self.temperature = temperature
        self.hidden_match_weight = hidden_match_weight
        self.attention_transfer_weight = attention_transfer_weight
        self.lr = learning_rate
        self.device = torch.device(device)

    # -- loss components ----------------------------------------------------

    @staticmethod
    def soft_label_loss(
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        temperature: float,
    ) -> torch.Tensor:
        """KL-divergence loss on temperature-softened probabilities."""
        s_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
        t_probs = F.softmax(teacher_logits / temperature, dim=-1)
        loss = F.kl_div(s_log_probs, t_probs, reduction="batchmean")
        return loss * (temperature ** 2)

    @staticmethod
    def intermediate_matching(
        teacher_hiddens: list[torch.Tensor],
        student_hiddens: list[torch.Tensor],
    ) -> torch.Tensor:
        """MSE between aligned teacher / student hidden states.

        If the number of layers differs, teacher layers are evenly sampled
        to match the student count.  Dimension mismatches are handled by a
        learned linear projection (created on the fly).
        """
        n_s = len(student_hiddens)
        n_t = len(teacher_hiddens)
        if n_s == 0 or n_t == 0:
            return torch.tensor(0.0)

        # select teacher layers to align with student layers
        indices = [int(round(i * (n_t - 1) / max(n_s - 1, 1))) for i in range(n_s)]
        selected_t = [teacher_hiddens[i] for i in indices]

        total_loss = torch.tensor(0.0, device=student_hiddens[0].device)
        for t_h, s_h in zip(selected_t, student_hiddens):
            # flatten to 2-D for comparison
            t_flat = t_h.view(t_h.size(0), -1)
            s_flat = s_h.view(s_h.size(0), -1)

            # project student dim to teacher dim if different
            if s_flat.size(1) != t_flat.size(1):
                proj = nn.Linear(s_flat.size(1), t_flat.size(1), bias=False).to(s_flat.device)
                nn.init.kaiming_uniform_(proj.weight)
                s_flat = proj(s_flat)

            total_loss = total_loss + F.mse_loss(s_flat, t_flat)

        return total_loss / max(n_s, 1)

    @staticmethod
    def attention_transfer(
        teacher_attns: list[torch.Tensor],
        student_attns: list[torch.Tensor],
    ) -> torch.Tensor:
        """L2 loss between Gram-normalised attention maps."""
        n = min(len(teacher_attns), len(student_attns))
        if n == 0:
            return torch.tensor(0.0)

        total_loss = torch.tensor(0.0, device=teacher_attns[0].device)
        for t_a, s_a in zip(teacher_attns[:n], student_attns[:n]):
            # normalise each attention map
            t_norm = t_a / (t_a.norm(dim=-1, keepdim=True) + 1e-8)
            s_norm = s_a / (s_a.norm(dim=-1, keepdim=True) + 1e-8)
            # pad smaller map if spatial dims differ
            if t_norm.shape != s_norm.shape:
                min_rows = min(t_norm.size(-2), s_norm.size(-2))
                min_cols = min(t_norm.size(-1), s_norm.size(-1))
                t_norm = t_norm[..., :min_rows, :min_cols]
                s_norm = s_norm[..., :min_rows, :min_cols]
            total_loss = total_loss + F.mse_loss(s_norm, t_norm)
        return total_loss / n

    # -- main distillation loop --------------------------------------------

    def distill(
        self,
        teacher: nn.Module,
        student: nn.Module,
        data: dict[str, torch.Tensor],
        temperature: Optional[float] = None,
        epochs: int = 50,
        batch_size: int = 64,
    ) -> DistillationResult:
        """Run full distillation training.

        Parameters
        ----------
        teacher : nn.Module
            Pre-trained teacher model.
        student : nn.Module
            Un-trained (or partially trained) student model.
        data : dict
            Must contain ``"x"`` (input features) and ``"y"`` (labels).
        temperature : float, optional
            Override default temperature.
        epochs : int
            Training epochs.
        batch_size : int
            Mini-batch size.
        """
        T = temperature or self.temperature
        teacher = teacher.to(self.device).eval()
        student = student.to(self.device).train()
        x = data["x"].to(self.device)
        y = data["y"].to(self.device)

        dataset = TensorDataset(x, y)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        optimiser = Adam(student.parameters(), lr=self.lr)

        result = DistillationResult(student=student)
        result.compression_ratio = _count_parameters(teacher) / max(_count_parameters(student), 1)

        for epoch in range(epochs):
            epoch_loss = 0.0
            for xb, yb in loader:
                with torch.no_grad():
                    teacher_logits = teacher(xb)
                student_logits = student(xb)

                kd_loss = self.soft_label_loss(student_logits, teacher_logits, T)
                ce_loss = F.cross_entropy(student_logits, yb)

                # hidden matching
                t_hid = _extract_hidden_states(teacher, xb)
                s_hid = _extract_hidden_states(student, xb)
                hid_loss = self.intermediate_matching(t_hid, s_hid)

                # attention transfer
                t_att = _extract_attention_maps(teacher, xb)
                s_att = _extract_attention_maps(student, xb)
                att_loss = self.attention_transfer(t_att, s_att)

                loss = (
                    self.alpha * kd_loss
                    + (1 - self.alpha) * ce_loss
                    + self.hidden_match_weight * hid_loss
                    + self.attention_transfer_weight * att_loss
                )

                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
                epoch_loss += loss.item() * xb.size(0)

            avg_loss = epoch_loss / len(dataset)
            result.epoch_losses.append(avg_loss)
            if (epoch + 1) % 10 == 0:
                logger.info("Distill epoch %d/%d  loss=%.4f", epoch + 1, epochs, avg_loss)

        # final evaluation
        student.eval()
        with torch.no_grad():
            t_logits = teacher(x)
            s_logits = student(x)
        result.teacher_accuracy = _accuracy(t_logits, y)
        result.student_accuracy = _accuracy(s_logits, y)
        result.final_kd_loss = self.soft_label_loss(s_logits, t_logits, T).item()
        result.final_ce_loss = F.cross_entropy(s_logits, y).item()
        logger.info(
            "Distillation complete – teacher_acc=%.4f  student_acc=%.4f  compression=%.1fx",
            result.teacher_accuracy, result.student_accuracy, result.compression_ratio,
        )
        return result

    # -- progressive distillation ------------------------------------------

    def progressive_distillation(
        self,
        teacher: nn.Module,
        student_factory: Any,
        student_sizes: Sequence[int],
        data: dict[str, torch.Tensor],
        epochs_per_stage: int = 30,
    ) -> ProgressiveResult:
        """Distill through a chain of progressively smaller students.

        Parameters
        ----------
        teacher : nn.Module
            Original large teacher.
        student_factory : callable
            ``student_factory(hidden_size) -> nn.Module``.
        student_sizes : Sequence[int]
            Decreasing hidden sizes for each student stage.
        data : dict
            Training data with ``"x"`` and ``"y"``.
        epochs_per_stage : int
            Epochs to train each intermediate student.
        """
        prog = ProgressiveResult()
        current_teacher = teacher

        for i, size in enumerate(student_sizes):
            logger.info("Progressive stage %d/%d  hidden_size=%d", i + 1, len(student_sizes), size)
            student = student_factory(size)
            result = self.distill(
                teacher=current_teacher,
                student=student,
                data=data,
                epochs=epochs_per_stage,
            )
            prog.students.append(result.student)
            prog.results.append(result)
            current_teacher = result.student  # cascade

        return prog
