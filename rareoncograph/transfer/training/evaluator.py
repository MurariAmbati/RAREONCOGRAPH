"""
Evaluator — evaluation metrics for transfer learning.

AUROC, AUPRC, F1, calibration error, Brier score, coverage@risk,
selective accuracy, and disease-stratified evaluation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Metric result
# ---------------------------------------------------------------------------

@dataclass
class EvalMetrics:
    """Container for all evaluation metrics."""
    auroc: float = 0.0
    auprc: float = 0.0
    f1: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    accuracy: float = 0.0
    brier_score: float = 0.0
    calibration_error: float = 0.0
    coverage_at_risk: float = 0.0
    selective_accuracy: float = 0.0
    n_samples: int = 0
    per_disease: dict[str, dict[str, float]] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Core metric functions
# ---------------------------------------------------------------------------

def _binary_auroc(y_true: NDArray, y_score: NDArray) -> float:
    """Compute AUROC via trapezoidal rule (no sklearn dependency)."""
    order = np.argsort(-y_score)
    y_true = y_true[order]
    n_pos = y_true.sum()
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    tpr_prev, fpr_prev = 0.0, 0.0
    auc = 0.0
    tp, fp = 0.0, 0.0
    for i in range(len(y_true)):
        if y_true[i] == 1:
            tp += 1
        else:
            fp += 1
        tpr = tp / n_pos
        fpr = fp / n_neg
        auc += 0.5 * (tpr + tpr_prev) * (fpr - fpr_prev)
        tpr_prev, fpr_prev = tpr, fpr
    return float(auc)


def _binary_auprc(y_true: NDArray, y_score: NDArray) -> float:
    """Compute AUPRC (average precision)."""
    order = np.argsort(-y_score)
    y_true = y_true[order]
    n_pos = y_true.sum()
    if n_pos == 0:
        return 0.0
    tp = 0.0
    ap = 0.0
    for i in range(len(y_true)):
        if y_true[i] == 1:
            tp += 1
            ap += tp / (i + 1)
    return float(ap / n_pos)


def _f1_precision_recall(
    y_true: NDArray, y_pred: NDArray,
) -> tuple[float, float, float]:
    tp = ((y_pred == 1) & (y_true == 1)).sum()
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    fn = ((y_pred == 0) & (y_true == 1)).sum()
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return float(f1), float(prec), float(rec)


def _brier_score(y_true: NDArray, y_prob: NDArray) -> float:
    """Mean squared error between predicted probability and true label."""
    return float(np.mean((y_prob - y_true) ** 2))


def _calibration_error(
    y_true: NDArray, y_prob: NDArray, n_bins: int = 10,
) -> float:
    """Expected Calibration Error (ECE)."""
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (y_prob >= lo) & (y_prob < hi)
        if mask.sum() == 0:
            continue
        bin_acc = y_true[mask].mean()
        bin_conf = y_prob[mask].mean()
        ece += mask.sum() / len(y_true) * abs(bin_acc - bin_conf)
    return float(ece)


def _coverage_at_risk(
    y_true: NDArray, y_prob: NDArray, y_pred: NDArray,
    risk_threshold: float = 0.1,
) -> float:
    """Coverage at risk: fraction of predictions where the model
    is accurate *and* confidence exceeds ``1 - risk_threshold``."""
    confidence = np.maximum(y_prob, 1 - y_prob)
    correct = (y_pred == y_true).astype(float)
    high_conf = confidence >= (1 - risk_threshold)
    if high_conf.sum() == 0:
        return 0.0
    return float(correct[high_conf].mean())


def _selective_accuracy(
    y_true: NDArray, y_pred: NDArray, selection_mask: NDArray,
) -> float:
    """Accuracy only on selected (non-abstained) predictions."""
    if selection_mask.sum() == 0:
        return 0.0
    return float((y_pred[selection_mask] == y_true[selection_mask]).mean())


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

class Evaluator:
    """Evaluation suite for transfer learning models.

    Computes classification metrics, calibration, selective-prediction
    metrics, and disease-stratified breakdowns.
    """

    def __init__(
        self,
        threshold: float = 0.5,
        calibration_bins: int = 10,
        risk_threshold: float = 0.1,
    ) -> None:
        self.threshold = threshold
        self.calibration_bins = calibration_bins
        self.risk_threshold = risk_threshold

    # ------------------------------------------------------------------ #
    # Full evaluation
    # ------------------------------------------------------------------ #

    def evaluate(
        self,
        y_true: NDArray,
        y_prob: NDArray,
        disease_labels: Optional[NDArray] = None,
        selection_mask: Optional[NDArray] = None,
    ) -> EvalMetrics:
        """Compute all metrics."""
        y_true = np.asarray(y_true, dtype=np.int32).ravel()
        y_prob = np.asarray(y_prob, dtype=np.float64).ravel()
        y_pred = (y_prob >= self.threshold).astype(np.int32)

        auroc = _binary_auroc(y_true, y_prob)
        auprc = _binary_auprc(y_true, y_prob)
        f1, prec, rec = _f1_precision_recall(y_true, y_pred)
        acc = float((y_pred == y_true).mean())
        brier = _brier_score(y_true, y_prob)
        cal_err = _calibration_error(y_true, y_prob, self.calibration_bins)
        cov_risk = _coverage_at_risk(y_true, y_prob, y_pred, self.risk_threshold)

        sel_acc = 0.0
        if selection_mask is not None:
            sel_acc = _selective_accuracy(y_true, y_pred, np.asarray(selection_mask, dtype=bool))

        metrics = EvalMetrics(
            auroc=auroc,
            auprc=auprc,
            f1=f1,
            precision=prec,
            recall=rec,
            accuracy=acc,
            brier_score=brier,
            calibration_error=cal_err,
            coverage_at_risk=cov_risk,
            selective_accuracy=sel_acc,
            n_samples=len(y_true),
        )

        # Disease-stratified
        if disease_labels is not None:
            metrics.per_disease = self._stratified(y_true, y_prob, y_pred, disease_labels)

        return metrics

    # ------------------------------------------------------------------ #
    # Stratified evaluation
    # ------------------------------------------------------------------ #

    def _stratified(
        self,
        y_true: NDArray,
        y_prob: NDArray,
        y_pred: NDArray,
        disease_labels: NDArray,
    ) -> dict[str, dict[str, float]]:
        results: dict[str, dict[str, float]] = {}
        for disease in np.unique(disease_labels):
            mask = disease_labels == disease
            if mask.sum() < 2:
                continue
            yt = y_true[mask]
            yp = y_prob[mask]
            yd = y_pred[mask]
            f1, prec, rec = _f1_precision_recall(yt, yd)
            results[str(disease)] = {
                "auroc": _binary_auroc(yt, yp),
                "f1": f1,
                "precision": prec,
                "recall": rec,
                "n_samples": int(mask.sum()),
                "positive_rate": float(yt.mean()),
            }
        return results

    # ------------------------------------------------------------------ #
    # Multi-class extension
    # ------------------------------------------------------------------ #

    def evaluate_multiclass(
        self,
        y_true: NDArray,
        y_prob_matrix: NDArray,
    ) -> dict[str, float]:
        """One-vs-rest metrics for multi-class problems."""
        n_classes = y_prob_matrix.shape[1]
        aurocs: list[float] = []
        for c in range(n_classes):
            binary_true = (y_true == c).astype(int)
            if binary_true.sum() == 0 or binary_true.sum() == len(binary_true):
                continue
            aurocs.append(_binary_auroc(binary_true, y_prob_matrix[:, c]))

        y_pred = y_prob_matrix.argmax(axis=1)
        acc = float((y_pred == y_true).mean())

        return {
            "macro_auroc": float(np.mean(aurocs)) if aurocs else 0.0,
            "accuracy": acc,
            "n_classes": n_classes,
        }

    # ------------------------------------------------------------------ #
    # Calibration curve data
    # ------------------------------------------------------------------ #

    def calibration_curve(
        self, y_true: NDArray, y_prob: NDArray, n_bins: int = 10,
    ) -> dict[str, NDArray]:
        """Return bin-level calibration data for plotting."""
        bin_edges = np.linspace(0, 1, n_bins + 1)
        bin_accs: list[float] = []
        bin_confs: list[float] = []
        bin_counts: list[int] = []

        for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
            mask = (y_prob >= lo) & (y_prob < hi)
            count = int(mask.sum())
            bin_counts.append(count)
            if count == 0:
                bin_accs.append(0.0)
                bin_confs.append((lo + hi) / 2)
            else:
                bin_accs.append(float(y_true[mask].mean()))
                bin_confs.append(float(y_prob[mask].mean()))

        return {
            "bin_accuracy": np.array(bin_accs),
            "bin_confidence": np.array(bin_confs),
            "bin_count": np.array(bin_counts),
        }
