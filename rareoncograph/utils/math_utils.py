"""
Math utilities for RareOncoGraph.

Provides:
- cosine_similarity     — pairwise or single-pair cosine sim
- jaccard_index         — set-based Jaccard
- gower_distance        — mixed-type distance
- softmax / log_sum_exp — numerically stable implementations
- moving_average        — simple and exponential
- z_score              — population and sample Z-score
- percentile_rank      — rank of a value within a distribution
- bootstrap_ci         — bootstrap confidence interval
"""

from __future__ import annotations

import logging
import math
from typing import Sequence

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Cosine similarity
# ---------------------------------------------------------------------------


def cosine_similarity(
    a: np.ndarray,
    b: np.ndarray,
    *,
    eps: float = 1e-8,
) -> float | np.ndarray:
    """Cosine similarity between vectors or matrices.

    - 1-D, 1-D → scalar
    - 2-D, 2-D → pairwise matrix (rows vs rows)
    - 2-D, 1-D → vector of similarities (each row vs b)
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    if a.ndim == 1 and b.ndim == 1:
        denom = max(np.linalg.norm(a) * np.linalg.norm(b), eps)
        return float(np.dot(a, b) / denom)

    if a.ndim == 2 and b.ndim == 1:
        b = b.reshape(1, -1)

    norm_a = np.linalg.norm(a, axis=1, keepdims=True)
    norm_b = np.linalg.norm(b, axis=1, keepdims=True)
    norm_a = np.maximum(norm_a, eps)
    norm_b = np.maximum(norm_b, eps)
    sim = (a / norm_a) @ (b / norm_b).T
    return sim.squeeze()


# ---------------------------------------------------------------------------
# Jaccard index
# ---------------------------------------------------------------------------


def jaccard_index(a: set | frozenset, b: set | frozenset) -> float:
    """Jaccard similarity between two sets."""
    if not a and not b:
        return 1.0
    intersection = len(a & b)
    union = len(a | b)
    return intersection / union if union else 0.0


def weighted_jaccard(
    a: dict[str, float],
    b: dict[str, float],
) -> float:
    """Weighted (generalised) Jaccard for feature dictionaries.

    J_w = Σ min(a_i, b_i) / Σ max(a_i, b_i)
    """
    keys = set(a) | set(b)
    if not keys:
        return 1.0
    num = sum(min(a.get(k, 0.0), b.get(k, 0.0)) for k in keys)
    den = sum(max(a.get(k, 0.0), b.get(k, 0.0)) for k in keys)
    return num / den if den else 0.0


# ---------------------------------------------------------------------------
# Gower distance
# ---------------------------------------------------------------------------


def gower_distance(
    a: dict[str, float | int | str],
    b: dict[str, float | int | str],
    *,
    ranges: dict[str, float] | None = None,
) -> float:
    """Mixed-type Gower distance.

    For numeric features the absolute difference is divided by the range.
    For categorical features a 0/1 match indicator is used.
    Each feature contributes equally.
    """
    keys = set(a) | set(b)
    if not keys:
        return 0.0
    ranges = ranges or {}
    total = 0.0
    count = 0
    for k in keys:
        va, vb = a.get(k), b.get(k)
        if va is None or vb is None:
            continue
        if isinstance(va, str) or isinstance(vb, str):
            total += 0.0 if str(va) == str(vb) else 1.0
        else:
            r = ranges.get(k, 1.0)
            total += abs(float(va) - float(vb)) / max(r, 1e-9)
        count += 1
    return total / max(count, 1)


# ---------------------------------------------------------------------------
# Softmax / log-sum-exp
# ---------------------------------------------------------------------------


def softmax(x: np.ndarray, *, axis: int = -1, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable softmax."""
    x = np.asarray(x, dtype=np.float64) / temperature
    x_max = np.max(x, axis=axis, keepdims=True)
    exps = np.exp(x - x_max)
    return exps / np.sum(exps, axis=axis, keepdims=True)


def log_sum_exp(x: np.ndarray, *, axis: int = -1) -> np.ndarray:
    """Numerically stable log-sum-exp."""
    x = np.asarray(x, dtype=np.float64)
    x_max = np.max(x, axis=axis, keepdims=True)
    return np.log(np.sum(np.exp(x - x_max), axis=axis, keepdims=True)) + x_max


# ---------------------------------------------------------------------------
# Moving average
# ---------------------------------------------------------------------------


def moving_average(
    values: Sequence[float],
    *,
    window: int = 5,
    mode: str = "simple",
) -> list[float]:
    """Compute a moving average.

    Parameters
    ----------
    mode:
        ``"simple"`` — equally weighted window.
        ``"exponential"`` — exponential moving average (window = span).
    """
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return []

    if mode == "exponential":
        alpha = 2.0 / (window + 1)
        result = np.empty(n)
        result[0] = arr[0]
        for i in range(1, n):
            result[i] = alpha * arr[i] + (1 - alpha) * result[i - 1]
        return result.tolist()

    # simple
    result = np.empty(n)
    cumsum = np.cumsum(arr)
    for i in range(n):
        lo = max(0, i - window + 1)
        result[i] = (cumsum[i] - (cumsum[lo - 1] if lo > 0 else 0.0)) / (i - lo + 1)
    return result.tolist()


# ---------------------------------------------------------------------------
# Z-score
# ---------------------------------------------------------------------------


def z_score(
    value: float,
    values: Sequence[float],
    *,
    sample: bool = True,
) -> float:
    """Z-score of *value* relative to the distribution *values*.

    Uses sample std (ddof=1) when *sample* is True, population std otherwise.
    """
    arr = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1 if sample else 0))
    if std < 1e-12:
        return 0.0
    return (value - mean) / std


# ---------------------------------------------------------------------------
# Percentile rank
# ---------------------------------------------------------------------------


def percentile_rank(value: float, values: Sequence[float]) -> float:
    """Percentile rank of *value* within *values* (0–100)."""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return 0.0
    count_below = np.sum(arr < value)
    count_equal = np.sum(arr == value)
    return float((count_below + 0.5 * count_equal) / len(arr) * 100.0)


# ---------------------------------------------------------------------------
# Bootstrap confidence interval
# ---------------------------------------------------------------------------


def bootstrap_ci(
    values: Sequence[float],
    *,
    stat_fn: str = "mean",
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute a bootstrap confidence interval.

    Returns (point_estimate, lower_bound, upper_bound).

    Parameters
    ----------
    stat_fn:
        ``"mean"`` or ``"median"``.
    confidence:
        Confidence level (0 < c < 1).
    """
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.RandomState(seed)
    fn = np.mean if stat_fn == "mean" else np.median

    point = float(fn(arr))
    boot: list[float] = []
    for _ in range(n_bootstrap):
        sample = rng.choice(arr, size=len(arr), replace=True)
        boot.append(float(fn(sample)))

    boot.sort()
    alpha = (1 - confidence) / 2
    lo = boot[max(0, int(alpha * n_bootstrap))]
    hi = boot[min(n_bootstrap - 1, int((1 - alpha) * n_bootstrap))]
    return point, lo, hi
