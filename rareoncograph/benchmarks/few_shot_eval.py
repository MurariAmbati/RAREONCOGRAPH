"""
Few-shot evaluation benchmark for RareOncoGraph.

N-way K-shot classification on held-out cancer types: given K support
examples for each of N cancer classes, classify query cases and measure
accuracy.  Compares to nearest-neighbour and logistic-regression baselines.
"""

from __future__ import annotations

import collections
import logging
import math
import random
from typing import Any, Optional, Sequence

import numpy as np
from pydantic import BaseModel, Field

from rareoncograph.constants import AnalogType, DataSource
from rareoncograph.exceptions import BenchmarkExecutionError, InsufficientTestDataError
from rareoncograph.types import BenchmarkResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Synthetic feature bank (gene-expression-like profiles per cancer type)
# ---------------------------------------------------------------------------

class CancerFeatureBank(BaseModel):
    """Feature vectors for N cancer types, M samples each."""
    cancer_id: str
    feature_dim: int = 50
    samples: list[list[float]] = Field(default_factory=list)


_CANCER_SEEDS: dict[str, list[float]] = {
    "ACC":  [0.9, 0.2, 0.1, 0.8, 0.05, 0.7, 0.3, 0.6, 0.15, 0.4],
    "CHOL": [0.3, 0.85, 0.6, 0.15, 0.7, 0.1, 0.5, 0.2, 0.75, 0.4],
    "MESO": [0.1, 0.3, 0.9, 0.4, 0.2, 0.8, 0.05, 0.7, 0.3, 0.6],
    "PCPG": [0.7, 0.1, 0.3, 0.9, 0.5, 0.15, 0.8, 0.05, 0.6, 0.2],
    "THYM": [0.2, 0.6, 0.4, 0.1, 0.9, 0.3, 0.7, 0.5, 0.1, 0.8],
    "UVM":  [0.5, 0.4, 0.05, 0.3, 0.15, 0.9, 0.6, 0.8, 0.2, 0.7],
    "UCS":  [0.4, 0.7, 0.2, 0.5, 0.6, 0.05, 0.9, 0.3, 0.8, 0.1],
}

# Extend seed vectors to feature_dim by repeating + noise
_FEATURE_DIM = 50
_SAMPLES_PER_CANCER = 30


def _generate_feature_bank(
    seed: int = 42,
    feature_dim: int = _FEATURE_DIM,
    samples_per_cancer: int = _SAMPLES_PER_CANCER,
    noise_std: float = 0.15,
) -> dict[str, CancerFeatureBank]:
    """Generate synthetic feature vectors for each cancer type."""
    rng = np.random.RandomState(seed)
    banks: dict[str, CancerFeatureBank] = {}

    for cancer_id, base_seed in _CANCER_SEEDS.items():
        # Tile seed to fill feature_dim
        base = np.array(base_seed * (feature_dim // len(base_seed) + 1))[:feature_dim]
        samples: list[list[float]] = []
        for _ in range(samples_per_cancer):
            vec = base + rng.normal(0, noise_std, feature_dim)
            vec = np.clip(vec, 0.0, 1.0)
            samples.append(vec.tolist())

        banks[cancer_id] = CancerFeatureBank(
            cancer_id=cancer_id,
            feature_dim=feature_dim,
            samples=samples,
        )

    return banks


# ---------------------------------------------------------------------------
# Classifiers
# ---------------------------------------------------------------------------

def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0


def _euclidean_distance(a: list[float], b: list[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


class NearestCentroidClassifier:
    """Nearest-centroid (prototype network) baseline."""

    def fit(self, support: dict[str, list[list[float]]]) -> None:
        self._centroids: dict[str, list[float]] = {}
        for label, vecs in support.items():
            n = len(vecs)
            dim = len(vecs[0])
            centroid = [sum(vecs[i][d] for i in range(n)) / n for d in range(dim)]
            self._centroids[label] = centroid

    def predict(self, query: list[float]) -> str:
        best_label = ""
        best_sim = -1.0
        for label, centroid in self._centroids.items():
            sim = _cosine_similarity(query, centroid)
            if sim > best_sim:
                best_sim = sim
                best_label = label
        return best_label


class KNNClassifier:
    """K-Nearest Neighbours baseline."""

    def __init__(self, k: int = 3) -> None:
        self._k = k
        self._examples: list[tuple[str, list[float]]] = []

    def fit(self, support: dict[str, list[list[float]]]) -> None:
        self._examples = []
        for label, vecs in support.items():
            for v in vecs:
                self._examples.append((label, v))

    def predict(self, query: list[float]) -> str:
        dists = [
            (_euclidean_distance(query, v), label)
            for label, v in self._examples
        ]
        dists.sort(key=lambda x: x[0])
        votes: collections.Counter[str] = collections.Counter()
        for _, lbl in dists[: self._k]:
            votes[lbl] += 1
        return votes.most_common(1)[0][0]


class LogisticRegressionClassifier:
    """Minimal softmax regression baseline (gradient descent)."""

    def __init__(self, lr: float = 0.1, epochs: int = 200) -> None:
        self._lr = lr
        self._epochs = epochs
        self._W: Optional[np.ndarray] = None
        self._labels: list[str] = []

    def _softmax(self, logits: np.ndarray) -> np.ndarray:
        e = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
        return e / e.sum(axis=-1, keepdims=True)

    def fit(self, support: dict[str, list[list[float]]]) -> None:
        self._labels = sorted(support.keys())
        label_to_idx = {lbl: i for i, lbl in enumerate(self._labels)}

        X_list: list[list[float]] = []
        y_list: list[int] = []
        for label, vecs in support.items():
            idx = label_to_idx[label]
            for v in vecs:
                X_list.append(v)
                y_list.append(idx)

        X = np.array(X_list, dtype=np.float64)
        y = np.array(y_list, dtype=np.int64)
        n_classes = len(self._labels)
        dim = X.shape[1]

        self._W = np.zeros((dim, n_classes), dtype=np.float64)

        for _ in range(self._epochs):
            logits = X @ self._W
            probs = self._softmax(logits)
            one_hot = np.zeros_like(probs)
            one_hot[np.arange(len(y)), y] = 1.0
            grad = X.T @ (probs - one_hot) / len(y)
            self._W -= self._lr * grad

    def predict(self, query: list[float]) -> str:
        if self._W is None:
            return self._labels[0] if self._labels else ""
        x = np.array(query, dtype=np.float64)
        logits = x @ self._W
        return self._labels[int(np.argmax(logits))]


# ---------------------------------------------------------------------------
# Episode sampling
# ---------------------------------------------------------------------------

class Episode(BaseModel):
    """One N-way K-shot episode."""
    n_way: int
    k_shot: int
    support: dict[str, list[list[float]]] = Field(default_factory=dict)
    queries: list[tuple[str, list[float]]] = Field(default_factory=list)


def _sample_episodes(
    banks: dict[str, CancerFeatureBank],
    n_way: int,
    k_shot: int,
    n_query: int,
    n_episodes: int,
    rng: random.Random,
) -> list[Episode]:
    """Sample N-way K-shot episodes."""
    all_ids = sorted(banks.keys())
    if n_way > len(all_ids):
        raise InsufficientTestDataError(
            f"Requested {n_way}-way but only {len(all_ids)} cancer types available"
        )

    episodes: list[Episode] = []
    for _ in range(n_episodes):
        chosen = rng.sample(all_ids, n_way)
        support: dict[str, list[list[float]]] = {}
        queries: list[tuple[str, list[float]]] = []

        for cid in chosen:
            samples = list(banks[cid].samples)
            rng.shuffle(samples)
            if len(samples) < k_shot + n_query:
                raise InsufficientTestDataError(
                    f"Not enough samples for {cid}: have {len(samples)}, "
                    f"need {k_shot + n_query}"
                )
            support[cid] = samples[:k_shot]
            for s in samples[k_shot : k_shot + n_query]:
                queries.append((cid, s))

        rng.shuffle(queries)
        episodes.append(Episode(n_way=n_way, k_shot=k_shot, support=support, queries=queries))

    return episodes


# ---------------------------------------------------------------------------
# Benchmark class
# ---------------------------------------------------------------------------

class FewShotEvaluationBenchmark:
    """
    Few-shot classification benchmark.

    Generates N-way K-shot episodes, evaluates multiple classifiers
    (nearest centroid, KNN, logistic regression), and reports accuracy
    as a function of K.
    """

    DEFAULT_N_WAY = 5
    DEFAULT_K_SHOTS = [1, 3, 5, 10]
    DEFAULT_N_QUERY = 5
    DEFAULT_N_EPISODES = 50

    def __init__(
        self,
        feature_banks: Optional[dict[str, CancerFeatureBank]] = None,
        seed: int = 42,
        n_way: int = DEFAULT_N_WAY,
        k_shots: Optional[list[int]] = None,
        n_query: int = DEFAULT_N_QUERY,
        n_episodes: int = DEFAULT_N_EPISODES,
    ) -> None:
        self._banks = feature_banks or _generate_feature_bank(seed=seed)
        self._rng = random.Random(seed)
        self._n_way = min(n_way, len(self._banks))
        self._k_shots = k_shots or self.DEFAULT_K_SHOTS
        self._n_query = n_query
        self._n_episodes = n_episodes

        if len(self._banks) < 2:
            raise InsufficientTestDataError(
                "Few-shot benchmark needs at least 2 cancer types"
            )

    def _evaluate_classifier(
        self,
        classifier: Any,
        episodes: list[Episode],
    ) -> list[float]:
        """Return per-episode accuracy for a classifier."""
        accuracies: list[float] = []
        for ep in episodes:
            classifier.fit(ep.support)
            correct = 0
            total = 0
            for true_label, query_vec in ep.queries:
                pred = classifier.predict(query_vec)
                if pred == true_label:
                    correct += 1
                total += 1
            accuracies.append(correct / total if total > 0 else 0.0)
        return accuracies

    def run(self) -> list[BenchmarkResult]:
        """Execute the few-shot evaluation benchmark."""
        results: list[BenchmarkResult] = []

        classifiers = {
            "nearest_centroid": NearestCentroidClassifier(),
            "knn_3": KNNClassifier(k=3),
            "logistic_regression": LogisticRegressionClassifier(),
        }

        for k_shot in self._k_shots:
            max_available = min(
                len(bank.samples) for bank in self._banks.values()
            )
            if k_shot + self._n_query > max_available:
                logger.warning(
                    "Skipping k=%d: need %d samples but max available is %d",
                    k_shot, k_shot + self._n_query, max_available,
                )
                continue

            episodes = _sample_episodes(
                self._banks,
                n_way=self._n_way,
                k_shot=k_shot,
                n_query=self._n_query,
                n_episodes=self._n_episodes,
                rng=self._rng,
            )

            for clf_name, clf in classifiers.items():
                accs = self._evaluate_classifier(clf, episodes)
                mean_acc = sum(accs) / len(accs) if accs else 0.0
                std_acc = (
                    math.sqrt(sum((a - mean_acc) ** 2 for a in accs) / len(accs))
                    if len(accs) > 1 else 0.0
                )
                results.append(
                    BenchmarkResult(
                        benchmark_name="few_shot",
                        metric_name=f"{clf_name}_acc@k{k_shot}",
                        value=round(mean_acc, 4),
                        std=round(std_acc, 4),
                        n_samples=len(accs),
                        details={
                            "n_way": self._n_way,
                            "k_shot": k_shot,
                            "n_episodes": self._n_episodes,
                            "per_episode": [round(a, 4) for a in accs[:10]],
                        },
                    )
                )

        logger.info(
            "FewShotEvaluationBenchmark completed: %d results across %d k-values "
            "and %d classifiers",
            len(results),
            len(self._k_shots),
            len(classifiers),
        )
        return results

    def learning_curve(self) -> dict[str, list[tuple[int, float]]]:
        """
        Compute accuracy vs K for each classifier.
        Returns {classifier_name: [(k, accuracy), ...]}.
        """
        results = self.run()
        curves: dict[str, list[tuple[int, float]]] = {}
        for r in results:
            parts = r.metric_name.split("_acc@k")
            if len(parts) != 2:
                continue
            clf_name = parts[0]
            k = int(parts[1])
            curves.setdefault(clf_name, []).append((k, r.value))

        for clf_name in curves:
            curves[clf_name].sort(key=lambda x: x[0])

        return curves
