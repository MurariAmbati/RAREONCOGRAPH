"""
HeterogeneityHandler – handle data heterogeneity in federated
rare cancer learning.

Non-IID detection, data distribution alignment, gradient diversity
measurement, client clustering for personalised FL, and adaptive
personalisation strategy selection.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from enum import Enum, unique
from typing import Any, Optional

import numpy as np
import torch
import torch.nn.functional as F

from rareoncograph.exceptions import RareOncoGraphError

logger = logging.getLogger(__name__)


class HeterogeneityError(RareOncoGraphError):
    """Raised on heterogeneity analysis errors."""


@unique
class PersonalisationStrategy(str, Enum):
    """Strategies for handling data heterogeneity."""
    GLOBAL = "global"            # Standard FedAvg – data is roughly IID
    LOCAL_FINETUNE = "local_finetune"  # Fine-tune global model locally
    CLUSTERED = "clustered"      # Cluster clients and train per-cluster models
    PER_LAYER = "per_layer"      # Personalise some layers, share others
    MIXTURE = "mixture"          # Mixture-of-experts across clusters
    META = "meta"                # Meta-learning personalisation


@dataclass
class DistributionStats:
    """Statistics about a single client's data distribution."""
    client_id: str
    class_counts: dict[str, int] = field(default_factory=dict)
    class_proportions: dict[str, float] = field(default_factory=dict)
    num_classes: int = 0
    total_samples: int = 0
    entropy: float = 0.0
    gini: float = 0.0


@dataclass
class HeterogeneityReport:
    """Global heterogeneity assessment across the federation."""
    num_clients: int = 0
    global_class_counts: dict[str, int] = field(default_factory=dict)
    js_divergence_matrix: Optional[np.ndarray] = None
    mean_js_divergence: float = 0.0
    max_js_divergence: float = 0.0
    label_skew: float = 0.0
    feature_skew: float = 0.0
    gradient_diversity: float = 0.0
    recommended_strategy: PersonalisationStrategy = PersonalisationStrategy.GLOBAL
    client_stats: list[DistributionStats] = field(default_factory=list)


@dataclass
class ClusterAssignment:
    """Cluster assignment for clients."""
    cluster_id: int
    client_ids: list[str]
    centroid: Optional[torch.Tensor] = None


# ---------------------------------------------------------------------------
# HeterogeneityHandler
# ---------------------------------------------------------------------------


class HeterogeneityHandler:
    """Analyse and mitigate data heterogeneity across federated clients."""

    def __init__(
        self,
        device: Optional[torch.device] = None,
        js_threshold_low: float = 0.1,
        js_threshold_high: float = 0.4,
    ) -> None:
        self.device = device or torch.device("cpu")
        self.js_threshold_low = js_threshold_low
        self.js_threshold_high = js_threshold_high

        self._latest_report: Optional[HeterogeneityReport] = None
        self._cluster_cache: dict[str, list[ClusterAssignment]] = {}

        logger.info("HeterogeneityHandler initialised")

    # ------------------------------------------------------------------
    # Non-IID measurement
    # ------------------------------------------------------------------

    def measure_noniid(
        self,
        client_distributions: dict[str, dict[str, int]],
    ) -> HeterogeneityReport:
        """Measure the degree of non-IID-ness across clients.

        Computes:
          - Per-client entropy and Gini index
          - Pairwise Jensen-Shannon divergence
          - Label skew (variance of class proportions across clients)
        """
        if not client_distributions:
            raise HeterogeneityError("No client distributions provided")

        # Compute global distribution
        global_counts: dict[str, int] = {}
        for dist in client_distributions.values():
            for cls, cnt in dist.items():
                global_counts[cls] = global_counts.get(cls, 0) + cnt
        all_classes = sorted(global_counts.keys())

        # Per-client stats
        client_stats: list[DistributionStats] = []
        prop_matrix: list[np.ndarray] = []

        for cid, dist in client_distributions.items():
            total = sum(dist.values())
            total = max(total, 1)
            proportions = {cls: dist.get(cls, 0) / total for cls in all_classes}
            entropy = self._entropy(list(proportions.values()))
            gini = self._gini(list(proportions.values()))

            stats = DistributionStats(
                client_id=cid,
                class_counts=dict(dist),
                class_proportions=proportions,
                num_classes=sum(1 for v in dist.values() if v > 0),
                total_samples=total,
                entropy=entropy,
                gini=gini,
            )
            client_stats.append(stats)
            prop_matrix.append(np.array([proportions[c] for c in all_classes]))

        prop_array = np.array(prop_matrix)

        # Pairwise JS divergence
        n = len(client_stats)
        js_matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                jsd = self._js_divergence(prop_array[i], prop_array[j])
                js_matrix[i, j] = jsd
                js_matrix[j, i] = jsd

        # Label skew: mean variance of class proportions across clients
        label_skew = float(np.mean(np.var(prop_array, axis=0)))

        mean_js = float(js_matrix[np.triu_indices(n, k=1)].mean()) if n > 1 else 0.0
        max_js = float(js_matrix.max()) if n > 1 else 0.0

        # Determine recommended strategy
        strategy = self._recommend_strategy(mean_js, label_skew, n)

        report = HeterogeneityReport(
            num_clients=n,
            global_class_counts=global_counts,
            js_divergence_matrix=js_matrix,
            mean_js_divergence=mean_js,
            max_js_divergence=max_js,
            label_skew=label_skew,
            recommended_strategy=strategy,
            client_stats=client_stats,
        )
        self._latest_report = report

        logger.info(
            "Non-IID measurement: %d clients, mean_JS=%.4f, max_JS=%.4f, "
            "label_skew=%.6f → strategy=%s",
            n,
            mean_js,
            max_js,
            label_skew,
            strategy.value,
        )
        return report

    # ------------------------------------------------------------------
    # Client clustering
    # ------------------------------------------------------------------

    def cluster_clients(
        self,
        client_models: dict[str, dict[str, torch.Tensor]],
        n_clusters: Optional[int] = None,
        method: str = "kmeans",
    ) -> list[ClusterAssignment]:
        """Cluster clients based on model parameter similarity.

        Uses flattened model parameters as feature vectors and applies
        k-means. If *n_clusters* is not specified, selects via the
        elbow heuristic.
        """
        if not client_models:
            raise HeterogeneityError("No client models provided")

        client_ids = list(client_models.keys())
        features: list[torch.Tensor] = []
        for cid in client_ids:
            flat = torch.cat([v.flatten().float() for v in client_models[cid].values()])
            features.append(flat)

        feature_matrix = torch.stack(features)  # [N, D]
        n = feature_matrix.size(0)

        if n_clusters is None:
            n_clusters = self._elbow_k(feature_matrix, max_k=min(n, 8))
        n_clusters = min(n_clusters, n)

        # Simple k-means
        assignments = self._kmeans(feature_matrix, n_clusters)

        clusters: list[ClusterAssignment] = []
        for k in range(n_clusters):
            member_indices = [i for i, a in enumerate(assignments) if a == k]
            if not member_indices:
                continue
            member_ids = [client_ids[i] for i in member_indices]
            centroid = feature_matrix[member_indices].mean(dim=0)
            clusters.append(ClusterAssignment(
                cluster_id=k,
                client_ids=member_ids,
                centroid=centroid,
            ))

        self._cluster_cache[f"round_{len(self._cluster_cache)}"] = clusters

        logger.info(
            "Clustered %d clients into %d clusters (method=%s)",
            n,
            len(clusters),
            method,
        )
        return clusters

    # ------------------------------------------------------------------
    # Distribution alignment
    # ------------------------------------------------------------------

    def align_distributions(
        self,
        source_dist: dict[str, float],
        target_dist: dict[str, float],
    ) -> dict[str, float]:
        """Compute importance weights to align source distribution to target.

        Returns per-class importance weights for re-weighting the
        source client's loss function.
        """
        all_classes = set(source_dist) | set(target_dist)
        weights: dict[str, float] = {}

        for cls in all_classes:
            s = source_dist.get(cls, 1e-8)
            t = target_dist.get(cls, 1e-8)
            weights[cls] = t / max(s, 1e-8)

        # Clip extreme weights to avoid instability
        max_weight = 10.0
        min_weight = 0.1
        for cls in weights:
            weights[cls] = min(max(weights[cls], min_weight), max_weight)

        # Renormalise
        total = sum(weights.values())
        n = len(weights)
        for cls in weights:
            weights[cls] = weights[cls] / total * n

        logger.debug("Distribution alignment: %d classes, max_w=%.2f", len(weights), max(weights.values()))
        return weights

    # ------------------------------------------------------------------
    # Gradient diversity
    # ------------------------------------------------------------------

    def compute_gradient_diversity(
        self,
        client_gradients: dict[str, dict[str, torch.Tensor]],
    ) -> float:
        """Measure gradient diversity across clients.

        Gradient diversity = 1 - (||Σ g_i||² / (N * Σ ||g_i||²))
        where g_i are the per-client gradient vectors.
        A value of 0 means all gradients are identical;
        a value close to 1 means high diversity (non-IID).
        """
        if not client_gradients:
            return 0.0

        client_ids = list(client_gradients.keys())
        n = len(client_ids)
        if n < 2:
            return 0.0

        flat_grads: list[torch.Tensor] = []
        for cid in client_ids:
            flat = torch.cat([
                g.flatten().float().to(self.device)
                for g in client_gradients[cid].values()
            ])
            flat_grads.append(flat)

        grad_stack = torch.stack(flat_grads)  # [N, D]
        sum_grad = grad_stack.sum(dim=0)
        sum_grad_norm_sq = sum_grad.norm(2) ** 2
        sum_ind_norms_sq = (grad_stack.norm(2, dim=1) ** 2).sum()

        if sum_ind_norms_sq < 1e-12:
            return 0.0

        diversity = 1.0 - (sum_grad_norm_sq / (n * sum_ind_norms_sq)).item()
        diversity = max(0.0, min(1.0, diversity))

        if self._latest_report is not None:
            self._latest_report.gradient_diversity = diversity

        logger.info("Gradient diversity: %.4f (%d clients)", diversity, n)
        return diversity

    # ------------------------------------------------------------------
    # Personalisation strategy selection
    # ------------------------------------------------------------------

    def personalization_strategy(
        self,
        heterogeneity_level: Optional[float] = None,
        num_clients: Optional[int] = None,
        gradient_diversity: Optional[float] = None,
    ) -> dict[str, Any]:
        """Select a personalisation strategy based on heterogeneity level.

        Returns the recommended strategy and its configuration.
        """
        if heterogeneity_level is None and self._latest_report is not None:
            heterogeneity_level = self._latest_report.mean_js_divergence

        if heterogeneity_level is None:
            heterogeneity_level = 0.0

        n = num_clients or (self._latest_report.num_clients if self._latest_report else 2)
        gd = gradient_diversity or (
            self._latest_report.gradient_diversity if self._latest_report else 0.0
        )

        strategy = self._recommend_strategy(heterogeneity_level, gd, n)

        config: dict[str, Any] = {
            "strategy": strategy.value,
            "heterogeneity_level": heterogeneity_level,
            "gradient_diversity": gd,
            "num_clients": n,
        }

        if strategy == PersonalisationStrategy.GLOBAL:
            config["description"] = "Data is approximately IID – use standard FedAvg"
        elif strategy == PersonalisationStrategy.LOCAL_FINETUNE:
            config["description"] = "Moderate heterogeneity – fine-tune globally trained model locally"
            config["finetune_epochs"] = max(1, int(heterogeneity_level * 10))
            config["finetune_lr"] = 1e-4
        elif strategy == PersonalisationStrategy.CLUSTERED:
            config["description"] = "High heterogeneity – cluster clients and train per-cluster models"
            config["recommended_clusters"] = max(2, min(n // 2, 5))
        elif strategy == PersonalisationStrategy.PER_LAYER:
            config["description"] = "Personalise final layers while sharing feature extractor"
            config["shared_pattern"] = "backbone|encoder|feature"
            config["personal_pattern"] = "head|classifier|fc|output"
        elif strategy == PersonalisationStrategy.MIXTURE:
            config["description"] = "Very high heterogeneity – mixture of experts approach"
            config["num_experts"] = max(2, n // 3)
        elif strategy == PersonalisationStrategy.META:
            config["description"] = "Use meta-learning (MAML/Reptile) for fast adaptation"
            config["inner_lr"] = 1e-2
            config["inner_steps"] = 5

        logger.info(
            "Personalisation strategy: %s (het=%.4f, gd=%.4f, n=%d)",
            strategy.value,
            heterogeneity_level,
            gd,
            n,
        )
        return config

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _recommend_strategy(
        self,
        mean_js: float,
        label_skew_or_gd: float,
        n_clients: int,
    ) -> PersonalisationStrategy:
        """Heuristic strategy recommendation."""
        combined = 0.6 * mean_js + 0.4 * label_skew_or_gd

        if combined < self.js_threshold_low:
            return PersonalisationStrategy.GLOBAL
        elif combined < self.js_threshold_high:
            if n_clients >= 6:
                return PersonalisationStrategy.CLUSTERED
            return PersonalisationStrategy.LOCAL_FINETUNE
        else:
            if n_clients <= 3:
                return PersonalisationStrategy.META
            if n_clients >= 8:
                return PersonalisationStrategy.MIXTURE
            return PersonalisationStrategy.PER_LAYER

    @staticmethod
    def _entropy(probs: list[float]) -> float:
        """Shannon entropy of a discrete distribution."""
        return -sum(p * math.log(p + 1e-12) for p in probs if p > 0)

    @staticmethod
    def _gini(probs: list[float]) -> float:
        """Gini impurity index."""
        return 1.0 - sum(p * p for p in probs)

    @staticmethod
    def _kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
        """KL divergence D(P || Q) with smoothing."""
        eps = 1e-10
        p = np.clip(p, eps, None)
        q = np.clip(q, eps, None)
        p = p / p.sum()
        q = q / q.sum()
        return float(np.sum(p * np.log(p / q)))

    @classmethod
    def _js_divergence(cls, p: np.ndarray, q: np.ndarray) -> float:
        """Jensen-Shannon divergence (symmetric, bounded [0, ln2])."""
        m = 0.5 * (p + q)
        return 0.5 * cls._kl_divergence(p, m) + 0.5 * cls._kl_divergence(q, m)

    def _kmeans(
        self,
        data: torch.Tensor,
        k: int,
        max_iter: int = 100,
    ) -> list[int]:
        """Simple k-means clustering on a [N, D] tensor."""
        n = data.size(0)
        rng = np.random.default_rng()
        indices = rng.choice(n, size=k, replace=False)
        centroids = data[indices].clone()

        assignments = [0] * n
        for _ in range(max_iter):
            # Assign
            dists = torch.cdist(data, centroids)  # [N, K]
            new_assignments = dists.argmin(dim=1).tolist()

            if new_assignments == assignments:
                break
            assignments = new_assignments

            # Update centroids
            for c in range(k):
                members = [i for i, a in enumerate(assignments) if a == c]
                if members:
                    centroids[c] = data[members].mean(dim=0)

        return assignments

    def _elbow_k(self, data: torch.Tensor, max_k: int = 8) -> int:
        """Select k via the elbow method (inertia drop-off)."""
        n = data.size(0)
        if n <= 2:
            return min(n, 2)

        inertias: list[float] = []
        for k in range(1, min(max_k + 1, n + 1)):
            assignments = self._kmeans(data, k)
            centroids: list[torch.Tensor] = []
            for c in range(k):
                members = [i for i, a in enumerate(assignments) if a == c]
                centroids.append(data[members].mean(dim=0) if members else data[0])
            inertia = 0.0
            for i, a in enumerate(assignments):
                inertia += (data[i] - centroids[a]).norm(2).item() ** 2
            inertias.append(inertia)

        if len(inertias) < 3:
            return 2

        # Find the elbow (max second derivative)
        diffs = [inertias[i] - inertias[i + 1] for i in range(len(inertias) - 1)]
        if len(diffs) < 2:
            return 2
        second_diffs = [diffs[i] - diffs[i + 1] for i in range(len(diffs) - 1)]
        best_k = int(np.argmax(second_diffs)) + 2  # +2 because of indexing offset
        return max(2, min(best_k, max_k))
