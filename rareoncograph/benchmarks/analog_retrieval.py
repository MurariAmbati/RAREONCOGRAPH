"""
Analog retrieval benchmark for RareOncoGraph.

Evaluates how well the system identifies relevant analog (donor) cancer types
for a query rare cancer.  Uses expert-curated ground-truth analog pairs and
computes ranking metrics (Recall@K, NDCG, MAP, MRR).
"""

from __future__ import annotations

import itertools
import logging
import math
import random
from typing import Any, Optional, Sequence

from pydantic import BaseModel, Field

from rareoncograph.constants import AnalogType, DataSource
from rareoncograph.exceptions import BenchmarkExecutionError, InsufficientTestDataError
from rareoncograph.types import BenchmarkResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Ground-truth analog pairs (expert-curated from literature / TCGA PanCan)
# ---------------------------------------------------------------------------

class AnalogPair(BaseModel):
    """One expert-curated analog relationship."""
    rare_cancer: str
    analog_cancer: str
    analog_type: AnalogType
    confidence: float = 1.0
    source: str = "expert"
    pmids: list[str] = Field(default_factory=list)


# Representative curated pairs used as ground truth
_CURATED_PAIRS: list[dict[str, Any]] = [
    {"rare_cancer": "ACC", "analog_cancer": "HCC", "analog_type": AnalogType.MOLECULAR,
     "confidence": 0.8, "pmids": ["26018084"]},
    {"rare_cancer": "ACC", "analog_cancer": "UCEC", "analog_type": AnalogType.MOLECULAR,
     "confidence": 0.7},
    {"rare_cancer": "ACC", "analog_cancer": "PCPG", "analog_type": AnalogType.MOLECULAR,
     "confidence": 0.75, "pmids": ["24311514"]},
    {"rare_cancer": "CHOL", "analog_cancer": "HCC", "analog_type": AnalogType.HISTOLOGICAL,
     "confidence": 0.85, "pmids": ["35085862"]},
    {"rare_cancer": "CHOL", "analog_cancer": "PAAD", "analog_type": AnalogType.MOLECULAR,
     "confidence": 0.7},
    {"rare_cancer": "MESO", "analog_cancer": "CCRCC", "analog_type": AnalogType.MOLECULAR,
     "confidence": 0.8, "pmids": ["29489754"]},
    {"rare_cancer": "MESO", "analog_cancer": "UVM", "analog_type": AnalogType.MOLECULAR,
     "confidence": 0.75, "pmids": ["29489754"]},
    {"rare_cancer": "PCPG", "analog_cancer": "CCRCC", "analog_type": AnalogType.MOLECULAR,
     "confidence": 0.85, "pmids": ["28248203"]},
    {"rare_cancer": "PCPG", "analog_cancer": "GIST", "analog_type": AnalogType.THERAPEUTIC,
     "confidence": 0.6},
    {"rare_cancer": "THYM", "analog_cancer": "LUAD", "analog_type": AnalogType.MOLECULAR,
     "confidence": 0.65},
    {"rare_cancer": "UVM", "analog_cancer": "SKCM", "analog_type": AnalogType.HISTOLOGICAL,
     "confidence": 0.9, "pmids": ["28249167"]},
    {"rare_cancer": "UVM", "analog_cancer": "MESO", "analog_type": AnalogType.MOLECULAR,
     "confidence": 0.7},
    {"rare_cancer": "UCS", "analog_cancer": "HGSOC", "analog_type": AnalogType.MOLECULAR,
     "confidence": 0.85, "pmids": ["28249182"]},
    {"rare_cancer": "UCS", "analog_cancer": "UCEC", "analog_type": AnalogType.HISTOLOGICAL,
     "confidence": 0.8},
    {"rare_cancer": "UCS", "analog_cancer": "TNBC", "analog_type": AnalogType.MOLECULAR,
     "confidence": 0.6},
    {"rare_cancer": "DLBC", "analog_cancer": "CLL", "analog_type": AnalogType.MOLECULAR,
     "confidence": 0.65},
    {"rare_cancer": "KICH", "analog_cancer": "KIRP", "analog_type": AnalogType.HISTOLOGICAL,
     "confidence": 0.8},
    {"rare_cancer": "KICH", "analog_cancer": "CCRCC", "analog_type": AnalogType.MOLECULAR,
     "confidence": 0.75},
]


def _build_ground_truth() -> dict[str, list[AnalogPair]]:
    """Parse curated pairs into per-rare-cancer lookup."""
    gt: dict[str, list[AnalogPair]] = {}
    for entry in _CURATED_PAIRS:
        pair = AnalogPair.model_validate(entry)
        gt.setdefault(pair.rare_cancer, []).append(pair)
    return gt


# ---------------------------------------------------------------------------
# Ranking metrics
# ---------------------------------------------------------------------------

def _recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Recall@K — fraction of relevant items in top-K."""
    if not relevant:
        return 0.0
    hits = sum(1 for item in retrieved[:k] if item in relevant)
    return hits / len(relevant)


def _precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Precision@K — fraction of top-K that are relevant."""
    if k == 0:
        return 0.0
    hits = sum(1 for item in retrieved[:k] if item in relevant)
    return hits / k


def _average_precision(retrieved: list[str], relevant: set[str]) -> float:
    """Average precision for a single query."""
    if not relevant:
        return 0.0
    hits = 0
    sum_prec = 0.0
    for i, item in enumerate(retrieved):
        if item in relevant:
            hits += 1
            sum_prec += hits / (i + 1)
    return sum_prec / len(relevant) if relevant else 0.0


def _reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    """Reciprocal rank — 1/rank of first relevant result."""
    for i, item in enumerate(retrieved):
        if item in relevant:
            return 1.0 / (i + 1)
    return 0.0


def _dcg(relevances: list[float], k: int) -> float:
    """Discounted cumulative gain at k."""
    return sum(
        rel / math.log2(i + 2) for i, rel in enumerate(relevances[:k])
    )


def _ndcg_at_k(
    retrieved: list[str],
    relevance_map: dict[str, float],
    k: int,
) -> float:
    """Normalised Discounted Cumulative Gain at K."""
    rels = [relevance_map.get(item, 0.0) for item in retrieved[:k]]
    ideal_rels = sorted(relevance_map.values(), reverse=True)[:k]
    dcg_val = _dcg(rels, k)
    idcg_val = _dcg(ideal_rels, k)
    return dcg_val / idcg_val if idcg_val > 0 else 0.0


# ---------------------------------------------------------------------------
# Benchmark class
# ---------------------------------------------------------------------------

class AnalogRetrievalBenchmark:
    """
    Benchmark analog retrieval quality.

    Simulates a retrieval system: for each rare cancer in the ground-truth set,
    score all candidate analogs and compare the ranking against the expert
    curated pairs.  When no external retriever is supplied, uses a built-in
    heuristic scorer (Jaccard on driver-gene sets from disease packs).
    """

    K_VALUES = (1, 3, 5, 10)

    def __init__(
        self,
        ground_truth: Optional[dict[str, list[AnalogPair]]] = None,
        retriever: Any | None = None,
        seed: int = 42,
    ) -> None:
        self._gt = ground_truth or _build_ground_truth()
        self._retriever = retriever
        self._rng = random.Random(seed)

        if len(self._gt) < 2:
            raise InsufficientTestDataError(
                "Need at least 2 rare cancers in ground truth"
            )

    # ------------------------------------------------------------------
    # Built-in scoring heuristic (Jaccard on driver-gene symbols)
    # ------------------------------------------------------------------

    def _heuristic_score(
        self,
        query_genes: set[str],
        candidate_genes: set[str],
    ) -> float:
        """Simple Jaccard similarity on gene symbol sets."""
        if not query_genes and not candidate_genes:
            return 0.0
        intersection = query_genes & candidate_genes
        union = query_genes | candidate_genes
        return len(intersection) / len(union) if union else 0.0

    def _get_pack_genes(self, cancer_id: str) -> set[str]:
        """Try to load driver genes from a registered disease pack."""
        try:
            from rareoncograph.disease_packs import DiseasePackRegistry
            registry = DiseasePackRegistry()
            registry.auto_discover("rareoncograph.disease_packs.packs")
            pack = registry.get(cancer_id)
            return {d.gene_symbol for d in pack.get_known_drivers()}
        except Exception:
            return set()

    def _retrieve_candidates(
        self, query_cancer: str, all_candidates: list[str]
    ) -> list[str]:
        """Rank candidates for a query rare cancer."""
        if self._retriever is not None:
            return self._retriever.retrieve(query_cancer, all_candidates)

        query_genes = self._get_pack_genes(query_cancer)

        scored: list[tuple[str, float]] = []
        for cand in all_candidates:
            if cand == query_cancer:
                continue
            cand_genes = self._get_pack_genes(cand)
            score = self._heuristic_score(query_genes, cand_genes)
            scored.append((cand, score))

        # Break ties randomly for fairness
        self._rng.shuffle(scored)
        scored.sort(key=lambda x: x[1], reverse=True)
        return [c for c, _ in scored]

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------

    def run(self) -> list[BenchmarkResult]:
        """Execute the benchmark and return a list of BenchmarkResult."""
        all_known_cancers = sorted(
            {pair.analog_cancer for pairs in self._gt.values() for pair in pairs}
            | set(self._gt.keys())
        )

        per_query_metrics: dict[str, list[float]] = {
            f"recall@{k}": [] for k in self.K_VALUES
        }
        per_query_metrics.update({
            f"ndcg@{k}": [] for k in self.K_VALUES
        })
        per_query_metrics["map"] = []
        per_query_metrics["mrr"] = []

        for query_cancer, gt_pairs in self._gt.items():
            relevant = {p.analog_cancer for p in gt_pairs}
            relevance_map = {p.analog_cancer: p.confidence for p in gt_pairs}

            retrieved = self._retrieve_candidates(query_cancer, all_known_cancers)

            for k in self.K_VALUES:
                per_query_metrics[f"recall@{k}"].append(
                    _recall_at_k(retrieved, relevant, k)
                )
                per_query_metrics[f"ndcg@{k}"].append(
                    _ndcg_at_k(retrieved, relevance_map, k)
                )

            per_query_metrics["map"].append(
                _average_precision(retrieved, relevant)
            )
            per_query_metrics["mrr"].append(
                _reciprocal_rank(retrieved, relevant)
            )

        # Aggregate
        results: list[BenchmarkResult] = []
        for metric_name, values in per_query_metrics.items():
            if not values:
                continue
            mean_val = sum(values) / len(values)
            std_val = (
                math.sqrt(sum((v - mean_val) ** 2 for v in values) / len(values))
                if len(values) > 1 else 0.0
            )
            results.append(
                BenchmarkResult(
                    benchmark_name="analog_retrieval",
                    metric_name=metric_name,
                    value=round(mean_val, 4),
                    std=round(std_val, 4),
                    n_samples=len(values),
                    details={
                        "per_query": {
                            cancer: round(v, 4)
                            for cancer, v in zip(self._gt.keys(), values)
                        }
                    },
                )
            )

        logger.info(
            "AnalogRetrievalBenchmark completed: %d metrics over %d queries",
            len(results),
            len(self._gt),
        )
        return results

    # ------------------------------------------------------------------
    # Bootstrap confidence intervals
    # ------------------------------------------------------------------

    def bootstrap_ci(
        self,
        results: list[BenchmarkResult],
        n_bootstrap: int = 1000,
        confidence: float = 0.95,
    ) -> dict[str, tuple[float, float]]:
        """Compute bootstrap confidence intervals for each metric."""
        ci: dict[str, tuple[float, float]] = {}
        alpha = (1 - confidence) / 2

        for r in results:
            per_query = r.details.get("per_query", {})
            if not per_query:
                continue
            values = list(per_query.values())
            n = len(values)
            if n < 2:
                continue

            boot_means: list[float] = []
            for _ in range(n_bootstrap):
                sample = [values[self._rng.randint(0, n - 1)] for _ in range(n)]
                boot_means.append(sum(sample) / n)

            boot_means.sort()
            lo = boot_means[int(alpha * n_bootstrap)]
            hi = boot_means[int((1 - alpha) * n_bootstrap) - 1]
            ci[r.metric_name] = (round(lo, 4), round(hi, 4))

        return ci
