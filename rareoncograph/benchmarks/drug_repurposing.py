"""
Drug repurposing benchmark for RareOncoGraph.

Evaluates how well the system predicts approved drugs crossing from one
indication to another, using known FDA cross-indication approvals as
ground truth.  Metrics include precision, recall, F1, and ranking quality.
"""

from __future__ import annotations

import logging
import math
import random
from typing import Any, Optional

from pydantic import BaseModel, Field

from rareoncograph.constants import DataSource, EvidenceTier
from rareoncograph.exceptions import BenchmarkExecutionError, InsufficientTestDataError
from rareoncograph.types import BenchmarkResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Ground-truth cross-indication drug approvals
# ---------------------------------------------------------------------------

class DrugCrossover(BaseModel):
    """One known FDA cross-indication approval."""
    drug_name: str
    original_indication: str
    repurposed_indication: str
    approval_year: int
    evidence_tier: EvidenceTier = EvidenceTier.TIER_1A
    pmids: list[str] = Field(default_factory=list)
    nct_ids: list[str] = Field(default_factory=list)


_KNOWN_CROSSOVERS: list[dict[str, Any]] = [
    {
        "drug_name": "imatinib",
        "original_indication": "CML",
        "repurposed_indication": "GIST",
        "approval_year": 2002,
        "pmids": ["11821453"],
    },
    {
        "drug_name": "imatinib",
        "original_indication": "CML",
        "repurposed_indication": "DFSP",
        "approval_year": 2006,
        "pmids": ["16461911"],
    },
    {
        "drug_name": "pembrolizumab",
        "original_indication": "SKCM",
        "repurposed_indication": "MSI-H_agnostic",
        "approval_year": 2017,
        "pmids": ["28596308"],
    },
    {
        "drug_name": "larotrectinib",
        "original_indication": "NTRK_agnostic",
        "repurposed_indication": "IFS",
        "approval_year": 2018,
        "pmids": ["29466156"],
    },
    {
        "drug_name": "entrectinib",
        "original_indication": "NSCLC",
        "repurposed_indication": "NTRK_agnostic",
        "approval_year": 2019,
        "pmids": ["31838007"],
    },
    {
        "drug_name": "trastuzumab_deruxtecan",
        "original_indication": "BRCA",
        "repurposed_indication": "HER2_agnostic",
        "approval_year": 2024,
        "pmids": ["37870976"],
    },
    {
        "drug_name": "dabrafenib_trametinib",
        "original_indication": "SKCM",
        "repurposed_indication": "BRAF_agnostic",
        "approval_year": 2022,
        "pmids": ["35486694"],
    },
    {
        "drug_name": "selpercatinib",
        "original_indication": "NSCLC",
        "repurposed_indication": "RET_agnostic",
        "approval_year": 2022,
        "pmids": ["36028527"],
    },
    {
        "drug_name": "pemigatinib",
        "original_indication": "CHOL",
        "repurposed_indication": "myeloid_8p11",
        "approval_year": 2022,
        "pmids": ["34649963"],
    },
    {
        "drug_name": "tebentafusp",
        "original_indication": "UVM",
        "repurposed_indication": "UVM",
        "approval_year": 2022,
        "pmids": ["35309836"],
    },
    {
        "drug_name": "belzutifan",
        "original_indication": "CCRCC",
        "repurposed_indication": "VHL_disease",
        "approval_year": 2021,
        "pmids": ["34432976"],
    },
    {
        "drug_name": "olaparib",
        "original_indication": "BRCA_OVCA",
        "repurposed_indication": "BRCA_PDAC",
        "approval_year": 2019,
        "pmids": ["31157956"],
    },
]


def _build_crossover_ground_truth() -> list[DrugCrossover]:
    return [DrugCrossover.model_validate(d) for d in _KNOWN_CROSSOVERS]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _precision_recall_f1(
    predicted: set[str], actual: set[str]
) -> tuple[float, float, float]:
    """Compute precision, recall, F1."""
    if not predicted and not actual:
        return 1.0, 1.0, 1.0
    if not predicted:
        return 0.0, 0.0, 0.0
    if not actual:
        return 0.0, 0.0, 0.0
    tp = len(predicted & actual)
    precision = tp / len(predicted)
    recall = tp / len(actual)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def _average_precision_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """Average precision at K."""
    hits = 0
    sum_prec = 0.0
    for i, item in enumerate(ranked[:k]):
        if item in relevant:
            hits += 1
            sum_prec += hits / (i + 1)
    return sum_prec / min(len(relevant), k) if relevant else 0.0


def _hit_rate_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """Hit rate — 1 if any relevant item is in top-K, else 0."""
    return 1.0 if any(item in relevant for item in ranked[:k]) else 0.0


# ---------------------------------------------------------------------------
# Predictor interface
# ---------------------------------------------------------------------------

class RepurposingPredictor:
    """Interface for a drug repurposing predictor."""

    def predict(
        self,
        rare_cancer: str,
        candidate_drugs: list[str],
    ) -> list[tuple[str, float]]:
        """Return (drug, score) pairs ranked by predicted repurposing likelihood."""
        raise NotImplementedError


class HeuristicPredictor(RepurposingPredictor):
    """
    Baseline heuristic predictor that scores drugs by overlap of
    target pathways between original and query indication.
    """

    _DRUG_PATHWAY_MAP: dict[str, set[str]] = {
        "imatinib": {"KIT", "PDGFRA", "ABL1", "BCR"},
        "pembrolizumab": {"PD1", "PDL1", "TMB", "MSI"},
        "larotrectinib": {"NTRK1", "NTRK2", "NTRK3"},
        "entrectinib": {"NTRK1", "NTRK2", "NTRK3", "ROS1", "ALK"},
        "trastuzumab_deruxtecan": {"ERBB2", "HER2"},
        "dabrafenib_trametinib": {"BRAF", "MAPK", "MEK"},
        "selpercatinib": {"RET"},
        "pemigatinib": {"FGFR1", "FGFR2", "FGFR3"},
        "tebentafusp": {"gp100", "MLANA"},
        "belzutifan": {"HIF2A", "VHL"},
        "olaparib": {"BRCA1", "BRCA2", "PARP", "HRD"},
    }

    _CANCER_PATHWAY_MAP: dict[str, set[str]] = {
        "GIST": {"KIT", "PDGFRA"},
        "DFSP": {"PDGFB", "COL1A1", "PDGFRA"},
        "ACC": {"TP53", "CTNNB1", "IGF2"},
        "CHOL": {"FGFR2", "IDH1", "IDH2", "KRAS"},
        "MESO": {"BAP1", "NF2", "CDKN2A"},
        "PCPG": {"SDHB", "VHL", "RET", "NF1"},
        "THYM": {"GTF2I", "KIT", "EGFR"},
        "UVM": {"GNAQ", "GNA11", "BAP1", "gp100"},
        "UCS": {"TP53", "PTEN", "PIK3CA"},
        "CML": {"ABL1", "BCR"},
        "SKCM": {"BRAF", "NRAS", "PD1", "PDL1"},
        "NSCLC": {"ALK", "ROS1", "RET", "BRAF", "NTRK1"},
        "BRCA": {"ERBB2", "BRCA1", "BRCA2", "HER2"},
        "CCRCC": {"VHL", "HIF2A", "PBRM1"},
    }

    def __init__(self, seed: int = 42):
        self._rng = random.Random(seed)

    def predict(
        self,
        rare_cancer: str,
        candidate_drugs: list[str],
    ) -> list[tuple[str, float]]:
        cancer_pathways = self._CANCER_PATHWAY_MAP.get(rare_cancer, set())
        scored: list[tuple[str, float]] = []
        for drug in candidate_drugs:
            drug_pathways = self._DRUG_PATHWAY_MAP.get(drug, set())
            if not drug_pathways and not cancer_pathways:
                score = 0.0
            elif not drug_pathways or not cancer_pathways:
                score = 0.0
            else:
                score = len(drug_pathways & cancer_pathways) / len(
                    drug_pathways | cancer_pathways
                )
            scored.append((drug, score))

        self._rng.shuffle(scored)
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored


# ---------------------------------------------------------------------------
# Benchmark class
# ---------------------------------------------------------------------------

class DrugRepurposingBenchmark:
    """
    Evaluate drug repurposing predictions against known cross-indication
    approvals.

    For each rare cancer in the ground truth, the system must rank candidate
    drugs.  Ground-truth positives are drugs that actually received
    cross-indication approval.
    """

    K_VALUES = (1, 3, 5)

    def __init__(
        self,
        ground_truth: Optional[list[DrugCrossover]] = None,
        predictor: Optional[RepurposingPredictor] = None,
        seed: int = 42,
    ) -> None:
        self._crossovers = ground_truth or _build_crossover_ground_truth()
        self._predictor = predictor or HeuristicPredictor(seed=seed)
        self._rng = random.Random(seed)

        if len(self._crossovers) < 2:
            raise InsufficientTestDataError(
                "Drug repurposing benchmark needs at least 2 crossover examples"
            )

    def _group_by_indication(self) -> dict[str, list[DrugCrossover]]:
        groups: dict[str, list[DrugCrossover]] = {}
        for c in self._crossovers:
            groups.setdefault(c.repurposed_indication, []).append(c)
        return groups

    def run(self) -> list[BenchmarkResult]:
        """Execute the drug repurposing benchmark."""
        all_drugs = sorted({c.drug_name for c in self._crossovers})
        by_indication = self._group_by_indication()

        precisions: list[float] = []
        recalls: list[float] = []
        f1s: list[float] = []
        hit_rates: dict[int, list[float]] = {k: [] for k in self.K_VALUES}
        ap_scores: dict[int, list[float]] = {k: [] for k in self.K_VALUES}

        per_indication_details: dict[str, dict[str, Any]] = {}

        for indication, crossovers in by_indication.items():
            relevant_drugs = {c.drug_name for c in crossovers}
            ranked = self._predictor.predict(indication, all_drugs)
            ranked_names = [name for name, _ in ranked]

            top_k = set(ranked_names[: len(relevant_drugs)])
            p, r, f = _precision_recall_f1(top_k, relevant_drugs)
            precisions.append(p)
            recalls.append(r)
            f1s.append(f)

            for k in self.K_VALUES:
                hit_rates[k].append(_hit_rate_at_k(ranked_names, relevant_drugs, k))
                ap_scores[k].append(
                    _average_precision_at_k(ranked_names, relevant_drugs, k)
                )

            per_indication_details[indication] = {
                "precision": round(p, 4),
                "recall": round(r, 4),
                "f1": round(f, 4),
                "relevant_drugs": sorted(relevant_drugs),
                "top_ranked": ranked_names[:5],
            }

        results: list[BenchmarkResult] = []

        def _agg(name: str, values: list[float]) -> None:
            if not values:
                return
            mean = sum(values) / len(values)
            std = (
                math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))
                if len(values) > 1
                else 0.0
            )
            results.append(
                BenchmarkResult(
                    benchmark_name="drug_repurposing",
                    metric_name=name,
                    value=round(mean, 4),
                    std=round(std, 4),
                    n_samples=len(values),
                    details=per_indication_details,
                )
            )

        _agg("precision", precisions)
        _agg("recall", recalls)
        _agg("f1", f1s)
        for k in self.K_VALUES:
            _agg(f"hit_rate@{k}", hit_rates[k])
            _agg(f"ap@{k}", ap_scores[k])

        logger.info(
            "DrugRepurposingBenchmark completed: %d metrics over %d indications",
            len(results),
            len(by_indication),
        )
        return results

    # ------------------------------------------------------------------
    # Stratified evaluation
    # ------------------------------------------------------------------

    def evaluate_by_evidence_tier(self) -> dict[str, list[BenchmarkResult]]:
        """Run separate evaluations grouped by evidence tier."""
        tier_groups: dict[str, list[DrugCrossover]] = {}
        for c in self._crossovers:
            tier_name = c.evidence_tier.value if hasattr(c.evidence_tier, "value") else str(c.evidence_tier)
            tier_groups.setdefault(tier_name, []).append(c)

        tier_results: dict[str, list[BenchmarkResult]] = {}
        for tier, crossovers in tier_groups.items():
            sub_bench = DrugRepurposingBenchmark(
                ground_truth=crossovers,
                predictor=self._predictor,
            )
            tier_results[tier] = sub_bench.run()

        return tier_results

    # ------------------------------------------------------------------
    # Leave-one-drug-out analysis
    # ------------------------------------------------------------------

    def leave_one_drug_out(self) -> dict[str, float]:
        """
        For each unique drug, remove all its crossovers, re-run benchmark,
        and measure the drop in mean F1.  Identifies drugs whose presence
        disproportionately influences the benchmark.
        """
        all_drugs = sorted({c.drug_name for c in self._crossovers})
        baseline = self.run()
        baseline_f1 = next(
            (r.value for r in baseline if r.metric_name == "f1"),
            0.0,
        )

        sensitivity: dict[str, float] = {}
        for drug in all_drugs:
            reduced = [c for c in self._crossovers if c.drug_name != drug]
            if len(reduced) < 2:
                continue
            sub_bench = DrugRepurposingBenchmark(
                ground_truth=reduced,
                predictor=self._predictor,
            )
            sub_results = sub_bench.run()
            sub_f1 = next(
                (r.value for r in sub_results if r.metric_name == "f1"),
                0.0,
            )
            sensitivity[drug] = round(baseline_f1 - sub_f1, 4)

        return sensitivity
