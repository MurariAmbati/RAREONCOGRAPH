"""
Leave-one-out benchmark for RareOncoGraph.

For each rare cancer type, removes it entirely, attempts to reconstruct
its properties from remaining types via knowledge transfer, and measures
how well the held-out cancer is recovered.  This evaluates genuine
cross-cancer transfer ability.
"""

from __future__ import annotations

import collections
import logging
import math
import random
from typing import Any, Optional

from pydantic import BaseModel, Field

from rareoncograph.constants import AnalogType, DataSource, TCGA_RARE_STUDIES
from rareoncograph.exceptions import BenchmarkExecutionError, InsufficientTestDataError
from rareoncograph.types import BenchmarkResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Internal data structures
# ---------------------------------------------------------------------------

class CancerProfile(BaseModel):
    """Minimal profile of a cancer for LOO evaluation."""
    cancer_id: str
    drivers: set[str] = Field(default_factory=set)
    pathways: set[str] = Field(default_factory=set)
    drugs: set[str] = Field(default_factory=set)
    subtypes: list[str] = Field(default_factory=list)
    analog_ids: set[str] = Field(default_factory=set)


class RecoveryMetrics(BaseModel):
    """Per-cancer recovery quality."""
    cancer_id: str
    driver_jaccard: float = 0.0
    pathway_jaccard: float = 0.0
    drug_jaccard: float = 0.0
    driver_recall: float = 0.0
    driver_precision: float = 0.0
    drug_recall: float = 0.0


# ---------------------------------------------------------------------------
# Reference profiles (built from our disease packs)
# ---------------------------------------------------------------------------

_REFERENCE_PROFILES: dict[str, dict[str, Any]] = {
    "ACC": {
        "drivers": {"TP53", "CTNNB1", "IGF2", "ZNRF3", "PRKAR1A", "MEN1", "DAXX", "TERT"},
        "pathways": {"Wnt/beta-catenin", "p53", "IGF", "cell_cycle"},
        "drugs": {"mitotane", "etoposide_doxorubicin_cisplatin", "streptozocin"},
        "subtypes": ["C1A_steroidogenesis_low", "C1B_steroidogenesis_high", "C2_mixed"],
        "analog_ids": {"HCC", "UCEC", "COAD", "PCPG"},
    },
    "CHOL": {
        "drivers": {"FGFR2", "IDH1", "IDH2", "KRAS", "TP53", "ARID1A", "BAP1", "SMAD4"},
        "pathways": {"FGFR", "RAS/MAPK", "chromatin_remodeling", "IDH_metabolism"},
        "drugs": {"pemigatinib", "futibatinib", "ivosidenib", "gemcitabine_cisplatin_durvalumab"},
        "subtypes": ["IDH_mutant", "FGFR2_rearranged", "KRAS_TP53", "chromatin_remodeling"],
        "analog_ids": {"HCC", "PAAD", "AML"},
    },
    "MESO": {
        "drivers": {"BAP1", "NF2", "CDKN2A", "TP53", "SETD2", "LATS2", "MTAP"},
        "pathways": {"Hippo", "chromatin_remodeling", "cell_cycle", "BAP1_ubiquitin"},
        "drugs": {"nivolumab_ipilimumab", "cisplatin_pemetrexed", "carboplatin_pemetrexed"},
        "subtypes": ["epithelioid", "sarcomatoid", "biphasic", "peritoneal"],
        "analog_ids": {"CCRCC", "UVM", "LUSC"},
    },
    "PCPG": {
        "drivers": {"SDHB", "SDHD", "VHL", "RET", "NF1", "MAX", "TMEM127", "HRAS", "EPAS1"},
        "pathways": {"pseudohypoxia", "kinase_signaling", "Wnt_altered", "SDH_TCA"},
        "drugs": {"131I_MIBG", "temozolomide", "sunitinib", "belzutifan", "selpercatinib"},
        "subtypes": ["Cluster_1A_SDHx", "Cluster_1B_VHL", "Cluster_2_kinase", "Cluster_3_Wnt"],
        "analog_ids": {"CCRCC", "GIST", "ACC", "NBL"},
    },
    "THYM": {
        "drivers": {"GTF2I", "TP53", "HRAS", "NRAS", "KIT", "EGFR", "CDKN2A", "BAP1"},
        "pathways": {"RAS/MAPK", "cell_cycle", "chromatin_remodeling"},
        "drugs": {"CAP_chemotherapy", "carboplatin_paclitaxel", "sunitinib"},
        "subtypes": ["WHO_A", "WHO_AB", "WHO_B1_B3", "thymic_carcinoma"],
        "analog_ids": {"LUAD", "HNSC", "GIST"},
    },
    "UVM": {
        "drivers": {"GNAQ", "GNA11", "BAP1", "SF3B1", "EIF1AX", "CYSLTR2", "PLCB4"},
        "pathways": {"Gq_signaling", "chromatin_remodeling", "splicing", "MAPK"},
        "drugs": {"tebentafusp", "selumetinib", "darovasertib"},
        "subtypes": ["Class_1A_EIF1AX", "Class_1B_SF3B1", "Class_2_BAP1", "MBD4_null"],
        "analog_ids": {"SKCM", "MESO", "CCRCC"},
    },
    "UCS": {
        "drivers": {"TP53", "PTEN", "PIK3CA", "FBXW7", "KRAS", "PPP2R1A", "ARID1A", "CCNE1"},
        "pathways": {"p53", "PI3K/AKT", "Wnt", "cell_cycle", "chromatin_remodeling"},
        "drugs": {"carboplatin_paclitaxel", "ifosfamide", "lenvatinib_pembrolizumab"},
        "subtypes": ["serous_like", "endometrioid_like", "MSI_H_POLE", "CN_low"],
        "analog_ids": {"HGSOC", "UCEC", "ULMS", "TNBC"},
    },
}


def _build_profiles() -> dict[str, CancerProfile]:
    """Convert reference data to CancerProfile objects."""
    profiles: dict[str, CancerProfile] = {}
    for cid, data in _REFERENCE_PROFILES.items():
        profiles[cid] = CancerProfile(
            cancer_id=cid,
            drivers=data["drivers"],
            pathways=data["pathways"],
            drugs=data["drugs"],
            subtypes=data["subtypes"],
            analog_ids=data["analog_ids"],
        )
    return profiles


# ---------------------------------------------------------------------------
# Transfer predictor
# ---------------------------------------------------------------------------

class TransferPredictor:
    """
    Predicts a held-out cancer's profile from its analogs'
    profiles using weighted voting.
    """

    def __init__(self, seed: int = 42):
        self._rng = random.Random(seed)

    def predict_profile(
        self,
        held_out_id: str,
        remaining_profiles: dict[str, CancerProfile],
    ) -> CancerProfile:
        """
        Reconstruct the held-out cancer's profile by aggregating information
        from its known analogs (if they exist in remaining set), plus a
        similarity-weighted contribution from all other cancers.
        """
        # Collect analog profiles
        analog_ids = set()
        for cid, prof in remaining_profiles.items():
            if held_out_id in prof.analog_ids:
                analog_ids.add(cid)

        predicted_drivers: collections.Counter[str] = collections.Counter()
        predicted_pathways: collections.Counter[str] = collections.Counter()
        predicted_drugs: collections.Counter[str] = collections.Counter()

        # Weight analogs at 3x, non-analogs at 1x
        for cid, prof in remaining_profiles.items():
            weight = 3.0 if cid in analog_ids else 1.0
            for d in prof.drivers:
                predicted_drivers[d] += weight
            for p in prof.pathways:
                predicted_pathways[p] += weight
            for dr in prof.drugs:
                predicted_drugs[dr] += weight

        # Take top-K by weighted vote
        n_cancers = len(remaining_profiles)
        threshold_drivers = max(1, n_cancers * 0.3)
        threshold_drugs = max(1, n_cancers * 0.2)

        return CancerProfile(
            cancer_id=held_out_id,
            drivers={
                g for g, c in predicted_drivers.items() if c >= threshold_drivers
            },
            pathways={
                p for p, c in predicted_pathways.items() if c >= threshold_drivers
            },
            drugs={
                d for d, c in predicted_drugs.items() if c >= threshold_drugs
            },
        )


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def _precision(predicted: set[str], actual: set[str]) -> float:
    if not predicted:
        return 0.0
    return len(predicted & actual) / len(predicted)


def _recall(predicted: set[str], actual: set[str]) -> float:
    if not actual:
        return 0.0
    return len(predicted & actual) / len(actual)


# ---------------------------------------------------------------------------
# Benchmark class
# ---------------------------------------------------------------------------

class LeaveOneOutBenchmark:
    """
    Leave-one-rare-cancer-out evaluation.

    For each rare cancer type, hold it out, predict its profile using
    knowledge transfer from remaining cancers, and measure recovery.
    """

    def __init__(
        self,
        profiles: Optional[dict[str, CancerProfile]] = None,
        predictor: Optional[TransferPredictor] = None,
        seed: int = 42,
    ) -> None:
        self._profiles = profiles or _build_profiles()
        self._predictor = predictor or TransferPredictor(seed=seed)
        self._rng = random.Random(seed)

        if len(self._profiles) < 3:
            raise InsufficientTestDataError(
                "LOO benchmark requires at least 3 cancer profiles"
            )

    def run(self) -> list[BenchmarkResult]:
        """Execute leave-one-out evaluation over all profiles."""
        all_metrics: list[RecoveryMetrics] = []

        for held_out_id in sorted(self._profiles):
            remaining = {
                k: v for k, v in self._profiles.items() if k != held_out_id
            }
            truth = self._profiles[held_out_id]
            predicted = self._predictor.predict_profile(held_out_id, remaining)

            metrics = RecoveryMetrics(
                cancer_id=held_out_id,
                driver_jaccard=_jaccard(predicted.drivers, truth.drivers),
                pathway_jaccard=_jaccard(predicted.pathways, truth.pathways),
                drug_jaccard=_jaccard(predicted.drugs, truth.drugs),
                driver_recall=_recall(predicted.drivers, truth.drivers),
                driver_precision=_precision(predicted.drivers, truth.drivers),
                drug_recall=_recall(predicted.drugs, truth.drugs),
            )
            all_metrics.append(metrics)

        return self._aggregate(all_metrics)

    def _aggregate(self, metrics: list[RecoveryMetrics]) -> list[BenchmarkResult]:
        """Aggregate per-cancer metrics into benchmark results."""
        results: list[BenchmarkResult] = []
        attr_names = [
            "driver_jaccard",
            "pathway_jaccard",
            "drug_jaccard",
            "driver_recall",
            "driver_precision",
            "drug_recall",
        ]

        per_cancer = {m.cancer_id: m.model_dump() for m in metrics}

        for attr in attr_names:
            values = [getattr(m, attr) for m in metrics]
            mean = sum(values) / len(values) if values else 0.0
            std = (
                math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))
                if len(values) > 1 else 0.0
            )
            results.append(
                BenchmarkResult(
                    benchmark_name="leave_one_out",
                    metric_name=attr,
                    value=round(mean, 4),
                    std=round(std, 4),
                    n_samples=len(values),
                    details={
                        "per_cancer": {
                            cid: round(getattr(m, attr), 4)
                            for cid, m in zip(
                                [m.cancer_id for m in metrics], metrics
                            )
                        }
                    },
                )
            )

        # Add composite score
        if metrics:
            composite_values = [
                (
                    m.driver_jaccard * 0.3
                    + m.pathway_jaccard * 0.2
                    + m.drug_jaccard * 0.2
                    + m.driver_recall * 0.15
                    + m.drug_recall * 0.15
                )
                for m in metrics
            ]
            mean = sum(composite_values) / len(composite_values)
            std = (
                math.sqrt(
                    sum((v - mean) ** 2 for v in composite_values)
                    / len(composite_values)
                )
                if len(composite_values) > 1 else 0.0
            )
            results.append(
                BenchmarkResult(
                    benchmark_name="leave_one_out",
                    metric_name="composite_score",
                    value=round(mean, 4),
                    std=round(std, 4),
                    n_samples=len(composite_values),
                    details={
                        "weights": {
                            "driver_jaccard": 0.3,
                            "pathway_jaccard": 0.2,
                            "drug_jaccard": 0.2,
                            "driver_recall": 0.15,
                            "drug_recall": 0.15,
                        },
                        "per_cancer": {
                            metrics[i].cancer_id: round(v, 4)
                            for i, v in enumerate(composite_values)
                        },
                    },
                )
            )

        logger.info(
            "LeaveOneOutBenchmark completed: %d metrics, %d cancers",
            len(results),
            len(metrics),
        )
        return results

    def hardest_cancers(self, results: list[BenchmarkResult], top_n: int = 3) -> list[str]:
        """Return the cancers most poorly recovered."""
        composite = next(
            (r for r in results if r.metric_name == "composite_score"), None
        )
        if composite is None or "per_cancer" not in composite.details:
            return []

        per_cancer = composite.details["per_cancer"]
        ranked = sorted(per_cancer.items(), key=lambda x: x[1])
        return [cid for cid, _ in ranked[:top_n]]

    def detailed_recovery(self) -> dict[str, RecoveryMetrics]:
        """Return per-cancer recovery metrics without aggregation."""
        detail: dict[str, RecoveryMetrics] = {}
        for held_out_id in sorted(self._profiles):
            remaining = {
                k: v for k, v in self._profiles.items() if k != held_out_id
            }
            truth = self._profiles[held_out_id]
            predicted = self._predictor.predict_profile(held_out_id, remaining)
            detail[held_out_id] = RecoveryMetrics(
                cancer_id=held_out_id,
                driver_jaccard=_jaccard(predicted.drivers, truth.drivers),
                pathway_jaccard=_jaccard(predicted.pathways, truth.pathways),
                drug_jaccard=_jaccard(predicted.drugs, truth.drugs),
                driver_recall=_recall(predicted.drivers, truth.drivers),
                driver_precision=_precision(predicted.drivers, truth.drivers),
                drug_recall=_recall(predicted.drugs, truth.drugs),
            )
        return detail
