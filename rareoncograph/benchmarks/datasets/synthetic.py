"""
Synthetic benchmark data generation for RareOncoGraph.

Generates synthetic cancer cases with known properties, controllable
similarity, and planted analogs — useful for controlled benchmarking
where exact ground truth is required.
"""

from __future__ import annotations

import hashlib
import logging
import math
import random
from typing import Any, Optional

import numpy as np
from pydantic import BaseModel, Field

from rareoncograph.constants import AnalogType, EvidenceTier
from rareoncograph.types import BenchmarkResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Reference gene/pathway universe
# ---------------------------------------------------------------------------

_GENE_UNIVERSE: list[str] = [
    "TP53", "KRAS", "BRAF", "PIK3CA", "PTEN", "EGFR", "ERBB2", "APC",
    "CTNNB1", "IDH1", "IDH2", "NF1", "NF2", "RB1", "VHL", "BAP1",
    "ARID1A", "SMAD4", "CDKN2A", "MYC", "CCNE1", "CDK4", "MDM2",
    "FGFR2", "FGFR3", "RET", "ALK", "MET", "KIT", "PDGFRA",
    "GNAQ", "GNA11", "SF3B1", "EIF1AX", "SDHB", "SDHD", "MAX",
    "TMEM127", "GTF2I", "SETD2", "PBRM1", "SMARCA4", "FBXW7",
    "PPP2R1A", "DAXX", "ATRX", "TERT", "HRAS", "NRAS", "LATS2",
]

_PATHWAY_UNIVERSE: list[str] = [
    "RAS_MAPK", "PI3K_AKT", "Wnt_beta_catenin", "p53",
    "cell_cycle", "chromatin_remodeling", "Hippo",
    "Notch", "Hedgehog", "JAK_STAT", "FGFR_signaling",
    "RTK_signaling", "DNA_damage_repair", "mTOR",
    "pseudohypoxia", "Gq_signaling", "TGFb",
]

_DRUG_UNIVERSE: list[str] = [
    "cisplatin", "carboplatin", "paclitaxel", "doxorubicin",
    "pembrolizumab", "nivolumab", "ipilimumab", "imatinib",
    "sunitinib", "pemigatinib", "tebentafusp", "larotrectinib",
    "olaparib", "temozolomide", "selumetinib", "dabrafenib",
    "trametinib", "ivosidenib", "belzutifan", "selpercatinib",
]


# ---------------------------------------------------------------------------
# Synthetic case model
# ---------------------------------------------------------------------------

class SyntheticCase(BaseModel):
    """One synthetic cancer case with known ground-truth properties."""
    case_id: str
    cancer_type: str
    drivers: list[str] = Field(default_factory=list)
    pathways: list[str] = Field(default_factory=list)
    drugs: list[str] = Field(default_factory=list)
    feature_vector: list[float] = Field(default_factory=list)
    planted_analogs: list[str] = Field(default_factory=list)
    noise_level: float = 0.0


class SyntheticCohort(BaseModel):
    """A set of synthetic cases for one cancer type."""
    cancer_type: str
    cases: list[SyntheticCase] = Field(default_factory=list)
    centroid: list[float] = Field(default_factory=list)
    true_drivers: list[str] = Field(default_factory=list)
    true_pathways: list[str] = Field(default_factory=list)
    true_drugs: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

class SyntheticDataGenerator:
    """
    Generate synthetic cancer cohorts with controllable properties.

    Parameters
    ----------
    n_cancer_types : int
        Number of synthetic cancer types to generate.
    n_samples_per_type : int
        Samples per cancer type.
    n_drivers_per_type : int
        Number of driver genes per cancer type (drawn from universe).
    feature_dim : int
        Dimensionality of feature vectors.
    noise_std : float
        Standard deviation of per-sample noise added to the centroid.
    analog_overlap : float
        Fraction of drivers/pathways shared between planted analog pairs.
    seed : int
        Random seed for reproducibility.
    """

    def __init__(
        self,
        n_cancer_types: int = 10,
        n_samples_per_type: int = 25,
        n_drivers_per_type: int = 8,
        n_pathways_per_type: int = 4,
        n_drugs_per_type: int = 4,
        feature_dim: int = 50,
        noise_std: float = 0.15,
        analog_overlap: float = 0.5,
        seed: int = 42,
    ) -> None:
        self._n_types = n_cancer_types
        self._n_samples = n_samples_per_type
        self._n_drivers = min(n_drivers_per_type, len(_GENE_UNIVERSE))
        self._n_pathways = min(n_pathways_per_type, len(_PATHWAY_UNIVERSE))
        self._n_drugs = min(n_drugs_per_type, len(_DRUG_UNIVERSE))
        self._feature_dim = feature_dim
        self._noise_std = noise_std
        self._analog_overlap = analog_overlap
        self._rng = random.Random(seed)
        self._np_rng = np.random.RandomState(seed)

    # ------------------------------------------------------------------
    # Core generation
    # ------------------------------------------------------------------

    def generate(self) -> list[SyntheticCohort]:
        """Generate synthetic cohorts with planted analogs."""
        cohorts: list[SyntheticCohort] = []
        type_centroids: dict[str, np.ndarray] = {}

        # Step 1: assign drivers, pathways, drugs, and centroids
        cancer_configs: list[dict[str, Any]] = []
        available_genes = list(_GENE_UNIVERSE)
        available_pathways = list(_PATHWAY_UNIVERSE)
        available_drugs = list(_DRUG_UNIVERSE)

        for i in range(self._n_types):
            ctype = f"SYNTH_{i:03d}"
            self._rng.shuffle(available_genes)
            self._rng.shuffle(available_pathways)
            self._rng.shuffle(available_drugs)

            drivers = available_genes[: self._n_drivers]
            pathways = available_pathways[: self._n_pathways]
            drugs = available_drugs[: self._n_drugs]

            centroid = self._np_rng.uniform(0.0, 1.0, self._feature_dim)
            type_centroids[ctype] = centroid

            cancer_configs.append({
                "cancer_type": ctype,
                "drivers": list(drivers),
                "pathways": list(pathways),
                "drugs": list(drugs),
                "centroid": centroid,
            })

        # Step 2: plant analog relationships (pairs share partial drivers)
        analog_map: dict[str, list[str]] = {}
        n_pairs = max(1, self._n_types // 3)
        pair_indices = self._rng.sample(
            range(self._n_types), min(n_pairs * 2, self._n_types)
        )
        for j in range(0, len(pair_indices) - 1, 2):
            a = cancer_configs[pair_indices[j]]
            b = cancer_configs[pair_indices[j + 1]]

            # Share drivers
            n_share = max(1, int(self._n_drivers * self._analog_overlap))
            shared_drivers = a["drivers"][:n_share]
            b["drivers"] = shared_drivers + b["drivers"][n_share:]

            # Share pathways
            n_pw_share = max(1, int(self._n_pathways * self._analog_overlap))
            b["pathways"] = a["pathways"][:n_pw_share] + b["pathways"][n_pw_share:]

            # Make centroids closer
            blend = 0.3
            b["centroid"] = (1 - blend) * b["centroid"] + blend * a["centroid"]

            analog_map.setdefault(a["cancer_type"], []).append(b["cancer_type"])
            analog_map.setdefault(b["cancer_type"], []).append(a["cancer_type"])

        # Step 3: generate samples
        for cfg in cancer_configs:
            ctype = cfg["cancer_type"]
            centroid = cfg["centroid"]
            cases: list[SyntheticCase] = []

            for s in range(self._n_samples):
                noise = self._np_rng.normal(0, self._noise_std, self._feature_dim)
                feature_vec = np.clip(centroid + noise, 0.0, 1.0)

                # Stochastic driver dropout (simulate heterogeneity)
                sample_drivers = [
                    d for d in cfg["drivers"]
                    if self._rng.random() < 0.85
                ]
                if not sample_drivers and cfg["drivers"]:
                    sample_drivers = [cfg["drivers"][0]]

                case_id_raw = f"{ctype}_{s:04d}"
                case_id = hashlib.md5(case_id_raw.encode()).hexdigest()[:12]

                cases.append(SyntheticCase(
                    case_id=case_id,
                    cancer_type=ctype,
                    drivers=sample_drivers,
                    pathways=cfg["pathways"],
                    drugs=cfg["drugs"],
                    feature_vector=feature_vec.tolist(),
                    planted_analogs=analog_map.get(ctype, []),
                    noise_level=self._noise_std,
                ))

            cohorts.append(SyntheticCohort(
                cancer_type=ctype,
                cases=cases,
                centroid=centroid.tolist(),
                true_drivers=cfg["drivers"],
                true_pathways=cfg["pathways"],
                true_drugs=cfg["drugs"],
            ))

        logger.info(
            "Generated %d synthetic cohorts (%d samples each, %d analog pairs)",
            len(cohorts),
            self._n_samples,
            sum(len(v) for v in analog_map.values()) // 2,
        )
        return cohorts

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def generate_with_difficulty(
        self,
        difficulty: str = "medium",
    ) -> list[SyntheticCohort]:
        """
        Generate cohorts at preset difficulty levels.

        - easy:   high overlap, low noise → analogs are obvious
        - medium: moderate overlap and noise
        - hard:   low overlap, high noise → analogs are subtle
        """
        presets = {
            "easy":   {"analog_overlap": 0.7, "noise_std": 0.08},
            "medium": {"analog_overlap": 0.5, "noise_std": 0.15},
            "hard":   {"analog_overlap": 0.25, "noise_std": 0.30},
        }
        if difficulty not in presets:
            raise ValueError(f"Unknown difficulty: {difficulty}")

        self._analog_overlap = presets[difficulty]["analog_overlap"]
        self._noise_std = presets[difficulty]["noise_std"]
        return self.generate()

    def compute_planted_similarity(
        self,
        cohorts: list[SyntheticCohort],
    ) -> dict[tuple[str, str], float]:
        """
        Compute Jaccard similarity between all planted analog pairs
        to verify the ground truth.
        """
        driver_map = {c.cancer_type: set(c.true_drivers) for c in cohorts}
        analog_pairs: set[tuple[str, str]] = set()
        for c in cohorts:
            for case in c.cases:
                for analog in case.planted_analogs:
                    pair = tuple(sorted([c.cancer_type, analog]))
                    analog_pairs.add(pair)

        similarities: dict[tuple[str, str], float] = {}
        for a, b in analog_pairs:
            da = driver_map.get(a, set())
            db = driver_map.get(b, set())
            union = da | db
            jacc = len(da & db) / len(union) if union else 0.0
            similarities[(a, b)] = round(jacc, 4)

        return similarities

    def to_benchmark_input(
        self,
        cohorts: list[SyntheticCohort],
    ) -> dict[str, Any]:
        """
        Package cohorts into a format consumable by AnalogRetrievalBenchmark.
        Returns dict with 'profiles' and 'ground_truth' keys.
        """
        from rareoncograph.benchmarks.analog_retrieval import AnalogPair

        profiles: dict[str, dict[str, Any]] = {}
        gt_pairs: list[AnalogPair] = []
        seen_pairs: set[tuple[str, str]] = set()

        for c in cohorts:
            profiles[c.cancer_type] = {
                "drivers": set(c.true_drivers),
                "pathways": set(c.true_pathways),
                "drugs": set(c.true_drugs),
                "centroid": c.centroid,
            }
            for case in c.cases:
                for analog in case.planted_analogs:
                    pair_key = tuple(sorted([c.cancer_type, analog]))
                    if pair_key not in seen_pairs:
                        gt_pairs.append(AnalogPair(
                            rare_cancer=c.cancer_type,
                            analog_cancer=analog,
                            analog_type=AnalogType.MOLECULAR,
                            confidence=0.9,
                            source="synthetic",
                        ))
                        seen_pairs.add(pair_key)

        return {
            "profiles": profiles,
            "ground_truth": {
                p.rare_cancer: [p]
                for p in gt_pairs
            },
        }
