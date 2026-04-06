"""
Ground-truth dataset management for RareOncoGraph benchmarks.

Stores curated analog pairs, known drug crossovers, expert evidence
annotations, and pathway-membership references with YAML-backed
persistence and version tracking.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Optional, Sequence

from pydantic import BaseModel, Field

from rareoncograph.constants import AnalogType, DataSource, EvidenceTier
from rareoncograph.exceptions import BenchmarkConfigError
from rareoncograph.types import BenchmarkResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

class AnalogGroundTruth(BaseModel):
    """Expert-curated analog pair."""
    rare_cancer: str
    analog_cancer: str
    analog_type: AnalogType
    confidence: float = 1.0
    curator: str = "rareoncograph_team"
    pmids: list[str] = Field(default_factory=list)
    notes: str = ""


class DrugCrossoverGroundTruth(BaseModel):
    """Known FDA cross-indication approval."""
    drug_name: str
    original_indication: str
    new_indication: str
    approval_year: int
    evidence_tier: EvidenceTier = EvidenceTier.TIER_1A
    nct_ids: list[str] = Field(default_factory=list)
    pmids: list[str] = Field(default_factory=list)


class EvidenceAnnotation(BaseModel):
    """Expert evidence annotation (CIViC-style)."""
    gene: str
    variant: str
    disease: str
    tier: EvidenceTier
    direction: str = "supports"
    drugs: list[str] = Field(default_factory=list)
    source: DataSource = DataSource.CIVIC
    pmids: list[str] = Field(default_factory=list)
    annotation_id: str = ""


class PathwayMembership(BaseModel):
    """Gene → pathway mapping for enrichment ground truth."""
    pathway_name: str
    gene_set: set[str] = Field(default_factory=set)
    source: str = "MSigDB"


# ---------------------------------------------------------------------------
# Dataset container
# ---------------------------------------------------------------------------

class GroundTruthDataset(BaseModel):
    """Versioned container for all ground-truth data."""
    version: str = "1.0.0"
    created_at: datetime.datetime = Field(default_factory=datetime.datetime.utcnow)
    updated_at: datetime.datetime = Field(default_factory=datetime.datetime.utcnow)
    analog_pairs: list[AnalogGroundTruth] = Field(default_factory=list)
    drug_crossovers: list[DrugCrossoverGroundTruth] = Field(default_factory=list)
    evidence_annotations: list[EvidenceAnnotation] = Field(default_factory=list)
    pathway_memberships: list[PathwayMembership] = Field(default_factory=list)

    def content_hash(self) -> str:
        """SHA-256 of the ordered JSON dump for integrity checks."""
        payload = self.model_dump_json(exclude={"created_at", "updated_at"})
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def summary(self) -> dict[str, int]:
        return {
            "analog_pairs": len(self.analog_pairs),
            "drug_crossovers": len(self.drug_crossovers),
            "evidence_annotations": len(self.evidence_annotations),
            "pathway_memberships": len(self.pathway_memberships),
        }


# ---------------------------------------------------------------------------
# Built-in curated data
# ---------------------------------------------------------------------------

def _default_analog_pairs() -> list[AnalogGroundTruth]:
    raw: list[dict[str, Any]] = [
        {"rare_cancer": "ACC", "analog_cancer": "HCC",
         "analog_type": AnalogType.MOLECULAR, "confidence": 0.8,
         "pmids": ["26018084"]},
        {"rare_cancer": "ACC", "analog_cancer": "UCEC",
         "analog_type": AnalogType.MOLECULAR, "confidence": 0.7},
        {"rare_cancer": "ACC", "analog_cancer": "PCPG",
         "analog_type": AnalogType.MOLECULAR, "confidence": 0.75,
         "pmids": ["24311514"]},
        {"rare_cancer": "CHOL", "analog_cancer": "HCC",
         "analog_type": AnalogType.HISTOLOGICAL, "confidence": 0.85,
         "pmids": ["35085862"]},
        {"rare_cancer": "CHOL", "analog_cancer": "PAAD",
         "analog_type": AnalogType.MOLECULAR, "confidence": 0.7},
        {"rare_cancer": "MESO", "analog_cancer": "CCRCC",
         "analog_type": AnalogType.MOLECULAR, "confidence": 0.8,
         "pmids": ["29489754"]},
        {"rare_cancer": "MESO", "analog_cancer": "UVM",
         "analog_type": AnalogType.MOLECULAR, "confidence": 0.75},
        {"rare_cancer": "PCPG", "analog_cancer": "CCRCC",
         "analog_type": AnalogType.MOLECULAR, "confidence": 0.85,
         "pmids": ["28248203"]},
        {"rare_cancer": "PCPG", "analog_cancer": "GIST",
         "analog_type": AnalogType.THERAPEUTIC, "confidence": 0.6},
        {"rare_cancer": "THYM", "analog_cancer": "LUAD",
         "analog_type": AnalogType.MOLECULAR, "confidence": 0.65},
        {"rare_cancer": "UVM", "analog_cancer": "SKCM",
         "analog_type": AnalogType.HISTOLOGICAL, "confidence": 0.9,
         "pmids": ["28249167"]},
        {"rare_cancer": "UVM", "analog_cancer": "MESO",
         "analog_type": AnalogType.MOLECULAR, "confidence": 0.7},
        {"rare_cancer": "UCS", "analog_cancer": "HGSOC",
         "analog_type": AnalogType.MOLECULAR, "confidence": 0.85,
         "pmids": ["28249182"]},
        {"rare_cancer": "UCS", "analog_cancer": "UCEC",
         "analog_type": AnalogType.HISTOLOGICAL, "confidence": 0.8},
    ]
    return [AnalogGroundTruth.model_validate(d) for d in raw]


def _default_drug_crossovers() -> list[DrugCrossoverGroundTruth]:
    raw: list[dict[str, Any]] = [
        {"drug_name": "imatinib", "original_indication": "CML",
         "new_indication": "GIST", "approval_year": 2002,
         "pmids": ["11821453"]},
        {"drug_name": "imatinib", "original_indication": "CML",
         "new_indication": "DFSP", "approval_year": 2006,
         "pmids": ["16461911"]},
        {"drug_name": "pembrolizumab", "original_indication": "SKCM",
         "new_indication": "MSI-H_agnostic", "approval_year": 2017,
         "pmids": ["28596308"]},
        {"drug_name": "larotrectinib", "original_indication": "NTRK_agnostic",
         "new_indication": "IFS", "approval_year": 2018,
         "pmids": ["29466156"]},
        {"drug_name": "trastuzumab_deruxtecan", "original_indication": "BRCA",
         "new_indication": "HER2_agnostic", "approval_year": 2024,
         "pmids": ["37870976"]},
        {"drug_name": "dabrafenib_trametinib", "original_indication": "SKCM",
         "new_indication": "BRAF_agnostic", "approval_year": 2022,
         "pmids": ["35486694"]},
        {"drug_name": "selpercatinib", "original_indication": "NSCLC",
         "new_indication": "RET_agnostic", "approval_year": 2022,
         "pmids": ["36028527"]},
    ]
    return [DrugCrossoverGroundTruth.model_validate(d) for d in raw]


def _default_evidence_annotations() -> list[EvidenceAnnotation]:
    raw: list[dict[str, Any]] = [
        {"gene": "FGFR2", "variant": "fusion", "disease": "CHOL",
         "tier": EvidenceTier.TIER_1A, "drugs": ["pemigatinib"],
         "pmids": ["32203698"], "annotation_id": "EA001"},
        {"gene": "IDH1", "variant": "R132C", "disease": "CHOL",
         "tier": EvidenceTier.TIER_1A, "drugs": ["ivosidenib"],
         "pmids": ["33418756"], "annotation_id": "EA002"},
        {"gene": "GNAQ", "variant": "Q209L", "disease": "UVM",
         "tier": EvidenceTier.TIER_1A, "drugs": ["tebentafusp"],
         "pmids": ["35309836"], "annotation_id": "EA003"},
        {"gene": "RET", "variant": "gain_of_function", "disease": "PCPG",
         "tier": EvidenceTier.TIER_1A, "drugs": ["selpercatinib"],
         "pmids": ["36028527"], "annotation_id": "EA004"},
        {"gene": "NTRK1", "variant": "fusion", "disease": "ANY",
         "tier": EvidenceTier.TIER_1A, "drugs": ["larotrectinib"],
         "pmids": ["29466156"], "annotation_id": "EA005"},
        {"gene": "BAP1", "variant": "loss_of_function", "disease": "MESO",
         "tier": EvidenceTier.TIER_2B, "drugs": ["tazemetostat"],
         "pmids": ["29489754"], "annotation_id": "EA006"},
    ]
    return [EvidenceAnnotation.model_validate(d) for d in raw]


def _default_pathway_memberships() -> list[PathwayMembership]:
    return [
        PathwayMembership(
            pathway_name="RAS/MAPK",
            gene_set={"KRAS", "NRAS", "HRAS", "BRAF", "MAP2K1", "MAP2K2", "NF1"},
        ),
        PathwayMembership(
            pathway_name="PI3K/AKT",
            gene_set={"PIK3CA", "PIK3R1", "PTEN", "AKT1", "MTOR", "TSC1", "TSC2"},
        ),
        PathwayMembership(
            pathway_name="p53",
            gene_set={"TP53", "MDM2", "MDM4", "CDKN2A", "ATM", "CHEK2"},
        ),
        PathwayMembership(
            pathway_name="Wnt/beta-catenin",
            gene_set={"CTNNB1", "APC", "AXIN1", "RNF43", "ZNRF3"},
        ),
        PathwayMembership(
            pathway_name="Chromatin_remodeling",
            gene_set={"BAP1", "ARID1A", "ARID1B", "SMARCA4", "PBRM1", "SETD2"},
        ),
        PathwayMembership(
            pathway_name="Hippo",
            gene_set={"NF2", "LATS1", "LATS2", "YAP1", "WWTR1"},
        ),
    ]


def build_default_dataset() -> GroundTruthDataset:
    """Assemble the default ground-truth dataset."""
    return GroundTruthDataset(
        analog_pairs=_default_analog_pairs(),
        drug_crossovers=_default_drug_crossovers(),
        evidence_annotations=_default_evidence_annotations(),
        pathway_memberships=_default_pathway_memberships(),
    )


# ---------------------------------------------------------------------------
# Manager with persistence
# ---------------------------------------------------------------------------

class GroundTruthManager:
    """
    Load, save, merge, and query ground-truth datasets.
    Supports JSON persistence with version tracking.
    """

    def __init__(self, data_dir: Optional[Path] = None) -> None:
        self._data_dir = data_dir
        self._dataset: Optional[GroundTruthDataset] = None

    @property
    def dataset(self) -> GroundTruthDataset:
        if self._dataset is None:
            self._dataset = self.load()
        return self._dataset

    def load(self, path: Optional[Path] = None) -> GroundTruthDataset:
        """Load from JSON or return the built-in default."""
        target = path or (
            self._data_dir / "ground_truth.json" if self._data_dir else None
        )
        if target is not None and target.exists():
            raw = json.loads(target.read_text(encoding="utf-8"))
            ds = GroundTruthDataset.model_validate(raw)
            logger.info(
                "Loaded ground truth v%s from %s (hash=%s)",
                ds.version, target, ds.content_hash(),
            )
            return ds
        return build_default_dataset()

    def save(self, path: Optional[Path] = None) -> Path:
        """Persist the current dataset to JSON."""
        target = path or (
            self._data_dir / "ground_truth.json" if self._data_dir else None
        )
        if target is None:
            raise BenchmarkConfigError("No path specified for saving ground truth")
        target.parent.mkdir(parents=True, exist_ok=True)
        self.dataset.updated_at = datetime.datetime.utcnow()
        target.write_text(
            self.dataset.model_dump_json(indent=2),
            encoding="utf-8",
        )
        logger.info("Saved ground truth to %s (hash=%s)", target, self.dataset.content_hash())
        return target

    def merge(self, other: GroundTruthDataset) -> None:
        """Merge another dataset into the current one, deduplicating."""
        ds = self.dataset

        existing_pairs = {
            (a.rare_cancer, a.analog_cancer) for a in ds.analog_pairs
        }
        for pair in other.analog_pairs:
            if (pair.rare_cancer, pair.analog_cancer) not in existing_pairs:
                ds.analog_pairs.append(pair)
                existing_pairs.add((pair.rare_cancer, pair.analog_cancer))

        existing_drugs = {
            (d.drug_name, d.new_indication) for d in ds.drug_crossovers
        }
        for dc in other.drug_crossovers:
            if (dc.drug_name, dc.new_indication) not in existing_drugs:
                ds.drug_crossovers.append(dc)
                existing_drugs.add((dc.drug_name, dc.new_indication))

        existing_ea = {ea.annotation_id for ea in ds.evidence_annotations if ea.annotation_id}
        for ea in other.evidence_annotations:
            if ea.annotation_id and ea.annotation_id not in existing_ea:
                ds.evidence_annotations.append(ea)
                existing_ea.add(ea.annotation_id)

        existing_pw = {pw.pathway_name for pw in ds.pathway_memberships}
        for pw in other.pathway_memberships:
            if pw.pathway_name not in existing_pw:
                ds.pathway_memberships.append(pw)
                existing_pw.add(pw.pathway_name)

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------

    def get_analogs_for(self, rare_cancer: str) -> list[AnalogGroundTruth]:
        return [
            a for a in self.dataset.analog_pairs
            if a.rare_cancer.upper() == rare_cancer.upper()
        ]

    def get_crossovers_for_drug(self, drug: str) -> list[DrugCrossoverGroundTruth]:
        return [
            d for d in self.dataset.drug_crossovers
            if d.drug_name.lower() == drug.lower()
        ]

    def get_evidence_for_gene(self, gene: str) -> list[EvidenceAnnotation]:
        return [
            ea for ea in self.dataset.evidence_annotations
            if ea.gene.upper() == gene.upper()
        ]

    def get_genes_in_pathway(self, pathway: str) -> set[str]:
        for pm in self.dataset.pathway_memberships:
            if pm.pathway_name.lower() == pathway.lower():
                return pm.gene_set
        return set()

    def validate(self) -> list[str]:
        """Run consistency checks on the dataset."""
        issues: list[str] = []
        ds = self.dataset

        cancer_ids = {a.rare_cancer for a in ds.analog_pairs} | {
            a.analog_cancer for a in ds.analog_pairs
        }
        for dc in ds.drug_crossovers:
            if dc.approval_year < 1990 or dc.approval_year > 2030:
                issues.append(
                    f"Suspicious approval year for {dc.drug_name}: {dc.approval_year}"
                )

        for ea in ds.evidence_annotations:
            if not ea.gene:
                issues.append(f"Empty gene in annotation {ea.annotation_id}")
            if not ea.pmids:
                issues.append(f"No PMIDs in annotation {ea.annotation_id}")

        annotation_ids = [ea.annotation_id for ea in ds.evidence_annotations if ea.annotation_id]
        if len(annotation_ids) != len(set(annotation_ids)):
            issues.append("Duplicate annotation IDs detected")

        return issues
