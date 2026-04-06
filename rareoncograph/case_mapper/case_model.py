"""
CaseModel — comprehensive representation of a patient case.

Includes diagnosis, molecular profile (mutations, CNVs, fusions, expression),
clinical features (age, stage, grade, performance status), treatment history,
and outcomes.  Provides feature extraction, completeness scoring, and
serialization for downstream ML and graph-projection pipelines.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import logging
import math
from typing import Any, Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from rareoncograph.constants import DataSource, NodeType, OntologySource
from rareoncograph.exceptions import CaseValidationError, MissingRequiredFieldError
from rareoncograph.types import (
    CaseInput,
    CopyNumberEvent,
    ConfidenceScore,
    DiseaseIdentity,
    EmbeddingVector,
    FusionInfo,
    GeneSymbol,
    PathwayInfo,
    VariantInfo,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Sub-models
# ---------------------------------------------------------------------------


class MolecularProfile(BaseModel):
    """Complete molecular characterisation of a case."""
    model_config = ConfigDict(populate_by_name=True)

    mutations: list[VariantInfo] = Field(default_factory=list)
    fusions: list[FusionInfo] = Field(default_factory=list)
    copy_number_events: list[CopyNumberEvent] = Field(default_factory=list)
    expression_values: dict[GeneSymbol, float] = Field(default_factory=dict)
    expression_programs: list[str] = Field(default_factory=list)
    tmb: Optional[float] = None
    msi_status: Optional[str] = None
    hrd_score: Optional[float] = None
    pdl1_tps: Optional[float] = None  # tumor proportion score %
    pdl1_cps: Optional[float] = None  # combined positive score

    @property
    def mutated_genes(self) -> set[GeneSymbol]:
        return {m.gene for m in self.mutations}

    @property
    def amplified_genes(self) -> set[GeneSymbol]:
        return {
            cn.gene for cn in self.copy_number_events
            if cn.event_type in ("amplification", "gain")
        }

    @property
    def deleted_genes(self) -> set[GeneSymbol]:
        return {
            cn.gene for cn in self.copy_number_events
            if cn.event_type in ("deletion", "loss")
        }

    @property
    def fusion_genes(self) -> set[GeneSymbol]:
        genes: set[GeneSymbol] = set()
        for f in self.fusions:
            genes.add(f.gene_5prime)
            genes.add(f.gene_3prime)
        return genes

    @property
    def all_altered_genes(self) -> set[GeneSymbol]:
        return self.mutated_genes | self.amplified_genes | self.deleted_genes | self.fusion_genes


class ClinicalFeatures(BaseModel):
    """Standardised clinical features."""
    model_config = ConfigDict(populate_by_name=True)

    age_at_diagnosis: Optional[int] = None
    age_group: Optional[str] = None
    sex: Optional[str] = None
    stage: Optional[str] = None  # e.g. "IIA"
    stage_t: Optional[str] = None
    stage_n: Optional[str] = None
    stage_m: Optional[str] = None
    grade: Optional[str] = None  # e.g. "G2"
    histology: Optional[str] = None
    histology_code: Optional[str] = None
    anatomical_site: Optional[str] = None
    site_code: Optional[str] = None
    ecog_ps: Optional[int] = None  # 0–5
    karnofsky_ps: Optional[int] = None  # 0–100
    charlson_index: Optional[int] = None
    is_pediatric: bool = False
    pathology_features: list[str] = Field(default_factory=list)
    comorbidities: list[str] = Field(default_factory=list)


class TreatmentRecord(BaseModel):
    """A single treatment entry."""
    name: str
    category: str = ""  # chemotherapy, targeted, immunotherapy, radiation, surgery
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    best_response: Optional[str] = None  # CR, PR, SD, PD
    duration_days: Optional[int] = None
    line: Optional[int] = None  # 1st line, 2nd line …
    is_current: bool = False


class OutcomeRecord(BaseModel):
    """Survival / outcome data for the case."""
    overall_survival_months: Optional[float] = None
    progression_free_survival_months: Optional[float] = None
    event_free_survival_months: Optional[float] = None
    os_event: Optional[bool] = None  # True = death observed
    pfs_event: Optional[bool] = None
    vital_status: Optional[str] = None  # alive, dead, unknown
    last_follow_up: Optional[str] = None


# ---------------------------------------------------------------------------
# Main CaseModel
# ---------------------------------------------------------------------------


class CaseModel(BaseModel):
    """Comprehensive representation of a patient or research case.

    Combines diagnosis, molecular profile, clinical features, treatment
    history and outcomes into a single serializable model used throughout
    the case_mapper pipeline.
    """
    model_config = ConfigDict(populate_by_name=True)

    # Identity
    case_id: str = Field(default_factory=lambda: str(uuid4()))
    source: Optional[DataSource] = None

    # Diagnosis
    raw_diagnosis: Optional[str] = None
    raw_diagnosis_code: Optional[str] = None
    ontology_source: Optional[OntologySource] = None
    resolved_disease: Optional[DiseaseIdentity] = None

    # Components
    molecular: MolecularProfile = Field(default_factory=MolecularProfile)
    clinical: ClinicalFeatures = Field(default_factory=ClinicalFeatures)
    treatments: list[TreatmentRecord] = Field(default_factory=list)
    outcome: Optional[OutcomeRecord] = None

    # Graph projection artifacts
    biomarker_labels: list[str] = Field(default_factory=list)
    pathway_labels: list[str] = Field(default_factory=list)
    embedding: Optional[EmbeddingVector] = None

    # Metadata
    notes: str = ""
    created_at: datetime.datetime = Field(default_factory=datetime.datetime.utcnow)
    updated_at: Optional[datetime.datetime] = None

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    @classmethod
    def from_case_input(cls, inp: CaseInput) -> "CaseModel":
        """Build a CaseModel from a raw CaseInput."""
        clinical = ClinicalFeatures(
            age_at_diagnosis=inp.age_at_diagnosis,
            sex=inp.sex,
            stage=inp.stage,
            grade=inp.grade,
            histology=inp.histology,
            histology_code=inp.histology_code,
            anatomical_site=inp.anatomical_site,
            site_code=inp.site_code,
            is_pediatric=inp.is_pediatric,
            pathology_features=list(inp.pathology_features),
        )
        molecular = MolecularProfile(
            mutations=list(inp.mutations),
            fusions=list(inp.fusions),
            copy_number_events=list(inp.copy_number_events),
            expression_programs=list(inp.expression_programs),
            tmb=inp.tmb,
            msi_status=inp.msi_status,
        )
        treatments = []
        for t in inp.prior_treatments:
            treatments.append(TreatmentRecord(name=t))
        if inp.current_treatment:
            treatments.append(TreatmentRecord(name=inp.current_treatment, is_current=True))

        return cls(
            case_id=inp.case_id,
            source=inp.source,
            raw_diagnosis=inp.diagnosis,
            raw_diagnosis_code=inp.diagnosis_code,
            ontology_source=inp.ontology_source,
            molecular=molecular,
            clinical=clinical,
            treatments=treatments,
            notes=inp.notes,
        )

    # ------------------------------------------------------------------
    # Feature extraction
    # ------------------------------------------------------------------

    def get_all_altered_genes(self) -> set[GeneSymbol]:
        """Return the union of all genes with any alteration."""
        return self.molecular.all_altered_genes

    def get_mutation_set(self) -> set[str]:
        """Return a set of normalised 'GENE PROTEIN_CHANGE' identifiers."""
        results: set[str] = set()
        for m in self.molecular.mutations:
            key = m.gene
            if m.hgvs_protein:
                key = f"{m.gene} {m.hgvs_protein}"
            results.add(key)
        return results

    def get_binary_feature_dict(self) -> dict[str, int]:
        """Extract binary (0/1) features suitable for ML input.

        Keys include: mutated genes, amplified/deleted genes, fusions,
        MSI-H status, TMB-high, pathology features, treatment categories.
        """
        features: dict[str, int] = {}

        for gene in self.molecular.mutated_genes:
            features[f"mut_{gene}"] = 1
        for gene in self.molecular.amplified_genes:
            features[f"amp_{gene}"] = 1
        for gene in self.molecular.deleted_genes:
            features[f"del_{gene}"] = 1
        for f in self.molecular.fusions:
            features[f"fusion_{f.gene_5prime}_{f.gene_3prime}"] = 1

        if self.molecular.msi_status and self.molecular.msi_status.upper() in ("MSI-H", "MSI-HIGH"):
            features["msi_high"] = 1
        if self.molecular.tmb is not None and self.molecular.tmb >= 10.0:
            features["tmb_high"] = 1
        if self.molecular.hrd_score is not None and self.molecular.hrd_score >= 42.0:
            features["hrd_positive"] = 1
        if self.molecular.pdl1_tps is not None and self.molecular.pdl1_tps >= 50.0:
            features["pdl1_high"] = 1

        for feat in self.clinical.pathology_features:
            features[f"path_{feat.lower().replace(' ', '_')}"] = 1

        treatment_cats = {t.category for t in self.treatments if t.category}
        for cat in treatment_cats:
            features[f"tx_{cat.lower().replace(' ', '_')}"] = 1

        return features

    def get_numeric_features(self) -> dict[str, Optional[float]]:
        """Extract numeric features for ML."""
        return {
            "age": float(self.clinical.age_at_diagnosis) if self.clinical.age_at_diagnosis is not None else None,
            "tmb": self.molecular.tmb,
            "hrd_score": self.molecular.hrd_score,
            "pdl1_tps": self.molecular.pdl1_tps,
            "pdl1_cps": self.molecular.pdl1_cps,
            "ecog_ps": float(self.clinical.ecog_ps) if self.clinical.ecog_ps is not None else None,
            "karnofsky_ps": float(self.clinical.karnofsky_ps) if self.clinical.karnofsky_ps is not None else None,
            "charlson_index": float(self.clinical.charlson_index) if self.clinical.charlson_index is not None else None,
            "n_mutations": float(len(self.molecular.mutations)),
            "n_fusions": float(len(self.molecular.fusions)),
            "n_cnvs": float(len(self.molecular.copy_number_events)),
            "n_treatments": float(len(self.treatments)),
        }

    # ------------------------------------------------------------------
    # Completeness scoring
    # ------------------------------------------------------------------

    _FIELD_WEIGHTS: dict[str, float] = {
        "diagnosis": 3.0,
        "mutations": 2.0,
        "stage": 1.5,
        "age": 1.0,
        "histology": 1.5,
        "tmb": 1.0,
        "msi": 1.0,
        "expression": 1.0,
        "fusions": 0.5,
        "cnvs": 0.5,
        "treatments": 1.0,
        "outcome": 1.0,
        "grade": 0.5,
        "ecog": 0.5,
    }

    def completeness_score(self) -> float:
        """Compute a weighted completeness score in [0, 1].

        Higher weight for clinically critical fields (diagnosis, mutations).
        """
        filled: dict[str, bool] = {
            "diagnosis": self.raw_diagnosis is not None or self.resolved_disease is not None,
            "mutations": len(self.molecular.mutations) > 0,
            "stage": self.clinical.stage is not None,
            "age": self.clinical.age_at_diagnosis is not None,
            "histology": self.clinical.histology is not None,
            "tmb": self.molecular.tmb is not None,
            "msi": self.molecular.msi_status is not None,
            "expression": len(self.molecular.expression_values) > 0,
            "fusions": len(self.molecular.fusions) > 0,
            "cnvs": len(self.molecular.copy_number_events) > 0,
            "treatments": len(self.treatments) > 0,
            "outcome": self.outcome is not None,
            "grade": self.clinical.grade is not None,
            "ecog": self.clinical.ecog_ps is not None,
        }
        total_w = sum(self._FIELD_WEIGHTS.values())
        earned = sum(self._FIELD_WEIGHTS[k] for k, v in filled.items() if v)
        return earned / total_w if total_w > 0 else 0.0

    def missing_fields(self) -> list[str]:
        """Return names of unfilled data fields."""
        filled = {
            "diagnosis": self.raw_diagnosis is not None or self.resolved_disease is not None,
            "mutations": len(self.molecular.mutations) > 0,
            "stage": self.clinical.stage is not None,
            "age": self.clinical.age_at_diagnosis is not None,
            "histology": self.clinical.histology is not None,
            "tmb": self.molecular.tmb is not None,
            "msi": self.molecular.msi_status is not None,
            "expression": len(self.molecular.expression_values) > 0,
            "fusions": len(self.molecular.fusions) > 0,
            "cnvs": len(self.molecular.copy_number_events) > 0,
            "treatments": len(self.treatments) > 0,
            "outcome": self.outcome is not None,
            "grade": self.clinical.grade is not None,
            "ecog": self.clinical.ecog_ps is not None,
        }
        return [k for k, v in filled.items() if not v]

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate_minimum(self) -> None:
        """Raise if the case lacks the absolute minimum data for mapping.

        At least a diagnosis (raw OR resolved) and one molecular feature
        are required.
        """
        if not self.raw_diagnosis and not self.resolved_disease and not self.raw_diagnosis_code:
            raise MissingRequiredFieldError("diagnosis")
        has_molecular = (
            len(self.molecular.mutations) > 0
            or len(self.molecular.fusions) > 0
            or len(self.molecular.copy_number_events) > 0
            or self.molecular.tmb is not None
            or self.molecular.msi_status is not None
        )
        if not has_molecular:
            raise CaseValidationError(
                "Case must have at least one molecular feature (mutation, fusion, CNV, TMB, or MSI).",
            )

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def content_hash(self) -> str:
        """Compute a deterministic hash over diagnosis + molecular data for dedup."""
        parts = [
            self.raw_diagnosis or "",
            self.raw_diagnosis_code or "",
            ",".join(sorted(m.name for m in self.molecular.mutations)),
            ",".join(sorted(f.name for f in self.molecular.fusions)),
            ",".join(sorted(f"{cn.gene}:{cn.event_type}" for cn in self.molecular.copy_number_events)),
            str(self.molecular.tmb or ""),
            self.molecular.msi_status or "",
        ]
        raw = "|".join(parts)
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    def to_summary_dict(self) -> dict[str, Any]:
        """Return a human-readable summary dict suitable for JSON export."""
        return {
            "case_id": self.case_id,
            "diagnosis": self.resolved_disease.primary_name if self.resolved_disease else self.raw_diagnosis,
            "age": self.clinical.age_at_diagnosis,
            "sex": self.clinical.sex,
            "stage": self.clinical.stage,
            "grade": self.clinical.grade,
            "n_mutations": len(self.molecular.mutations),
            "n_fusions": len(self.molecular.fusions),
            "n_cnvs": len(self.molecular.copy_number_events),
            "tmb": self.molecular.tmb,
            "msi_status": self.molecular.msi_status,
            "completeness": round(self.completeness_score(), 3),
            "altered_genes": sorted(self.get_all_altered_genes()),
            "n_treatments": len(self.treatments),
            "source": self.source.value if self.source else None,
        }

    def to_flat_dict(self) -> dict[str, Any]:
        """Flatten case into a single-level dict for tabular export."""
        flat: dict[str, Any] = {
            "case_id": self.case_id,
            "diagnosis": self.raw_diagnosis,
            "diagnosis_code": self.raw_diagnosis_code,
            "disease_name": self.resolved_disease.primary_name if self.resolved_disease else None,
            "oncotree_code": self.resolved_disease.oncotree_code if self.resolved_disease else None,
            "ncit_code": self.resolved_disease.ncit_code if self.resolved_disease else None,
            "is_rare": self.resolved_disease.is_rare if self.resolved_disease else None,
        }
        flat.update(self.get_numeric_features())
        flat.update(self.get_binary_feature_dict())
        flat["completeness"] = round(self.completeness_score(), 4)
        flat["missing_fields"] = ",".join(self.missing_fields())
        return flat
