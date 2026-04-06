"""
Pydantic models for GDC API responses.

These models closely mirror the GDC REST API JSON schema so that raw
responses can be validated and typed immediately after deserialization.
Down-stream transformers convert these into core RareOncoGraph types.
"""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


# ─────────────────────────────────────────────────────────────────────────────
# Demographic / clinical sub-models
# ─────────────────────────────────────────────────────────────────────────────

class GDCDemographic(BaseModel):
    """GDC demographic data for a case."""
    model_config = ConfigDict(extra="allow")

    gender: Optional[str] = None
    race: Optional[str] = None
    ethnicity: Optional[str] = None
    year_of_birth: Optional[int] = None
    age_at_index: Optional[int] = None
    vital_status: Optional[str] = None
    days_to_death: Optional[int] = None
    days_to_birth: Optional[int] = None


class GDCDiagnosis(BaseModel):
    """GDC diagnosis entry."""
    model_config = ConfigDict(extra="allow")

    diagnosis_id: Optional[str] = None
    primary_diagnosis: Optional[str] = None
    morphology: Optional[str] = None
    tissue_or_organ_of_origin: Optional[str] = None
    site_of_resection_or_biopsy: Optional[str] = None
    tumor_stage: Optional[str] = None
    tumor_grade: Optional[str] = None
    classification_of_tumor: Optional[str] = None
    age_at_diagnosis: Optional[int] = None
    days_to_last_follow_up: Optional[int] = None
    days_to_recurrence: Optional[int] = None
    icd_10_code: Optional[str] = None


class GDCTreatment(BaseModel):
    """GDC treatment record."""
    model_config = ConfigDict(extra="allow")

    treatment_id: Optional[str] = None
    treatment_type: Optional[str] = None
    therapeutic_agents: Optional[str] = None
    treatment_or_therapy: Optional[str] = None
    days_to_treatment_start: Optional[int] = None
    days_to_treatment_end: Optional[int] = None
    treatment_outcome: Optional[str] = None


class GDCExposure(BaseModel):
    """GDC exposure record (smoking, alcohol, etc.)."""
    model_config = ConfigDict(extra="allow")

    alcohol_history: Optional[str] = None
    cigarettes_per_day: Optional[float] = None
    years_smoked: Optional[float] = None
    pack_years_smoked: Optional[float] = None


class GDCClinical(BaseModel):
    """Aggregated clinical data for a GDC case."""
    model_config = ConfigDict(extra="allow")

    demographic: Optional[GDCDemographic] = None
    diagnoses: list[GDCDiagnosis] = Field(default_factory=list)
    treatments: list[GDCTreatment] = Field(default_factory=list)
    exposures: list[GDCExposure] = Field(default_factory=list)


# ─────────────────────────────────────────────────────────────────────────────
# Project
# ─────────────────────────────────────────────────────────────────────────────

class GDCProject(BaseModel):
    """A GDC project (e.g. TCGA-ACC, TARGET-NBL)."""
    model_config = ConfigDict(extra="allow")

    project_id: str
    name: Optional[str] = None
    program: Optional[dict[str, Any]] = None
    disease_type: list[str] = Field(default_factory=list)
    primary_site: list[str] = Field(default_factory=list)
    summary: Optional[dict[str, Any]] = None


# ─────────────────────────────────────────────────────────────────────────────
# Case
# ─────────────────────────────────────────────────────────────────────────────

class GDCSample(BaseModel):
    """A biospecimen sample within a case."""
    model_config = ConfigDict(extra="allow")

    sample_id: Optional[str] = None
    sample_type: Optional[str] = None
    tumor_descriptor: Optional[str] = None
    tissue_type: Optional[str] = None
    preservation_method: Optional[str] = None
    portions: list[dict[str, Any]] = Field(default_factory=list)


class GDCCase(BaseModel):
    """A GDC case with nested clinical and sample data."""
    model_config = ConfigDict(extra="allow")

    case_id: str
    submitter_id: Optional[str] = None
    project: Optional[GDCProject] = None
    demographic: Optional[GDCDemographic] = None
    diagnoses: list[GDCDiagnosis] = Field(default_factory=list)
    treatments: list[GDCTreatment] = Field(default_factory=list)
    exposures: list[GDCExposure] = Field(default_factory=list)
    samples: list[GDCSample] = Field(default_factory=list)
    primary_site: Optional[str] = None
    disease_type: Optional[str] = None


# ─────────────────────────────────────────────────────────────────────────────
# Mutation / SSM
# ─────────────────────────────────────────────────────────────────────────────

class GDCConsequence(BaseModel):
    """Variant consequence annotation."""
    model_config = ConfigDict(extra="allow")

    transcript: Optional[dict[str, Any]] = None


class GDCMutation(BaseModel):
    """A Simple Somatic Mutation from GDC."""
    model_config = ConfigDict(extra="allow")

    ssm_id: str
    genomic_dna_change: Optional[str] = None
    mutation_subtype: Optional[str] = None
    chromosome: Optional[str] = None
    start_position: Optional[int] = None
    end_position: Optional[int] = None
    reference_allele: Optional[str] = None
    tumor_allele: Optional[str] = None
    ncbi_build: Optional[str] = None
    consequence: list[GDCConsequence] = Field(default_factory=list)
    cosmic_id: list[str] = Field(default_factory=list)


class GDCMutationOccurrence(BaseModel):
    """An occurrence of a mutation in a specific case."""
    model_config = ConfigDict(extra="allow")

    case: Optional[GDCCase] = None
    ssm: Optional[GDCMutation] = None


# ─────────────────────────────────────────────────────────────────────────────
# Copy Number Variation
# ─────────────────────────────────────────────────────────────────────────────

class GDCCopyNumber(BaseModel):
    """Copy number segment from GDC."""
    model_config = ConfigDict(extra="allow")

    cnv_id: Optional[str] = None
    chromosome: Optional[str] = None
    start_position: Optional[int] = None
    end_position: Optional[int] = None
    copy_number: Optional[float] = None
    gene_level_cn: list[dict[str, Any]] = Field(default_factory=list)


# ─────────────────────────────────────────────────────────────────────────────
# Gene / Gene Expression
# ─────────────────────────────────────────────────────────────────────────────

class GDCGene(BaseModel):
    """Gene as returned by GDC gene endpoint."""
    model_config = ConfigDict(extra="allow")

    gene_id: str
    symbol: Optional[str] = None
    name: Optional[str] = None
    biotype: Optional[str] = None
    cytoband: list[str] = Field(default_factory=list)
    is_cancer_gene_census: bool = False


# ─────────────────────────────────────────────────────────────────────────────
# Aggregation / Facet
# ─────────────────────────────────────────────────────────────────────────────

class GDCBucket(BaseModel):
    """A single facet bucket."""
    key: str
    doc_count: int = 0


class GDCAggregation(BaseModel):
    """Facet aggregation from a GDC response."""
    buckets: list[GDCBucket] = Field(default_factory=list)


# ─────────────────────────────────────────────────────────────────────────────
# Pagination envelope
# ─────────────────────────────────────────────────────────────────────────────

class GDCPagination(BaseModel):
    """GDC pagination metadata."""
    count: int = 0
    total: int = 0
    size: int = 0
    from_: int = Field(0, alias="from")
    page: int = 1
    pages: int = 1
    sort: Optional[str] = None

    model_config = ConfigDict(populate_by_name=True)


class GDCResponse(BaseModel):
    """Top-level envelope for paginated GDC responses."""
    model_config = ConfigDict(extra="allow")

    hits: list[dict[str, Any]] = Field(default_factory=list)
    pagination: Optional[GDCPagination] = None
    aggregations: dict[str, GDCAggregation] = Field(default_factory=dict)
