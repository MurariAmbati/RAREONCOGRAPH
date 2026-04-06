"""
Pydantic v2 request schemas for the RareOncoGraph API.

Every public endpoint that accepts a JSON body deserialises it
through one of these models. Validators enforce domain constraints
(gene symbols, ontology codes, etc.) before the request reaches
business logic.
"""

from __future__ import annotations

import re
from datetime import date
from enum import Enum
from typing import Any, Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from rareoncograph.constants import (
    AnalogType,
    DataSource,
    EvidenceDirection,
    EvidenceTier,
    NodeType,
    OntologySource,
)


# ── Helpers ─────────────────────────────────────────────────────────────────

_GENE_RE = re.compile(r"^[A-Z][A-Z0-9\-]{0,19}$")


def _validate_gene(gene: str) -> str:
    if not _GENE_RE.match(gene):
        raise ValueError(f"Invalid gene symbol: {gene}")
    return gene


# ── Enums ───────────────────────────────────────────────────────────────────

class AnalysisMode(str, Enum):
    """Analysis depth/mode selector."""
    QUICK = "quick"
    STANDARD = "standard"
    COMPREHENSIVE = "comprehensive"


class BenchmarkType(str, Enum):
    ANALOG_RETRIEVAL = "analog_retrieval"
    DRUG_REPURPOSING = "drug_repurposing"
    EVIDENCE_GROUNDING = "evidence_grounding"
    FEW_SHOT_EVAL = "few_shot_eval"
    LEAVE_ONE_OUT = "leave_one_out"
    FULL_SUITE = "full_suite"


# ── Variant sub-model ──────────────────────────────────────────────────────

class VariantInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    gene: str
    name: str
    hgvs_protein: Optional[str] = None
    hgvs_coding: Optional[str] = None
    variant_type: Optional[str] = None
    allele_frequency: Optional[float] = Field(default=None, ge=0.0, le=1.0)

    @field_validator("gene")
    @classmethod
    def gene_upper(cls, v: str) -> str:
        return _validate_gene(v.upper())


class FusionInput(BaseModel):
    gene_5prime: str
    gene_3prime: str
    breakpoint_5prime: Optional[str] = None
    breakpoint_3prime: Optional[str] = None
    fusion_type: Optional[str] = None


class CopyNumberInput(BaseModel):
    gene: str
    event_type: str = Field(description="amplification | deletion | gain | loss")
    copy_number: Optional[float] = Field(default=None, ge=0)

    @field_validator("event_type")
    @classmethod
    def valid_event(cls, v: str) -> str:
        allowed = {"amplification", "deletion", "gain", "loss"}
        v_lower = v.lower()
        if v_lower not in allowed:
            raise ValueError(f"event_type must be one of {allowed}")
        return v_lower


# ── Case Submission ─────────────────────────────────────────────────────────

class CaseSubmission(BaseModel):
    """Submit a new rare-cancer case for analysis."""

    model_config = ConfigDict(str_strip_whitespace=True)

    diagnosis: str = Field(min_length=2, max_length=512)
    diagnosis_code: Optional[str] = None
    ontology_source: Optional[OntologySource] = None
    histology: Optional[str] = Field(default=None, max_length=512)
    histology_code: Optional[str] = None
    anatomical_site: Optional[str] = Field(default=None, max_length=256)
    age_at_diagnosis: Optional[int] = Field(default=None, ge=0, le=120)
    sex: Optional[str] = Field(default=None, pattern=r"^(male|female|other|unknown)$")
    stage: Optional[str] = None
    grade: Optional[str] = None

    # Molecular
    mutations: list[VariantInput] = Field(default_factory=list, max_length=200)
    fusions: list[FusionInput] = Field(default_factory=list, max_length=50)
    copy_number_events: list[CopyNumberInput] = Field(default_factory=list, max_length=200)
    expression_programs: list[str] = Field(default_factory=list, max_length=50)
    tmb: Optional[float] = Field(default=None, ge=0)
    msi_status: Optional[str] = None

    # Treatment
    prior_treatments: list[str] = Field(default_factory=list, max_length=100)
    current_treatment: Optional[str] = None

    # Pathology
    pathology_features: list[str] = Field(default_factory=list)

    # Metadata
    is_pediatric: bool = False
    notes: Optional[str] = Field(default=None, max_length=5000)

    @model_validator(mode="after")
    def require_diagnosis_or_code(self) -> CaseSubmission:
        if not self.diagnosis and not self.diagnosis_code:
            raise ValueError("Either diagnosis or diagnosis_code is required")
        return self


class BatchCaseSubmission(BaseModel):
    """Submit multiple cases at once."""
    cases: list[CaseSubmission] = Field(min_length=1, max_length=500)
    analysis_mode: AnalysisMode = AnalysisMode.STANDARD
    notify_on_complete: bool = False


# ── Transfer Analysis ───────────────────────────────────────────────────────

class TransferAnalysisRequest(BaseModel):
    """Request a transfer reasoning analysis for a submitted case."""

    model_config = ConfigDict(str_strip_whitespace=True)

    case_id: UUID
    analysis_mode: AnalysisMode = AnalysisMode.STANDARD
    max_donors: int = Field(default=10, ge=1, le=50)
    min_confidence: float = Field(default=0.1, ge=0.0, le=1.0)
    allowed_analog_types: list[AnalogType] = Field(
        default_factory=lambda: [
            AnalogType.DIRECT,
            AnalogType.LINEAGE,
            AnalogType.PATHWAY,
            AnalogType.SITE,
        ],
    )
    include_preclinical: bool = True
    include_trials: bool = True
    include_literature: bool = True


class TransferCompareRequest(BaseModel):
    """Compare transfer analyses for multiple cases."""
    analysis_ids: list[UUID] = Field(min_length=2, max_length=10)
    comparison_fields: list[str] = Field(
        default_factory=lambda: ["donors", "hypotheses", "confidence"],
    )


# ── Evidence Search ─────────────────────────────────────────────────────────

class EvidenceSearchRequest(BaseModel):
    """Complex evidence search with multiple criteria."""

    model_config = ConfigDict(str_strip_whitespace=True)

    genes: list[str] = Field(default_factory=list, max_length=50)
    variants: list[str] = Field(default_factory=list, max_length=50)
    diseases: list[str] = Field(default_factory=list, max_length=20)
    disease_codes: list[str] = Field(default_factory=list, max_length=20)
    evidence_types: list[str] = Field(default_factory=list)
    evidence_directions: list[EvidenceDirection] = Field(default_factory=list)
    min_tier: Optional[EvidenceTier] = None
    data_sources: list[DataSource] = Field(default_factory=list)
    drugs: list[str] = Field(default_factory=list, max_length=20)
    include_transferred: bool = True
    free_text: Optional[str] = Field(default=None, max_length=1000)

    @field_validator("genes")
    @classmethod
    def genes_upper(cls, v: list[str]) -> list[str]:
        return [g.upper() for g in v]

    @model_validator(mode="after")
    def at_least_one_criterion(self) -> EvidenceSearchRequest:
        has_any = (
            self.genes
            or self.variants
            or self.diseases
            or self.disease_codes
            or self.drugs
            or self.free_text
        )
        if not has_any:
            raise ValueError("At least one search criterion is required")
        return self


# ── Graph Subgraph ──────────────────────────────────────────────────────────

class GraphSubgraphRequest(BaseModel):
    """Extract a subgraph by node/edge criteria."""

    model_config = ConfigDict(str_strip_whitespace=True)

    center_node_ids: list[str] = Field(default_factory=list, max_length=20)
    node_types: list[NodeType] = Field(default_factory=list)
    max_depth: int = Field(default=2, ge=1, le=5)
    max_nodes: int = Field(default=500, ge=1, le=5000)
    include_edge_types: Optional[list[str]] = None
    exclude_edge_types: Optional[list[str]] = None
    min_edge_weight: float = Field(default=0.0, ge=0.0, le=1.0)
    include_embeddings: bool = False

    @model_validator(mode="after")
    def needs_something(self) -> GraphSubgraphRequest:
        if not self.center_node_ids and not self.node_types:
            raise ValueError("Provide center_node_ids or node_types")
        return self


# ── Literature Search ───────────────────────────────────────────────────────

class LiteratureSearchRequest(BaseModel):
    """Search biomedical literature."""

    model_config = ConfigDict(str_strip_whitespace=True)

    disease_terms: list[str] = Field(default_factory=list, max_length=20)
    gene_symbols: list[str] = Field(default_factory=list, max_length=30)
    variant_names: list[str] = Field(default_factory=list, max_length=30)
    pathway_terms: list[str] = Field(default_factory=list, max_length=10)
    free_text: Optional[str] = Field(default=None, max_length=2000)
    date_from: Optional[date] = None
    date_to: Optional[date] = None
    max_results: int = Field(default=50, ge=1, le=500)
    sort_by: str = Field(default="relevance", pattern=r"^(relevance|date|citations)$")
    include_abstracts: bool = True
    only_reviews: bool = False
    only_case_reports: bool = False

    @field_validator("gene_symbols")
    @classmethod
    def genes_upper(cls, v: list[str]) -> list[str]:
        return [g.upper() for g in v]

    @model_validator(mode="after")
    def at_least_one_term(self) -> LiteratureSearchRequest:
        has_any = (
            self.disease_terms
            or self.gene_symbols
            or self.variant_names
            or self.pathway_terms
            or self.free_text
        )
        if not has_any:
            raise ValueError("At least one search term is required")
        return self


class TextAnnotationRequest(BaseModel):
    """Extract biomedical entities from free text."""
    text: str = Field(min_length=10, max_length=50_000)
    entity_types: list[str] = Field(
        default_factory=lambda: ["gene", "variant", "disease", "drug"],
    )


# ── Benchmark ───────────────────────────────────────────────────────────────

class BenchmarkRunRequest(BaseModel):
    """Request to run a benchmark suite or individual benchmark."""

    benchmark_type: BenchmarkType = BenchmarkType.FULL_SUITE
    disease_packs: list[str] = Field(
        default_factory=list,
        description="Pack IDs; empty means all registered packs",
    )
    n_folds: int = Field(default=5, ge=2, le=20)
    random_seed: int = Field(default=42)
    include_baselines: bool = True
    custom_params: dict[str, Any] = Field(default_factory=dict)
    notify_on_complete: bool = False


class DiseasePackBuildRequest(BaseModel):
    """Request to build a new custom disease pack."""

    disease_name: str = Field(min_length=2, max_length=256)
    oncotree_code: Optional[str] = None
    ncit_code: Optional[str] = None
    orphacode: Optional[str] = None
    key_genes: list[str] = Field(default_factory=list, max_length=100)
    key_pathways: list[str] = Field(default_factory=list, max_length=50)
    include_literature: bool = True
    include_preclinical: bool = True
    include_trials: bool = True

    @field_validator("key_genes")
    @classmethod
    def genes_upper(cls, v: list[str]) -> list[str]:
        return [g.upper() for g in v]
