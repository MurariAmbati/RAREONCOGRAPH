"""
Pydantic v2 response schemas for the RareOncoGraph API.

Each response model defines the exact JSON shape returned to callers.
Large nested payloads are kept flat where practical to simplify client
consumption.
"""

from __future__ import annotations

import datetime
from enum import Enum
from typing import Any, Generic, Optional, TypeVar
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from rareoncograph.constants import (
    AnalogType,
    DataSource,
    EdgeType,
    EvidenceDirection,
    EvidenceTier,
    NodeType,
    OntologySource,
)

T = TypeVar("T")


# ── Generic wrappers ───────────────────────────────────────────────────────

class ErrorDetail(BaseModel):
    loc: list[str] = Field(default_factory=list)
    msg: str
    type: str


class ErrorResponse(BaseModel):
    """Standard error body."""
    error: str
    detail: str = ""
    request_id: Optional[str] = None
    errors: list[ErrorDetail] = Field(default_factory=list)


class StatusResponse(BaseModel):
    """Generic status body."""
    status: str
    message: str = ""


# ── Case ────────────────────────────────────────────────────────────────────

class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class ResolvedDiseaseResponse(BaseModel):
    primary_name: str
    oncotree_code: Optional[str] = None
    ncit_code: Optional[str] = None
    orphacode: Optional[str] = None
    is_rare: bool = True
    is_pediatric: bool = False


class VariantResponse(BaseModel):
    gene: str
    name: str
    hgvs_protein: Optional[str] = None
    variant_type: Optional[str] = None
    clinical_significance: Optional[str] = None


class CaseResponse(BaseModel):
    """Full case detail returned after submission or query."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    diagnosis: str
    resolved_disease: Optional[ResolvedDiseaseResponse] = None
    histology: Optional[str] = None
    anatomical_site: Optional[str] = None
    age_at_diagnosis: Optional[int] = None
    sex: Optional[str] = None
    mutations: list[VariantResponse] = Field(default_factory=list)
    fusions: list[dict[str, Any]] = Field(default_factory=list)
    copy_number_events: list[dict[str, Any]] = Field(default_factory=list)
    is_pediatric: bool = False
    status: TaskStatus = TaskStatus.PENDING
    created_at: datetime.datetime
    updated_at: Optional[datetime.datetime] = None


class CaseStatusResponse(BaseModel):
    case_id: UUID
    status: TaskStatus
    progress: float = Field(ge=0.0, le=1.0, default=0.0)
    current_step: Optional[str] = None
    steps_completed: int = 0
    steps_total: int = 0
    started_at: Optional[datetime.datetime] = None
    estimated_remaining_seconds: Optional[float] = None
    error: Optional[str] = None


class BatchSubmissionResponse(BaseModel):
    batch_id: UUID
    total_cases: int
    accepted: int
    rejected: int
    rejected_details: list[dict[str, str]] = Field(default_factory=list)


# ── Transfer ────────────────────────────────────────────────────────────────

class DonorResponse(BaseModel):
    disease_name: str
    analog_type: AnalogType
    composite_score: float
    shared_pathways: list[str] = Field(default_factory=list)
    shared_biomarkers: list[str] = Field(default_factory=list)
    shared_lineage: Optional[str] = None
    confidence: float = 0.0
    explanation: str = ""


class HypothesisResponse(BaseModel):
    id: UUID
    hypothesis_type: str
    description: str
    evidence_tier: EvidenceTier
    analog_type: AnalogType
    donor_diseases: list[str] = Field(default_factory=list)
    confidence: float = 0.0
    uncertainty: float = 0.0
    abstention_flag: bool = False
    abstention_reason: str = ""
    rank: int = 0


class RecommendationResponse(BaseModel):
    category: str
    title: str
    description: str
    supporting_evidence_count: int = 0
    confidence: float = 0.0
    actionability: str = ""
    related_trials: list[str] = Field(default_factory=list)


class TransferResultResponse(BaseModel):
    """Full transfer analysis result."""

    model_config = ConfigDict(from_attributes=True)

    analysis_id: UUID
    case_id: UUID
    status: TaskStatus = TaskStatus.PENDING
    donors: list[DonorResponse] = Field(default_factory=list)
    hypotheses: list[HypothesisResponse] = Field(default_factory=list)
    recommendations: list[RecommendationResponse] = Field(default_factory=list)
    overall_confidence: float = 0.0
    analysis_mode: str = "standard"
    started_at: Optional[datetime.datetime] = None
    completed_at: Optional[datetime.datetime] = None
    duration_seconds: Optional[float] = None


class TransferCompareResponse(BaseModel):
    analyses: list[TransferResultResponse]
    shared_donors: list[str] = Field(default_factory=list)
    shared_hypotheses: list[str] = Field(default_factory=list)
    divergent_findings: list[dict[str, Any]] = Field(default_factory=list)


# ── Evidence ────────────────────────────────────────────────────────────────

class EvidenceItemResponse(BaseModel):
    id: UUID
    source: DataSource
    disease: str
    gene: str
    variant: str
    evidence_type: str
    evidence_direction: Optional[EvidenceDirection] = None
    tier: EvidenceTier
    drugs: list[str] = Field(default_factory=list)
    clinical_significance: str = ""
    description: str = ""
    pubmed_ids: list[str] = Field(default_factory=list)


class EvidenceResultResponse(BaseModel):
    items: list[EvidenceItemResponse] = Field(default_factory=list)
    total: int = 0
    tier_distribution: dict[str, int] = Field(default_factory=dict)


class TierDistributionResponse(BaseModel):
    tier: str
    count: int
    percentage: float


class EvidenceConflictResponse(BaseModel):
    gene: str
    variant: str
    disease: str
    conflicting_statements: list[EvidenceItemResponse] = Field(default_factory=list)
    resolution_suggestion: str = ""


# ── Graph ───────────────────────────────────────────────────────────────────

class GraphNodeResponse(BaseModel):
    node_id: str
    node_type: NodeType
    label: str
    properties: dict[str, Any] = Field(default_factory=dict)
    sources: list[DataSource] = Field(default_factory=list)


class GraphEdgeResponse(BaseModel):
    source_id: str
    target_id: str
    edge_type: EdgeType
    weight: float = 1.0
    properties: dict[str, Any] = Field(default_factory=dict)
    evidence_count: int = 0


class GraphDataResponse(BaseModel):
    """Graph data payload (nodes + edges)."""
    nodes: list[GraphNodeResponse] = Field(default_factory=list)
    edges: list[GraphEdgeResponse] = Field(default_factory=list)
    node_count: int = 0
    edge_count: int = 0


class GraphPathResponse(BaseModel):
    nodes: list[GraphNodeResponse] = Field(default_factory=list)
    edges: list[GraphEdgeResponse] = Field(default_factory=list)
    path_length: int = 0
    total_weight: float = 0.0


class GraphStatisticsResponse(BaseModel):
    total_nodes: int = 0
    total_edges: int = 0
    node_counts: dict[str, int] = Field(default_factory=dict)
    edge_counts: dict[str, int] = Field(default_factory=dict)
    avg_degree: float = 0.0
    density: float = 0.0
    connected_components: int = 0
    rare_disease_count: int = 0
    total_evidence_statements: int = 0
    data_sources: list[str] = Field(default_factory=list)


# ── Ontology ────────────────────────────────────────────────────────────────

class OntologyNodeResponse(BaseModel):
    code: str
    label: str
    source: OntologySource
    parent_code: Optional[str] = None
    children_codes: list[str] = Field(default_factory=list)
    synonyms: list[str] = Field(default_factory=list)
    definition: str = ""
    depth: int = 0
    is_leaf: bool = False


class OntologyMappingResponse(BaseModel):
    source_system: OntologySource
    source_code: str
    source_label: str
    target_system: OntologySource
    target_code: str
    target_label: str
    confidence: float = 1.0
    mapping_type: str = "exact"


class DiseaseIdentityResponse(BaseModel):
    primary_name: str
    oncotree_code: Optional[str] = None
    ncit_code: Optional[str] = None
    orphacode: Optional[str] = None
    is_rare: bool = True
    is_pediatric: bool = False
    incidence_per_100k: Optional[float] = None
    aliases: list[str] = Field(default_factory=list)


class HierarchyNodeResponse(BaseModel):
    code: str
    label: str
    children: list[HierarchyNodeResponse] = Field(default_factory=list)
    depth: int = 0


# ── Literature ──────────────────────────────────────────────────────────────

class ArticleResponse(BaseModel):
    pubmed_id: Optional[str] = None
    pmc_id: Optional[str] = None
    doi: Optional[str] = None
    title: str
    authors: list[str] = Field(default_factory=list)
    journal: str = ""
    year: Optional[int] = None
    abstract: str = ""
    mesh_terms: list[str] = Field(default_factory=list)
    is_review: bool = False
    is_case_report: bool = False
    citation_count: int = 0
    relevance_score: float = 0.0


class LiteratureResultResponse(BaseModel):
    articles: list[ArticleResponse] = Field(default_factory=list)
    total: int = 0
    query_terms_used: list[str] = Field(default_factory=list)


class AnnotationEntity(BaseModel):
    text: str
    entity_type: str
    start: int
    end: int
    normalized_id: Optional[str] = None
    confidence: float = 0.0


class AnnotationResponse(BaseModel):
    entities: list[AnnotationEntity] = Field(default_factory=list)
    gene_count: int = 0
    variant_count: int = 0
    disease_count: int = 0
    drug_count: int = 0


# ── Disease Packs ──────────────────────────────────────────────────────────

class DiseasePackSummary(BaseModel):
    pack_id: str
    disease_name: str
    version: str
    description: str = ""
    gene_count: int = 0
    pathway_count: int = 0
    labeled_cases_count: int = 0
    tags: list[str] = Field(default_factory=list)


class DriverResponse(BaseModel):
    gene: str
    variant_types: list[str] = Field(default_factory=list)
    frequency: Optional[float] = None
    evidence_tier: Optional[str] = None
    is_actionable: bool = False


class TherapeuticResponse(BaseModel):
    drug: str
    target_gene: Optional[str] = None
    evidence_tier: Optional[str] = None
    response_rate: Optional[float] = None
    trials: list[str] = Field(default_factory=list)
    source: Optional[str] = None


class AnalogResponse(BaseModel):
    disease_name: str
    analog_type: AnalogType
    similarity_score: float = 0.0
    shared_pathways: list[str] = Field(default_factory=list)
    shared_biomarkers: list[str] = Field(default_factory=list)
    justification: str = ""


class DiseasePackResponse(BaseModel):
    """Full disease pack detail."""

    model_config = ConfigDict(from_attributes=True)

    pack_id: str
    disease_name: str
    version: str
    description: str = ""
    key_genes: list[str] = Field(default_factory=list)
    key_pathways: list[str] = Field(default_factory=list)
    key_papers: list[str] = Field(default_factory=list)
    public_datasets: list[str] = Field(default_factory=list)
    donor_diseases: list[str] = Field(default_factory=list)
    labeled_cases_count: int = 0
    tags: list[str] = Field(default_factory=list)


# ── Benchmarks ──────────────────────────────────────────────────────────────

class MetricResponse(BaseModel):
    metric_name: str
    value: float
    std: Optional[float] = None
    n_samples: int = 0


class BenchmarkResultResponse(BaseModel):
    benchmark_id: UUID
    benchmark_type: str
    status: TaskStatus = TaskStatus.PENDING
    metrics: list[MetricResponse] = Field(default_factory=list)
    disease_packs: list[str] = Field(default_factory=list)
    started_at: Optional[datetime.datetime] = None
    completed_at: Optional[datetime.datetime] = None
    duration_seconds: Optional[float] = None
    details: dict[str, Any] = Field(default_factory=dict)


class BenchmarkCompareResponse(BaseModel):
    benchmarks: list[BenchmarkResultResponse] = Field(default_factory=list)
    metric_deltas: dict[str, float] = Field(default_factory=dict)


class BenchmarkHistoryItem(BaseModel):
    benchmark_id: UUID
    benchmark_type: str
    status: TaskStatus
    started_at: Optional[datetime.datetime] = None
    completed_at: Optional[datetime.datetime] = None
    summary_metric: Optional[float] = None


# ── Visualization ───────────────────────────────────────────────────────────

class ConstellationNode(BaseModel):
    id: str
    label: str
    disease_type: str
    similarity: float = 0.0
    radius: float = 1.0
    color_group: str = ""
    is_center: bool = False


class ConstellationEdge(BaseModel):
    source: str
    target: str
    weight: float = 0.0
    edge_type: str = ""


class ConstellationResponse(BaseModel):
    center_case_id: str
    nodes: list[ConstellationNode] = Field(default_factory=list)
    edges: list[ConstellationEdge] = Field(default_factory=list)


class EvidenceLandscapePoint(BaseModel):
    gene: str
    variant: Optional[str] = None
    tier: str
    direction: Optional[str] = None
    x: float = 0.0
    y: float = 0.0
    size: float = 1.0
    drug_label: Optional[str] = None


class EvidenceLandscapeResponse(BaseModel):
    case_id: str
    points: list[EvidenceLandscapePoint] = Field(default_factory=list)
    tier_counts: dict[str, int] = Field(default_factory=dict)


class PathwayMapNode(BaseModel):
    id: str
    label: str
    node_type: str
    is_altered: bool = False
    alteration_type: Optional[str] = None


class PathwayMapEdge(BaseModel):
    source: str
    target: str
    interaction_type: str = ""


class PathwayMapResponse(BaseModel):
    case_id: str
    pathways: list[str] = Field(default_factory=list)
    nodes: list[PathwayMapNode] = Field(default_factory=list)
    edges: list[PathwayMapEdge] = Field(default_factory=list)
