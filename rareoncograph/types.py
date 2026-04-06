"""
Core type definitions for RareOncoGraph.

This module defines all shared Pydantic models, TypedDicts, type aliases,
and protocol classes used across the system. Every subsystem imports its
domain types from here to maintain a single source of truth.
"""

from __future__ import annotations

import datetime
from enum import Enum
from typing import Any, Optional, Protocol, Sequence, TypeVar, Union
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from rareoncograph.constants import (
    AMPTier,
    AnalogType,
    DataSource,
    EdgeType,
    EvidenceDirection,
    EvidenceTier,
    NodeType,
    OntologySource,
    SEERRareTier,
)


# =============================================================================
# Type Aliases
# =============================================================================

NodeId = str
EdgeId = str
GraphId = str
DiseaseCode = str
GeneSymbol = str
VariantName = str
PathwayId = str
PubMedId = str
PMCId = str
CIViCId = int
ClinVarId = int
ORPHAcode = str
NCItCode = str
OncoTreeCode = str
EmbeddingVector = list[float]
ConfidenceScore = float  # 0.0 to 1.0
T = TypeVar("T")


# =============================================================================
# Base Models
# =============================================================================

class TimestampedModel(BaseModel):
    """Base model with creation and update timestamps."""
    model_config = ConfigDict(populate_by_name=True)

    created_at: datetime.datetime = Field(default_factory=datetime.datetime.utcnow)
    updated_at: Optional[datetime.datetime] = None


class IdentifiedModel(TimestampedModel):
    """Base model with UUID identification."""
    id: UUID = Field(default_factory=uuid4)


# =============================================================================
# Ontology Types
# =============================================================================

class OntologyMapping(BaseModel):
    """A mapping between two ontology codes."""
    source_system: OntologySource
    source_code: str
    source_label: str
    target_system: OntologySource
    target_code: str
    target_label: str
    confidence: ConfidenceScore = 1.0
    mapping_type: str = "exact"  # exact, broad, narrow, related
    provenance: str = ""


class DiseaseIdentity(IdentifiedModel):
    """Unified disease identity across multiple ontology systems."""
    primary_name: str
    oncotree_code: Optional[OncoTreeCode] = None
    ncit_code: Optional[NCItCode] = None
    orphacode: Optional[ORPHAcode] = None
    seer_tier: Optional[SEERRareTier] = None
    icd_o_3_morphology: Optional[str] = None
    icd_o_3_topography: Optional[str] = None
    icd_10_code: Optional[str] = None
    aliases: list[str] = Field(default_factory=list)
    is_rare: bool = True
    is_pediatric: bool = False
    incidence_per_100k: Optional[float] = None
    annual_cases_usa: Optional[int] = None
    parent_disease: Optional[str] = None
    mappings: list[OntologyMapping] = Field(default_factory=list)
    description: str = ""


class OntologyNode(BaseModel):
    """A node in a disease ontology tree."""
    code: str
    label: str
    source: OntologySource
    parent_code: Optional[str] = None
    children_codes: list[str] = Field(default_factory=list)
    synonyms: list[str] = Field(default_factory=list)
    definition: str = ""
    depth: int = 0
    is_leaf: bool = False


# =============================================================================
# Molecular Types
# =============================================================================

class GeneInfo(BaseModel):
    """Gene information."""
    symbol: GeneSymbol
    entrez_id: Optional[int] = None
    ensembl_id: Optional[str] = None
    hgnc_id: Optional[str] = None
    name: str = ""
    chromosome: Optional[str] = None
    aliases: list[str] = Field(default_factory=list)
    is_oncogene: bool = False
    is_tumor_suppressor: bool = False


class VariantInfo(BaseModel):
    """Variant information."""
    name: VariantName
    gene: GeneSymbol
    hgvs_genomic: Optional[str] = None
    hgvs_coding: Optional[str] = None
    hgvs_protein: Optional[str] = None
    variant_type: str = ""  # missense, nonsense, frameshift, splice, etc.
    consequence: str = ""
    chromosome: Optional[str] = None
    position: Optional[int] = None
    reference: Optional[str] = None
    alternate: Optional[str] = None
    allele_frequency: Optional[float] = None
    dbsnp_id: Optional[str] = None
    cosmic_id: Optional[str] = None
    clinvar_id: Optional[ClinVarId] = None


class FusionInfo(BaseModel):
    """Gene fusion information."""
    name: str
    gene_5prime: GeneSymbol
    gene_3prime: GeneSymbol
    breakpoint_5prime: Optional[str] = None
    breakpoint_3prime: Optional[str] = None
    fusion_type: str = ""  # in-frame, out-of-frame, etc.
    is_driver: bool = False


class CopyNumberEvent(BaseModel):
    """Copy number alteration."""
    gene: GeneSymbol
    event_type: str  # amplification, deletion, gain, loss
    copy_number: Optional[float] = None
    segment_mean: Optional[float] = None
    is_focal: bool = False


class ExpressionProgram(BaseModel):
    """Transcriptional or cell-state expression program."""
    program_id: str
    name: str
    genes: list[GeneSymbol] = Field(default_factory=list)
    weights: list[float] = Field(default_factory=list)
    source: str = ""  # NMF, scRNA cluster, hallmark, etc.
    description: str = ""


class PathwayInfo(BaseModel):
    """Biological pathway."""
    pathway_id: PathwayId
    name: str
    database: str = ""  # reactome, kegg, hallmark, etc.
    genes: list[GeneSymbol] = Field(default_factory=list)
    description: str = ""
    url: str = ""


# =============================================================================
# Evidence Types
# =============================================================================

class EvidenceStatement(IdentifiedModel):
    """A curated evidence statement about a variant in a disease context."""
    source: DataSource
    source_id: str = ""
    disease: str = ""
    disease_code: Optional[DiseaseCode] = None
    gene: GeneSymbol = ""
    variant: VariantName = ""
    evidence_type: str = ""  # predictive, prognostic, diagnostic, predisposing
    evidence_direction: Optional[EvidenceDirection] = None
    evidence_level: Optional[str] = None  # source-specific level
    amp_tier: Optional[AMPTier] = None
    tier: EvidenceTier = EvidenceTier.INSUFFICIENT
    drugs: list[str] = Field(default_factory=list)
    clinical_significance: str = ""
    description: str = ""
    pubmed_ids: list[PubMedId] = Field(default_factory=list)
    rating: Optional[int] = None
    status: str = ""


class PaperReference(BaseModel):
    """A biomedical literature reference."""
    pubmed_id: Optional[PubMedId] = None
    pmc_id: Optional[PMCId] = None
    doi: Optional[str] = None
    title: str = ""
    authors: list[str] = Field(default_factory=list)
    journal: str = ""
    year: Optional[int] = None
    abstract: str = ""
    mesh_terms: list[str] = Field(default_factory=list)
    cited_diseases: list[str] = Field(default_factory=list)
    cited_genes: list[GeneSymbol] = Field(default_factory=list)
    cited_variants: list[VariantName] = Field(default_factory=list)
    is_review: bool = False
    is_case_report: bool = False
    citation_count: int = 0
    relevance_score: float = 0.0


class LiteratureQuery(BaseModel):
    """Parameters for searching biomedical literature."""
    disease_terms: list[str] = Field(default_factory=list)
    gene_symbols: list[GeneSymbol] = Field(default_factory=list)
    variant_names: list[VariantName] = Field(default_factory=list)
    pathway_terms: list[str] = Field(default_factory=list)
    oncotree_codes: list[OncoTreeCode] = Field(default_factory=list)
    ncit_codes: list[NCItCode] = Field(default_factory=list)
    orphacodes: list[ORPHAcode] = Field(default_factory=list)
    free_text: str = ""
    date_from: Optional[str] = None
    date_to: Optional[str] = None
    max_results: int = 50


# =============================================================================
# Case Types
# =============================================================================

class CaseInput(BaseModel):
    """Input data for a patient or research case."""
    case_id: str = Field(default_factory=lambda: str(uuid4()))
    diagnosis: Optional[str] = None
    diagnosis_code: Optional[str] = None
    ontology_source: Optional[OntologySource] = None
    histology: Optional[str] = None
    histology_code: Optional[str] = None
    anatomical_site: Optional[str] = None
    site_code: Optional[str] = None
    age_at_diagnosis: Optional[int] = None
    sex: Optional[str] = None
    stage: Optional[str] = None
    grade: Optional[str] = None

    # Molecular
    mutations: list[VariantInfo] = Field(default_factory=list)
    fusions: list[FusionInfo] = Field(default_factory=list)
    copy_number_events: list[CopyNumberEvent] = Field(default_factory=list)
    expression_programs: list[str] = Field(default_factory=list)
    tmb: Optional[float] = None
    msi_status: Optional[str] = None

    # Treatment
    prior_treatments: list[str] = Field(default_factory=list)
    current_treatment: Optional[str] = None

    # Pathology
    pathology_features: list[str] = Field(default_factory=list)

    # Metadata
    source: Optional[DataSource] = None
    is_pediatric: bool = False
    notes: str = ""


class CaseNode(IdentifiedModel):
    """A case mapped into the knowledge graph."""
    case_input: CaseInput
    resolved_disease: Optional[DiseaseIdentity] = None
    resolved_site: Optional[str] = None
    age_group: Optional[str] = None
    biomarker_nodes: list[str] = Field(default_factory=list)
    pathway_nodes: list[str] = Field(default_factory=list)
    expression_nodes: list[str] = Field(default_factory=list)
    treatment_nodes: list[str] = Field(default_factory=list)
    missing_data_flags: list[str] = Field(default_factory=list)
    embedding: Optional[EmbeddingVector] = None


# =============================================================================
# Transfer Reasoning Types
# =============================================================================

class DonorCandidate(BaseModel):
    """A candidate donor cancer for transfer learning."""
    disease: DiseaseIdentity
    analog_type: AnalogType
    similarity_scores: dict[str, float] = Field(default_factory=dict)
    composite_score: float = 0.0
    shared_pathways: list[str] = Field(default_factory=list)
    shared_biomarkers: list[str] = Field(default_factory=list)
    shared_lineage: Optional[str] = None
    evidence_paths: list[str] = Field(default_factory=list)
    confidence: ConfidenceScore = 0.0
    explanation: str = ""


class TransferHypothesis(IdentifiedModel):
    """A hypothesis generated by the transfer reasoning engine."""
    case_id: str
    hypothesis_type: str  # biomarker_significance, pathway, treatment_route
    description: str
    evidence_tier: EvidenceTier
    analog_type: AnalogType
    donor_diseases: list[str] = Field(default_factory=list)
    supporting_evidence: list[EvidenceStatement] = Field(default_factory=list)
    supporting_papers: list[PaperReference] = Field(default_factory=list)
    confidence: ConfidenceScore = 0.0
    uncertainty: float = 0.0  # Higher = more uncertain
    evidence_density: float = 0.0  # How much evidence supports this
    abstention_flag: bool = False
    abstention_reason: str = ""
    rank: int = 0


class NeighborhoodResult(BaseModel):
    """Disease neighborhood estimation result."""
    center_disease: DiseaseIdentity
    neighbors: list[DonorCandidate] = Field(default_factory=list)
    view: str = "composite"  # histology, pathway, biomarker, age_group, cell_state
    total_candidates_considered: int = 0
    graph_density: float = 0.0


# =============================================================================
# Graph Types
# =============================================================================

class GraphNode(BaseModel):
    """A node in the heterogeneous knowledge graph."""
    node_id: NodeId
    node_type: NodeType
    label: str
    properties: dict[str, Any] = Field(default_factory=dict)
    embedding: Optional[EmbeddingVector] = None
    sources: list[DataSource] = Field(default_factory=list)


class GraphEdge(BaseModel):
    """An edge in the heterogeneous knowledge graph."""
    edge_id: Optional[EdgeId] = None
    source_id: NodeId
    target_id: NodeId
    edge_type: EdgeType
    weight: float = 1.0
    properties: dict[str, Any] = Field(default_factory=dict)
    sources: list[DataSource] = Field(default_factory=list)
    evidence_count: int = 0


class GraphStatistics(BaseModel):
    """Statistics about the knowledge graph."""
    total_nodes: int = 0
    total_edges: int = 0
    node_counts: dict[str, int] = Field(default_factory=dict)
    edge_counts: dict[str, int] = Field(default_factory=dict)
    avg_degree: float = 0.0
    density: float = 0.0
    connected_components: int = 0
    rare_disease_count: int = 0
    common_disease_count: int = 0
    pediatric_disease_count: int = 0
    total_evidence_statements: int = 0
    total_papers: int = 0
    data_sources: list[str] = Field(default_factory=list)


# =============================================================================
# Preclinical Types
# =============================================================================

class CellLineInfo(BaseModel):
    """Cancer cell line information."""
    cell_line_id: str
    name: str
    disease: str = ""
    disease_code: Optional[str] = None
    tissue: str = ""
    primary_site: str = ""
    histology: str = ""
    is_pediatric: bool = False
    mutations: list[VariantInfo] = Field(default_factory=list)
    source: str = ""  # CCLE, DepMap, etc.


class DependencyScore(BaseModel):
    """Gene dependency score from DepMap."""
    cell_line: str
    gene: GeneSymbol
    score: float  # CERES/Chronos score (negative = essential)
    source: str = "depmap"
    disease_context: str = ""
    is_common_essential: bool = False
    is_selective: bool = False


class PreclinicalEvidence(BaseModel):
    """Preclinical model system evidence for a rare disease."""
    disease: str
    cell_lines: list[CellLineInfo] = Field(default_factory=list)
    dependencies: list[DependencyScore] = Field(default_factory=list)
    similarity_to_case: float = 0.0
    biological_justification: str = ""
    confidence: ConfidenceScore = 0.0
    caveats: list[str] = Field(default_factory=list)


# =============================================================================
# Clinical Trial Types
# =============================================================================

class ClinicalTrialInfo(BaseModel):
    """Clinical trial information."""
    nct_id: str
    title: str
    phase: str = ""
    status: str = ""
    conditions: list[str] = Field(default_factory=list)
    interventions: list[str] = Field(default_factory=list)
    biomarkers: list[str] = Field(default_factory=list)
    locations: list[str] = Field(default_factory=list)
    sponsor: str = ""
    start_date: Optional[str] = None
    primary_completion: Optional[str] = None
    enrollment: Optional[int] = None
    url: str = ""


# =============================================================================
# Disease Pack Types
# =============================================================================

class DiseasePackManifest(BaseModel):
    """Manifest for a disease pack."""
    pack_id: str
    disease_name: str
    disease_identity: DiseaseIdentity
    version: str = "1.0.0"
    description: str = ""
    known_biomarkers: list[dict[str, Any]] = Field(default_factory=list)
    key_pathways: list[str] = Field(default_factory=list)
    key_papers: list[PubMedId] = Field(default_factory=list)
    key_genes: list[GeneSymbol] = Field(default_factory=list)
    public_datasets: list[str] = Field(default_factory=list)
    donor_diseases: list[str] = Field(default_factory=list)
    labeled_cases_count: int = 0
    tags: list[str] = Field(default_factory=list)


# =============================================================================
# Benchmark Types
# =============================================================================

class BenchmarkResult(BaseModel):
    """Result from a benchmark evaluation."""
    benchmark_name: str
    metric_name: str
    value: float
    std: Optional[float] = None
    n_samples: int = 0
    details: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime.datetime = Field(default_factory=datetime.datetime.utcnow)


class EvaluationReport(BaseModel):
    """Complete evaluation report."""
    model_name: str
    model_version: str
    results: list[BenchmarkResult] = Field(default_factory=list)
    baselines: dict[str, list[BenchmarkResult]] = Field(default_factory=dict)
    ablations: dict[str, list[BenchmarkResult]] = Field(default_factory=dict)
    timestamp: datetime.datetime = Field(default_factory=datetime.datetime.utcnow)
    config: dict[str, Any] = Field(default_factory=dict)


# =============================================================================
# Protocol Definitions
# =============================================================================

class DataAdapter(Protocol):
    """Protocol for all data source adapters."""

    async def connect(self) -> None: ...
    async def disconnect(self) -> None: ...
    async def health_check(self) -> bool: ...
    def source_name(self) -> str: ...


class GraphStore(Protocol):
    """Protocol for graph storage backends."""

    async def add_node(self, node: GraphNode) -> NodeId: ...
    async def add_edge(self, edge: GraphEdge) -> EdgeId: ...
    async def get_node(self, node_id: NodeId) -> Optional[GraphNode]: ...
    async def get_neighbors(
        self, node_id: NodeId, edge_types: Optional[list[EdgeType]] = None
    ) -> list[GraphNode]: ...
    async def query(self, cypher: str, params: Optional[dict] = None) -> list[dict]: ...


class EvidenceGrounder(Protocol):
    """Protocol for evidence grounding implementations."""

    async def ground(
        self,
        disease: DiseaseIdentity,
        gene: GeneSymbol,
        variant: VariantName,
    ) -> list[EvidenceStatement]: ...


class SimilarityComputer(Protocol):
    """Protocol for similarity computation strategies."""

    def compute(
        self,
        source: DiseaseIdentity,
        target: DiseaseIdentity,
    ) -> float: ...

    def name(self) -> str: ...
