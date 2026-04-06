"""
Complete graph schema definition for the RareOncoGraph knowledge graph.

Defines all node types, edge types, property schemas, validation rules,
and schema versioning for the heterogeneous rare-cancer graph.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import logging
from dataclasses import dataclass, field
from enum import Enum, unique
from typing import Any, Optional

from rareoncograph.constants import EdgeType, NodeType
from rareoncograph.exceptions import GraphSchemaError

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "2.0.0"
SCHEMA_DATE = "2026-04-01"


@unique
class PropertyType(str, Enum):
    """Supported property value types."""
    STRING = "string"
    INTEGER = "integer"
    FLOAT = "float"
    BOOLEAN = "boolean"
    LIST_STRING = "list_string"
    LIST_FLOAT = "list_float"
    LIST_INT = "list_int"
    DATETIME = "datetime"
    DICT = "dict"
    EMBEDDING = "embedding"


@dataclass(frozen=True)
class PropertyDefinition:
    """Definition of a single node or edge property."""
    name: str
    prop_type: PropertyType
    required: bool = False
    default: Any = None
    description: str = ""
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    allowed_values: Optional[tuple[str, ...]] = None
    max_length: Optional[int] = None
    indexed: bool = False
    unique: bool = False
    full_text: bool = False

    def validate_value(self, value: Any) -> bool:
        """Validate a value against this property definition."""
        if value is None:
            return not self.required
        type_checks = {
            PropertyType.STRING: lambda v: isinstance(v, str),
            PropertyType.INTEGER: lambda v: isinstance(v, int) and not isinstance(v, bool),
            PropertyType.FLOAT: lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
            PropertyType.BOOLEAN: lambda v: isinstance(v, bool),
            PropertyType.LIST_STRING: lambda v: isinstance(v, list) and all(isinstance(i, str) for i in v),
            PropertyType.LIST_FLOAT: lambda v: isinstance(v, list) and all(isinstance(i, (int, float)) for i in v),
            PropertyType.LIST_INT: lambda v: isinstance(v, list) and all(isinstance(i, int) for i in v),
            PropertyType.DATETIME: lambda v: isinstance(v, (str, datetime.datetime)),
            PropertyType.DICT: lambda v: isinstance(v, dict),
            PropertyType.EMBEDDING: lambda v: isinstance(v, list) and all(isinstance(i, (int, float)) for i in v),
        }
        checker = type_checks.get(self.prop_type)
        if checker and not checker(value):
            return False
        if self.min_value is not None and isinstance(value, (int, float)):
            if value < self.min_value:
                return False
        if self.max_value is not None and isinstance(value, (int, float)):
            if value > self.max_value:
                return False
        if self.allowed_values is not None and isinstance(value, str):
            if value not in self.allowed_values:
                return False
        if self.max_length is not None and isinstance(value, str):
            if len(value) > self.max_length:
                return False
        return True


@dataclass
class NodeSchema:
    """Schema definition for a node type."""
    node_type: NodeType
    properties: dict[str, PropertyDefinition] = field(default_factory=dict)
    id_fields: tuple[str, ...] = ("label",)
    description: str = ""
    merge_strategy: str = "update"  # update, keep_first, keep_latest

    @property
    def required_properties(self) -> list[str]:
        return [name for name, prop in self.properties.items() if prop.required]

    @property
    def indexed_properties(self) -> list[str]:
        return [name for name, prop in self.properties.items() if prop.indexed]

    @property
    def unique_properties(self) -> list[str]:
        return [name for name, prop in self.properties.items() if prop.unique]


@dataclass
class EdgeSchema:
    """Schema definition for an edge type."""
    edge_type: EdgeType
    allowed_pairs: list[tuple[NodeType, NodeType]] = field(default_factory=list)
    properties: dict[str, PropertyDefinition] = field(default_factory=dict)
    directed: bool = True
    description: str = ""
    requires_evidence: bool = False
    min_weight: float = 0.0
    max_weight: float = 1.0


# ---------------------------------------------------------------------------
# Common property definitions reused across node types
# ---------------------------------------------------------------------------

_LABEL = PropertyDefinition("label", PropertyType.STRING, required=True, indexed=True, description="Display label")
_SOURCES = PropertyDefinition("sources", PropertyType.LIST_STRING, description="Data sources")
_EMBEDDING = PropertyDefinition("embedding", PropertyType.EMBEDDING, description="Feature embedding vector")
_DESCRIPTION = PropertyDefinition("description", PropertyType.STRING, description="Free-text description")
_CONFIDENCE = PropertyDefinition("confidence", PropertyType.FLOAT, min_value=0.0, max_value=1.0, description="Confidence score")
_CREATED_AT = PropertyDefinition("created_at", PropertyType.DATETIME, description="Creation timestamp")
_UPDATED_AT = PropertyDefinition("updated_at", PropertyType.DATETIME, description="Last update timestamp")

# Edge common properties
_WEIGHT = PropertyDefinition("weight", PropertyType.FLOAT, min_value=0.0, max_value=1.0, default=1.0, description="Edge weight")
_EVIDENCE_COUNT = PropertyDefinition("evidence_count", PropertyType.INTEGER, min_value=0, default=0, description="Number of supporting evidences")
_EDGE_SOURCES = PropertyDefinition("sources", PropertyType.LIST_STRING, description="Data sources for this edge")


def _common_props(*extras: PropertyDefinition) -> dict[str, PropertyDefinition]:
    base = {p.name: p for p in [_LABEL, _SOURCES, _EMBEDDING, _DESCRIPTION, _CREATED_AT, _UPDATED_AT]}
    for p in extras:
        base[p.name] = p
    return base


def _edge_common(*extras: PropertyDefinition) -> dict[str, PropertyDefinition]:
    base = {p.name: p for p in [_WEIGHT, _EVIDENCE_COUNT, _EDGE_SOURCES]}
    for p in extras:
        base[p.name] = p
    return base


# ---------------------------------------------------------------------------
# Node schemas
# ---------------------------------------------------------------------------

_DISEASE_SCHEMA = NodeSchema(
    node_type=NodeType.DISEASE,
    properties=_common_props(
        PropertyDefinition("oncotree_code", PropertyType.STRING, indexed=True, unique=True),
        PropertyDefinition("ncit_code", PropertyType.STRING, indexed=True),
        PropertyDefinition("orphacode", PropertyType.STRING, indexed=True),
        PropertyDefinition("is_rare", PropertyType.BOOLEAN, default=True),
        PropertyDefinition("is_pediatric", PropertyType.BOOLEAN, default=False),
        PropertyDefinition("incidence_per_100k", PropertyType.FLOAT, min_value=0.0),
        PropertyDefinition("annual_cases_usa", PropertyType.INTEGER, min_value=0),
        PropertyDefinition("seer_tier", PropertyType.STRING),
        PropertyDefinition("aliases", PropertyType.LIST_STRING),
        PropertyDefinition("parent_disease", PropertyType.STRING),
    ),
    id_fields=("label", "oncotree_code"),
    description="A rare or common cancer disease entity",
    merge_strategy="update",
)

_GENE_SCHEMA = NodeSchema(
    node_type=NodeType.GENE,
    properties=_common_props(
        PropertyDefinition("symbol", PropertyType.STRING, required=True, indexed=True, unique=True),
        PropertyDefinition("entrez_id", PropertyType.INTEGER, indexed=True),
        PropertyDefinition("ensembl_id", PropertyType.STRING, indexed=True),
        PropertyDefinition("hgnc_id", PropertyType.STRING, indexed=True),
        PropertyDefinition("chromosome", PropertyType.STRING),
        PropertyDefinition("aliases", PropertyType.LIST_STRING),
        PropertyDefinition("is_oncogene", PropertyType.BOOLEAN, default=False),
        PropertyDefinition("is_tumor_suppressor", PropertyType.BOOLEAN, default=False),
    ),
    id_fields=("symbol",),
    description="A human gene",
    merge_strategy="update",
)

_VARIANT_SCHEMA = NodeSchema(
    node_type=NodeType.VARIANT,
    properties=_common_props(
        PropertyDefinition("gene", PropertyType.STRING, required=True, indexed=True),
        PropertyDefinition("hgvs_genomic", PropertyType.STRING, indexed=True),
        PropertyDefinition("hgvs_coding", PropertyType.STRING, indexed=True),
        PropertyDefinition("hgvs_protein", PropertyType.STRING, indexed=True),
        PropertyDefinition("variant_type", PropertyType.STRING),
        PropertyDefinition("consequence", PropertyType.STRING),
        PropertyDefinition("chromosome", PropertyType.STRING),
        PropertyDefinition("position", PropertyType.INTEGER),
        PropertyDefinition("reference", PropertyType.STRING),
        PropertyDefinition("alternate", PropertyType.STRING),
        PropertyDefinition("allele_frequency", PropertyType.FLOAT, min_value=0.0, max_value=1.0),
        PropertyDefinition("dbsnp_id", PropertyType.STRING, indexed=True),
        PropertyDefinition("cosmic_id", PropertyType.STRING, indexed=True),
        PropertyDefinition("clinvar_id", PropertyType.INTEGER, indexed=True),
    ),
    id_fields=("gene", "hgvs_protein"),
    description="A genomic variant (mutation)",
    merge_strategy="update",
)

_FUSION_SCHEMA = NodeSchema(
    node_type=NodeType.FUSION,
    properties=_common_props(
        PropertyDefinition("gene_5prime", PropertyType.STRING, required=True, indexed=True),
        PropertyDefinition("gene_3prime", PropertyType.STRING, required=True, indexed=True),
        PropertyDefinition("breakpoint_5prime", PropertyType.STRING),
        PropertyDefinition("breakpoint_3prime", PropertyType.STRING),
        PropertyDefinition("fusion_type", PropertyType.STRING),
        PropertyDefinition("is_driver", PropertyType.BOOLEAN, default=False),
    ),
    id_fields=("gene_5prime", "gene_3prime"),
    description="A gene fusion event",
)

_CNV_SCHEMA = NodeSchema(
    node_type=NodeType.COPY_NUMBER_EVENT,
    properties=_common_props(
        PropertyDefinition("gene", PropertyType.STRING, required=True, indexed=True),
        PropertyDefinition("event_type", PropertyType.STRING, required=True,
                           allowed_values=("amplification", "deletion", "gain", "loss")),
        PropertyDefinition("copy_number", PropertyType.FLOAT),
        PropertyDefinition("segment_mean", PropertyType.FLOAT),
        PropertyDefinition("is_focal", PropertyType.BOOLEAN, default=False),
    ),
    id_fields=("gene", "event_type"),
    description="A copy-number alteration event",
)

_EXPRESSION_PROGRAM_SCHEMA = NodeSchema(
    node_type=NodeType.EXPRESSION_PROGRAM,
    properties=_common_props(
        PropertyDefinition("program_id", PropertyType.STRING, required=True, indexed=True, unique=True),
        PropertyDefinition("genes", PropertyType.LIST_STRING),
        PropertyDefinition("weights", PropertyType.LIST_FLOAT),
        PropertyDefinition("source_method", PropertyType.STRING),
    ),
    id_fields=("program_id",),
    description="A transcriptional / cell-state expression program",
)

_PATHWAY_SCHEMA = NodeSchema(
    node_type=NodeType.PATHWAY,
    properties=_common_props(
        PropertyDefinition("pathway_id", PropertyType.STRING, required=True, indexed=True, unique=True),
        PropertyDefinition("database", PropertyType.STRING),
        PropertyDefinition("genes", PropertyType.LIST_STRING),
        PropertyDefinition("url", PropertyType.STRING),
    ),
    id_fields=("pathway_id",),
    description="A biological pathway",
)

_DRUG_SCHEMA = NodeSchema(
    node_type=NodeType.DRUG,
    properties=_common_props(
        PropertyDefinition("drug_id", PropertyType.STRING, indexed=True),
        PropertyDefinition("drug_class", PropertyType.STRING),
        PropertyDefinition("targets", PropertyType.LIST_STRING),
        PropertyDefinition("mechanism", PropertyType.STRING),
        PropertyDefinition("fda_approved", PropertyType.BOOLEAN, default=False),
        PropertyDefinition("aliases", PropertyType.LIST_STRING),
    ),
    id_fields=("label",),
    description="A therapeutic drug",
)

_CELL_LINE_SCHEMA = NodeSchema(
    node_type=NodeType.CELL_LINE,
    properties=_common_props(
        PropertyDefinition("cell_line_id", PropertyType.STRING, required=True, indexed=True, unique=True),
        PropertyDefinition("disease", PropertyType.STRING, indexed=True),
        PropertyDefinition("disease_code", PropertyType.STRING),
        PropertyDefinition("tissue", PropertyType.STRING),
        PropertyDefinition("primary_site", PropertyType.STRING),
        PropertyDefinition("histology", PropertyType.STRING),
        PropertyDefinition("is_pediatric", PropertyType.BOOLEAN, default=False),
    ),
    id_fields=("cell_line_id",),
    description="A cancer cell line",
)

_CASE_SCHEMA = NodeSchema(
    node_type=NodeType.CASE,
    properties=_common_props(
        PropertyDefinition("case_id", PropertyType.STRING, required=True, indexed=True, unique=True),
        PropertyDefinition("diagnosis", PropertyType.STRING),
        PropertyDefinition("age_at_diagnosis", PropertyType.INTEGER),
        PropertyDefinition("sex", PropertyType.STRING),
        PropertyDefinition("stage", PropertyType.STRING),
        PropertyDefinition("grade", PropertyType.STRING),
        PropertyDefinition("tmb", PropertyType.FLOAT, min_value=0.0),
        PropertyDefinition("msi_status", PropertyType.STRING),
        PropertyDefinition("is_pediatric", PropertyType.BOOLEAN, default=False),
    ),
    id_fields=("case_id",),
    description="A patient or research case",
)

_CLINICAL_TRIAL_SCHEMA = NodeSchema(
    node_type=NodeType.CLINICAL_TRIAL,
    properties=_common_props(
        PropertyDefinition("nct_id", PropertyType.STRING, required=True, indexed=True, unique=True),
        PropertyDefinition("phase", PropertyType.STRING),
        PropertyDefinition("status", PropertyType.STRING),
        PropertyDefinition("conditions", PropertyType.LIST_STRING),
        PropertyDefinition("interventions", PropertyType.LIST_STRING),
        PropertyDefinition("biomarkers", PropertyType.LIST_STRING),
        PropertyDefinition("sponsor", PropertyType.STRING),
        PropertyDefinition("enrollment", PropertyType.INTEGER, min_value=0),
        PropertyDefinition("start_date", PropertyType.STRING),
        PropertyDefinition("url", PropertyType.STRING),
    ),
    id_fields=("nct_id",),
    description="A clinical trial (ClinicalTrials.gov)",
)

_PAPER_SCHEMA = NodeSchema(
    node_type=NodeType.PAPER,
    properties=_common_props(
        PropertyDefinition("pubmed_id", PropertyType.STRING, indexed=True, unique=True),
        PropertyDefinition("pmc_id", PropertyType.STRING, indexed=True),
        PropertyDefinition("doi", PropertyType.STRING, indexed=True),
        PropertyDefinition("title", PropertyType.STRING, full_text=True),
        PropertyDefinition("authors", PropertyType.LIST_STRING),
        PropertyDefinition("journal", PropertyType.STRING),
        PropertyDefinition("year", PropertyType.INTEGER),
        PropertyDefinition("abstract", PropertyType.STRING, full_text=True),
        PropertyDefinition("mesh_terms", PropertyType.LIST_STRING),
        PropertyDefinition("is_review", PropertyType.BOOLEAN, default=False),
        PropertyDefinition("is_case_report", PropertyType.BOOLEAN, default=False),
        PropertyDefinition("citation_count", PropertyType.INTEGER, min_value=0, default=0),
        PropertyDefinition("relevance_score", PropertyType.FLOAT, min_value=0.0, max_value=1.0),
    ),
    id_fields=("pubmed_id",),
    description="A biomedical publication",
)

_EVIDENCE_SCHEMA = NodeSchema(
    node_type=NodeType.EVIDENCE_STATEMENT,
    properties=_common_props(
        PropertyDefinition("source_id", PropertyType.STRING, indexed=True),
        PropertyDefinition("evidence_source", PropertyType.STRING, required=True),
        PropertyDefinition("disease", PropertyType.STRING, indexed=True),
        PropertyDefinition("gene", PropertyType.STRING, indexed=True),
        PropertyDefinition("variant", PropertyType.STRING, indexed=True),
        PropertyDefinition("evidence_type", PropertyType.STRING),
        PropertyDefinition("evidence_direction", PropertyType.STRING),
        PropertyDefinition("evidence_level", PropertyType.STRING),
        PropertyDefinition("amp_tier", PropertyType.STRING),
        PropertyDefinition("tier", PropertyType.STRING),
        PropertyDefinition("drugs", PropertyType.LIST_STRING),
        PropertyDefinition("clinical_significance", PropertyType.STRING),
        PropertyDefinition("pubmed_ids", PropertyType.LIST_STRING),
        PropertyDefinition("rating", PropertyType.INTEGER, min_value=0),
    ),
    id_fields=("evidence_source", "source_id"),
    description="A curated evidence statement",
)

_HISTOLOGY_SCHEMA = NodeSchema(
    node_type=NodeType.HISTOLOGY,
    properties=_common_props(
        PropertyDefinition("histology_code", PropertyType.STRING, indexed=True, unique=True),
        PropertyDefinition("morphology_code", PropertyType.STRING),
    ),
    id_fields=("label",),
    description="Histological classification",
)

_ANATOMICAL_SITE_SCHEMA = NodeSchema(
    node_type=NodeType.ANATOMICAL_SITE,
    properties=_common_props(
        PropertyDefinition("site_code", PropertyType.STRING, indexed=True, unique=True),
        PropertyDefinition("topography_code", PropertyType.STRING),
    ),
    id_fields=("label",),
    description="Anatomical site of disease",
)

_AGE_GROUP_SCHEMA = NodeSchema(
    node_type=NodeType.AGE_GROUP,
    properties=_common_props(
        PropertyDefinition("min_age", PropertyType.INTEGER, min_value=0),
        PropertyDefinition("max_age", PropertyType.INTEGER, min_value=0),
        PropertyDefinition("group_name", PropertyType.STRING),
    ),
    id_fields=("label",),
    description="Age group classification",
)

_DEPENDENCY_SCHEMA = NodeSchema(
    node_type=NodeType.DEPENDENCY,
    properties=_common_props(
        PropertyDefinition("gene", PropertyType.STRING, required=True, indexed=True),
        PropertyDefinition("score", PropertyType.FLOAT),
        PropertyDefinition("is_common_essential", PropertyType.BOOLEAN, default=False),
        PropertyDefinition("is_selective", PropertyType.BOOLEAN, default=False),
    ),
    id_fields=("label", "gene"),
    description="Gene dependency from DepMap",
)

_ONTOLOGY_TERM_SCHEMA = NodeSchema(
    node_type=NodeType.ONTOLOGY_TERM,
    properties=_common_props(
        PropertyDefinition("code", PropertyType.STRING, required=True, indexed=True, unique=True),
        PropertyDefinition("ontology_source", PropertyType.STRING, required=True),
        PropertyDefinition("parent_code", PropertyType.STRING),
        PropertyDefinition("children_codes", PropertyType.LIST_STRING),
        PropertyDefinition("synonyms", PropertyType.LIST_STRING),
        PropertyDefinition("depth", PropertyType.INTEGER, min_value=0),
        PropertyDefinition("is_leaf", PropertyType.BOOLEAN, default=False),
    ),
    id_fields=("code", "ontology_source"),
    description="An ontology term from any supported system",
)

_ALIAS_SCHEMA = NodeSchema(
    node_type=NodeType.ALIAS,
    properties=_common_props(),
    id_fields=("label",),
    description="Alias label for another node",
)

_PROTEIN_SCHEMA = NodeSchema(
    node_type=NodeType.PROTEIN,
    properties=_common_props(
        PropertyDefinition("uniprot_id", PropertyType.STRING, indexed=True, unique=True),
        PropertyDefinition("gene", PropertyType.STRING, indexed=True),
        PropertyDefinition("mass", PropertyType.FLOAT),
        PropertyDefinition("function_desc", PropertyType.STRING),
    ),
    id_fields=("uniprot_id",),
    description="A protein product",
)

_COHORT_SCHEMA = NodeSchema(
    node_type=NodeType.COHORT,
    properties=_common_props(
        PropertyDefinition("cohort_id", PropertyType.STRING, required=True, indexed=True, unique=True),
        PropertyDefinition("study", PropertyType.STRING),
        PropertyDefinition("sample_count", PropertyType.INTEGER, min_value=0),
    ),
    id_fields=("cohort_id",),
    description="A genomic cohort / study",
)

_SAMPLE_SCHEMA = NodeSchema(
    node_type=NodeType.SAMPLE,
    properties=_common_props(
        PropertyDefinition("sample_id", PropertyType.STRING, required=True, indexed=True, unique=True),
        PropertyDefinition("sample_type", PropertyType.STRING),
    ),
    id_fields=("sample_id",),
    description="A biological sample",
)

_CELL_STATE_PROGRAM_SCHEMA = NodeSchema(
    node_type=NodeType.CELL_STATE_PROGRAM,
    properties=_common_props(
        PropertyDefinition("program_id", PropertyType.STRING, required=True, indexed=True, unique=True),
        PropertyDefinition("cell_type", PropertyType.STRING),
        PropertyDefinition("genes", PropertyType.LIST_STRING),
    ),
    id_fields=("program_id",),
    description="A cell-state transcriptional program",
)

_TREATMENT_CONTEXT_SCHEMA = NodeSchema(
    node_type=NodeType.TREATMENT_CONTEXT,
    properties=_common_props(
        PropertyDefinition("drugs", PropertyType.LIST_STRING),
        PropertyDefinition("disease_context", PropertyType.STRING),
        PropertyDefinition("response", PropertyType.STRING),
    ),
    id_fields=("label",),
    description="A therapeutic treatment context",
)


class GraphSchema:
    """
    Master schema for the RareOncoGraph heterogeneous knowledge graph.

    Provides schema definitions for all node and edge types, validation,
    and schema versioning for forward/backward compatibility.
    """

    def __init__(self) -> None:
        self.version = SCHEMA_VERSION
        self.date = SCHEMA_DATE
        self._node_schemas: dict[NodeType, NodeSchema] = {}
        self._edge_schemas: dict[EdgeType, EdgeSchema] = {}
        self._register_node_schemas()
        self._register_edge_schemas()

    # -- Node registration ---------------------------------------------------

    def _register_node_schemas(self) -> None:
        schemas = [
            _DISEASE_SCHEMA, _GENE_SCHEMA, _VARIANT_SCHEMA, _FUSION_SCHEMA,
            _CNV_SCHEMA, _EXPRESSION_PROGRAM_SCHEMA, _PATHWAY_SCHEMA,
            _DRUG_SCHEMA, _CELL_LINE_SCHEMA, _CASE_SCHEMA,
            _CLINICAL_TRIAL_SCHEMA, _PAPER_SCHEMA, _EVIDENCE_SCHEMA,
            _HISTOLOGY_SCHEMA, _ANATOMICAL_SITE_SCHEMA, _AGE_GROUP_SCHEMA,
            _DEPENDENCY_SCHEMA, _ONTOLOGY_TERM_SCHEMA, _ALIAS_SCHEMA,
            _PROTEIN_SCHEMA, _COHORT_SCHEMA, _SAMPLE_SCHEMA,
            _CELL_STATE_PROGRAM_SCHEMA, _TREATMENT_CONTEXT_SCHEMA,
        ]
        for s in schemas:
            self._node_schemas[s.node_type] = s

    # -- Edge registration ---------------------------------------------------

    def _register_edge_schemas(self) -> None:
        """Register all edge schemas with allowed source→target pairs."""
        # Helper to build an EdgeSchema concisely
        def _es(et: EdgeType, pairs: list[tuple[NodeType, NodeType]], *,
                directed: bool = True, req_ev: bool = False,
                desc: str = "", extra_props: dict[str, PropertyDefinition] | None = None) -> EdgeSchema:
            props = _edge_common()
            if extra_props:
                props.update(extra_props)
            return EdgeSchema(edge_type=et, allowed_pairs=pairs, properties=props,
                              directed=directed, requires_evidence=req_ev, description=desc)

        D, G, V, P, DR, CL, CS, CT, PB, EV = (
            NodeType.DISEASE, NodeType.GENE, NodeType.VARIANT, NodeType.PATHWAY,
            NodeType.DRUG, NodeType.CELL_LINE, NodeType.CASE, NodeType.CLINICAL_TRIAL,
            NodeType.PAPER, NodeType.EVIDENCE_STATEMENT,
        )
        FU = NodeType.FUSION
        CN = NodeType.COPY_NUMBER_EVENT
        EP = NodeType.EXPRESSION_PROGRAM
        HI = NodeType.HISTOLOGY
        AS = NodeType.ANATOMICAL_SITE
        AG = NodeType.AGE_GROUP
        DP = NodeType.DEPENDENCY
        OT = NodeType.ONTOLOGY_TERM
        AL = NodeType.ALIAS
        PR = NodeType.PROTEIN
        CO = NodeType.COHORT
        SA = NodeType.SAMPLE
        SP = NodeType.CELL_STATE_PROGRAM
        TC = NodeType.TREATMENT_CONTEXT

        sim_prop = PropertyDefinition("similarity_method", PropertyType.STRING, description="Method used")
        tier_prop = PropertyDefinition("evidence_tier", PropertyType.STRING, description="Evidence tier")

        edge_defs: list[EdgeSchema] = [
            _es(EdgeType.IS_A, [(D, D), (OT, OT), (HI, HI)], desc="Ontology subsumption"),
            _es(EdgeType.PART_OF, [(AS, AS), (G, P)], desc="Part-of relation"),
            _es(EdgeType.SAME_FAMILY_AS, [(D, D)], directed=False, desc="Same disease family"),
            _es(EdgeType.SUBTYPE_OF, [(D, D), (HI, HI)], desc="Clinical subtype"),
            _es(EdgeType.MAPS_TO, [(OT, OT), (D, OT)], desc="Cross-ontology mapping"),
            _es(EdgeType.HAS_ALIAS, [(D, AL), (G, AL)], desc="Has alias name"),
            _es(EdgeType.HARBORS, [(D, V), (CS, V), (SA, V)], desc="Disease harbors variant"),
            _es(EdgeType.ACTIVATES, [(V, G), (G, G), (V, P)], desc="Activating relationship"),
            _es(EdgeType.SUPPRESSES, [(V, G), (G, G)], desc="Suppressing relationship"),
            _es(EdgeType.AMPLIFIES, [(CN, G)], desc="Gene amplification"),
            _es(EdgeType.DELETES, [(CN, G)], desc="Gene deletion"),
            _es(EdgeType.FUSES_WITH, [(G, G)], directed=False, desc="Gene fusion partner"),
            _es(EdgeType.CO_OCCURS_WITH, [(V, V), (G, G)], directed=False, desc="Co-occurrence"),
            _es(EdgeType.MUTUALLY_EXCLUSIVE_WITH, [(V, V), (G, G)], directed=False, desc="Mutual exclusivity"),
            _es(EdgeType.MEMBER_OF, [(G, P), (G, SP)], desc="Gene is member of pathway/program"),
            _es(EdgeType.INTERACTS_WITH, [(PR, PR), (G, G)], directed=False, desc="Protein/gene interaction"),
            _es(EdgeType.REGULATES, [(G, G), (EP, G)], desc="Transcriptional regulation"),
            _es(EdgeType.EXPRESSED_IN, [(G, D), (G, CL), (EP, D)], desc="Expression in context"),
            _es(EdgeType.SUPPORTS, [(EV, V), (EV, DR), (PB, EV)], req_ev=True, desc="Evidence supports claim"),
            _es(EdgeType.CONTRADICTS, [(EV, V), (EV, DR)], req_ev=True, desc="Evidence contradicts"),
            _es(EdgeType.REPORTED_IN, [(V, PB), (G, PB), (D, PB), (EV, PB)], desc="Reported in paper"),
            _es(EdgeType.STUDIED_IN, [(D, CT), (V, CT), (DR, CT)], desc="Studied in trial"),
            _es(EdgeType.CURATED_BY, [(EV, EV)], desc="Curation provenance"),
            _es(EdgeType.SENSITIVE_TO, [(D, DR), (V, DR), (CL, DR)], req_ev=True,
                extra_props={"evidence_tier": tier_prop}, desc="Drug sensitivity"),
            _es(EdgeType.RESISTANT_TO, [(D, DR), (V, DR), (CL, DR)], req_ev=True,
                extra_props={"evidence_tier": tier_prop}, desc="Drug resistance"),
            _es(EdgeType.PROGNOSTIC_IN, [(V, D), (G, D)], req_ev=True, desc="Prognostic biomarker"),
            _es(EdgeType.DIAGNOSTIC_FOR, [(V, D), (G, D)], req_ev=True, desc="Diagnostic biomarker"),
            _es(EdgeType.TREATED_WITH, [(D, DR), (CS, DR)], desc="Treatment relationship"),
            _es(EdgeType.ENROLLED_IN, [(CS, CT)], desc="Case enrolled in trial"),
            _es(EdgeType.MODELED_BY, [(D, CL)], desc="Disease modeled by cell line"),
            _es(EdgeType.DEPENDENT_ON, [(CL, G), (CL, DP)], desc="Cell line dependency"),
            _es(EdgeType.VULNERABLE_TO, [(CL, DR)], desc="Cell line drug vulnerability"),
            _es(EdgeType.SIMILAR_TO, [(D, D)], directed=False,
                extra_props={"similarity_method": sim_prop}, desc="Multi-view similarity"),
            _es(EdgeType.HISTOLOGY_SIMILAR, [(D, D)], directed=False,
                extra_props={"similarity_method": sim_prop}, desc="Histology-based similarity"),
            _es(EdgeType.PATHWAY_SIMILAR, [(D, D)], directed=False,
                extra_props={"similarity_method": sim_prop}, desc="Pathway-based similarity"),
            _es(EdgeType.LINEAGE_SIMILAR, [(D, D)], directed=False,
                extra_props={"similarity_method": sim_prop}, desc="Lineage-based similarity"),
            _es(EdgeType.BIOMARKER_SIMILAR, [(D, D)], directed=False,
                extra_props={"similarity_method": sim_prop}, desc="Biomarker-based similarity"),
            _es(EdgeType.CELL_STATE_SIMILAR, [(D, D)], directed=False,
                extra_props={"similarity_method": sim_prop}, desc="Cell-state similarity"),
            _es(EdgeType.EVIDENCE_TOPOLOGY_SIMILAR, [(D, D)], directed=False,
                extra_props={"similarity_method": sim_prop}, desc="Evidence-topology similarity"),
            _es(EdgeType.DIAGNOSED_AS, [(CS, D)], desc="Case diagnosed as disease"),
            _es(EdgeType.LOCATED_AT, [(D, AS), (CS, AS)], desc="Located at anatomical site"),
            _es(EdgeType.IN_AGE_GROUP, [(CS, AG)], desc="Case in age group"),
            _es(EdgeType.HAS_BIOMARKER, [(CS, V), (CS, G), (CS, FU)], desc="Case has biomarker"),
            _es(EdgeType.HAS_EXPRESSION, [(CS, EP)], desc="Case has expression program"),
            _es(EdgeType.HAS_TREATMENT, [(CS, TC)], desc="Case has treatment"),
            _es(EdgeType.MISSING_DATA, [(CS, G), (CS, V)], desc="Missing data flag"),
            _es(EdgeType.DONOR_FOR, [(D, D)], desc="Donor cancer for transfer"),
            _es(EdgeType.TRANSFERS_TO, [(D, D)], desc="Transfer reasoning link"),
        ]
        for es in edge_defs:
            self._edge_schemas[es.edge_type] = es

    # -- Public API ----------------------------------------------------------

    def get_node_schema(self, node_type: NodeType) -> NodeSchema:
        if node_type not in self._node_schemas:
            raise GraphSchemaError(f"Unknown node type: {node_type}")
        return self._node_schemas[node_type]

    def get_edge_schema(self, edge_type: EdgeType) -> EdgeSchema:
        if edge_type not in self._edge_schemas:
            raise GraphSchemaError(f"Unknown edge type: {edge_type}")
        return self._edge_schemas[edge_type]

    @property
    def node_types(self) -> list[NodeType]:
        return list(self._node_schemas.keys())

    @property
    def edge_types(self) -> list[EdgeType]:
        return list(self._edge_schemas.keys())

    def validate_node_properties(self, node_type: NodeType, properties: dict[str, Any]) -> list[str]:
        """Validate properties against schema. Returns list of error messages."""
        schema = self.get_node_schema(node_type)
        errors: list[str] = []
        for name in schema.required_properties:
            if name not in properties or properties[name] is None:
                errors.append(f"Missing required property '{name}' for {node_type.value}")
        for key, value in properties.items():
            if key in schema.properties:
                prop_def = schema.properties[key]
                if not prop_def.validate_value(value):
                    errors.append(
                        f"Invalid value for '{key}' on {node_type.value}: "
                        f"expected {prop_def.prop_type.value}, got {type(value).__name__}"
                    )
        return errors

    def validate_edge(self, edge_type: EdgeType, source_type: NodeType, target_type: NodeType,
                      properties: dict[str, Any] | None = None) -> list[str]:
        """Validate an edge against schema. Returns list of error messages."""
        schema = self.get_edge_schema(edge_type)
        errors: list[str] = []
        if (source_type, target_type) not in schema.allowed_pairs:
            errors.append(
                f"Edge type {edge_type.value} does not allow "
                f"{source_type.value} -> {target_type.value}"
            )
        if properties:
            for key, value in properties.items():
                if key in schema.properties:
                    prop_def = schema.properties[key]
                    if not prop_def.validate_value(value):
                        errors.append(
                            f"Invalid edge property '{key}' on {edge_type.value}: "
                            f"expected {prop_def.prop_type.value}"
                        )
        return errors

    def fingerprint(self) -> str:
        """Compute a deterministic hash of the entire schema for version tracking."""
        data = {
            "version": self.version,
            "nodes": {
                nt.value: {
                    "properties": sorted(ns.properties.keys()),
                    "id_fields": list(ns.id_fields),
                }
                for nt, ns in sorted(self._node_schemas.items(), key=lambda x: x[0].value)
            },
            "edges": {
                et.value: {
                    "pairs": [(s.value, t.value) for s, t in es.allowed_pairs],
                    "directed": es.directed,
                }
                for et, es in sorted(self._edge_schemas.items(), key=lambda x: x[0].value)
            },
        }
        raw = json.dumps(data, sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        """Serialize schema to a dictionary."""
        return {
            "version": self.version,
            "date": self.date,
            "fingerprint": self.fingerprint(),
            "node_types": {
                nt.value: {
                    "description": ns.description,
                    "id_fields": list(ns.id_fields),
                    "required_properties": ns.required_properties,
                    "indexed_properties": ns.indexed_properties,
                    "property_count": len(ns.properties),
                }
                for nt, ns in self._node_schemas.items()
            },
            "edge_types": {
                et.value: {
                    "description": es.description,
                    "directed": es.directed,
                    "requires_evidence": es.requires_evidence,
                    "allowed_pairs": [(s.value, t.value) for s, t in es.allowed_pairs],
                }
                for et, es in self._edge_schemas.items()
            },
        }
