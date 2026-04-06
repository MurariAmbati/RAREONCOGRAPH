"""
Domain constants for RareOncoGraph.

Contains all fixed enumerations, taxonomy identifiers, NCI rare-cancer
thresholds, SEER tier mappings, default graph parameters, and reference
values used throughout the system.
"""

from __future__ import annotations

from enum import Enum, IntEnum, unique


# =============================================================================
# Rare Cancer Thresholds (NCI definitions)
# =============================================================================

NCI_RARE_INCIDENCE_THRESHOLD = 15  # per 100,000 per year
NCI_RARE_ANNUAL_CASES_THRESHOLD = 40_000  # USA per year
RARE_CANCER_FRACTION_ALL_CANCERS = 0.27  # ~27% of all cancers
RARE_CANCER_FRACTION_ALL_DEATHS = 0.25  # ~25% of cancer deaths

# All childhood cancers are considered rare by NCI
ALL_CHILDHOOD_CANCERS_ARE_RARE = True
PEDIATRIC_AGE_CUTOFF = 18
AYA_AGE_RANGE = (15, 39)


# =============================================================================
# Disease Identity Systems
# =============================================================================

@unique
class OntologySource(str, Enum):
    """Supported disease ontology systems."""
    ONCOTREE = "oncotree"
    NCIT = "ncit"
    ORPHANET = "orphanet"
    SEER_RARE = "seer_rare"
    ICD_O_3 = "icd_o_3"
    ICD_10 = "icd_10"
    MONDO = "mondo"
    DOID = "doid"
    UMLS = "umls"
    MESH = "mesh"
    SNOMED = "snomed"


@unique
class SEERRareTier(IntEnum):
    """SEER Rare Cancer Classification tiers from RARECARE."""
    TIER_1 = 1  # Narrow histologic grouping
    TIER_2 = 2  # Broader clinical-management grouping


# =============================================================================
# Graph Node Types
# =============================================================================

@unique
class NodeType(str, Enum):
    """All node types in the heterogeneous knowledge graph."""
    # Disease identity
    DISEASE = "disease"
    HISTOLOGY = "histology"
    ANATOMICAL_SITE = "anatomical_site"
    AGE_GROUP = "age_group"

    # Molecular
    GENE = "gene"
    VARIANT = "variant"
    FUSION = "fusion"
    COPY_NUMBER_EVENT = "copy_number_event"
    EXPRESSION_PROGRAM = "expression_program"
    PATHWAY = "pathway"
    PROTEIN = "protein"

    # Evidence
    EVIDENCE_STATEMENT = "evidence_statement"
    PAPER = "paper"
    CLINICAL_TRIAL = "clinical_trial"

    # Cohort and data
    COHORT = "cohort"
    CASE = "case"
    SAMPLE = "sample"

    # Preclinical
    CELL_LINE = "cell_line"
    DEPENDENCY = "dependency"
    DRUG = "drug"

    # Ontology
    ONTOLOGY_TERM = "ontology_term"
    ALIAS = "alias"

    # Composite
    CELL_STATE_PROGRAM = "cell_state_program"
    TREATMENT_CONTEXT = "treatment_context"


# =============================================================================
# Graph Edge Types
# =============================================================================

@unique
class EdgeType(str, Enum):
    """All edge types in the heterogeneous knowledge graph."""
    # Ontology relations
    IS_A = "is_a"
    PART_OF = "part_of"
    SAME_FAMILY_AS = "same_family_as"
    SUBTYPE_OF = "subtype_of"
    MAPS_TO = "maps_to"
    HAS_ALIAS = "has_alias"

    # Molecular relations
    HARBORS = "harbors"
    ACTIVATES = "activates"
    SUPPRESSES = "suppresses"
    AMPLIFIES = "amplifies"
    DELETES = "deletes"
    FUSES_WITH = "fuses_with"
    CO_OCCURS_WITH = "co_occurs_with"
    MUTUALLY_EXCLUSIVE_WITH = "mutually_exclusive_with"
    MEMBER_OF = "member_of"
    INTERACTS_WITH = "interacts_with"
    REGULATES = "regulates"
    EXPRESSED_IN = "expressed_in"

    # Evidence relations
    SUPPORTS = "supports"
    CONTRADICTS = "contradicts"
    REPORTED_IN = "reported_in"
    STUDIED_IN = "studied_in"
    CURATED_BY = "curated_by"

    # Clinical relations
    SENSITIVE_TO = "sensitive_to"
    RESISTANT_TO = "resistant_to"
    PROGNOSTIC_IN = "prognostic_in"
    DIAGNOSTIC_FOR = "diagnostic_for"
    TREATED_WITH = "treated_with"
    ENROLLED_IN = "enrolled_in"

    # Preclinical
    MODELED_BY = "modeled_by"
    DEPENDENT_ON = "dependent_on"
    VULNERABLE_TO = "vulnerable_to"

    # Similarity (multi-view)
    SIMILAR_TO = "similar_to"
    HISTOLOGY_SIMILAR = "histology_similar"
    PATHWAY_SIMILAR = "pathway_similar"
    LINEAGE_SIMILAR = "lineage_similar"
    BIOMARKER_SIMILAR = "biomarker_similar"
    CELL_STATE_SIMILAR = "cell_state_similar"
    EVIDENCE_TOPOLOGY_SIMILAR = "evidence_topology_similar"

    # Case relations
    DIAGNOSED_AS = "diagnosed_as"
    LOCATED_AT = "located_at"
    IN_AGE_GROUP = "in_age_group"
    HAS_BIOMARKER = "has_biomarker"
    HAS_EXPRESSION = "has_expression"
    HAS_TREATMENT = "has_treatment"
    MISSING_DATA = "missing_data"

    # Transfer
    DONOR_FOR = "donor_for"
    TRANSFERS_TO = "transfers_to"


# =============================================================================
# Analog Types for Transfer Reasoning
# =============================================================================

@unique
class AnalogType(str, Enum):
    """Types of analogs in transfer reasoning, ordered by strength."""
    DIRECT = "direct"            # Same disease, same biomarker context
    LINEAGE = "lineage"          # Same cell-of-origin or developmental lineage
    PATHWAY = "pathway"          # Same oncogenic pathway or transcriptional program
    SITE = "site"                # Same or similar anatomical site
    WEAK = "weak"                # Distant connection, needs human review
    PRECLINICAL = "preclinical"  # Supported by model systems, not clinical evidence
    NONE = "none"                # No meaningful connection found


# =============================================================================
# Evidence Tiers
# =============================================================================

@unique
class EvidenceTier(str, Enum):
    """Evidence tier hierarchy (strongest to weakest)."""
    CURATED_DIRECT = "curated_direct"           # CIViC/ClinGen for exact disease-variant
    CURATED_TRANSFERRED = "curated_transferred"  # CIViC/ClinGen for donor disease
    LITERATURE_DIRECT = "literature_direct"      # Paper directly mentioning disease-variant
    LITERATURE_DONOR = "literature_donor"        # Paper from a donor/analog disease
    MECHANISTIC = "mechanistic"                  # Pathway/mechanistic paper
    PRECLINICAL_DIRECT = "preclinical_direct"    # Direct preclinical model
    PRECLINICAL_ANALOG = "preclinical_analog"    # Analog preclinical model
    COMPUTATIONAL = "computational"              # In-silico prediction only
    INSUFFICIENT = "insufficient"                # Below threshold for any claim


@unique
class EvidenceDirection(str, Enum):
    """Direction of evidence for a biomarker interpretation."""
    SUPPORTS_SENSITIVITY = "supports_sensitivity"
    SUPPORTS_RESISTANCE = "supports_resistance"
    PROGNOSTIC_GOOD = "prognostic_good"
    PROGNOSTIC_POOR = "prognostic_poor"
    DIAGNOSTIC = "diagnostic"
    PREDISPOSING = "predisposing"
    ONCOGENIC = "oncogenic"
    UNCERTAIN = "uncertain"


# =============================================================================
# AMP/ASCO/CAP Tiers (for somatic variant classification)
# =============================================================================

@unique
class AMPTier(str, Enum):
    """AMP/ASCO/CAP evidence tiers for somatic variant interpretation."""
    TIER_IA = "tier_ia"    # FDA-approved therapy, in-label
    TIER_IB = "tier_ib"    # Well-powered studies, standard of care
    TIER_IIC = "tier_iic"  # FDA-approved therapy, off-label
    TIER_IID = "tier_iid"  # Preclinical or case studies
    TIER_III = "tier_iii"  # Unknown significance
    TIER_IV = "tier_iv"    # Benign or likely benign


# =============================================================================
# Data Source Identifiers
# =============================================================================

@unique
class DataSource(str, Enum):
    """Named data sources integrated by RareOncoGraph."""
    # Ontologies
    ONCOTREE = "oncotree"
    NCIT = "ncit"
    ORPHANET = "orphanet"
    SEER = "seer"

    # Adult genomics
    GDC = "gdc"
    TCGA = "tcga"
    GENIE = "genie"
    CBIOPORTAL = "cbioportal"

    # Pediatric
    TARGET = "target"
    STJUDE = "stjude"
    OPENPBTA = "openpbta"
    OPENPEDCAN = "openpedcan"
    PCDC = "pcdc"

    # Evidence
    CIVIC = "civic"
    CLINGEN = "clingen"
    METAKB = "metakb"
    CLINVAR = "clinvar"

    # Literature
    PUBMED = "pubmed"
    PMC = "pmc"
    EUROPEPMC = "europepmc"
    LITVAR = "litvar"

    # Preclinical
    DEPMAP = "depmap"
    CCLE = "ccle"
    PDC = "pdc"

    # Trials
    CLINICALTRIALS = "clinicaltrials"


# =============================================================================
# TCGA Rare Cancer Study Codes
# =============================================================================

TCGA_RARE_STUDIES = {
    "ACC": "Adrenocortical Carcinoma",
    "CHOL": "Cholangiocarcinoma",
    "MESO": "Mesothelioma",
    "PCPG": "Pheochromocytoma & Paraganglioma",
    "THYM": "Thymoma",
    "UVM": "Uveal Melanoma",
    "UCS": "Uterine Carcinosarcoma",
    "DLBC": "Diffuse Large B-Cell Lymphoma",
    "KICH": "Kidney Chromophobe",
    "TGCT": "Testicular Germ Cell Tumors",
}

# Studies useful as common-cancer donor anchors for transfer
TCGA_COMMON_DONOR_STUDIES = {
    "BRCA": "Breast Invasive Carcinoma",
    "LUAD": "Lung Adenocarcinoma",
    "LUSC": "Lung Squamous Cell Carcinoma",
    "COAD": "Colon Adenocarcinoma",
    "PRAD": "Prostate Adenocarcinoma",
    "SKCM": "Skin Cutaneous Melanoma",
    "GBM": "Glioblastoma Multiforme",
    "OV": "Ovarian Serous Cystadenocarcinoma",
    "PAAD": "Pancreatic Adenocarcinoma",
    "LIHC": "Liver Hepatocellular Carcinoma",
    "STAD": "Stomach Adenocarcinoma",
    "BLCA": "Bladder Urothelial Carcinoma",
    "HNSC": "Head and Neck Squamous Cell Carcinoma",
    "KIRP": "Kidney Renal Papillary Cell Carcinoma",
    "KIRC": "Kidney Renal Clear Cell Carcinoma",
    "THCA": "Thyroid Carcinoma",
    "UCEC": "Uterine Corpus Endometrial Carcinoma",
    "LGG": "Brain Lower Grade Glioma",
    "CESC": "Cervical Squamous Cell Carcinoma",
    "SARC": "Sarcoma",
    "READ": "Rectum Adenocarcinoma",
    "ESCA": "Esophageal Carcinoma",
}

# TARGET pediatric studies
TARGET_STUDIES = {
    "NBL": "Neuroblastoma",
    "WT": "Wilms Tumor",
    "OS": "Osteosarcoma",
    "AML": "Acute Myeloid Leukemia",
    "ALL": "Acute Lymphoblastic Leukemia",
    "RT": "Rhabdoid Tumor",
    "CCSK": "Clear Cell Sarcoma of the Kidney",
}

# =============================================================================
# Pathway Databases
# =============================================================================

@unique
class PathwayDatabase(str, Enum):
    """Supported pathway database references."""
    REACTOME = "reactome"
    KEGG = "kegg"
    GO_BP = "go_biological_process"
    GO_MF = "go_molecular_function"
    GO_CC = "go_cellular_component"
    HALLMARK = "hallmark"  # MSigDB Hallmark
    BIOCARTA = "biocarta"
    PID = "pid"
    WIKIPATHWAYS = "wikipathways"


# =============================================================================
# Graph Configuration Defaults
# =============================================================================

DEFAULT_GRAPH_CONFIG = {
    "min_edge_weight": 0.01,
    "max_neighbors_per_node": 500,
    "similarity_top_k": 50,
    "transfer_top_k": 20,
    "evidence_top_k": 30,
    "literature_top_k": 50,
    "embedding_dim": 256,
    "node_feature_dim": 128,
    "edge_feature_dim": 64,
}

# =============================================================================
# API Pagination
# =============================================================================

DEFAULT_PAGE_SIZE = 50
MAX_PAGE_SIZE = 500

# =============================================================================
# Color Scheme (hex values for Analog Constellation)
# =============================================================================

CONSTELLATION_COLORS = {
    "disease_family": "#1E3A5F",    # Deep blue
    "pathway_transfer": "#7B2D8E",  # Violet
    "curated_evidence": "#2E7D32",  # Green
    "literature_only": "#F9A825",   # Amber
    "preclinical": "#00897B",       # Teal
    "conflict": "#C62828",          # Red
    "trial_active": "#1565C0",      # Medium blue
    "uncertainty": "#757575",       # Gray
    "background": "#1A1A2E",        # Obsidian
    "surface": "#16213E",           # Slate
    "text_primary": "#E8E8E8",      # Off-white
    "text_secondary": "#9E9E9E",    # Light gray
    "accent": "#0F3460",            # Navy accent
    "edge_default": "#424242",      # Dark gray
}
