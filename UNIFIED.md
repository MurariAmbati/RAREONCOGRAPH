# UNIFIED.md — RareOncoGraph Complete System Specification

> **Open Graph-Based Rare-Cancer Reasoning Engine for Transfer Learning, Literature Grounding, and Low-Data Precision Oncology**
>
> *538 files · 476 Python modules · 32 React components · 13 documentation files · 30 top-level packages*

---

## Table of Contents

1. [Mission & Vision](#1-mission--vision)
2. [Architecture Overview](#2-architecture-overview)
3. [Project Structure](#3-project-structure)
4. [Core Package — `rareoncograph/`](#4-core-package)
5. [Ontologies Module — `ontologies/`](#5-ontologies-module)
6. [Data Adapters — `adapters/`](#6-data-adapters)
7. [Graph Builder — `graph_builder/`](#7-graph-builder)
8. [Case Mapper — `case_mapper/`](#8-case-mapper)
9. [Transfer Reasoning — `transfer/`](#9-transfer-reasoning)
10. [Evidence Engine — `evidence/`](#10-evidence-engine)
11. [Disease Packs — `disease_packs/`](#11-disease-packs)
12. [Causal Inference — `causal/`](#12-causal-inference)
13. [Digital Twin Simulator — `digital_twin/`](#13-digital-twin-simulator)
14. [Multi-Omics Integrator — `multi_omics/`](#14-multi-omics-integrator)
15. [Drug Synergy Predictor — `drug_synergy/`](#15-drug-synergy-predictor)
16. [Immune Repertoire Analyzer — `immune_repertoire/`](#16-immune-repertoire-analyzer)
17. [Variant Effect Predictor — `variant_effect/`](#17-variant-effect-predictor)
18. [Single-Cell Analysis — `single_cell/`](#18-single-cell-analysis)
19. [Spatial Transcriptomics — `spatial/`](#19-spatial-transcriptomics)
20. [Temporal Evolution — `temporal/`](#20-temporal-evolution)
21. [Real-World Evidence — `real_world_evidence/`](#21-real-world-evidence)
22. [Federated Learning — `federated/`](#22-federated-learning)
23. [LLM Reasoning — `llm_reasoning/`](#23-llm-reasoning)
24. [Knowledge Distillation — `distillation/`](#24-knowledge-distillation)
25. [Benchmarks — `benchmarks/`](#25-benchmarks)
26. [API Layer — `api/`](#26-api-layer)
27. [Visualization — `visualization/`](#27-visualization)
28. [Pipelines — `pipelines/`](#28-pipelines)
29. [Utilities — `utils/`](#29-utilities)
30. [Frontend — `frontend/`](#30-frontend)
31. [Configuration — `config/`](#31-configuration)
32. [Scripts — `scripts/`](#32-scripts)
33. [Testing — `tests/`](#33-testing)
34. [Data Sources & External APIs](#34-data-sources)
35. [Deployment & Infrastructure](#35-deployment)
36. [Development Workflow](#36-development-workflow)
37. [Coding Conventions](#37-coding-conventions)
38. [Security & Privacy](#38-security--privacy)
39. [Performance & Scalability](#39-performance--scalability)
40. [Glossary](#40-glossary)

---

## 1. Mission & Vision

**Problem:** Rare cancers (incidence <6/100K/year) collectively account for ~25% of all cancers but suffer from minimal clinical trial data, sparse molecular characterization, and no approved targeted therapies for most subtypes. Oncologists treating rare cancers must reason by analogy — "this rare cancer behaves somewhat like that common cancer" — but do so informally and inconsistently.

**Solution:** RareOncoGraph builds a heterogeneous knowledge graph connecting rare and common cancers through shared molecular features, pathway alterations, and clinical evidence, then applies graph neural networks and causal reasoning to **formalize and automate analogical transfer learning** for precision oncology in rare cancers.

**Key Innovation:** The "Analog Constellation" paradigm — instead of finding one perfect match, identify a *constellation* of partial analogs (molecular analog, pathway analog, histological analog, evidence analog) and synthesize transfer hypotheses from the union.

### What This System Does

1. **Ingests** multi-source cancer data (TCGA, GENIE, GDC, CIViC, PubMed, DepMap, OpenPBTA, 20+ sources)
2. **Constructs** a heterogeneous knowledge graph with 22 node types and 40+ edge types
3. **Maps** rare cancer cases onto the graph via ontology resolution, biomarker extraction, and expression profiling
4. **Finds** analog cohorts using multi-view similarity (molecular, clinical, pathway, evidence)
5. **Transfers** knowledge via GNN-based few-shot learning with uncertainty quantification
6. **Grounds** every hypothesis in multi-source evidence with AMP/ASCO/CAP tiering
7. **Simulates** treatment outcomes via digital twin models
8. **Explains** recommendations with causal reasoning, literature citations, and graph-based explanations

---

## 2. Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                         Frontend (React/Vite)                       │
│  Dashboard │ Constellation │ Graph │ Evidence │ Case Analysis       │
├─────────────────────────────────────────────────────────────────────┤
│                       FastAPI REST + WebSocket                      │
│  /cases │ /transfer │ /evidence │ /graph │ /ontology │ /viz        │
├─────────────────────────────────────────────────────────────────────┤
│                        Core Reasoning Layer                         │
│  ┌─────────────┐ ┌──────────────┐ ┌──────────────┐ ┌────────────┐ │
│  │   Transfer   │ │   Evidence   │ │    Causal    │ │  Digital   │ │
│  │  Reasoner    │ │   Engine     │ │  Inference   │ │   Twin     │ │
│  │  (GNN+FS)   │ │  (Grounding) │ │ (SCM+Do-Calc)│ │(ODE+Sim)  │ │
│  └─────────────┘ └──────────────┘ └──────────────┘ └────────────┘ │
├─────────────────────────────────────────────────────────────────────┤
│                     Integration & Analysis                          │
│  Case Mapper │ Multi-Omics │ Drug Synergy │ Immune │ Variant FX    │
│  Single-Cell │ Spatial │ Temporal │ RWE │ LLM │ Federated          │
├─────────────────────────────────────────────────────────────────────┤
│                     Knowledge Graph Layer                           │
│  ┌────────────┐ ┌────────────┐ ┌────────────┐ ┌────────────────┐  │
│  │   Neo4j    │ │  NetworkX  │ │  PyG/PyTorch│ │  Connectors    │  │
│  │ (Persist)  │ │ (Algo)     │ │  (GNN Data) │ │ (Disease/Gene) │  │
│  └────────────┘ └────────────┘ └────────────┘ └────────────────┘  │
├─────────────────────────────────────────────────────────────────────┤
│                        Data Adapters                                │
│  GDC │ GENIE │ cBioPortal │ StJude │ OpenPBTA │ PCDC │ CIViC      │
│  ClinGen │ ClinVar │ MetaKB │ PubMed │ EuropePMC │ LitVar         │
│  DepMap │ CCLE │ PDC │ ClinicalTrials.gov                          │
├─────────────────────────────────────────────────────────────────────┤
│                         Ontologies                                  │
│  OncoTree │ NCIt │ Orphanet │ SEER │ Cross-Mapper │ Unifier        │
└─────────────────────────────────────────────────────────────────────┘
```

### Technology Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.10+ |
| Models | Pydantic v2 |
| Graph DB | Neo4j 5.x (GDS + APOC plugins) |
| Graph Prototyping | NetworkX |
| GNN Framework | PyTorch + PyTorch Geometric (PyG) |
| API | FastAPI + Uvicorn |
| Frontend | React 18 + TypeScript + Vite |
| Cache | Redis 7 |
| HTTP | httpx (async) |
| ODE/Math | SciPy, NumPy |
| ML | scikit-learn |
| Visualization | D3.js, vis.js, Cytoscape.js, matplotlib |
| Deployment | Docker + docker-compose |
| Testing | pytest + pytest-asyncio |

---

## 3. Project Structure

```
RAREONCOGRAPH/
├── README.md                    # Project overview
├── UNIFIED.md                   # THIS FILE — complete specification
├── pyproject.toml               # Project config, dependencies, tools
├── Dockerfile                   # Multi-stage Docker build
├── docker-compose.yml           # Neo4j + Redis + API + Frontend + Worker
├── .env.example                 # Environment variable template
├── .gitignore                   # Git ignore rules
│
├── config/                      # Configuration management
│   ├── __init__.py
│   ├── settings.py              # Pydantic Settings (12 sub-configs)
│   └── logging_config.py        # JSON + color formatters, rotating files
│
├── rareoncograph/               # Main Python package (476 modules)
│   ├── __init__.py              # Package root
│   ├── version.py               # Semantic versioning
│   ├── constants.py             # All enums (NodeType, EdgeType, etc.)
│   ├── exceptions.py            # Exception hierarchy (~30 classes)
│   ├── types.py                 # Pydantic domain models (~40 models)
│   │
│   ├── ontologies/              # Disease ontology integration (18 files)
│   ├── adapters/                # External data source adapters (90+ files)
│   ├── graph_builder/           # Knowledge graph construction (33 files)
│   ├── case_mapper/             # Patient case mapping (11 files)
│   ├── transfer/                # Transfer learning + GNN (32 files)
│   ├── evidence/                # Evidence grounding + synthesis (20 files)
│   ├── disease_packs/           # Disease-specific knowledge (14 files)
│   ├── causal/                  # Causal inference engine (10 files)
│   ├── digital_twin/            # Virtual patient simulator (11 files)
│   ├── multi_omics/             # Multi-omics integration (10 files)
│   ├── drug_synergy/            # Drug combination prediction (6 files)
│   ├── immune_repertoire/       # Immune analysis (6 files)
│   ├── variant_effect/          # Variant impact prediction (7 files)
│   ├── single_cell/             # scRNA-seq analysis (8 files)
│   ├── spatial/                 # Spatial transcriptomics (8 files)
│   ├── temporal/                # Temporal evolution tracking (6 files)
│   ├── real_world_evidence/     # RWE from EHR/registries (6 files)
│   ├── federated/               # Privacy-preserving FL (10 files)
│   ├── llm_reasoning/           # LLM-augmented reasoning (8 files)
│   ├── distillation/            # Model compression (5 files)
│   ├── benchmarks/              # Evaluation suite (12 files)
│   ├── api/                     # FastAPI application (22 files)
│   ├── visualization/           # Visual output generation (8 files)
│   ├── pipelines/               # Orchestration workflows (15 files)
│   └── utils/                   # Shared utilities (9 files)
│
├── tests/                       # Test suite (45 files)
│   ├── conftest.py              # Shared fixtures
│   ├── unit/                    # Unit tests by module
│   └── integration/             # Integration tests
│
├── frontend/                    # React/TypeScript frontend (32+ files)
│   ├── src/
│   │   ├── components/          # Reusable UI components
│   │   ├── pages/               # View pages
│   │   ├── api/                 # API client + hooks
│   │   ├── store/               # Zustand state stores
│   │   └── styles/              # CSS
│   └── package.json
│
├── scripts/                     # CLI scripts (10 files)
│   ├── ingest_tcga.py           # TCGA data ingestion
│   ├── ingest_evidence.py       # Evidence data ingestion
│   ├── build_graph.py           # Graph construction
│   ├── train_model.py           # GNN training
│   ├── analyze_case.py          # Case analysis CLI
│   └── run_benchmarks.py        # Benchmark execution
│
└── docs/                        # Documentation (12 files)
    ├── ARCHITECTURE.md
    ├── API_GUIDE.md
    ├── GRAPH_SCHEMA.md
    ├── EVIDENCE_TIERS.md
    ├── TRANSFER_LEARNING.md
    ├── DISEASE_PACKS.md
    ├── DATA_SOURCES.md
    ├── DEPLOYMENT.md
    ├── BENCHMARKS.md
    ├── CLINICAL_VALIDATION.md
    ├── CONTRIBUTING.md
    └── CHANGELOG.md
```

---

## 4. Core Package

### `rareoncograph/constants.py`

All domain enumerations centralized:

| Enum | Values | Purpose |
|------|--------|---------|
| `NodeType` | 22 types | Disease, Gene, Variant, Pathway, Drug, CellLine, Patient, ClinicalTrial, Publication, Evidence, ExpressionProgram, CopyNumberEvent, Fusion, TreatmentRegimen, Outcome, TherapeuticContext, MolecularProfile, Histology, AnatomicalSite, AgeGroup, EthnicGroup, Biomarker |
| `EdgeType` | 40+ types | HAS_MUTATION, IN_PATHWAY, TREATS, SENSITIVE_TO, RESISTANT_TO, ANALOG_OF, PUBLISHED_IN, EVIDENCE_FOR, TARGETS, etc. |
| `AnalogType` | 6 types | MOLECULAR, PATHWAY, HISTOLOGICAL, EVIDENCE, CLINICAL, COMPOSITE |
| `EvidenceTier` | 9 tiers | TIER_IA, TIER_IB, TIER_IIC, TIER_IID, TIER_III, TIER_IV, PRECLINICAL, CASE_REPORT, COMPUTATIONAL |
| `DataSource` | 25 sources | TCGA, GENIE, GDC, CIVIC, CLINVAR, PUBMED, DEPMAP, etc. |

### `rareoncograph/types.py`

40+ Pydantic v2 models:

- **`DiseaseIdentity`** — Unified disease representation with OncoTree, NCIt, ICD-O-3, Orphanet codes
- **`VariantInfo`** — Gene, protein change, HGVS, classification, VAF, pathogenicity
- **`FusionInfo`** — Gene pair, breakpoints, in-frame status, known fusion database match
- **`CopyNumberEvent`** — Gene, type (gain/loss/amplification/deletion), segment details
- **`ExpressionProgram`** — Gene set, activity score, pathway association
- **`EvidenceStatement`** — Source, tier, direction, significance, disease context, publications
- **`CaseInput`** — Patient case with diagnosis, mutations, CNVs, fusions, expression, clinical features
- **`TransferHypothesis`** — Hypothesis type, confidence, evidence chain, donor-recipient relationship
- **`PaperReference`** — PMID, DOI, title, authors, journal, year, abstract
- **`ClinicalTrialInfo`** — NCT ID, title, phase, status, conditions, interventions, eligibility

### `rareoncograph/exceptions.py`

Hierarchical exception system (~30 classes):

```
RareOncoGraphError (base)
├── OntologyError
│   ├── OntologyLoadError
│   ├── OntologyMappingError
│   └── DiseaseResolutionError
├── AdapterError
│   ├── ConnectionError
│   ├── RateLimitError
│   ├── DataParsingError
│   └── AuthenticationError
├── GraphError
│   ├── GraphBuildError
│   ├── SchemaViolationError
│   └── QueryError
├── TransferError
│   ├── NoDonorFoundError
│   ├── InsufficientDataError
│   └── ModelError
├── EvidenceError
│   ├── GroundingError
│   └── ScoringError
└── APIError
    ├── ValidationError
    ├── NotFoundError
    └── AuthorizationError
```

---

## 5. Ontologies Module

**Purpose:** Resolve any cancer name/code to a unified `DiseaseIdentity` across OncoTree, NCIt, Orphanet, SEER, and ICD-O-3.

### Sub-packages

| Package | Files | Purpose |
|---------|-------|---------|
| `oncotree/` | loader, parser, models, mapper, cache | MSK OncoTree hierarchy (oncotree.mskcc.org) |
| `ncit/` | loader, models, parser, hierarchy, search | NCI Thesaurus (BFS from C3262 neoplasm root) |
| `orphanet/` | loader, models, mapper | Rare disease classifications with epidemiology |
| `seer/` | rare_tiers, models | SEER two-tier rarity classification (RARECARE) |
| `unifier/` | disease_identity, alias_resolver, cross_mapper | Cross-ontology unification with transitive closure |

### Key Algorithms

- **Wu-Palmer Similarity** (`ncit/hierarchy.py`): Semantic similarity using LCA depth in NCIt hierarchy
- **Transitive Closure Mapping** (`unifier/cross_mapper.py`): Map A→NCIt→B with 0.85 confidence decay per hop
- **Disease Identity Resolution** (`unifier/disease_identity.py`): 4 strategies — direct code, auto-detect system, name search, ICD-O-3 decoding

### Instructions

1. OncoTree is loaded from API `http://oncotree.mskcc.org/api/tumorTypes` with file-based caching (TTL configurable)
2. NCIt is loaded via EVS REST API with BFS from neoplasm root C3262
3. Cross-mapping confidence decays 15% per transitive hop
4. All ontology data is cached to disk for offline operation

---

## 6. Data Adapters

**Purpose:** Ingest data from 20+ external sources with unified interface, rate limiting, caching, retry, and circuit breaker.

### Base Infrastructure

| File | Class | Purpose |
|------|-------|---------|
| `base.py` | `BaseAdapter` | Abstract base with httpx client, rate limiting, caching, retry integration |
| `rate_limiter.py` | `TokenBucketRateLimiter` | Per-source token bucket with async acquire |
| `cache_manager.py` | `CacheManager` | L1 memory (LRU) + L2 disk (TTL) caching |
| `retry.py` | `RetryPolicy`, `CircuitBreaker` | Exponential backoff + jitter + circuit breaker (CLOSED→OPEN→HALF_OPEN) |

### Adapter Categories

#### Genomic Adapters (3 sub-packages, ~20 files)

| Source | Package | Key Classes |
|--------|---------|------------|
| GDC/TCGA | `genomic/gdc/` | `GDCClient`, `TCGAAdapter`, `TARGETAdapter`, `GDCQueryBuilder` |
| AACR GENIE | `genomic/genie/` | `GENIEClient`, `GENIEAdapter` |
| cBioPortal | `genomic/cbioportal/` | `CBioPortalClient`, `CBioPortalAdapter`, `CBioQueryBuilder` |

**TCGA Rare Cohorts:** ACC, CHOL, DLBC, KICH, MESO, PCPG, THYM, UCS, UVM
**Common Donor Cohorts:** BRCA, LUAD, COAD, PRAD, STAD, BLCA, HNSC, KIRC, LIHC, THCA, UCEC, OV, SKCM

#### Pediatric Adapters (4 sub-packages, ~20 files)

| Source | Key Classes |
|--------|------------|
| St. Jude PeCan | `StJudeAdapter` — neuroblastoma, medulloblastoma, ependymoma |
| OpenPBTA | `OpenPBTAAdapter` — S3-based MAF/TSV loading |
| OpenPedCan | `OpenPedCanAdapter` — multi-cohort (CBTTC, PNOC, GMKF) |
| PCDC | `PCDCAdapter`, `PCDCHarmonizer` — cross-consortia harmonization |

#### Evidence Adapters (4 sub-packages, ~20 files)

| Source | Key Classes |
|--------|------------|
| CIViC | `CIViCAdapter` — GraphQL, evidence levels A-E, types (Predictive/Diagnostic/Prognostic/Predisposing/Oncogenic/Functional) |
| ClinGen | `ClinGenAdapter` — gene-disease validity, dosage sensitivity, somatic actionability |
| MetaKB | `MetaKBAdapter`, `MetaKBAggregator` — cross-source deduplication, conflict resolution |
| ClinVar | `ClinVarAdapter`, `ClinVarParser` — E-utilities, pathogenicity classification |

#### Literature Adapters (3 sub-packages, ~15 files)

| Source | Key Classes |
|--------|------------|
| PubMed | `EUtilsClient`, `PubMedAdapter`, `PubMedQueryBuilder`, `PubMedParser` |
| Europe PMC | `EuropePMCAdapter`, `AnnotationAggregator` — SciLite text-mined entities |
| LitVar | `LitVarAdapter` — variant-centric literature |

#### Preclinical Adapters (3 sub-packages, ~15 files)

| Source | Key Classes |
|--------|------------|
| DepMap | `DepMapAdapter`, `DependencyScorer` — CRISPR/RNAi dependencies, selective targets |
| CCLE | `CCLEAdapter`, `CellLineMapper` — cell line → disease mapping via Cellosaurus |
| PDC | `PDCAdapter`, `ProteomicLinker` — proteomic data → genomic linkage |

#### Clinical Trials Adapter (~5 files)

| Source | Key Classes |
|--------|------------|
| ClinicalTrials.gov v2 | `ClinicalTrialsAdapter`, `CTQueryBuilder` — rare cancer trial search |

### Instructions for All Adapters

1. Every adapter extends `BaseAdapter` which provides httpx client lifecycle
2. Rate limits are per-source (e.g., NCBI: 3 req/s without API key, 10 req/s with)
3. All HTTP responses are cached in L1 memory (1000 items) + L2 disk (configurable TTL)
4. Circuit breaker opens after 5 consecutive failures, half-opens after 60 seconds
5. All adapters produce RareOncoGraph types (via transformer classes)

---

## 7. Graph Builder

**Purpose:** Construct and manage the heterogeneous knowledge graph across Neo4j, NetworkX, and PyG backends.

### Core (9 files)

| File | Purpose |
|------|---------|
| `schema.py` | Complete graph schema: 22 node types, 40+ edge types, property definitions, validation rules |
| `node_types.py` | Node registry with deterministic ID hashing, merge rules, required/optional fields |
| `edge_types.py` | Edge registry with allowed source→target pairs, weight computation, evidence requirements |
| `builder.py` | Main `GraphBuilder`: add_node, add_edge, merge_nodes, batch operations, deduplication |
| `merger.py` | Fuzzy matching, priority-based property merging, audit trail |
| `validator.py` | Schema conformance, orphan detection, cycle detection, property type checking |
| `indexer.py` | Create indexes for fast property lookup, full-text search, composite indexes |
| `statistics.py` | Degree distribution, clustering coefficient, betweenness centrality, component analysis |

### Neo4j Backend (6 files)

| File | Purpose |
|------|---------|
| `driver.py` | Connection pool, session management, async queries, health check |
| `queries.py` | Cypher templates for CRUD, pattern matching, path finding, neighborhood retrieval |
| `bulk_loader.py` | Batch UNWIND, CSV import, transaction batching, progress tracking |
| `constraints.py` | Uniqueness/existence constraints per node type |
| `indexes.py` | B-tree, full-text, composite index management |

### NetworkX Backend (5 files)

| File | Purpose |
|------|---------|
| `builder.py` | Heterogeneous `MultiDiGraph` construction |
| `algorithms.py` | Shortest paths, Louvain community detection, centrality, influence propagation |
| `metrics.py` | Type-aware degree, clustering, diameter, modularity |
| `export.py` | GraphML, GEXF, JSON, CSV export |

### PyG Backend (6 files)

| File | Purpose |
|------|---------|
| `converter.py` | NetworkX/Neo4j → PyG `HeteroData` with type mappings |
| `hetero_data.py` | Custom `HeteroData` wrapper with subgraph sampling, metadata |
| `feature_encoder.py` | Categorical, numerical, text (sentence-transformers), multi-hot encoding |
| `sampler.py` | Neighbor sampling, random walk, stratified by type, importance by evidence tier |
| `transforms.py` | Self-loops, normalization, dropout, metapath subgraph, negative edge sampling |

### Connectors (7 files)

| Connector | Links |
|-----------|-------|
| `disease_connector.py` | Ontology hierarchy, disease similarity (Wu-Palmer), disease-gene, disease-pathway |
| `genomic_connector.py` | Gene-variant, variant-disease, gene-pathway, CNV-gene, fusion pairs |
| `evidence_connector.py` | Evidence-variant, evidence-drug, evidence-disease, evidence-publication |
| `literature_connector.py` | Publication-gene, publication-disease, publication-variant, co-citation |
| `preclinical_connector.py` | Cell line-disease, dependency-gene, drug response |
| `trial_connector.py` | Trial-disease, trial-drug, trial-biomarker |

### Instructions

1. Node IDs are deterministic SHA-256 hashes of (type, primary_key) tuples
2. Duplicate nodes are auto-merged using property priority rules
3. Every edge requires at least one evidence source annotation
4. Graph construction is idempotent — re-running ingestion produces the same graph

---

## 8. Case Mapper

**Purpose:** Transform a raw patient case into a structured representation projected onto the knowledge graph.

### Pipeline

```
Raw Case Input
    ↓
DiagnosisResolver  →  DiseaseIdentity (unified ontology codes)
    ↓
BiomarkerExtractor →  Actionable biomarkers (MSI, TMB, HRD, fusions, hotspots)
    ↓
ExpressionMapper   →  Expression programs (NMF/SVD), pathway scores (GSEA/ssGSEA)
    ↓
ClinicalFeatureExtractor → Normalized clinical features (AJCC stage, Charlson)
    ↓
CaseModel          →  Complete structured case
    ↓
FeatureVectorizer  →  Fixed-length ML feature vector
    ↓
GraphProjector     →  Case node + edges in knowledge graph
    ↓
CohortFinder       →  Ranked analog cohorts (multi-axis matching)
```

### Key Modules

| Module | Algorithm |
|--------|-----------|
| `diagnosis_resolver.py` | Levenshtein fuzzy matching + ICD-O-3 decoding + abbreviation expansion |
| `biomarker_extractor.py` | MSI detection, TMB from MAF (mutations/Mb), HRD score, BRAF V600E/KRAS G12C hotspots |
| `expression_mapper.py` | NMF/SVD for program discovery, ComBat-like batch correction, PAM50-like subtyping |
| `similarity_scorer.py` | Multi-view: genomic Jaccard + expression cosine + clinical Gower + evidence overlap |
| `cohort_finder.py` | Multi-axis fallback: molecular → pathway → histological → composite |

---

## 9. Transfer Reasoning

**Purpose:** The core ML engine — transfer knowledge from data-rich common cancers to data-poor rare cancers via graph neural networks and few-shot learning.

### Architecture

```
HeteroGNN Encoder (pretrained on full graph)
    ↓
Prototype Network (few-shot classification)
    ↓
FewShot Adapter (FiLM, task-specific BN)
    ↓
Uncertainty Estimator (MC Dropout + Deep Ensembles)
    ↓
Abstention Module (selective prediction with coverage guarantees)
    ↓
Cross-Attention (rare ↔ donor relevance scoring)
```

### Sub-packages

#### Similarity (`transfer/similarity/`, 4 files)

| Module | Algorithm |
|--------|-----------|
| `molecular.py` | Jaccard on mutation sets, cosine on expression, driver-weighted overlap |
| `clinical.py` | Gower distance on mixed features, ontology-distance histology |
| `pathway.py` | Shared driver pathway detection, signaling cascade overlap |
| `composite.py` | Learnable attention-weighted multi-view combination |

#### GNN Models (`transfer/models/`, 8 files)

| Module | Architecture |
|--------|-------------|
| `graph_encoder.py` | Configurable GCN/GAT/GraphSAGE with skip connections, LayerNorm |
| `hetero_gnn.py` | PyG `HeteroConv` with type-specific message passing, cross-type attention |
| `prototype_network.py` | Few-shot prototypical networks with episodic training |
| `few_shot_adapter.py` | FiLM (Feature-wise Linear Modulation), low-rank adaptation |
| `uncertainty.py` | MC Dropout + Deep Ensembles + Evidential Deep Learning |
| `abstention.py` | Learned abstention with selective prediction, coverage guarantees |
| `attention.py` | Multi-head cross-attention between rare and donor embeddings |

#### Pre-training (`transfer/pretraining/`, 5 files)

| Module | Objective |
|--------|-----------|
| `masked_node.py` | Mask random gene/variant node features, reconstruct from context |
| `edge_reconstruction.py` | Predict masked edges, type-aware negative sampling |
| `contrastive.py` | GraphCL augmentations (node dropout, edge perturbation), InfoNCE loss |
| `pretrainer.py` | Multi-task orchestration with weighted loss combination |

#### Training (`transfer/training/`, 4 files)

| Module | Purpose |
|--------|---------|
| `trainer.py` | Mixed precision, gradient accumulation, early stopping, warmup |
| `evaluator.py` | AUROC, AUPRC, calibration error, Brier score, coverage@risk |
| `data_loader.py` | Heterogeneous batch loading, episodic sampling, balanced rare/common |
| `scheduler.py` | Warmup + cosine decay, cyclical LR, per-group scheduling |

#### Inference (`transfer/inference/`, 3 files)

| Module | Purpose |
|--------|---------|
| `predictor.py` | Single/batch prediction with ensemble uncertainty |
| `explainer.py` | GNNExplainer, integrated gradients, attention viz, counterfactuals |
| `ranker.py` | Rank hypotheses by clinical utility (evidence + confidence + actionability) |

### Instructions

1. **Pretraining** runs on the full knowledge graph (all cancers) to learn general biomedical representations
2. **Fine-tuning** adapts to the transfer task using common cancer labeled data
3. **Few-shot** adaptation uses K=5-20 support examples from the rare cancer
4. **Uncertainty** must always be reported — no prediction without confidence interval
5. **Abstention** threshold is calibrated to achieve 95% selective accuracy

---

## 10. Evidence Engine

**Purpose:** Ground every transfer hypothesis in multi-source evidence with structured tiering.

### Grounding Pipeline

```
TransferHypothesis
    ↓
VariantGrounding   →  Match by HGVS, gene+protein_change, genomic coordinates
PathwayGrounding   →  Infer drug sensitivity from pathway activation
DiseaseGrounding   →  Ontology hierarchy matching (parent→child inheritance)
LiteratureGrounding →  NLP claim extraction from abstracts
    ↓
CompositeGrounder  →  Combine all sources, resolve conflicts
    ↓
TierCalculator     →  AMP/ASCO/CAP 4-tier classification
ConfidenceScorer   →  Bayesian multi-source updating
RelevanceScorer    →  Case-specific relevance (exact vs related match)
ActionabilityScorer →  FDA status, NCCN guidelines, trial availability
    ↓
EvidenceSynthesizer →  Grouped by therapeutic implication
NarrativeGenerator  →  Human-readable clinical narratives
ConflictResolver    →  Authority-weighted voting for contradictions
```

### AMP/ASCO/CAP Evidence Tiers

| Tier | Definition | Criteria |
|------|-----------|----------|
| **IA** | FDA-approved companion diagnostic | Approved drug for specific biomarker in this tumor type |
| **IB** | Well-powered studies, guidelines | NCCN guideline, Level A evidence in same disease |
| **IIC** | FDA-approved for different tumor | Same biomarker, different cancer type (e.g., MSI-H agnostic) |
| **IID** | Preclinical + case reports | Cell line data, case reports, small series |
| **III** | VUS with some evidence | Computational predictions, functional studies |
| **IV** | Benign/likely benign | No therapeutic implication |

---

## 11. Disease Packs

**Purpose:** Curated, disease-specific knowledge packages for each rare cancer type.

### Built-in Packs

| Pack | Key Drivers | Standard of Care | Known Analogs |
|------|------------|-----------------|---------------|
| **ACC** | TP53, CTNNB1, IGF2, ZNRF3 | Mitotane + EDP | Hepatocellular, endometrial |
| **CHOL** | FGFR2 fusions, IDH1/2, KRAS | Gemcitabine/cisplatin, pemigatinib | Hepatocellular, pancreatic |
| **MESO** | BAP1, NF2, CDKN2A | Nivolumab+ipilimumab, pemetrexed/platinum | Ovarian serous, lung SCC |
| **PCPG** | SDHx, RET, VHL, NF1, MAX | Temozolomide/capecitabine, MIBG | Renal clear cell, thyroid medullary |
| **THYM** | GTF2I, TP53, HRAS | Cisplatin/doxorubicin/cyclophosphamide | Lung SCC (thymic carcinoma) |
| **UVM** | GNAQ, GNA11, BAP1, SF3B1 | Tebentafusp (HLA-A*02:01) | Distinct from cutaneous melanoma |
| **UCS** | TP53, PTEN, PIK3CA, FBXW7 | Carboplatin/paclitaxel | High-grade serous ovarian, endometrial |

### Disease Pack Schema

Each pack provides:
- `get_known_drivers()` → list of driver genes with frequencies
- `get_therapeutic_targets()` → druggable targets with evidence
- `get_standard_of_care()` → current treatment guidelines
- `get_molecular_subtypes()` → known subtypes with features
- `get_reference_expression_profile()` → centroid expression for subtyping
- `get_known_analogs()` → curated analog cancers with rationale

---

## 12. Causal Inference

**Purpose:** Formalize analogical reasoning as causal transportability. THE novel scientific contribution.

### Key Innovation: Causal Transportability for Cancer Analogs

Traditional analog reasoning is informal: "CHOL has FGFR2 fusions like bladder cancer, so maybe FGFR inhibitors work." Our causal framework formalizes this:

1. **Build causal model** for common cancer (e.g., FGFR2 fusion → pathway activation → drug sensitivity)
2. **Construct selection diagram** showing which variables differ between common and rare cancer
3. **Check transportability** conditions using do-calculus
4. **Compute transport formula** that adjusts for differences
5. **Quantify uncertainty** in transported effects

### Modules

| Module | Algorithm |
|--------|-----------|
| `structural_model.py` | DAG-based SCM with do-calculus, backdoor/frontdoor adjustment |
| `discovery.py` | PC algorithm + GES + hybrid structure learning from mixed data |
| `effect_estimator.py` | IPW, doubly-robust (AIPW), 2SLS instrumental variables |
| `counterfactual.py` | Abduction-action-prediction, "what if mutation X" / "what if drug Y" |
| `mediation.py` | Natural direct/indirect effects, pathway decomposition |
| `transportability.py` | Selection diagrams, S-admissibility, multi-source transport formulas |
| `mendelian_randomization.py` | IVW, MR-Egger, weighted median, MR-PRESSO |
| `graph_integration.py` | Causal DAGs ↔ Neo4j, causal edge annotation |
| `intervention_planner.py` | Rank interventions by expected causal effect, minimax-regret under uncertainty |

---

## 13. Digital Twin Simulator

**Purpose:** Create computational models of individual rare cancer patients for treatment simulation and optimization.

### Mathematical Models

| Model | Equations | Purpose |
|-------|-----------|---------|
| **Tumor Growth** | Gompertz/logistic ODE | Simulate tumor volume over time |
| **Clonal Dynamics** | Lotka-Volterra competition | Multi-clone competition under treatment |
| **Immune Response** | Kuznetsov-Taylor extended | CTL killing, exhaustion, checkpoint blockade |
| **Pharmacokinetics** | 1/2/3-compartment ODE | Drug concentration profiles |
| **Clonal Evolution** | Wright-Fisher + Poisson mutation | Resistance evolution, fitness landscapes |

### Modules

| Module | Purpose |
|--------|---------|
| `patient_twin.py` | Composite digital twin from case data |
| `tumor_model.py` | ODE-based tumor dynamics with `solve_ivp` |
| `immune_model.py` | Immune interaction dynamics |
| `pharmacokinetics.py` | Drug PK/PD modeling |
| `clonal_evolution.py` | Resistance evolution simulation |
| `treatment_simulator.py` | Protocol simulation + adaptive therapy |
| `response_predictor.py` | Hybrid ODE+ML response prediction (RECIST) |
| `sensitivity_analysis.py` | Sobol indices, Morris screening |
| `calibration.py` | MCMC + ABC parameter estimation |
| `scenario_engine.py` | Monte Carlo ensemble, virtual RCT |

---

## 14. Multi-Omics Integrator

**Purpose:** Integrate genomics, transcriptomics, proteomics, epigenomics, and metabolomics for comprehensive rare cancer characterization.

### Integration Methods

| Method | File | Algorithm |
|--------|------|-----------|
| Multi-view factorization | `integrator.py` | NMF joint factorization |
| Group factor analysis | `mofa.py` | Bayesian MOFA with ARD priors |
| Network fusion | `snf.py` | Similarity Network Fusion (iterative diffusion) |
| Cis/trans effects | `cis_trans.py` | Mutation→expression regulatory network |
| Pathway activity | `pathway_activity.py` | PARADIGM-like, GSVA, ssGSEA |
| Methylation | `methylation.py` | DMR detection, CIMP classification |
| Metabolomics | `metabolomics.py` | MSEA, flux estimation |
| Epigenomics | `epigenomics.py` | ChromHMM-like states, super-enhancer detection |
| Graph projection | `graph_projection.py` | Multi-omics features → knowledge graph |

---

## 15. Drug Synergy Predictor

**Purpose:** Predict synergistic drug combinations for rare cancers using graph-based transfer from cell line data.

### Modules

| Module | Purpose |
|--------|---------|
| `predictor.py` | GNN-based synergy prediction from drug-target-pathway graph |
| `scoring.py` | Bliss, Loewe, HSA, ZIP synergy score computation |
| `mechanism.py` | Explain synergy: synthetic lethality, parallel pathways, feedback breaking |
| `transfer_synergy.py` | Transfer cell line synergy → patient with domain adaptation |
| `dose_optimizer.py` | Multi-objective dose optimization, Pareto front, PK-based scheduling |

---

## 16. Immune Repertoire Analyzer

**Purpose:** Characterize immune landscape and predict immunotherapy response for rare cancers.

### Modules

| Module | Purpose |
|--------|---------|
| `tcr_analyzer.py` | TCR repertoire: clonality, diversity, V/J usage, clone tracking |
| `neoantigen_predictor.py` | MHC-I binding, immunogenicity scoring, neoantigen quality |
| `tme_deconvolution.py` | CIBERSORT-like bulk RNA-seq deconvolution (14 cell types) |
| `immunogenomics.py` | HLA typing, immune escape, immunophenoscore |
| `rare_cancer_immunity.py` | Specialized profiling for low-TMB rare cancers |

---

## 17. Variant Effect Predictor

**Purpose:** Predict functional impact of variants using protein structure, evolution, and aggregation across rare cohorts.

### Modules

| Module | Purpose |
|--------|---------|
| `structure_predictor.py` | AlphaFold structure-based prediction, pLDDT/RSA features |
| `evolutionary.py` | MSA conservation, SIFT-like scoring, DCA co-evolution |
| `functional_impact.py` | Ensemble: structural + evolutionary + domain + PTM + stability + splice |
| `vus_reclassifier.py` | Bayesian VUS scoring with posterior pathogenicity probability |
| `drug_sensitivity.py` | Variant → drug resistance/sensitivity, binding site impact |
| `rare_variant_aggregator.py` | SKAT/SKAT-O burden tests, cross-cancer variant sharing |

---

## 18. Single-Cell Analysis

**Purpose:** Integrate single-cell RNA-seq data for tumor heterogeneity and microenvironment characterization.

### Modules

| Module | Purpose |
|--------|---------|
| `data_loader.py` | Load AnnData/10X/CSV, quality control, normalization |
| `preprocessor.py` | Filtering, HVG selection, PCA, batch correction |
| `cell_type_annotator.py` | Marker-based and reference-based cell type annotation |
| `gene_programs.py` | NMF gene program discovery, activity scoring |
| `cnv_inference.py` | InferCNV-like copy number inference from scRNA-seq |
| `tme_profiler.py` | Tumor microenvironment composition from single cells |
| `trajectory.py` | Pseudotime trajectory analysis, RNA velocity |
| `graph_bridge.py` | Single-cell features → knowledge graph integration |

---

## 19. Spatial Transcriptomics

**Purpose:** Analyze spatial gene expression patterns within tumor tissue architecture.

### Modules

| Module | Purpose |
|--------|---------|
| `data_loader.py` | Load Visium/MERFISH/seqFISH data |
| `spot_analyzer.py` | Spot-level expression analysis, spatial statistics |
| `region_detector.py` | Spatial domain detection, tumor boundary identification |
| `deconvolution.py` | Cell type deconvolution per spatial spot |
| `ligand_receptor.py` | Spatial ligand-receptor interaction analysis |
| `spatial_graph.py` | Spatial proximity graph construction |
| `integration.py` | Link spatial patterns to knowledge graph features |

---

## 20. Temporal Evolution

**Purpose:** Track tumor molecular evolution across treatment timepoints.

### Modules

| Module | Purpose |
|--------|---------|
| `evolution_tracker.py` | Serial biopsy analysis, resistance monitoring |
| `phylogeny.py` | Clone tree reconstruction from VAFs, linear vs branching |
| `ctdna_monitor.py` | Liquid biopsy: tumor fraction, MRD detection, relapse prediction |
| `treatment_response.py` | RECIST curves, waterfall/swimmer/spider plots |
| `graph_temporal.py` | Versioned graph snapshots, temporal edge properties |

---

## 21. Real-World Evidence

**Purpose:** Extract and analyze real-world clinical outcomes from EHR and registry data.

### Modules

| Module | Purpose |
|--------|---------|
| `ehr_parser.py` | FHIR parsing, NLP for clinical notes, treatment timeline extraction |
| `outcome_extractor.py` | PFS/OS computation, line-of-therapy identification, RECIST from imaging |
| `comparator.py` | Propensity matching, Kaplan-Meier, Cox regression, forest plots |
| `registry_connector.py` | SEER/NCDB queries, incidence/survival statistics |
| `synthetic_control.py` | Synthetic control arms: IPTW, dynamic power priors, E-values |

---

## 22. Federated Learning

**Purpose:** Enable privacy-preserving multi-institutional learning for rare cancers where each site has only 5-20 cases.

### Modules

| Module | Purpose |
|--------|---------|
| `server.py` | Federation server: round orchestration, FedAvg/FedProx/FedBN |
| `client.py` | Institutional client: local training, DP noise injection |
| `aggregator.py` | FedAvg, FedProx, SCAFFOLD, robust trimmed-mean/median |
| `privacy.py` | Gaussian mechanism, RDP accounting, budget tracking |
| `secure_aggregation.py` | Shamir secret sharing, pairwise masking |
| `communication.py` | Top-k sparsification, quantization, sketching |
| `rare_cancer_fl.py` | Few-shot FL, MAML-style adaptation, Shapley contribution scores |
| `audit.py` | HIPAA/GDPR compliance, immutable event log, model hash chain |
| `heterogeneity.py` | Non-IID detection, client clustering, gradient diversity |

---

## 23. LLM Reasoning

**Purpose:** Augment graph-based reasoning with large language model capabilities for evidence synthesis and clinical narrative generation.

### Modules

| Module | Purpose |
|--------|---------|
| `engine.py` | LLM orchestration engine with provider abstraction (OpenAI, Anthropic, local) |
| `prompt_builder.py` | Domain-specific prompt templates for oncology reasoning |
| `context_retriever.py` | RAG: retrieve relevant graph context for LLM prompts |
| `response_parser.py` | Parse and validate LLM outputs into structured types |
| `guardrails.py` | Clinical safety guardrails, hallucination detection, fact verification |
| `embeddings.py` | Text embedding for semantic search across graph entities |
| `summarizer.py` | Evidence synthesis summarization |
| `chat_interface.py` | Interactive clinical discussion interface |

---

## 24. Knowledge Distillation

**Purpose:** Compress large GNN ensembles into deployable models without sacrificing rare-cancer-specific performance.

### Modules

| Module | Purpose |
|--------|---------|
| `distiller.py` | Teacher-student soft labels, intermediate matching, attention transfer |
| `pruning.py` | Magnitude/structured pruning, lottery ticket hypothesis |
| `quantization.py` | INT8, QAT, mixed-precision, dynamic quantization |
| `explainable_surrogate.py` | Interpretable surrogates (decision trees, rules) mimicking GNN |

---

## 25. Benchmarks

**Purpose:** Rigorous evaluation of transfer learning quality.

### Benchmark Tasks

| Benchmark | Metric | Ground Truth |
|-----------|--------|-------------|
| **Analog Retrieval** | Recall@K, NDCG, MAP, MRR | 18 expert-curated analog pairs |
| **Drug Repurposing** | Precision, Recall, Hit Rate@K | 12 FDA cross-indication approvals |
| **Evidence Grounding** | Tier accuracy, citation precision | CIViC gold-standard assertions |
| **Leave-One-Out** | Driver/pathway/drug recovery | Known rare cancer characterizations |
| **Few-Shot** | N-way K-shot accuracy vs K | Held-out cancer types |

### Reporting

- Markdown/HTML/LaTeX reports with bootstrap confidence intervals
- Paired permutation tests for statistical significance
- Visualization: ROC curves, radar charts, heatmaps, learning curves

---

## 26. API Layer

**Purpose:** RESTful + WebSocket API for all system capabilities.

### Route Groups

| Prefix | Endpoints | Purpose |
|--------|-----------|---------|
| `/cases` | POST, GET, DELETE, analyze, batch | Case management |
| `/transfer` | POST analyze, GET results/hypotheses/donors/recommendations | Transfer learning |
| `/evidence` | GET by variant/gene/disease, POST search, tiers, conflicts | Evidence queries |
| `/graph` | GET node/neighborhood/path/statistics, POST subgraph | Graph exploration |
| `/ontology` | GET disease/search/map/hierarchy/rare-cancers | Ontology lookup |
| `/literature` | POST search, GET by PMID/gene/variant, annotate | Literature search |
| `/disease-packs` | GET all/single/drivers/therapeutics/analogs, POST build | Disease packs |
| `/benchmarks` | POST run, GET status/results/history/compare | Benchmark execution |
| `/viz` | GET constellation/graph/evidence-landscape/pathway-map | Visualization data |

### Authentication

- HMAC-SHA256 API key authentication
- Key scopes: `read`, `write`, `admin`
- Per-key rate limiting
- Request timing + request ID middleware

### WebSocket

- Real-time analysis progress streaming
- Graph update notifications
- Evidence feed subscriptions

---

## 27. Visualization

**Purpose:** Generate interactive visualizations for clinical and research use.

### Analog Constellation

The signature visualization: maps cancers to 2D/3D space via t-SNE/UMAP on multi-view similarity. The rare cancer is the central "star", analog cancers form a surrounding constellation with:
- **Brightness** = similarity score
- **Color** = analog type (molecular=blue, pathway=green, histological=orange, evidence=purple)
- **Size** = evidence strength
- **Lines** = shared features connecting rare to analog

### Other Visualizations

| Type | Module | Output |
|------|--------|--------|
| Graph | `graph_viz.py` | Force-directed graph for vis.js/cytoscape.js |
| Evidence | `evidence_landscape.py` | Heatmap of tiers by gene/drug |
| Pathway | `pathway_map.py` | KEGG-style pathway overlaid with patient data |
| Colors | `color_schemes.py` | TCGA conventions, colorblind-safe palettes |
| Export | `exporters.py` | SVG, PNG, PDF, interactive HTML |

---

## 28. Pipelines

**Purpose:** Orchestrate end-to-end workflows with checkpointing and retry.

### Ingestion Pipelines

| Pipeline | Steps |
|----------|-------|
| `tcga_pipeline.py` | Fetch TCGA projects → clinical → mutations → CNV → expression → transform → graph |
| `evidence_pipeline.py` | CIViC + ClinVar + MetaKB → parse → normalize → deduplicate → grade → graph |
| `literature_pipeline.py` | PubMed + EuropePMC → fetch → extract entities → link → index |
| `ontology_pipeline.py` | OncoTree → NCIt → Orphanet → cross-map → hierarchy → graph |

### Analysis Pipelines

| Pipeline | Steps |
|----------|-------|
| `case_analysis.py` | Resolve → extract → map → project → find analogs → transfer → ground → synthesize |
| `cohort_analysis.py` | Load → batch → aggregate → patterns → stratify → report |
| `benchmark_pipeline.py` | Prepare → retrieval → repurposing → evidence → LOO → few-shot → report |

### Training Pipelines

| Pipeline | Steps |
|----------|-------|
| `pretrain_pipeline.py` | Graph data → encode → masked node → edge reconstruction → contrastive → save |
| `finetune_pipeline.py` | Load → task data → fine-tune → evaluate → save best |
| `few_shot_pipeline.py` | Load → episodes → ProtoNet → evaluate → save |

---

## 29. Utilities

### Files

| Module | Purpose |
|--------|---------|
| `async_utils.py` | `run_concurrent`, `gather_with_errors`, `async_retry`, `async_cache` |
| `hashing.py` | Content SHA-256, feature hashing, LSH, cache key generation |
| `io_utils.py` | Async JSON/YAML/TSV I/O, gzip, atomic writes |
| `math_utils.py` | Cosine similarity, Jaccard, Gower, softmax, bootstrap CI |
| `text_utils.py` | Gene name normalization, HGVS formatting, fuzzy entity match |
| `validation.py` | Gene symbol (HGNC), HGVS syntax, ICD-O-3, PMID, NCT ID validation |
| `profiling.py` | `@timed` decorator, memory profiling, query timing |
| `serialization.py` | Pydantic ↔ JSON/YAML/MessagePack, numpy/torch tensor serialization |

---

## 30. Frontend

**Technology:** React 18 + TypeScript + Vite + Zustand + TanStack Query

### Pages

| Page | Purpose |
|------|---------|
| `Dashboard.tsx` | System overview, active cases, recent analyses |
| `CaseAnalysis.tsx` | Case submission form + analysis results |
| `ConstellationView.tsx` | Interactive Analog Constellation visualization |
| `GraphExplorer.tsx` | Knowledge graph navigation with cytoscape.js |
| `EvidenceExplorer.tsx` | Evidence table with tier filtering |
| `LiteratureSearch.tsx` | Literature search and annotation |
| `DiseasePackViewer.tsx` | Browse disease pack knowledge |
| `BenchmarkResults.tsx` | Benchmark execution and results |

### Components

| Category | Components |
|----------|-----------|
| **Charts** | `SurvivalCurve`, `SimilarityRadar`, `EvidenceHeatmap` |
| **Case** | `CaseForm`, `CaseCard`, `MutationInput` |
| **Constellation** | `StarField`, `CancerBody`, `ConstellationControls` |
| **Evidence** | `EvidenceCard`, `EvidenceTable`, `TierBadge` |
| **Graph** | `GraphCanvas`, `GraphFilters`, `NodeDetail` |
| **Common** | `SearchBar`, `DataTable`, `LoadingSpinner`, `ErrorBoundary` |
| **Layout** | `Layout`, `Header`, `Sidebar` |

---

## 31. Configuration

### `config/settings.py` — Pydantic Settings

12 sub-configuration classes loaded from environment variables:

| Settings Class | Key Variables |
|---------------|---------------|
| `Neo4jSettings` | URI, user, password, database, pool_size |
| `RedisSettings` | host, port, db, max_memory (512MB), eviction (allkeys-lru) |
| `APISettings` | host, port, workers, cors_origins, rate_limit |
| `NCBISettings` | api_key, email, tool_name, rate_limit |
| `EuropePMCSettings` | base_url, max_concurrent |
| `CIViCSettings` | graphql_url |
| `GDCSettings` | base_url, max_concurrent |
| `CBioPortalSettings` | base_url |
| `ClinicalTrialsSettings` | base_url |
| `DepMapSettings` | base_url |
| `ModelSettings` | device, hidden_dim, n_layers, dropout, lr, epochs |
| `FeatureFlags` | enable_llm, enable_federated, enable_spatial, enable_digital_twin |

---

## 32. Scripts

| Script | Purpose |
|--------|---------|
| `ingest_tcga.py` | Ingest all TCGA data via GDC |
| `ingest_evidence.py` | Ingest CIViC + ClinVar + MetaKB |
| `ingest_literature.py` | Fetch and index PubMed/EuropePMC papers |
| `build_graph.py` | Construct full knowledge graph |
| `train_model.py` | Pre-train + fine-tune GNN models |
| `analyze_case.py` | CLI case analysis |
| `run_benchmarks.py` | Execute full benchmark suite |
| `seed_database.py` | Seed Neo4j with initial data |
| `export_data.py` | Export graph data to various formats |
| `validate_installation.py` | Verify all dependencies and connections |

---

## 33. Testing

### Test Strategy

| Level | Files | Framework |
|-------|-------|-----------|
| **Unit** | 35 test files | pytest, unittest.mock |
| **Integration** | 3 test files | pytest, mocked HTTP |
| **Fixtures** | `conftest.py` | Shared mocks for Settings, Neo4j, Redis, sample data |

### Key Test Areas

- Constants: enum uniqueness, value coverage
- Types: Pydantic model validation, serialization roundtrip
- Ontologies: OncoTree parsing, NCIt hierarchy, SEER tiers, cross-mapping
- Adapters: rate limiting, circuit breaker states, GDC query building, CIViC parsing
- Graph: schema validation, builder operations, Neo4j mocks, NetworkX export, PyG conversion
- Case Mapper: diagnosis resolution, biomarker extraction, similarity scoring
- Transfer: GNN forward pass shapes, prototype episodes, similarity modules
- Evidence: variant matching, AMP tiering, Bayesian confidence, conflict resolution
- API: route testing with TestClient, auth/key validation, schema validation

---

## 34. Data Sources

| Source | Type | URL | Data |
|--------|------|-----|------|
| **GDC** | REST | api.gdc.cancer.gov | TCGA + TARGET mutations, CNV, expression, clinical |
| **GENIE** | REST | cbioportal.org/api (genie) | Real-world genomic data |
| **cBioPortal** | REST | cbioportal.org/api | Multi-study cancer genomics |
| **OncoTree** | REST | oncotree.mskcc.org | Cancer type hierarchy |
| **NCIt** | REST | evsrest.nci.nih.gov | Cancer ontology |
| **Orphanet** | REST/XML | api.orphadata.com | Rare disease classifications |
| **CIViC** | GraphQL | civicdb.org/api/graphql | Clinical evidence |
| **ClinGen** | REST | reg.clinicalgenome.org | Gene-disease validity |
| **ClinVar** | REST | eutils.ncbi.nlm.nih.gov | Variant pathogenicity |
| **MetaKB** | REST | search.cancervariants.org | Harmonized evidence |
| **PubMed** | REST | eutils.ncbi.nlm.nih.gov | Biomedical literature |
| **Europe PMC** | REST | europepmc.org/restfulapi | Full-text + annotations |
| **LitVar** | REST | ncbi.nlm.nih.gov/research/litvar2-api | Variant-literature links |
| **DepMap** | REST | depmap.org/portal | Gene dependencies, drug sensitivity |
| **CCLE** | REST | depmap.org/portal | Cell line characterization |
| **PDC** | GraphQL | pdc.cancer.gov/graphql | Proteomics |
| **ClinicalTrials.gov** | REST | clinicaltrials.gov/api/v2 | Clinical trials |
| **St. Jude PeCan** | REST | pecan.stjude.cloud | Pediatric cancer genomics |
| **OpenPBTA** | S3 | d3b-openaccess-us-east-1-prd-pbta | Pediatric brain tumors |
| **OpenPedCan** | File | figshare releases | Cross-cohort pediatric data |
| **PCDC** | REST | commons.cri.uchicago.edu | Pediatric cancer data commons |
| **AlphaFold DB** | REST | alphafold.ebi.ac.uk | Protein structures |

---

## 35. Deployment

### Docker Compose Services

| Service | Image | Port | Purpose |
|---------|-------|------|---------|
| `neo4j` | neo4j:5.x (GDS+APOC) | 7474, 7687 | Graph database |
| `redis` | redis:7-alpine | 6379 | Cache (512MB, allkeys-lru) |
| `api` | rareoncograph:latest | 8000 | FastAPI backend |
| `frontend` | nginx:alpine | 3000 | React SPA |
| `worker` | rareoncograph:latest | — | Background pipeline runner |

### Multi-stage Dockerfile

1. **Base stage**: Python 3.11-slim, system deps, pip install
2. **Frontend builder**: Node 20, npm install, vite build
3. **Production**: Copy Python packages + frontend build, non-root user, healthcheck

### Environment Variables

See `.env.example` for all 60+ environment variables organized by subsystem.

---

## 36. Development Workflow

### Setup

```bash
# Clone and enter
cd RAREONCOGRAPH

# Install Python dependencies
pip install -e ".[dev,docs]"

# Start infrastructure
docker-compose up -d neo4j redis

# Run tests
pytest tests/ -v

# Start API
uvicorn rareoncograph.api.app:create_app --factory --reload

# Start frontend
cd frontend && npm install && npm run dev
```

### Data Ingestion Order

1. Ontologies (`scripts/seed_database.py`) — builds taxonomy
2. TCGA data (`scripts/ingest_tcga.py`) — populates genomic data
3. Evidence (`scripts/ingest_evidence.py`) — CIViC + ClinVar
4. Literature (`scripts/ingest_literature.py`) — PubMed papers
5. Graph construction (`scripts/build_graph.py`) — links everything
6. Model training (`scripts/train_model.py`) — pre-train GNN
7. Benchmarks (`scripts/run_benchmarks.py`) — validate performance

---

## 37. Coding Conventions

| Convention | Standard |
|-----------|----------|
| **Type hints** | All function signatures typed |
| **Models** | Pydantic v2 (`model_config = ConfigDict(...)`) |
| **Async** | `async/await` for all I/O (httpx, Neo4j, file I/O) |
| **Logging** | `logging.getLogger(__name__)` per module |
| **Error handling** | Custom exception hierarchy, never bare `except` |
| **HTTP client** | httpx (`AsyncClient`) with connection pooling |
| **Tests** | pytest with fixtures, parametrize, mock |
| **Formatting** | ruff (line-length=100), ruff format |
| **Type checking** | mypy (strict mode) |
| **Naming** | snake_case functions, PascalCase classes, UPPER_CASE constants |

---

## 38. Security & Privacy

| Requirement | Implementation |
|------------|----------------|
| **API Authentication** | HMAC-SHA256 API keys with rotation |
| **Data Privacy** | Differential privacy in federated learning (ε-DP) |
| **Secure Aggregation** | Shamir secret sharing, pairwise masking |
| **Audit Trail** | Immutable event log with SHA-256 chain |
| **HIPAA Compliance** | No PHI in logs, encrypted at rest, access controls |
| **GDPR** | Right to deletion, data minimization, consent tracking |
| **Input Validation** | Pydantic models validate all API inputs |
| **Rate Limiting** | Per-key rate limits to prevent abuse |
| **CORS** | Configurable allowed origins |
| **No hardcoded secrets** | All credentials via environment variables |

---

## 39. Performance & Scalability

| System | Strategy |
|--------|----------|
| **API** | Async FastAPI with uvicorn workers |
| **Graph queries** | Neo4j GDS for heavy graph algorithms |
| **Caching** | L1 memory (LRU) + L2 Redis + L3 disk |
| **Batch operations** | Neo4j UNWIND for bulk imports |
| **GNN training** | Mixed precision (FP16), gradient accumulation |
| **Model serving** | Knowledge distillation → INT8 quantized models |
| **Rate limiting** | Token bucket per external API source |
| **Retry** | Exponential backoff + circuit breaker |
| **Async I/O** | httpx, aiofiles for non-blocking I/O |
| **Compression** | Gzip for large responses, sparsified gradients in FL |

---

## 40. Glossary

| Term | Definition |
|------|-----------|
| **Analog** | A common cancer that shares molecular/pathway/clinical features with a rare cancer |
| **Analog Constellation** | Visual metaphor: multiple partial analogs forming a constellation around a rare cancer |
| **AMP/ASCO/CAP** | Guidelines for evidence tiering in clinical oncology |
| **Causal Transportability** | Conditions under which causal effects can be transferred between populations |
| **Digital Twin** | Computational model of an individual patient's tumor and physiology |
| **Do-calculus** | Rules for computing interventional distributions from observational data |
| **Few-shot Learning** | Learning from K=5-20 examples of a new class |
| **HeteroGNN** | Graph neural network handling multiple node and edge types |
| **Knowledge Graph** | Heterogeneous graph connecting cancer entities (diseases, genes, drugs, etc.) |
| **Prototypical Network** | Few-shot learning via distance to class prototypes |
| **ScRNA-seq** | Single-cell RNA sequencing |
| **Selection Diagram** | Causal diagram annotating differences between source and target populations |
| **TMB** | Tumor Mutational Burden — mutations per megabase |
| **Transfer Learning** | Using knowledge from data-rich domains to improve data-poor domains |
| **VUS** | Variant of Uncertain Significance |

---

*RareOncoGraph — 538 files, 30 packages, 476 Python modules, 32 React components — a complete open-source platform for rare cancer precision oncology through graph-based analogical reasoning.*
