# RareOncoGraph Architecture

## System Overview

RareOncoGraph is an open-source, graph-based rare-cancer reasoning engine designed for transfer learning, literature grounding, and low-data precision oncology. It constructs a heterogeneous biomedical knowledge graph linking rare cancers to better-studied analogs through shared molecular pathways, enabling evidence transfer where direct clinical data is scarce.

### Core Thesis

Rare cancers (incidence <15 per 100,000/year per NCI definitions) account for ~27% of all cancers but receive disproportionately less research and have fewer treatment options. RareOncoGraph bridges this gap by:

1. **Building a heterogeneous knowledge graph** spanning 22 node types and 40+ edge types across disease ontologies, genomics, evidence databases, literature, preclinical models, and clinical trials.
2. **Computing multi-view similarity** between cancers to identify "analog constellations" — related cancers that share actionable molecular features.
3. **Training GNN-based transfer models** that propagate treatment evidence from well-studied donors to rare cancers through learned graph structure.
4. **Grounding every recommendation** in tiered evidence (AMP/ASCO/CAP framework) with uncertainty quantification.

---

## High-Level Architecture

```
┌──────────────────────────────────────────────────────────┐
│                    Frontend (React/Vite)                  │
│  Case entry · Graph exploration · Evidence browser        │
└─────────────────────────┬────────────────────────────────┘
                          │  REST + WebSocket
┌─────────────────────────▼────────────────────────────────┐
│                  FastAPI Application Layer                │
│  Routes · Auth · Middleware · Rate limiting · Schemas     │
├──────────────────────────────────────────────────────────┤
│                    Domain Services                        │
│  ┌────────────┐ ┌──────────┐ ┌────────────┐ ┌────────┐  │
│  │ CaseMapper │ │ Transfer │ │  Evidence  │ │Benchm. │  │
│  │  Service   │ │ Reasoner │ │  Synth.    │ │ Suite  │  │
│  └──────┬─────┘ └────┬─────┘ └──────┬─────┘ └────────┘  │
│         │            │              │                     │
│  ┌──────▼────────────▼──────────────▼──────────────────┐ │
│  │             Knowledge Graph Layer                    │ │
│  │  GraphBuilder · Schema · Node/Edge registries       │ │
│  │  Neo4j connector · NetworkX fallback · PyG export   │ │
│  └────────┬───────────────────────────┬────────────────┘ │
│           │                           │                   │
│  ┌────────▼────────┐   ┌─────────────▼───────────────┐  │
│  │ Ontology Layer  │   │      Adapter Layer           │  │
│  │ OncoTree · NCIt │   │ GDC · CIViC · PubMed · ...  │  │
│  │ Orphanet · SEER │   │ Rate limiting · Retry · Cache│  │
│  └─────────────────┘   └─────────────────────────────┘  │
├──────────────────────────────────────────────────────────┤
│                   Infrastructure                          │
│  Neo4j 5.x · Redis 7 · PostgreSQL (optional) · Docker   │
└──────────────────────────────────────────────────────────┘
```

---

## Module Relationships

### `rareoncograph/` — Core Package

| Module | Purpose | Key Classes |
|--------|---------|-------------|
| `constants.py` | All enumerations, thresholds, reference dictionaries | `NodeType`, `EdgeType`, `EvidenceTier`, `AMPTier`, `DataSource` |
| `types.py` | Pydantic models, type aliases, protocol classes | `DiseaseIdentity`, `EvidenceStatement`, `CaseInput` |
| `exceptions.py` | Custom exception hierarchy | `RareOncoGraphError`, `GraphError`, `TransferError` |
| `version.py` | Semantic version string | `__version__` |

### `adapters/` — External Data Source Connectors

Each adapter follows a common `BaseAdapter` protocol with async `fetch_*` methods, built-in rate limiting via `rate_limiter.py`, retry logic via `retry.py`, and response caching via `cache_manager.py`.

| Sub-package | Sources | Output |
|-------------|---------|--------|
| `genomic/` | GDC/TCGA, cBioPortal, GENIE | Mutations, CNVs, fusions, expression |
| `evidence/` | CIViC, ClinVar, ClinGen, MetaKB | Evidence statements, variant interpretations |
| `literature/` | PubMed, Europe PMC, LitVar | Articles, NER annotations |
| `pediatric/` | TARGET, St. Jude, OpenPBTA, PCDC | Pediatric genomic/clinical data |
| `preclinical/` | DepMap/CCLE, PDC | Cell-line dependencies, drug sensitivity |
| `trials/` | ClinicalTrials.gov | Active trial records |

### `graph_builder/` — Knowledge Graph Construction

- **`schema.py`** — Versioned graph schema with `PropertyDefinition`, `NodeSchema`, `EdgeSchema`
- **`node_types.py`** — Node registry: property definitions, ID generation, merge rules
- **`edge_types.py`** — Edge registry: source→target constraints, weight computation
- **`builder.py`** — Orchestrator: runs build phases, manages backends
- **`merger.py`** — Deduplication logic and incremental merge
- **`indexer.py`** — Neo4j index and constraint management
- **`validator.py`** — Schema compliance checking
- **`statistics.py`** — Graph metrics computation
- **`connectors/`** — Backend-specific drivers (Neo4j, NetworkX, PyG)

### `case_mapper/` — Patient Case Mapping

Takes a patient case (mutations, clinical features, diagnosis) and maps it onto the knowledge graph:

1. `diagnosis_resolver.py` — Resolve free-text diagnosis → unified `DiseaseIdentity`
2. `biomarker_extractor.py` — Extract gene/variant/CNV/fusion biomarkers
3. `clinical_feature_extractor.py` — Extract age, stage, site, prior treatments
4. `feature_vectorizer.py` — Convert case features to numeric vectors
5. `expression_mapper.py` — Map expression profiles to gene programs
6. `graph_projector.py` — Project the case onto the knowledge graph
7. `similarity_scorer.py` — Compute multi-view similarity to all graph diseases
8. `cohort_finder.py` — Find matching cohorts for the case

### `transfer/` — Transfer Learning Engine

The core reasoning module:

- **`donor_selector.py`** — Select analog (donor) cancers ranked by multi-view similarity
- **`hypothesis_generator.py`** — Generate treatment transfer hypotheses
- **`confidence_estimator.py`** — Quantify uncertainty via MC-dropout + epistemic estimation
- **`reasoner.py`** — End-to-end orchestrator for case analysis
- **`models/`** — GNN architecture (HeteroSAGE, GAT variants)
- **`pretraining/`** — Self-supervised pretraining (node masking + contrastive)
- **`training/`** — Supervised fine-tuning + few-shot pipelines
- **`inference/`** — Inference engine with batch and real-time modes
- **`similarity/`** — Multi-view similarity computation (pathway, lineage, biomarker, cell-state, evidence-topology)

### `evidence/` — Evidence Processing

- **`retrieval/`** — Fetch evidence from adapters, literature search
- **`scoring/`** — Normalize, tier, and score evidence (AMP/ASCO/CAP)
- **`grounding/`** — Ground transfer hypotheses in retrieved evidence
- **`synthesis/`** — Synthesize multi-source evidence into coherent summaries

### `ontologies/` — Disease Ontology Management

Cross-maps between OncoTree, NCI Thesaurus, Orphanet, and SEER:

- `base.py` — Common `OntologyLoader` protocol
- `oncotree/` — OncoTree hierarchy parser
- `ncit/` — NCIt rare-cancer term extraction
- `orphanet/` — Orphanet disease classification
- `seer/` — SEER rare-cancer tier definitions
- `unifier/` — Cross-ontology alignment and mapping

### `disease_packs/` — Disease-Specific Configurations

Pre-built "packs" for specific rare cancers (ACC, CHOL, MESO, PCPG, THYM, UVM, UCS) containing:
- Known driver genes and recurrent variants
- Established treatment regimens
- Active clinical trials
- Key literature references
- Analog cancer mappings

### `pipelines/` — Data Processing Orchestration

- **`ingestion/`** — TCGA, evidence, literature ingestion pipelines
- **`analysis/`** — Case analysis, cohort analysis pipelines
- **`training/`** — Model training orchestration pipelines

### `benchmarks/` — Evaluation Suite

- `analog_retrieval.py` — Tests analog cancer retrieval quality (recall@k, MRR, NDCG)
- `drug_repurposing.py` — Drug repurposing prediction accuracy
- `evidence_grounding.py` — Evidence tier classification accuracy
- `leave_one_out.py` — Leave-one-out cross-validation of transfer predictions
- `few_shot_eval.py` — Few-shot learning performance on held-out cancers
- `datasets/` — Standard evaluation datasets
- `reporting/` — Result formatting and comparison

---

## Data Flow

### Ingestion Flow

```
External APIs ──► Adapters (rate-limited, cached)
                    │
                    ▼
              Raw data files (data/)
                    │
                    ▼
         Ingestion Pipelines (normalize, validate)
                    │
                    ▼
         GraphBuilder (merge, deduplicate, index)
                    │
                    ▼
           Neo4j Knowledge Graph
```

### Analysis Flow

```
Patient Case (JSON) ──► CaseMapper
                           │
                    ┌──────┴──────┐
                    ▼             ▼
             Diagnosis      Biomarker
             Resolver       Extractor
                    │             │
                    └──────┬──────┘
                           ▼
                    Graph Projector
                           │
                           ▼
                    Similarity Scorer (multi-view)
                           │
                           ▼
                    Donor Selector (top-k analogs)
                           │
                           ▼
                    Hypothesis Generator
                           │
                           ▼
                    Evidence Grounder (AMP tiers)
                           │
                           ▼
                    Confidence Estimator
                           │
                           ▼
               Recommendation Report (JSON)
```

---

## Technology Stack Rationale

| Technology | Role | Rationale |
|-----------|------|-----------|
| **Python 3.10+** | Core language | Ecosystem for bioinformatics, ML, and graph computing |
| **Neo4j 5.x** | Primary graph store | Native graph database with Cypher query language, GDS plugin for in-database graph algorithms |
| **NetworkX** | Local graph operations | In-memory graph for development, testing, and small-scale analysis |
| **PyTorch Geometric** | GNN training | Leading library for heterogeneous GNNs, MessagePassing API |
| **FastAPI** | REST/WebSocket API | Async, auto-docs (OpenAPI), Pydantic validation |
| **Redis 7** | Caching layer | Sub-millisecond reads for adapter response caching and rate limiting |
| **Pydantic v2** | Data validation | Runtime-validated models with JSON serialization |
| **sentence-transformers** | Text embeddings | Biomedical text embedding (PubMedBERT-based) |
| **React + Vite** | Frontend | Fast HMR, TypeScript, Tailwind CSS |
| **Docker Compose** | Deployment | Reproducible multi-service orchestration |

---

## Deployment Topology

### Development (Single Machine)

```
┌─────────────────────────────────┐
│           Docker Compose         │
│  ┌────────┐ ┌───────┐ ┌──────┐ │
│  │ Neo4j  │ │ Redis │ │ API  │ │
│  │ :7687  │ │ :6379 │ │:8000 │ │
│  └────────┘ └───────┘ └──────┘ │
│  ┌──────────────────────────┐   │
│  │    Frontend (:5173)      │   │
│  └──────────────────────────┘   │
└─────────────────────────────────┘
```

### Production

```
┌──────────┐     ┌──────────────────────────┐
│  Browser │────►│  NGINX / Load Balancer    │
└──────────┘     └────────┬─────────────────┘
                          │
              ┌───────────┴───────────┐
              ▼                       ▼
        ┌──────────┐          ┌──────────┐
        │ API Pod  │          │ API Pod  │
        │  (k8s)   │          │  (k8s)   │
        └────┬─────┘          └────┬─────┘
             │                     │
     ┌───────┴─────────────────────┴───────┐
     ▼                                     ▼
┌──────────┐                        ┌──────────┐
│ Neo4j    │                        │  Redis   │
│ Cluster  │                        │ Sentinel │
│ (3-node) │                        │          │
└──────────┘                        └──────────┘
```

---

## Configuration

All settings are managed via `config/settings.py` using Pydantic Settings:

- **Environment variables** with prefix-based namespacing (e.g., `NEO4J_URI`, `API_PORT`)
- **`.env` file** support for local development
- **Feature flags** to enable/disable subsystems (`ENABLE_PRECLINICAL`, `ENABLE_PEDIATRIC`)
- **Validated at startup** — configuration errors are caught before the application starts

---

## Security Considerations

- API key authentication with HMAC signatures
- Rate limiting per API key (configurable per-minute limits)
- Input validation on all API endpoints via Pydantic schemas
- No direct Cypher injection — all graph queries use parameterized statements
- Secrets stored as `SecretStr` (never logged or serialized)
- CORS restricted to configured origins
- Docker containers run as non-root users
