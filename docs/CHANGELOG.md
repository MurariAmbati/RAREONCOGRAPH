# Changelog

All notable changes to RareOncoGraph are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### Planned
- Pediatric cancer transfer learning (TARGET + St. Jude datasets)
- Real-time graph update subscriptions via WebSocket
- Multi-language literature retrieval (non-English PubMed)
- FHIR integration for EHR-based case import
- Interactive graph exploration frontend (React + D3.js)

---

## [0.1.0] — 2026-04-01

### Added

#### Core Framework
- Project scaffolding with Python 3.10+, FastAPI, PyTorch, PyTorch Geometric
- Pydantic v2 settings hierarchy with environment variable configuration
- Docker Compose orchestration (Neo4j 5.x, Redis 7, API, Frontend)
- Structured logging with JSON format support
- Custom exception hierarchy (`RareOncoGraphError`, `AdapterError`, `GraphError`, etc.)

#### Knowledge Graph (`graph_builder/`)
- Heterogeneous graph schema v2.0.0 with 22 node types and 40+ edge types
- `GraphBuilder` for constructing and maintaining the knowledge graph
- `IncrementalMerger` for efficient graph updates without full rebuild
- `GraphValidator` for schema conformance and integrity checking
- `GraphStatistics` for graph-level analytics
- Neo4j connector with async driver, connection pooling, and health checks
- NetworkX connector for in-memory graph operations and algorithm access
- PyG (PyTorch Geometric) connector for GNN training data preparation
- Node merge rules for deduplication across data sources
- Edge weight computation functions per edge type
- Full-text, composite, and unique index management

#### Ontology Integration (`ontologies/`)
- OncoTree cancer type taxonomy integration
- NCI Thesaurus (NCIt) cancer terminology mapping
- Orphanet rare disease classification integration
- SEER incidence data for rare-cancer identification
- Cross-ontology unifier for disease identity resolution

#### Data Adapters (`adapters/`)
- **Genomic**: GDC/TCGA adapter (mutations, CNVs, expression, clinical), cBioPortal adapter
- **Evidence**: CIViC adapter (GraphQL), ClinVar adapter, ClinGen adapter, MetaKB adapter
- **Literature**: PubMed/NCBI E-utilities adapter, Europe PMC adapter
- **Preclinical**: DepMap/CCLE adapter (drug response, gene dependencies, expression)
- **Trials**: ClinicalTrials.gov adapter (trial search, eligibility matching)
- **Pediatric**: TARGET adapter, St. Jude Cloud adapter, OpenPBTA adapter
- Base adapter class with async HTTP, authentication, pagination
- Rate limiter with token bucket algorithm and per-source configuration
- Retry decorator with exponential backoff and jitter
- Cache manager with Redis backend and TTL-based invalidation

#### Case Analysis (`case_mapper/`)
- `CaseModel` for structured patient case representation
- `DiagnosisResolver` for mapping free-text diagnoses to ontology codes
- `BiomarkerExtractor` for parsing mutation/CNV/expression data
- `ClinicalFeatureExtractor` for structured clinical feature extraction
- `ExpressionMapper` for transcriptomic program assignment
- `CohortFinder` for identifying similar patients in TCGA/TARGET cohorts
- `FeatureVectorizer` for converting cases to numerical vectors
- `SimilarityScorer` for multi-view case-to-disease similarity
- `GraphProjector` for embedding cases into the knowledge graph

#### Transfer Learning (`transfer/`)
- `TransferReasoner` — Main reasoning engine for cross-disease evidence transfer
- `DonorSelector` — Multi-view analog cancer selection with configurable weights
- `HypothesisGenerator` — Treatment hypothesis generation from analog evidence
- `ConfidenceEstimator` — MC-dropout uncertainty quantification
- HeteroGAT model architecture (heterogeneous graph attention network)
- Pretraining pipeline with masked feature prediction + contrastive objectives
- Fine-tuning pipeline with supervised evidence classification
- Few-shot pipeline with prototypical networks and MAML-style meta-learning
- Multi-view similarity: pathway, lineage, biomarker, cell-state, evidence-topology, histology
- Analog type classification: direct, lineage, pathway, site, preclinical, weak

#### Evidence System (`evidence/`)
- Evidence retrieval from all integrated sources
- Evidence normalization and harmonization across sources
- AMP/ASCO/CAP tiering (Tier IA through Tier IV)
- RareOncoGraph transfer tiers (curated_direct through insufficient)
- Evidence direction classification (sensitivity, resistance, prognostic, diagnostic, oncogenic)
- Composite evidence scoring with tier, source quality, recency, and concordance weights
- Evidence conflict detection and resolution
- Evidence grounding with traceable chains linking predictions to source data
- Evidence synthesis for generating human-readable summaries

#### Disease Packs (`disease_packs/`)
- Disease pack framework with YAML-based pack definitions
- Built-in packs: ACC, CHOL, MESO, PCPG, THYM, UVM, UCS
- Pack builder for creating new packs from graph data
- Pack loader for seeding the graph from curated packs
- Pack registry with auto-discovery of YAML files
- Pack validation against schema rules

#### Benchmarks (`benchmarks/`)
- Benchmark suite framework with standardized evaluation protocol
- Analog retrieval benchmark (Recall@k, MRR, NDCG)
- Drug repurposing benchmark (AUROC, Precision@k, Spearman ρ)
- Evidence grounding benchmark (tier accuracy, direction accuracy, F1)
- Leave-one-out cross-validation benchmark
- Few-shot classification benchmark (N-way K-shot)
- Reporting module with JSON, CSV, and Markdown output formats
- Baseline comparison (random, TF-IDF, graph heuristic)

#### Pipelines (`pipelines/`)
- Base pipeline class with progress tracking and error handling
- Ingestion pipelines: TCGA, evidence, literature
- Analysis pipelines: case analysis, cohort analysis
- Training pipelines: pretraining, fine-tuning, few-shot

#### API (`api/`)
- FastAPI application with lifespan management
- REST endpoints: cases, graph, evidence, transfer, ontology, literature, disease-packs, benchmarks, visualization
- WebSocket support for streaming case analysis with progress updates
- API key authentication with scoped permissions
- Rate limiting middleware (token bucket, 60 req/min default)
- CORS middleware for frontend integration
- Request validation with Pydantic v2 schemas
- Structured error responses with error codes and suggestions

#### Visualization (`visualization/`)
- Graph visualization data preparation (node positions, colors, grouping)
- Subgraph extraction for focused visualization
- Evidence chain visualization
- Similarity heatmap generation

#### CLI Scripts (`scripts/`)
- `ingest_tcga.py` — TCGA data download and ingestion
- `ingest_evidence.py` — Clinical evidence ingestion from all sources
- `ingest_literature.py` — Literature retrieval and NER extraction
- `build_graph.py` — Graph construction, indexing, and validation
- `run_benchmarks.py` — Benchmark suite execution and reporting
- `train_model.py` — GNN pretraining, fine-tuning, and few-shot
- `analyze_case.py` — Interactive case analysis CLI
- `export_data.py` — Data export (JSON, CSV, GraphML, Neo4j CSV)
- `validate_installation.py` — Installation verification
- `seed_database.py` — Initial database seeding

#### Utilities (`utils/`)
- Async utilities (semaphore wrapper, gather with progress)
- Content hashing for deduplication
- I/O utilities (safe file write, atomic operations)
- Math utilities (cosine similarity, softmax, statistics)
- Profiling decorators for performance measurement
- Serialization helpers (Pydantic, datetime, enum)
- Text utilities (normalization, tokenization, HGVS parsing)
- Validation utilities (gene symbol, OncoTree code, PMID)

#### Documentation (`docs/`)
- Architecture overview
- Data sources catalog
- Graph schema reference
- Transfer learning methodology
- Evidence tiering system
- API guide with endpoint documentation
- Deployment guide
- Contributing guidelines
- Disease pack documentation
- Benchmark documentation
- Clinical validation plan

---

## Roadmap

### v0.2.0 (Planned)

- [ ] Pediatric rare-cancer transfer learning with TARGET data
- [ ] Interactive frontend with graph visualization (React + Cytoscape.js)
- [ ] GENIE consortium data integration
- [ ] Real-time literature monitoring with automated re-scoring
- [ ] Multi-GPU distributed training support
- [ ] Extended disease packs: DLBC, KICH, TGCT
- [ ] Clinical trial matching with eligibility parsing

### v0.3.0 (Planned)

- [ ] FHIR R4 integration for EHR case import
- [ ] Explainable AI module (attention visualization, feature attribution)
- [ ] Multi-institutional federated learning support
- [ ] REST API v2 with GraphQL alternative endpoint
- [ ] Automated evidence re-scoring on database updates
- [ ] Germline variant integration for hereditary cancer assessment

### v1.0.0 (Planned)

- [ ] Complete V2 clinical validation (expert panel review)
- [ ] V3 retrospective cohort validation (institutional partnership)
- [ ] Production-hardened deployment with monitoring and alerting
- [ ] Comprehensive security audit
- [ ] FDA Software as a Medical Device (SaMD) pre-submission preparation
- [ ] Published validation manuscript
