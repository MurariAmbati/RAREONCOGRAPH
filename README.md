# RareOncoGraph

## Open Graph-Based Rare-Cancer Reasoning Engine for Transfer Learning, Literature Grounding, and Low-Data Precision Oncology

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)
[![Neo4j](https://img.shields.io/badge/Neo4j-5.x-008CC1.svg)](https://neo4j.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/)

---

## Executive Summary

**RareOncoGraph** is an open rare-cancer reasoning engine — not another generic precision-oncology dashboard and not a diagnostic oracle.

Rare cancers occur in fewer than 15 per 100,000 people each year (NCI definition), affecting fewer than 40,000 people per year in the United States. Together, rare cancers account for over a quarter of all cancers, about a quarter of cancer deaths, and **all childhood cancers are considered rare**.

When direct data are sparse, reasoning must become structured. RareOncoGraph builds a **disease-and-evidence graph** that links rare tumors to related common cancers, neighboring rare tumors, molecular pathways, curated variant evidence, literature, trials, and preclinical models — then uses that graph to generate **evidence-grounded hypotheses with explicit uncertainty**.

## Core Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                  RARE TUMOR BOARD WORKSPACE                      │
│              (Analog Constellation Visualization)                │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────┐  ┌──────────────┐  ┌────────────────────┐    │
│  │   Transfer    │  │  Literature   │  │    Evidence        │    │
│  │   Reasoner    │  │  Grounding    │  │    Synthesis       │    │
│  │              │  │  Engine       │  │    Engine          │    │
│  └──────┬───────┘  └──────┬───────┘  └────────┬───────────┘    │
│         │                 │                    │                 │
│  ┌──────┴─────────────────┴────────────────────┴───────────┐    │
│  │              HETEROGENEOUS KNOWLEDGE GRAPH                │    │
│  │  Diseases │ Genes │ Variants │ Pathways │ Papers │ Trials │    │
│  │  Cohorts │ Cell Lines │ Dependencies │ Evidence Stmts    │    │
│  └──────┬─────────────────┬────────────────────┬───────────┘    │
│         │                 │                    │                 │
│  ┌──────┴───────┐  ┌─────┴──────┐  ┌─────────┴──────────┐     │
│  │ Case-to-Graph│  │   Graph    │  │  Disease Pack       │     │
│  │   Mapper     │  │  Builder   │  │  Registry           │     │
│  └──────────────┘  └────────────┘  └────────────────────┘     │
│                                                                  │
├─────────────────────────────────────────────────────────────────┤
│                       DATA ADAPTERS                              │
│  GDC/TCGA │ GENIE │ cBioPortal │ TARGET │ St.Jude │ OpenPBTA  │
│  OpenPedCan │ PCDC │ CIViC │ ClinGen │ MetaKB │ ClinVar      │
│  PubMed │ EuropePMC │ LitVar │ DepMap │ CCLE │ PDC            │
├─────────────────────────────────────────────────────────────────┤
│                    ONTOLOGY FOUNDATION                           │
│         OncoTree │ NCIt │ Orphanet/ORPHAcode │ SEER Tiers      │
└─────────────────────────────────────────────────────────────────┘
```

## Five Core Modules

1. **Rare Disease Graph Builder** — Constructs the core heterogeneous graph from disease ontologies, biomarkers, pathways, evidence statements, papers, cohorts, and preclinical resources.

2. **Case-to-Graph Mapper** — Converts a patient or research case into graph objects: diagnosis code, histology, age group, site, biomarkers, expression programs, pathology tags, and prior treatment context.

3. **Transfer Reasoner** — Identifies which neighboring cancers and evidence regions are legitimate donors for transfer learning, distinguishing direct analogs, lineage analogs, pathway analogs, and weak analogs.

4. **Literature Grounding Engine** — Retrieves, ranks, and summarizes evidence from curated variant resources and the biomedical literature so the system can explain itself.

5. **Rare Tumor Board Workspace** — The visible product layer showing disease neighborhood, evidence paths, similar cohorts, preclinical signals, and open hypotheses for human review.

## Signature Feature: Analog Constellation

A rare case appears at the center of the screen. Around it orbit nearby cancers, pathways, biomarkers, curated evidence nodes, papers, and model systems. Edges are color-coded by relation type:

- **Deep Blue** — Disease-family transfer
- **Violet** — Pathway transfer
- **Green** — Curated evidence
- **Amber** — Literature-only evidence
- **Teal** — Preclinical support
- **Red** — Contradiction or conflict

## Scope

**First release targets rare solid tumors** with pediatric rare CNS and solid-tumor extension built in from the start:

### Adult Rare Cohorts (TCGA anchors)
- Adrenocortical Carcinoma (ACC)
- Cholangiocarcinoma (CHOL)
- Mesothelioma (MESO)
- Pheochromocytoma/Paraganglioma (PCPG)
- Thymoma (THYM)
- Uveal Melanoma (UVM)
- Uterine Carcinosarcoma (UCS)

### Pediatric Rare Tumors
- Pediatric Brain Tumors (OpenPBTA)
- Neuroblastoma (TARGET)
- Wilms Tumor (TARGET)
- Osteosarcoma (TARGET)
- Pediatric AML/ALL (TARGET)
- Rhabdomyosarcoma (PCDC)

## Quick Start

```bash
# Clone
git clone https://github.com/rareoncograph/rareoncograph.git
cd rareoncograph

# Environment
python -m venv .venv
.venv\Scripts\activate  # Windows
pip install -e ".[dev]"

# Configure
cp .env.example .env
# Edit .env with your API keys and Neo4j credentials

# Build ontology graph
python scripts/build_graph.py --stage ontology

# Build full graph
python scripts/build_graph.py --stage all

# Run API
uvicorn rareoncograph.api.app:app --reload

# Run benchmarks
python scripts/run_benchmarks.py --suite full

# Launch frontend
cd frontend && npm install && npm run dev
```

## Project Structure

```
rareoncograph/
├── config/              # Configuration management
├── rareoncograph/       # Main Python package
│   ├── ontologies/      # Disease identity layer (OncoTree, NCIt, Orphanet, SEER)
│   ├── adapters/        # Data source adapters (20+ sources)
│   ├── graph_builder/   # Graph construction (Neo4j, NetworkX, PyG)
│   ├── case_mapper/     # Case-to-graph conversion
│   ├── transfer/        # Transfer reasoner and GNN models
│   ├── evidence/        # Evidence grounding and synthesis
│   ├── disease_packs/   # Extensible disease pack system
│   ├── benchmarks/      # Evaluation framework
│   ├── api/             # FastAPI REST/WebSocket API
│   ├── app/             # Workspace and visualization
│   ├── pipelines/       # Data ingestion and training pipelines
│   └── utils/           # Shared utilities
├── tests/               # Comprehensive test suite
├── scripts/             # CLI tools and automation
├── docs/                # Documentation
└── frontend/            # React/TypeScript frontend
```

## Data Sources

| Category | Sources | Purpose |
|----------|---------|---------|
| **Ontologies** | OncoTree, NCIt, Orphanet, SEER | Disease identity and taxonomy |
| **Adult Genomics** | GDC/TCGA, AACR GENIE, cBioPortal | Adult cancer genomics backbone |
| **Pediatric** | TARGET, St. Jude Cloud, OpenPBTA, OpenPedCan, PCDC | Pediatric cancer backbone |
| **Evidence** | CIViC, ClinGen Somatic, VICC MetaKB, ClinVar | Curated variant interpretation |
| **Literature** | PubMed/PMC, Europe PMC, LitVar 2.0 | Literature grounding |
| **Preclinical** | DepMap, CCLE, PDC | Model systems and dependencies |

## Training Stages

1. **Ontology & Alias Graph** — Build disease identity from OncoTree + NCIt + ORPHAcode + SEER
2. **Adult Graph Pretrain** — Self-supervised learning on GDC/TCGA + GENIE + cBioPortal
3. **Pediatric Graph Pretrain** — Learn pediatric structure from TARGET + St. Jude + OpenPBTA + OpenPedCan
4. **Evidence Alignment** — Align embeddings to CIViC + ClinGen + MetaKB evidence
5. **Literature Reranker** — Train retrieval/reranking on PubMed/PMC/EuropePMC
6. **Few-Shot Adaptation** — Disease adapters + abstention calibration

## Evaluation

- SEER rare-tier holdout stratification
- Leave-one-rare-histology-out transfer
- Few-shot adaptation benchmarks (1/5/10 shot)
- Evidence-grounding benchmarks vs CIViC/ClinGen
- Pediatric external validation on OpenPBTA/OpenPedCan/PCDC

## License

Apache License 2.0

## Citation

```bibtex
@software{rareoncograph2026,
  title={RareOncoGraph: Open Graph-Based Rare-Cancer Reasoning Engine},
  year={2026},
  url={https://github.com/rareoncograph/rareoncograph}
}
```
