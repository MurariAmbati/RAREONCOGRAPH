# Transfer Learning Methodology

## Problem Formulation

### The Rare Cancer Data Problem

Rare cancers (NCI definition: <15 cases per 100,000/year, or <40,000 annual US cases) collectively represent ~27% of all cancers and ~25% of cancer deaths. Yet each individual rare cancer has limited:

- **Genomic profiling data** — Few sequenced tumors; underpowered mutation-frequency analysis
- **Clinical trial enrollment** — Insufficient patient pools for randomized controlled trials
- **Evidence-based treatment guidelines** — Scant data for biomarker-to-therapy associations
- **Survival outcome data** — Small cohorts with wide confidence intervals

### Transfer Learning Hypothesis

Many rare cancers share molecular mechanisms with better-studied common cancers. If we can identify these shared mechanisms with granular specificity, we can *transfer* treatment evidence from data-rich "donor" cancers to data-poor "recipient" rare cancers, with quantified confidence.

### Formal Problem Statement

Given:
- A heterogeneous knowledge graph $G = (V, E, \tau_v, \tau_e)$ with node type function $\tau_v$ and edge type function $\tau_e$
- A rare cancer $d_r$ with limited direct evidence
- A set of candidate donor cancers $\mathcal{D} = \{d_1, d_2, \ldots, d_n\}$ with richer evidence

Find:
- The optimal analog constellation $\mathcal{A}^* \subset \mathcal{D}$ such that treatment hypotheses transferred from $\mathcal{A}^*$ to $d_r$ maximize clinical utility while maintaining evidence fidelity
- A confidence score $c \in [0, 1]$ for each transferred hypothesis
- An evidence grounding chain linking each hypothesis to its source evidence

---

## GNN Architecture

### Heterogeneous Graph Neural Network

RareOncoGraph uses a heterogeneous graph attention network (HeteroGAT) built on PyTorch Geometric's `HeteroConv` framework.

#### Architecture Overview

```
Node Features ──► Type-specific Linear Projection
                       │
                       ▼
              ┌─────────────────────────────┐
              │    L × HeteroConv Layers    │
              │  ┌────────────────────────┐ │
              │  │  Per-edge-type GAT     │ │
              │  │  Multi-head attention   │ │
              │  │  Residual connections   │ │
              │  │  Layer normalization    │ │
              │  └────────────────────────┘ │
              └─────────────────────────────┘
                       │
                       ▼
              Task-specific Head (MLP)
```

#### Hyperparameters

| Parameter | Default | Range | Description |
|-----------|---------|-------|-------------|
| `hidden_dim` | 256 | 32–2048 | Hidden representation dimension |
| `num_layers` | 4 | 1–12 | Number of message-passing layers |
| `num_heads` | 8 | 1–32 | Attention heads per layer |
| `dropout` | 0.1 | 0.0–0.5 | Dropout rate |
| `learning_rate` | 1e-3 | 1e-6–1.0 | Initial learning rate |

#### Key Design Decisions

1. **Type-specific projections**: Each node type has its own input projection to a shared hidden space, accommodating heterogeneous feature dimensions.

2. **Per-edge-type attention**: Each edge type has independent attention parameters, allowing the model to learn type-specific message importance.

3. **Residual connections**: Every GNN layer uses residual connections to preserve low-level features through deep architectures.

4. **Layer normalization**: Applied after each GNN layer for training stability.

---

## Pretraining Objectives

### Phase 1: Self-Supervised Pretraining

Pretraining uses the full knowledge graph (all 22 node types, 40+ edge types) with two complementary objectives:

#### Objective 1: Masked Node Feature Prediction

Random masking of node features followed by reconstruction:

$$\mathcal{L}_{\text{mask}} = \frac{1}{|\mathcal{M}|} \sum_{v \in \mathcal{M}} \| f_\theta(G \setminus \{x_v\}) - x_v \|^2$$

where $\mathcal{M}$ is the set of masked nodes (15% of nodes per batch), $x_v$ is the original feature vector, and $f_\theta$ is the GNN encoder.

#### Objective 2: Contrastive Edge Prediction

Positive pairs are connected nodes; negatives are sampled non-edges:

$$\mathcal{L}_{\text{contrast}} = -\log \frac{\exp(\text{sim}(z_u, z_v) / \tau)}{\sum_{v' \in \mathcal{N}^-} \exp(\text{sim}(z_u, z_{v'}) / \tau)}$$

where $\tau = 0.07$ is the temperature, $z_u, z_v$ are node embeddings, and $\mathcal{N}^-$ is the negative sample set.

#### Combined Pretraining Loss

$$\mathcal{L}_{\text{pretrain}} = \lambda_1 \mathcal{L}_{\text{mask}} + \lambda_2 \mathcal{L}_{\text{contrast}}$$

Default: $\lambda_1 = 1.0$, $\lambda_2 = 0.5$.

### Phase 2: Supervised Fine-Tuning

Fine-tuning adds a classification head on top of the pretrained encoder:

- **Task**: Predict treatment response (sensitive/resistant) and evidence tier for disease–variant–drug triples
- **Loss**: Cross-entropy with label smoothing (0.1) and class-weight balancing for rare categories
- **Data**: Labeled evidence from CIViC, ClinVar, and curated disease packs

$$\mathcal{L}_{\text{finetune}} = \text{CE}(y, \hat{y}) + \lambda_{\text{reg}} \| \theta - \theta_{\text{pretrained}} \|^2$$

The regularization term prevents catastrophic forgetting of pretrained representations.

---

## Few-Shot Adaptation

### The Ultra-Rare Challenge

Some cancers have fewer than 50 sequenced cases (<5 per 100K/year). Standard fine-tuning fails. We use prototypical networks adapted for graph-structured data.

### Prototypical Network on Graphs

For N-way K-shot classification:

1. **Support set**: $K$ labeled examples per class (cancer type)
2. **Prototype computation**: $c_k = \frac{1}{|S_k|} \sum_{(x_i, y_i) \in S_k} f_\theta(x_i)$
3. **Query classification**: $p(y = k | x) = \frac{\exp(-d(f_\theta(x), c_k))}{\sum_{k'} \exp(-d(f_\theta(x), c_{k'}))}$

where $d$ is Euclidean distance in the embedding space.

### Graph-Aware Adaptation

Standard prototypical networks operate on flat features. We augment them with:

1. **Graph context embedding**: Each example's embedding includes its local graph neighbourhood (2-hop subgraph) processed by the pretrained GNN
2. **Lightweight adapter layers**: Small (64-dim) adapter modules are tuned per episode while the pretrained backbone is frozen
3. **Meta-learning**: MAML-style outer loop enables fast adaptation

$$\theta' = \theta - \alpha \nabla_\theta \mathcal{L}_{\text{support}}(\theta)$$
$$\theta \leftarrow \theta - \beta \nabla_\theta \mathcal{L}_{\text{query}}(\theta')$$

---

## Analog Constellation Concept

### What is an Analog Constellation?

An analog constellation is a set of cancers (both common and rare) that share specific molecular features and may benefit from cross-disease evidence transfer. Unlike simple histological grouping, analog constellations are:

- **Multi-dimensional**: Based on combined pathway, lineage, biomarker, cell-state, and evidence-topology similarity
- **Asymmetric**: A common cancer may be a good donor for a rare cancer without the reverse being equally useful
- **Context-specific**: The constellation changes based on the patient's specific biomarker profile

### Multi-View Similarity

The aggregate similarity between two diseases $d_i$ and $d_j$ is:

$$\text{sim}(d_i, d_j) = \sum_{v \in \mathcal{V}} w_v \cdot s_v(d_i, d_j)$$

where $\mathcal{V}$ is the set of similarity views:

| View | Weight $w_v$ | Metric | Description |
|------|---------|--------|-------------|
| Pathway | 0.25 | Cosine(pathway embedding) | Shared oncogenic pathways |
| Lineage | 0.20 | Cosine(cell-of-origin features) | Developmental lineage similarity |
| Biomarker | 0.20 | Jaccard(driver gene sets) | Shared actionable biomarkers |
| Cell-state | 0.15 | Cosine(expression program vectors) | Transcriptomic program overlap |
| Evidence-topology | 0.10 | Graph structural similarity | Similar evidence neighbourhood structure |
| Histology | 0.10 | Cosine(histological features) | Morphological similarity |

### Analog Type Classification

Based on the dominant similarity view and overall score:

| Analog Type | Criteria | Confidence Range |
|-------------|----------|-----------------|
| **Direct** | Same disease, same biomarker context | 0.9–1.0 |
| **Lineage** | Same cell-of-origin, lineage_sim > 0.7 | 0.6–0.9 |
| **Pathway** | Shared oncogenic pathway, pathway_sim > 0.6 | 0.5–0.8 |
| **Site** | Same anatomical site, lower molecular match | 0.3–0.6 |
| **Preclinical** | Only preclinical model evidence | 0.2–0.5 |
| **Weak** | Distant connection, needs expert review | 0.1–0.3 |

---

## Uncertainty Quantification

### Why Uncertainty Matters

In clinical decision support, a confident wrong answer is worse than an honest "I don't know." RareOncoGraph quantifies uncertainty at every level.

### MC Dropout

During inference, we run $T = 20$ forward passes with dropout enabled:

$$\hat{y} = \frac{1}{T} \sum_{t=1}^{T} f_{\tilde{\theta}_t}(x)$$

$$\text{Var}[\hat{y}] = \frac{1}{T} \sum_{t=1}^{T} (f_{\tilde{\theta}_t}(x) - \hat{y})^2$$

where $\tilde{\theta}_t$ represents the model with different dropout masks.

### Epistemic vs. Aleatoric Uncertainty

- **Epistemic uncertainty** (model uncertainty): Estimated by MC dropout variance. High when the model has seen few similar examples — common for ultra-rare cancers.
- **Aleatoric uncertainty** (data uncertainty): Estimated by a learned variance head. High when the data itself is inherently noisy (conflicting evidence).

### Abstention Mechanism

When total uncertainty exceeds a threshold ($\delta = 0.3$ by default), the system abstains rather than making a low-confidence recommendation:

$$\text{abstain}(x) = \begin{cases} 1 & \text{if } \text{Var}[\hat{y}] > \delta \\ 0 & \text{otherwise} \end{cases}$$

Abstained cases are flagged for expert human review with a summary of the uncertainty sources.

---

## Training Pipeline

### End-to-End Flow

```
1. Graph Construction → Full heterogeneous knowledge graph
2. Feature Engineering → Node/edge features from properties + embeddings
3. Train/Val/Test Split → Temporal split (evidence before/after cutoff date)
4. Pretraining (100 epochs) → Self-supervised on full graph
5. Fine-tuning (50 epochs) → Supervised on labeled evidence
6. Few-shot Adaptation → Per-disease prototypical adaptation
7. Evaluation → Benchmark suite metrics
8. Deployment → Inference engine with uncertainty
```

### Data Splits

We use **temporal splits** rather than random splits to avoid data leakage:

- **Training**: Evidence published before 2024-01-01
- **Validation**: Evidence from 2024-01-01 to 2024-12-31
- **Test**: Evidence from 2025-01-01 onward

For leave-one-out evaluation, one rare cancer is held out entirely and predictions are compared against known evidence.
