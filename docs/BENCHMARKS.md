# Benchmarks

## Overview

The RareOncoGraph benchmark suite evaluates system performance on five standardized tasks, each targeting a different aspect of the transfer-learning pipeline. Benchmarks are deterministic (seeded randomness), reproducible, and tracked over time to detect regressions.

---

## Benchmark Tasks

### 1. Analog Retrieval (`retrieval`)

**Goal**: Evaluate the system's ability to retrieve correct analog (donor) cancers for a given rare cancer.

**Setup**:
- For each of the 10 TCGA rare cancers, the correct analogs are defined by expert-curated ground-truth mappings
- The system ranks all candidate diseases by multi-view similarity

**Metrics**:

| Metric | Description | Target |
|--------|-------------|--------|
| Recall@1 | Fraction of queries where the top-1 result is correct | ≥ 0.60 |
| Recall@3 | Fraction where a correct analog is in top 3 | ≥ 0.80 |
| Recall@5 | Fraction where a correct analog is in top 5 | ≥ 0.90 |
| Recall@10 | Fraction where a correct analog is in top 10 | ≥ 0.95 |
| MRR | Mean Reciprocal Rank across all queries | ≥ 0.70 |
| NDCG@10 | Normalized Discounted Cumulative Gain at 10 | ≥ 0.75 |

**Ground Truth**:
- Expert-curated analog mappings stored in `benchmarks/datasets/analog_ground_truth.json`
- Each rare cancer has 3–8 ranked correct analogs with relevance grades (3=strong, 2=moderate, 1=weak)

**Example**:
```
Query: ACC (Adrenocortical Carcinoma)
Ground truth analogs: HCC (3), PCPG (2), OV (2), LIHC (1)
System ranking: [HCC, PCPG, SKCM, OV, THCA, ...]
  → Recall@3 = 0.67 (2 of 3 strong analogs in top 3)
  → MRR = 1.0 (best analog at rank 1)
```

---

### 2. Drug Repurposing (`repurposing`)

**Goal**: Predict drug sensitivity/resistance for rare cancers using transferred evidence from analog cancers.

**Setup**:
- Held-out drug response data from DepMap/CCLE cell lines of rare-cancer lineages
- The system predicts drug sensitivity using transferred evidence from common-cancer analogs
- Predictions are compared against actual cell-line drug response

**Metrics**:

| Metric | Description | Target |
|--------|-------------|--------|
| Precision@5 | Precision of top 5 drug predictions | ≥ 0.50 |
| Precision@10 | Precision of top 10 drug predictions | ≥ 0.40 |
| Hit Rate | Fraction of true sensitivities found | ≥ 0.60 |
| AUROC | Area under ROC for sensitivity classification | ≥ 0.70 |
| Spearman ρ | Rank correlation of predicted vs. actual sensitivity | ≥ 0.40 |

**Dataset**:
- `benchmarks/datasets/drug_repurposing_holdout.json`
- 50+ rare-cancer cell lines with known drug response profiles
- 20+ drugs per cell line from PRISM repurposing screen

---

### 3. Evidence Grounding (`evidence`)

**Goal**: Evaluate the accuracy of evidence tier and direction classification.

**Setup**:
- Held-out CIViC evidence statements (curated after training cutoff date)
- The system classifies evidence tier (AMP tier) and direction (sensitivity/resistance/prognostic)
- Predictions are compared against expert-curated labels

**Metrics**:

| Metric | Description | Target |
|--------|-------------|--------|
| Tier Accuracy | Correct AMP tier prediction | ≥ 0.75 |
| Tier ±1 Accuracy | Correct within one tier level | ≥ 0.90 |
| Direction Accuracy | Correct evidence direction | ≥ 0.85 |
| Tier F1 (macro) | Macro F1 across all tier classes | ≥ 0.65 |
| Direction F1 | F1 for direction classification | ≥ 0.80 |

**Dataset**:
- `benchmarks/datasets/evidence_holdout.json`
- 500+ CIViC evidence statements published after 2025-01-01
- Labels: AMP tier (IA, IB, IIC, IID, III, IV), direction (8 classes)

---

### 4. Leave-One-Out Cross-Validation (`loo`)

**Goal**: Simulate the rare-cancer scenario by completely holding out one rare cancer and predicting its treatment profile using only analog evidence.

**Setup**:
- For each TCGA rare cancer, remove all direct evidence from the graph
- Use only transferred evidence from analogs to predict treatments
- Compare predictions against the held-out ground truth

**Metrics**:

| Metric | Description | Target |
|--------|-------------|--------|
| Recall@5 (treatments) | Fraction of true treatments in top 5 predictions | ≥ 0.50 |
| Recall@10 (treatments) | Fraction in top 10 | ≥ 0.70 |
| Mean Confidence | Average confidence of correct predictions | ≥ 0.50 |
| Abstention Rate | Fraction of questions the model abstains on | ≤ 0.30 |
| Correct Abstention | Abstention correlates with actual uncertainty | ≥ 0.70 |

**Procedure**:
```
For each rare cancer r in {ACC, CHOL, MESO, PCPG, THYM, UVM, UCS, DLBC, KICH, TGCT}:
    1. Mask all direct evidence for r
    2. Run transfer reasoning using remaining graph
    3. Compare predicted treatments/biomarkers against masked ground truth
    4. Record metrics
Report: mean ± std across all held-out cancers
```

---

### 5. Few-Shot Classification (`fewshot`)

**Goal**: Evaluate few-shot learning performance for ultra-rare cancers with very limited data.

**Setup**:
- N-way K-shot episodes: 5 cancer types, K={1, 5, 10} labeled examples each
- Pretrained GNN + prototypical network
- Classification task: given a case, predict the cancer type

**Metrics**:

| Metric | Description | Target (5-shot) |
|--------|-------------|-----------------|
| 1-shot Accuracy | Accuracy with 1 example per class | ≥ 0.45 |
| 5-shot Accuracy | Accuracy with 5 examples per class | ≥ 0.65 |
| 10-shot Accuracy | Accuracy with 10 examples per class | ≥ 0.75 |
| 5-shot F1 (macro) | Macro F1 with 5 examples | ≥ 0.60 |
| Adaptation Speed | Gradient steps to convergence | ≤ 50 |

**Episode Generation**:
- 1000 episodes per K-shot setting
- Sampled from TCGA rare-cancer cases with stratification
- Fixed seed for reproducibility

---

## Datasets

All benchmark datasets are stored in `rareoncograph/benchmarks/datasets/`:

| File | Description | Records |
|------|-------------|---------|
| `analog_ground_truth.json` | Expert-curated analog mappings for 10 rare cancers | 10 queries, 50+ analogs |
| `drug_repurposing_holdout.json` | Cell-line drug response data (held out from training) | 50+ cell lines, 1000+ responses |
| `evidence_holdout.json` | CIViC evidence post-2025 | 500+ statements |
| `loo_ground_truth.json` | Treatment ground truth per rare cancer | 10 cancers, 200+ treatments |
| `fewshot_episodes.json` | Pre-generated few-shot episodes | 3000 episodes |

---

## Running Benchmarks

### All Benchmarks

```bash
python -m scripts.run_benchmarks --all --output-dir results/benchmarks
```

### Specific Benchmarks

```bash
python -m scripts.run_benchmarks --benchmarks retrieval evidence
```

### With Baseline Comparison

```bash
python -m scripts.run_benchmarks --all --compare-baseline --baseline-dir results/baselines
```

### Custom Configuration

```bash
python -m scripts.run_benchmarks \
  --benchmarks retrieval loo \
  --k-values 1 3 5 10 20 \
  --n-folds 10 \
  --seed 42 \
  --format markdown \
  --output-dir results/experiment_1
```

---

## Baselines

Baseline results for comparison:

### Random Baseline

Random rankings/predictions to establish the chance level.

### TF-IDF Baseline

Text-based retrieval using TF-IDF on disease descriptions and gene lists. Tests whether the GNN adds value over simple text matching.

### Graph Heuristic Baseline

Uses hand-crafted graph distance metrics (shortest path, Jaccard coefficient on neighbours) without learned embeddings.

### Previous Release

Compare against the last released version to detect regressions.

---

## Adding New Benchmarks

### Step 1: Create Benchmark Class

```python
# rareoncograph/benchmarks/my_benchmark.py
from rareoncograph.benchmarks.benchmark_suite import BaseBenchmark

class MyBenchmark(BaseBenchmark):
    name = "my_benchmark"
    description = "Evaluates X quality"

    async def run(self, config: dict) -> dict:
        # Load data
        dataset = self.load_dataset("my_dataset.json")

        # Run evaluation
        metrics = {}
        for example in dataset:
            prediction = await self.predict(example)
            metrics = self.update_metrics(metrics, prediction, example["label"])

        return {"metrics": self.finalize_metrics(metrics)}
```

### Step 2: Add Dataset

Place your dataset in `benchmarks/datasets/my_dataset.json`.

### Step 3: Register

Add to the runner mapping in `scripts/run_benchmarks.py` and to `benchmark_suite.py`.

### Step 4: Document

Add a section to this document describing the task, metrics, and targets.

---

## Interpreting Results

### Reading the Output

```
Benchmark Results Summary
══════════════════════════════════════════════
  retrieval: Analog retrieval (recall@k, MRR, NDCG)
    recall_at_1                         0.7000
    recall_at_3                         0.9000
    recall_at_5                         0.9000
    mrr                                 0.8167
    ndcg_at_10                          0.8234
```

### What Good Looks Like

- **retrieval**: MRR > 0.7, Recall@5 > 0.9 — the system reliably finds correct analogs
- **repurposing**: AUROC > 0.7 — predictions are significantly better than chance
- **evidence**: Tier accuracy > 0.75 — evidence classification is clinically useful
- **loo**: Recall@5 > 0.5 — the system recovers treatments even with zero direct data
- **fewshot**: 5-shot accuracy > 0.65 — rapid adaptation to new cancers works

### Warning Signs

- **MRR drops significantly** → Similarity computation may have regressed
- **Abstention rate > 0.4** → Model is too uncertain, may need more training data
- **Tier accuracy < 0.7** → Evidence scoring logic needs tuning
- **1-shot accuracy < random (0.20 for 5-way)** → Few-shot adaptation is broken
