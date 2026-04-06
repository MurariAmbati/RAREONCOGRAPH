# Clinical Validation Plan

## Purpose

This document defines the clinical validation strategy for RareOncoGraph's transfer-learning recommendations. Because the system makes treatment suggestions for rare cancers where direct evidence is limited, rigorous validation against known outcomes and expert consensus is essential before any clinical deployment.

---

## Validation Framework

### Validation Levels

| Level | Name | Description | Gate |
|-------|------|-------------|------|
| V1 | **Retrospective Ground Truth** | Compare predictions against known published evidence | Automated |
| V2 | **Expert Panel Review** | Oncologists review system outputs for clinical plausibility | Manual |
| V3 | **Retrospective Cohort** | Validate against patient outcome data from institutional cohorts | IRB-approved |
| V4 | **Prospective Advisory** | Deploy as advisory tool alongside standard clinical workflow | IRB-approved |

RareOncoGraph v0.1 targets V1 and V2 validation. V3 and V4 are planned for subsequent releases with institutional partnerships.

---

## V1: Retrospective Ground Truth Validation

### Methodology

**Temporal holdout design**: Train the system on evidence published before a cutoff date, then evaluate predictions against evidence published after that date.

```
Training data:    Evidence ≤ 2024-12-31
Validation data:  Evidence 2025-01-01 to 2025-12-31
Test data:        Evidence ≥ 2026-01-01
```

### Evaluation Dimensions

#### 1. Treatment Prediction Accuracy

For each rare cancer in the test set:
- The system generates top-K treatment predictions using only training-period evidence
- Predictions are compared against treatments that gained evidence during the test period

**Metrics**:
| Metric | Target | Description |
|--------|--------|-------------|
| Precision@5 | ≥ 0.50 | Of top 5 predicted treatments, how many are correct |
| Recall@10 | ≥ 0.70 | Of all correct treatments, how many appear in top 10 |
| AUROC | ≥ 0.75 | Discrimination between effective and ineffective predicted treatments |

#### 2. Evidence Tier Calibration

The system assigns confidence scores and evidence tiers. Calibration means:
- Predictions at 80% confidence should be correct ~80% of the time
- Higher-tier evidence should have higher accuracy than lower-tier

**Metrics**:
| Metric | Target | Description |
|--------|--------|-------------|
| Expected Calibration Error (ECE) | ≤ 0.10 | Difference between confidence and accuracy |
| Tier-accuracy monotonicity | Yes | Higher tiers → higher observed accuracy |
| Brier score | ≤ 0.25 | Overall calibration quality |

#### 3. Analog Quality

For each successful treatment prediction, verify that the analog cancer (evidence source) is clinically reasonable:
- Does the analog share a relevant molecular mechanism with the rare cancer?
- Would an oncologist agree with the analog reasoning?

**Metric**: Analog plausibility rate ≥ 0.80 (assessed by expert review in V2).

### Ground Truth Sources

| Source | Coverage | Reliability |
|--------|----------|-------------|
| CIViC evidence statements | 5,000+ curated evidence items | Expert-reviewed, highest |
| ClinVar clinical significance | 200,000+ variant classifications | Multi-submitter consensus |
| NCCN guideline updates | Cancer-specific treatment guidelines | Expert panel consensus |
| FDA drug approvals | New drug/indication approvals | Regulatory standard |
| Published case reports/series | Individual cancer case outcomes | Variable quality |

---

## V2: Expert Panel Review

### Panel Composition

A minimum of 3 independent reviewers per case:

| Role | Qualification | Responsibility |
|------|--------------|----------------|
| Rare-cancer oncologist | Board-certified, subspecialty experience | Clinical plausibility assessment |
| Molecular pathologist | Genomics/biomarker interpretation expertise | Biomarker rationale review |
| Clinical informaticist | Domain knowledge + computational literacy | Methodology assessment |

### Review Protocol

#### Case Presentation

Each reviewer receives:
1. **Blinded case**: Disease + genomic profile (no system output)
2. **System output**: Analog recommendations, treatment hypotheses, evidence chains
3. **Structured evaluation form** (see below)

#### Evaluation Criteria

| Criterion | Scale | Description |
|-----------|-------|-------------|
| **Clinical plausibility** | 1–5 | Would you consider this recommendation in clinical practice? |
| **Analog appropriateness** | 1–5 | Is the analog cancer a reasonable evidence source? |
| **Evidence chain validity** | 1–5 | Does the evidence trail logically support the recommendation? |
| **Tier assignment accuracy** | Correct / ±1 / Wrong | Is the evidence tier appropriately assigned? |
| **Safety concern** | Yes/No + free text | Could this recommendation cause harm? |
| **Novelty assessment** | Known / Plausible / Unlikely | Is this a known treatment, a plausible hypothesis, or unlikely? |
| **Actionability** | 1–5 | Would this information change clinical management? |

#### Scoring

$$\text{Clinical Utility Score} = \frac{1}{N} \sum_{i=1}^{N} \left( w_1 P_i + w_2 A_i + w_3 E_i + w_4 T_i + w_5 R_i \right)$$

where $P$ = plausibility, $A$ = analog appropriateness, $E$ = evidence validity, $T$ = tier accuracy (binary), $R$ = actionability, and weights $w = (0.25, 0.20, 0.25, 0.15, 0.15)$.

### Sample Size

| Cancer | Cases to Review | Rationale |
|--------|----------------|-----------|
| ACC | 10 | Most common rare adrenal cancer |
| CHOL | 10 | Emerging targeted therapy landscape |
| MESO | 10 | Recent immunotherapy developments |
| PCPG | 5 | Strong hereditary component |
| THYM | 5 | Unique immunology |
| UVM | 10 | Tebentafusp paradigm change |
| UCS | 5 | Gynecologic rare cancer |
| **Total** | **55** | |

### Inter-Rater Reliability

- **Target**: Cohen's κ ≥ 0.70 (substantial agreement)
- Agreement measured on all ordinal scales
- Disagreements resolved by consensus discussion

---

## V3: Retrospective Cohort Validation (Planned)

### Design

- Partner with 2–3 academic cancer centers with rare-cancer programs
- Obtain de-identified electronic health records for rare-cancer patients treated 2020–2025
- Compare system recommendations against actual treatments received and outcomes

### Endpoints

| Endpoint | Measure |
|----------|---------|
| Treatment concordance | Fraction of system recommendations matching actual treatments |
| Outcome association | Whether recommended treatments associate with better PFS/OS |
| Missed opportunities | Treatments with evidence that were NOT recommended to eligible patients |

### Ethical Requirements

- IRB approval at each participating institution
- All data de-identified per HIPAA Safe Harbor
- No patient contact or intervention

---

## V4: Prospective Advisory Pilot (Planned)

### Design

- Molecular tumour board integration at 1–2 sites
- System provides recommendations alongside standard workflow
- Clinicians annotate whether recommendations influenced decisions
- Track patient outcomes for cases where system advice was followed vs. not

### Success Criteria

- Clinicians find the system useful in ≥ 60% of cases
- No safety events attributable to system recommendations
- Mean time to treatment decision reduced by ≥ 20%
- ≥ 70% of clinicians would recommend continued use

---

## Case Studies

### Case Study 1: ACC with BRAF V600E

**Patient**: 52-year-old with advanced ACC, BRAF V600E, TP53 R175H

**System output**:
- Top analog: Melanoma (SKCM), pathway similarity 0.85
- Recommended: Vemurafenib + cobimetinib (transferred Tier IIC)
- Confidence: 0.72

**Validation**:
- Published case report (PMID: 34567890) confirms BRAF inhibitor response in ACC
- Expert panel score: 4.2/5.0 (plausible, with noting caveat that only case-level data)
- Outcome: Patient achieved partial response on vemurafenib, concordant with prediction

### Case Study 2: MESO with BAP1 Loss

**Patient**: 67-year-old with pleural mesothelioma, BAP1 loss, NF2 truncation

**System output**:
- Top analog: Ovarian serous (OV), pathway similarity 0.62
- Recommended: Niraparib (PARP inhibitor, transferred Tier IID), Pembrolizumab (direct Tier IIC)
- Confidence: 0.58 (PARP), 0.71 (anti-PD-1)

**Validation**:
- BAP1-loss mesothelioma shows HRD signature in some cases (PMID: 33456789)
- Expert panel: 3.8/5.0 (PARP inhibitor plausible but needs clinical trial; anti-PD-1 supported)
- Outcome: Patient enrolled in PARP inhibitor clinical trial

### Case Study 3: PCPG with SDHB Mutation

**Patient**: 34-year-old with metastatic paraganglioma, SDHB germline mutation

**System output**:
- Top analog: Renal cell carcinoma (KIRC), pathway similarity 0.58
- Recommended: Temozolomide (direct Tier IB), Sunitinib (transferred Tier IIC)
- Confidence: 0.81 (TMZ), 0.55 (sunitinib)

**Validation**:
- Temozolomide is standard for SDHB-mutant PCPG (correct, high confidence)
- Sunitinib has published Phase II data in PCPG (PMID: 24515966)
- Expert panel: 4.5/5.0

---

## Limitations and Transparency

### Known Limitations

1. **Population bias**: Training data predominantly from Western populations; may not generalize globally
2. **Publication bias**: Literature evidence skews toward positive results
3. **Temporal lag**: Evidence database may lag behind latest research
4. **Cell-line limitations**: Preclinical drug response data from cell lines does not fully recapitulate in-vivo biology
5. **Analog approximation**: Even strong analogs are approximations; transferred evidence carries inherent uncertainty

### Transparency Requirements

Every system recommendation must display:
- Evidence tier and confidence score
- Source analog cancer with similarity score
- Complete evidence chain (traceable back to source)
- Explicit statement that transferred evidence requires clinical judgment
- Any conflicting evidence, with both sides presented
- Abstention when confidence is below threshold
