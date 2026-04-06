# Evidence Tiering System

## Overview

RareOncoGraph implements a multi-layered evidence tiering system that combines the standard AMP/ASCO/CAP framework for somatic variant clinical significance with a custom transfer-evidence tier system that accounts for evidence provenance across analog cancers.

Every treatment recommendation, biomarker interpretation, and transfer hypothesis is annotated with both tier systems, confidence scores, and evidence direction, providing clinicians with transparent reasoning chains.

---

## AMP/ASCO/CAP Framework

The Association for Molecular Pathology (AMP), American Society of Clinical Oncology (ASCO), and College of American Pathologists (CAP) published joint guidelines for classifying the clinical significance of somatic variants in cancer (Li et al., *J Mol Diagn*, 2017).

### Tier Definitions

#### Tier I — Variants of Strong Clinical Significance

Evidence from well-powered studies with consensus from professional guidelines supporting clinical utility.

| Sub-tier | Criteria | Example |
|----------|----------|---------|
| **Tier IA** | FDA-approved therapy, in-label for the specific cancer type. Included in professional guidelines (NCCN, ESMO, ASCO). | BRAF V600E in melanoma → vemurafenib |
| **Tier IB** | Well-powered studies with expert consensus showing significant clinical utility. Standard of care based on published evidence. | EGFR exon 19 deletion in NSCLC → erlotinib |

#### Tier II — Variants of Potential Clinical Significance

Evidence from smaller studies, case series, or extrapolated from a different cancer type.

| Sub-tier | Criteria | Example |
|----------|----------|---------|
| **Tier IIC** | FDA-approved therapy, but used off-label. Clinical trial eligibility biomarker. Evidence from a different tumour type. | NTRK fusion in a non-approved tumour type → larotrectinib |
| **Tier IID** | Preclinical studies. Small case reports or series. Evidence from pathways or drug class mechanisms. | Drug sensitivity in cell-line models + mechanistic rationale |

#### Tier III — Variants of Unknown Clinical Significance

Not observed at a significant frequency in population databases. No published evidence linking the variant to clinical outcomes.

| Criteria | Notes |
|----------|-------|
| Not in CIViC/ClinVar with actionable interpretation | Novel variants in known cancer genes |
| Predicted functional impact by in-silico tools | SIFT, PolyPhen, REVEL scores available |
| Variant not present in controls | Somatic variant of unknown significance (VUS) |

#### Tier IV — Benign or Likely Benign

| Criteria | Notes |
|----------|-------|
| Common population polymorphism (>1% MAF) | gnomAD, ExAC frequency |
| No functional impact in experimental assays | Well-characterized neutral variant |
| Benign assertion in ClinVar with concordant submitters | Multiple labs classify as benign |

---

## RareOncoGraph Evidence Tiers

Because AMP/ASCO/CAP tiers were designed for direct biomarker interpretations, RareOncoGraph adds a complementary tier system for **transferred evidence** that tracks provenance:

### Tier Definitions

| Tier | Name | Description | Confidence Range |
|------|------|-------------|-----------------|
| `curated_direct` | Curated Direct | Expert-curated evidence (CIViC, ClinGen) for the exact disease–variant pair | 0.85–1.0 |
| `curated_transferred` | Curated Transferred | Expert-curated evidence for a donor/analog disease, transferred to the patient's rare cancer | 0.65–0.90 |
| `literature_direct` | Literature Direct | Published paper directly mentioning the rare cancer + variant | 0.60–0.85 |
| `literature_donor` | Literature Donor | Published paper from a donor cancer, applied via analog reasoning | 0.40–0.70 |
| `mechanistic` | Mechanistic | Pathway-level or mechanistic evidence without disease-specific data | 0.35–0.65 |
| `preclinical_direct` | Preclinical Direct | Direct preclinical model evidence (cell line same lineage) | 0.30–0.60 |
| `preclinical_analog` | Preclinical Analog | Preclinical evidence from an analog cancer's model | 0.20–0.50 |
| `computational` | Computational | Pure in-silico prediction (functional impact, pathway analysis) | 0.10–0.40 |
| `insufficient` | Insufficient | Below threshold for any meaningful claim | 0.00–0.15 |

### Tier Promotion Rules

Evidence can be promoted or downgraded based on corroboration:

- **Multiple independent sources at the same tier** → Promote by one sub-level (e.g., `literature_donor` with 3+ papers → approaches `literature_direct` confidence)
- **Concordant preclinical + mechanistic** → Promote to `literature_donor` equivalent
- **Conflicting evidence at same tier** → Downgrade confidence, flag for review

---

## Evidence Direction

Each evidence statement has a direction indicating what the biomarker predicts:

| Direction | Meaning | Symbol |
|-----------|---------|--------|
| `supports_sensitivity` | Biomarker predicts drug sensitivity/response | ➕ |
| `supports_resistance` | Biomarker predicts drug resistance | ➖ |
| `prognostic_good` | Biomarker associated with favorable prognosis | ↑ |
| `prognostic_poor` | Biomarker associated with poor prognosis | ↓ |
| `diagnostic` | Biomarker supports a specific diagnosis | 🔍 |
| `predisposing` | Germline variant increases cancer risk | ⚡ |
| `oncogenic` | Variant has oncogenic function (driver) | 🔴 |
| `uncertain` | Direction unclear or conflicting | ❓ |

---

## Scoring Methodology

### Evidence Score Computation

Each evidence statement receives a composite score:

$$S_{\text{evidence}} = w_{\text{tier}} \cdot T + w_{\text{source}} \cdot Q + w_{\text{recency}} \cdot R + w_{\text{concordance}} \cdot C$$

| Component | Weight | Range | Description |
|-----------|--------|-------|-------------|
| $T$ — Tier score | 0.40 | 0–1 | From tier ranking (see table below) |
| $Q$ — Source quality | 0.25 | 0–1 | Source reliability (CIViC > PubMed > preprint) |
| $R$ — Recency | 0.15 | 0–1 | Exponential decay from publication date |
| $C$ — Concordance | 0.20 | 0–1 | Agreement across independent sources |

### Tier Score Mapping

| Tier | $T$ Score |
|------|-----------|
| `curated_direct` | 1.00 |
| `curated_transferred` | 0.85 |
| `literature_direct` | 0.70 |
| `literature_donor` | 0.55 |
| `mechanistic` | 0.40 |
| `preclinical_direct` | 0.35 |
| `preclinical_analog` | 0.25 |
| `computational` | 0.15 |
| `insufficient` | 0.05 |

### Source Quality Mapping

| Source | $Q$ Score |
|--------|-----------|
| CIViC (expert-curated, reviewed) | 1.00 |
| ClinVar (multi-submitter concordant) | 0.95 |
| ClinGen (gene-level validity) | 0.90 |
| MetaKB (harmonized multi-source) | 0.85 |
| PubMed (peer-reviewed journal) | 0.75 |
| Europe PMC (full-text mined) | 0.70 |
| Preprint (bioRxiv, medRxiv) | 0.40 |
| Computational prediction | 0.20 |

### Recency Weighting

$$R = \exp\left(-\frac{(\text{today} - \text{pub\_date})}{365 \times \tau}\right)$$

where $\tau = 5$ years (half-life).

---

## Conflict Resolution

### Identifying Conflicts

Two evidence statements **conflict** when they:

1. Address the same gene–variant–disease triple
2. Have opposing directions (e.g., one says `supports_sensitivity`, another says `supports_resistance`)
3. Both meet minimum tier threshold (not `insufficient`)

### Resolution Strategy

```
1. Compare tier levels:
   - If one is ≥2 tiers above the other → Higher tier wins
   - If within 1 tier → Proceed to step 2

2. Compare source quality:
   - Expert-curated > community-curated > literature-mined > computational
   - If same quality → Proceed to step 3

3. Compare recency:
   - More recent evidence wins (with minimum 2-year age difference)
   - If similar age → Proceed to step 4

4. Count independent sources:
   - Side with more independent supporting sources wins

5. If still unresolved:
   - Mark as "conflicting evidence"
   - Present both sides to the user
   - Downgrade confidence score by 30%
   - Flag for expert review
```

### Conflict Annotation

Conflicting evidence is annotated in the response:

```json
{
  "gene": "BRAF",
  "variant": "V600E",
  "disease": "ACC",
  "conflict": true,
  "primary_interpretation": {
    "direction": "supports_sensitivity",
    "drug": "vemurafenib",
    "evidence_tier": "curated_transferred",
    "confidence": 0.52,
    "sources": ["CIViC:EID1234 (melanoma)", "PMID:34567890"]
  },
  "conflicting_interpretation": {
    "direction": "supports_resistance",
    "drug": "vemurafenib",
    "evidence_tier": "preclinical_direct",
    "confidence": 0.38,
    "sources": ["PMID:35678901 (ACC cell line)"]
  },
  "resolution": "Higher-tier evidence from donor (melanoma) favours sensitivity; however, direct ACC preclinical data shows resistance. Recommend expert review.",
  "expert_review_recommended": true
}
```

---

## Transfer Evidence Downgrade

When evidence is transferred from a donor cancer to a rare cancer, its effective tier is adjusted:

| Original Tier (in donor) | Effective Tier (in recipient) | Downgrade |
|---------------------------|-------------------------------|-----------|
| Tier IA (FDA-approved, in-label) | Tier IIC (off-label) | 2 sub-tiers |
| Tier IB (well-powered) | Tier IID (limited evidence) | 2 sub-tiers |
| Tier IIC (off-label) | `curated_transferred` | 1 level |
| Tier IID (preclinical) | `preclinical_analog` | 1 level |

The downgrade is modulated by the analog similarity score:

$$T_{\text{effective}} = T_{\text{original}} \times (0.5 + 0.5 \times \text{sim}(d_{\text{donor}}, d_{\text{recipient}}))$$

High-confidence analogs (sim > 0.8) receive less downgrade than weak analogs (sim < 0.4).

---

## Display and Reporting

### Evidence Summary Card

Each recommendation includes a structured evidence card:

```
╔══════════════════════════════════════════════════════╗
║  BRAF V600E → Vemurafenib                           ║
║  Disease: Adrenocortical Carcinoma (ACC)             ║
╠══════════════════════════════════════════════════════╣
║  AMP Tier:       IIC (off-label)                    ║
║  Transfer Tier:  curated_transferred                 ║
║  Direction:      Supports sensitivity                ║
║  Confidence:     0.72                                ║
║  Source Disease:  Melanoma (SKCM)                    ║
║  Analog Type:    Pathway (BRAF/MAPK pathway)        ║
║  Similarity:     0.68                                ║
║                                                      ║
║  Evidence Chain:                                     ║
║    1. CIViC EID:1234 (Melanoma, Tier IA)            ║
║    2. PMID:34567890 (BRAF inhibitors in ACC)        ║
║    3. DepMap: ACC cell lines BRAF-dependent          ║
║                                                      ║
║  ⚠ No direct randomized trial in ACC               ║
╚══════════════════════════════════════════════════════╝
```
