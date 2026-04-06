# Disease Packs

## Concept

A **disease pack** is a curated, self-contained knowledge module for a specific rare cancer type. Each pack bundles the critical information needed to bootstrap the transfer-learning engine for that cancer:

- Known driver genes and recurrent genomic alterations
- Established treatment regimens and clinical guidelines
- Active and recently-completed clinical trials
- Key literature references
- Pre-computed analog cancer mappings with confidence scores
- Disease-specific graph configuration (priority node types, edge weights)

Disease packs enable RareOncoGraph to deliver immediate, high-quality results for supported cancers without requiring a full graph build or model training cycle.

---

## Pack Structure

Each pack is defined as a YAML file in `rareoncograph/disease_packs/packs/<code>.yaml`:

```yaml
# rareoncograph/disease_packs/packs/acc.yaml
pack_id: acc
version: "1.0.0"
disease:
  primary_name: "Adrenocortical Carcinoma"
  oncotree_code: "ACC"
  ncit_code: "C9325"
  orphacode: "ORPHA:1501"
  is_rare: true
  is_pediatric: false
  incidence_per_100k: 0.7
  seer_tier: 1

genomic_profile:
  driver_genes:
    - gene: TP53
      frequency: 0.25
      role: tumor_suppressor
      key_variants: ["R175H", "R248W", "R273H"]
    - gene: CTNNB1
      frequency: 0.16
      role: oncogene
      key_variants: ["S45F", "S45P"]
    - gene: ZNRF3
      frequency: 0.21
      role: tumor_suppressor
    - gene: DAXX
      frequency: 0.08
      role: tumor_suppressor
    - gene: MEN1
      frequency: 0.07
      role: tumor_suppressor

  recurrent_cnvs:
    - gene: CDKN2A
      event: DEL
      frequency: 0.15
    - gene: TERT
      event: AMP
      frequency: 0.14

  key_pathways:
    - "Wnt/β-catenin signaling"
    - "p53 signaling"
    - "IGF2 overexpression"
    - "Steroidogenesis"

  molecular_subtypes:
    - name: "COC1 (Steroid-phenotype-high)"
      description: "High steroidogenic differentiation, better prognosis"
    - name: "COC2 (Proliferation)"
      description: "High proliferation, TP53 mutations, worse prognosis"
    - name: "COC3 (Steroid-phenotype-low)"
      description: "Low steroidogenic, CTNNB1 mutations"

treatment:
  standard_of_care:
    - name: "Mitotane (adjuvant/advanced)"
      line: 1
      evidence_tier: "tier_ib"
      notes: "First-line for advanced ACC; narrow therapeutic window"
    - name: "EDP-M (etoposide/doxorubicin/cisplatin + mitotane)"
      line: 1
      evidence_tier: "tier_ib"
      notes: "FIRM-ACT trial; first-line systemic for advanced"

  investigational:
    - name: "Pembrolizumab"
      mechanism: "Anti-PD-1 checkpoint inhibitor"
      evidence_tier: "tier_iid"
      trials: ["NCT02673333"]
    - name: "Cabozantinib"
      mechanism: "Multi-kinase inhibitor (VEGFR, MET, AXL)"
      evidence_tier: "tier_iid"
      trials: ["NCT03612232"]

analogs:
  - disease: "Hepatocellular Carcinoma"
    oncotree_code: "HCC"
    analog_type: "pathway"
    similarity: 0.58
    rationale: "Shared Wnt/β-catenin activation, CTNNB1 mutations"
  - disease: "Pheochromocytoma & Paraganglioma"
    oncotree_code: "PCPG"
    analog_type: "lineage"
    similarity: 0.52
    rationale: "Shared adrenal origin, neural crest lineage"
  - disease: "Ovarian Serous Cystadenocarcinoma"
    oncotree_code: "OV"
    analog_type: "pathway"
    similarity: 0.47
    rationale: "Shared TP53 dominance, steroidogenic features"

key_references:
  - pmid: "27149842"
    title: "Comprehensive Pan-Genomic Characterization of Adrenocortical Carcinoma"
    journal: "Cancer Cell"
    year: 2016
  - pmid: "22261898"
    title: "First international randomized trial in locally advanced and metastatic ACC"
    journal: "NEJM"
    year: 2012

active_trials:
  - nct_id: "NCT02673333"
    title: "Pembrolizumab in Advanced ACC"
    phase: "II"
    status: "Active, not recruiting"
  - nct_id: "NCT03612232"
    title: "Cabozantinib in Advanced ACC"
    phase: "II"
    status: "Recruiting"
```

---

## Built-In Packs

RareOncoGraph ships with disease packs for the following rare cancers:

### ACC — Adrenocortical Carcinoma

- **Incidence**: ~0.7/100K/year
- **Key drivers**: TP53 (25%), CTNNB1 (16%), ZNRF3 (21%)
- **Standard treatment**: Mitotane, EDP-M
- **Key analogs**: HCC (Wnt pathway), PCPG (adrenal lineage)

### CHOL — Cholangiocarcinoma

- **Incidence**: ~1.3/100K/year
- **Key drivers**: IDH1 (15%), FGFR2 fusions (14%), KRAS (15%), TP53 (25%)
- **Standard treatment**: Gemcitabine/cisplatin, pemigatinib (FGFR2)
- **Key analogs**: HCC (liver origin), PAAD (biliary proximity)

### MESO — Mesothelioma

- **Incidence**: ~1.0/100K/year
- **Key drivers**: BAP1 (23%), NF2 (19%), CDKN2A loss (49%), TP53 (8%)
- **Standard treatment**: Pemetrexed/cisplatin, nivolumab/ipilimumab
- **Key analogs**: OV (serous cavity), LUAD (thoracic origin)

### PCPG — Pheochromocytoma & Paraganglioma

- **Incidence**: ~0.8/100K/year
- **Key drivers**: SDHB (10%), VHL (9%), RET (5%), NF1 (3%)
- **Standard treatment**: Surgical resection, CVD chemotherapy (advanced)
- **Key analogs**: ACC (adrenal lineage), THCA (endocrine)

### THYM — Thymoma

- **Incidence**: ~0.3/100K/year
- **Key drivers**: GTF2I (39%), HRAS (4%), TP53 (3%)
- **Standard treatment**: Surgical resection, cisplatin-based chemo
- **Key analogs**: DLBC (immune cell origin), LUAD (thoracic)

### UVM — Uveal Melanoma

- **Incidence**: ~0.5/100K/year
- **Key drivers**: GNAQ (45%), GNA11 (32%), BAP1 (47%), SF3B1 (18%)
- **Standard treatment**: Plaque brachytherapy, tebentafusp (HLA-A*02:01+)
- **Key analogs**: SKCM (melanocyte lineage), DLBC (immune features)

### UCS — Uterine Carcinosarcoma

- **Incidence**: ~0.5/100K/year
- **Key drivers**: TP53 (91%), PTEN (19%), PIK3CA (20%), FBXW7 (15%)
- **Standard treatment**: Carboplatin/paclitaxel
- **Key analogs**: UCEC (uterine origin), OV (gynecologic, TP53)

---

## Loading Packs

### Programmatic Loading

```python
from rareoncograph.disease_packs.pack_loader import PackLoader
from rareoncograph.disease_packs.pack_registry import PackRegistry

# Load all built-in packs
registry = PackRegistry()
registry.load_builtin_packs()

# Get a specific pack
acc_pack = registry.get_pack("ACC")
print(acc_pack.disease.primary_name)
print(acc_pack.genomic_profile.driver_genes)

# Load into graph
loader = PackLoader()
await loader.load_pack("ACC")
```

### CLI Loading

```bash
# Load all packs (part of seed_database)
python -m scripts.seed_database --phases disease_packs

# Load at startup (done automatically by the API lifespan)
```

---

## Creating Custom Packs

### Step 1: Create the YAML File

Create `rareoncograph/disease_packs/packs/<code>.yaml` following the schema above.

### Step 2: Register the Pack

Add to the registry in `pack_registry.py`:

```python
# The pack registry auto-discovers YAML files in the packs/ directory.
# Simply adding a file there is sufficient.
```

### Step 3: Validate

```python
from rareoncograph.disease_packs.pack_loader import PackLoader

loader = PackLoader()
validation = loader.validate_pack("my_cancer")
if validation.is_valid:
    print("Pack is valid!")
else:
    for error in validation.errors:
        print(f"Error: {error}")
```

### Step 4: Test

Add test cases in `tests/unit/disease_packs/test_<code>.py`:

```python
def test_my_cancer_pack_loads():
    registry = PackRegistry()
    pack = registry.get_pack("MY_CANCER")
    assert pack is not None
    assert pack.disease.is_rare
    assert len(pack.genomic_profile.driver_genes) > 0
```

---

## Pack Validation Rules

| Rule | Description |
|------|-------------|
| `disease.oncotree_code` required | Must map to a valid OncoTree code |
| At least 1 driver gene | Pack must have genomic information |
| At least 1 treatment | Standard or investigational |
| At least 1 analog | Must have transfer reasoning targets |
| At least 1 reference | Must cite published literature |
| Valid evidence tiers | All tiers must be from the allowed enum |
| Unique pack_id | No duplicate pack IDs in the registry |

---

## Pack API

Disease packs are exposed via the REST API:

```http
GET /api/v1/disease-packs
GET /api/v1/disease-packs/acc
GET /api/v1/disease-packs/acc/analogs
GET /api/v1/disease-packs/acc/treatments
```

See [API_GUIDE.md](API_GUIDE.md) for full details.
