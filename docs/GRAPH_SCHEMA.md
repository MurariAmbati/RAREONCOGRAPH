# Graph Schema

**Schema Version**: 2.0.0  
**Last Updated**: 2026-04-01

The RareOncoGraph knowledge graph is a typed, directed, heterogeneous property graph. Every node and edge has a type, a set of required and optional properties, and constraints governing valid connections.

---

## Overview

- **22 node types** covering disease identity, molecular features, evidence, cohort data, preclinical models, and ontology terms
- **40+ edge types** representing biological relationships, evidence links, clinical connections, similarity measures, and transfer reasoning paths
- **All properties are typed and validated** at ingestion time against this schema
- **Deterministic node IDs** computed via content hashing for deduplication

---

## Node Types

### Disease Identity Nodes

#### `disease`
Primary disease entity representing a unified cancer type.

| Property | Type | Required | Indexed | Description |
|----------|------|----------|---------|-------------|
| `id` | string | ✓ | unique | Deterministic hash of primary identifiers |
| `primary_name` | string | ✓ | full-text | Canonical disease name |
| `oncotree_code` | string | | ✓ | OncoTree classification code |
| `ncit_code` | string | | ✓ | NCI Thesaurus code |
| `orphacode` | string | | ✓ | Orphanet disorder code |
| `is_rare` | boolean | ✓ | ✓ | NCI rare cancer status |
| `is_pediatric` | boolean | ✓ | | Primarily pediatric |
| `seer_tier` | integer | | | SEER rare tier (1 or 2) |
| `incidence_per_100k` | float | | | Annual incidence rate |
| `aliases` | list[string] | | full-text | Alternative names |

#### `histology`
Histological subtype classification.

| Property | Type | Required | Indexed | Description |
|----------|------|----------|---------|-------------|
| `id` | string | ✓ | unique | Hash of ICD-O-3 morphology code |
| `name` | string | ✓ | full-text | Histology name |
| `icd_o_3_code` | string | ✓ | ✓ | ICD-O-3 morphology code |
| `grade` | string | | | Histological grade |

#### `anatomical_site`
Body site / topography.

| Property | Type | Required | Indexed | Description |
|----------|------|----------|---------|-------------|
| `id` | string | ✓ | unique | Hash of ICD-O-3 topography |
| `name` | string | ✓ | full-text | Site name |
| `icd_o_3_topography` | string | ✓ | ✓ | ICD-O-3 topography code |
| `system` | string | | | Organ system |

#### `age_group`
Age group classification (pediatric, AYA, adult, elderly).

| Property | Type | Required | Indexed | Description |
|----------|------|----------|---------|-------------|
| `id` | string | ✓ | unique | Canonical age-group key |
| `label` | string | ✓ | | Human-readable label |
| `min_age` | integer | ✓ | | Lower bound (inclusive) |
| `max_age` | integer | ✓ | | Upper bound (inclusive) |

### Molecular Nodes

#### `gene`
A human gene.

| Property | Type | Required | Indexed | Description |
|----------|------|----------|---------|-------------|
| `id` | string | ✓ | unique | HGNC symbol hash |
| `symbol` | string | ✓ | unique | HUGO gene symbol |
| `entrez_id` | integer | | ✓ | NCBI Entrez Gene ID |
| `ensembl_id` | string | | ✓ | Ensembl gene ID |
| `name` | string | | full-text | Full gene name |
| `is_cancer_gene` | boolean | | ✓ | In Cancer Gene Census |
| `is_oncogene` | boolean | | | Oncogene classification |
| `is_tsg` | boolean | | | Tumour suppressor classification |
| `chromosome` | string | | | Chromosomal location |

#### `variant`
A specific genomic variant (SNV, indel, etc.).

| Property | Type | Required | Indexed | Description |
|----------|------|----------|---------|-------------|
| `id` | string | ✓ | unique | Hash of gene+hgvs |
| `gene_symbol` | string | ✓ | ✓ | Associated gene |
| `name` | string | ✓ | ✓ | Short name (e.g., V600E) |
| `hgvs_c` | string | | | HGVS coding notation |
| `hgvs_p` | string | | ✓ | HGVS protein notation |
| `variant_type` | string | ✓ | | missense, nonsense, frameshift, etc. |
| `consequence` | string | | | VEP-style consequence |
| `frequency` | float | | | Population allele frequency |

#### `fusion`
Gene fusion event.

| Property | Type | Required | Indexed | Description |
|----------|------|----------|---------|-------------|
| `id` | string | ✓ | unique | Hash of gene_5p + gene_3p |
| `gene_5p` | string | ✓ | ✓ | 5′ partner gene |
| `gene_3p` | string | ✓ | ✓ | 3′ partner gene |
| `name` | string | ✓ | full-text | Fusion name (e.g., EML4-ALK) |
| `breakpoint_5p` | string | | | 5′ breakpoint |
| `breakpoint_3p` | string | | | 3′ breakpoint |
| `is_driver` | boolean | | ✓ | Known driver fusion |

#### `copy_number_event`
Copy-number alteration.

| Property | Type | Required | Indexed | Description |
|----------|------|----------|---------|-------------|
| `id` | string | ✓ | unique | Hash of gene + event |
| `gene_symbol` | string | ✓ | ✓ | Affected gene |
| `event` | string | ✓ | ✓ | AMP, DEL, GAIN, LOSS |
| `log2_ratio` | float | | | Log2 copy-number ratio |
| `segment_mean` | float | | | Segment mean |

#### `expression_program`
Transcriptomic program or module (e.g., cell-state program).

| Property | Type | Required | Indexed | Description |
|----------|------|----------|---------|-------------|
| `id` | string | ✓ | unique | Program identifier |
| `name` | string | ✓ | full-text | Program name |
| `genes` | list[string] | ✓ | | Member gene symbols |
| `source` | string | ✓ | | Algorithm/source |
| `n_genes` | integer | ✓ | | Gene count |

#### `pathway`
Biological pathway.

| Property | Type | Required | Indexed | Description |
|----------|------|----------|---------|-------------|
| `id` | string | ✓ | unique | Pathway database ID |
| `name` | string | ✓ | full-text | Pathway name |
| `database` | string | ✓ | ✓ | Source database (reactome, kegg, hallmark) |
| `genes` | list[string] | | | Member genes |
| `n_genes` | integer | | | Gene count |

#### `protein`
Protein entity.

| Property | Type | Required | Indexed | Description |
|----------|------|----------|---------|-------------|
| `id` | string | ✓ | unique | UniProt accession |
| `gene_symbol` | string | ✓ | ✓ | Encoding gene |
| `name` | string | ✓ | full-text | Protein name |
| `uniprot_id` | string | ✓ | unique | UniProt ID |

### Evidence Nodes

#### `evidence_statement`
A curated or extracted evidence assertion linking a biomarker to a disease and/or treatment.

| Property | Type | Required | Indexed | Description |
|----------|------|----------|---------|-------------|
| `id` | string | ✓ | unique | Hash of source+source_id |
| `source` | string | ✓ | ✓ | Data source (civic, clinvar, etc.) |
| `source_id` | string | ✓ | ✓ | External source identifier |
| `evidence_tier` | string | ✓ | ✓ | RareOncoGraph evidence tier |
| `amp_tier` | string | | ✓ | AMP/ASCO/CAP tier |
| `direction` | string | ✓ | ✓ | Evidence direction |
| `significance` | string | | | Clinical significance |
| `description` | string | | full-text | Narrative description |
| `drugs` | list[string] | | | Associated drug names |
| `pmids` | list[integer] | | | Supporting PubMed IDs |
| `confidence` | float | | | Confidence score (0–1) |

#### `paper`
Published article or preprint.

| Property | Type | Required | Indexed | Description |
|----------|------|----------|---------|-------------|
| `id` | string | ✓ | unique | PMID or DOI hash |
| `pmid` | string | | unique | PubMed ID |
| `doi` | string | | ✓ | Digital Object Identifier |
| `title` | string | ✓ | full-text | Article title |
| `abstract` | string | | full-text | Abstract text |
| `year` | integer | | ✓ | Publication year |
| `journal` | string | | ✓ | Journal name |
| `authors` | list[string] | | | Author list |
| `mesh_terms` | list[string] | | | MeSH descriptors |
| `embedding` | list[float] | | | Text embedding vector |

#### `clinical_trial`
Registered clinical trial.

| Property | Type | Required | Indexed | Description |
|----------|------|----------|---------|-------------|
| `id` | string | ✓ | unique | NCT ID |
| `nct_id` | string | ✓ | unique | ClinicalTrials.gov ID |
| `title` | string | ✓ | full-text | Trial title |
| `status` | string | ✓ | ✓ | Recruiting, Active, Completed, etc. |
| `phase` | string | | ✓ | Trial phase (I, II, III, IV) |
| `conditions` | list[string] | | | Target diseases |
| `interventions` | list[string] | | | Drug/procedure names |
| `start_date` | datetime | | | Trial start date |

### Cohort & Data Nodes

#### `cohort`
A cohort of patients from a study.

| Property | Type | Required | Indexed | Description |
|----------|------|----------|---------|-------------|
| `id` | string | ✓ | unique | Study ID hash |
| `name` | string | ✓ | full-text | Cohort name (e.g., TCGA-ACC) |
| `source` | string | ✓ | ✓ | Data source |
| `n_cases` | integer | ✓ | | Number of cases |
| `diseases` | list[string] | | | Disease codes |

#### `case`
An individual patient case.

| Property | Type | Required | Indexed | Description |
|----------|------|----------|---------|-------------|
| `id` | string | ✓ | unique | Case barcode hash |
| `barcode` | string | ✓ | ✓ | Case barcode |
| `age_at_diagnosis` | integer | | | Age in years |
| `gender` | string | | | Male, Female, Other |
| `vital_status` | string | | | Alive, Dead |
| `stage` | string | | ✓ | Clinical stage |

#### `sample`
A biospecimen sample.

| Property | Type | Required | Indexed | Description |
|----------|------|----------|---------|-------------|
| `id` | string | ✓ | unique | Sample barcode hash |
| `barcode` | string | ✓ | ✓ | Sample barcode |
| `sample_type` | string | ✓ | ✓ | Tumour, Normal, etc. |

### Preclinical Nodes

#### `cell_line`
Cancer cell line model.

| Property | Type | Required | Indexed | Description |
|----------|------|----------|---------|-------------|
| `id` | string | ✓ | unique | DepMap ID hash |
| `depmap_id` | string | ✓ | unique | DepMap accession |
| `name` | string | ✓ | full-text | Cell line name |
| `disease` | string | ✓ | ✓ | Disease annotation |
| `lineage` | string | | ✓ | Cell lineage |
| `source` | string | | | Source dataset |

#### `dependency`
Gene dependency in a cell line.

| Property | Type | Required | Indexed | Description |
|----------|------|----------|---------|-------------|
| `id` | string | ✓ | unique | Hash of cell_line+gene |
| `gene_symbol` | string | ✓ | ✓ | Target gene |
| `effect_score` | float | ✓ | | Chronos gene effect score |
| `is_dependency` | boolean | ✓ | ✓ | Below dependency threshold |

#### `drug`
Therapeutic agent.

| Property | Type | Required | Indexed | Description |
|----------|------|----------|---------|-------------|
| `id` | string | ✓ | unique | Hash of canonical name |
| `name` | string | ✓ | full-text | Drug name |
| `aliases` | list[string] | | full-text | Trade names / synonyms |
| `mechanism` | string | | ✓ | Mechanism of action |
| `targets` | list[string] | | | Target gene symbols |
| `fda_approved` | boolean | | ✓ | FDA approval status |
| `chembl_id` | string | | ✓ | ChEMBL compound ID |

### Ontology Nodes

#### `ontology_term`
Generic ontology term for cross-mapping.

| Property | Type | Required | Indexed | Description |
|----------|------|----------|---------|-------------|
| `id` | string | ✓ | unique | System+code hash |
| `system` | string | ✓ | ✓ | Ontology system |
| `code` | string | ✓ | ✓ | Term code |
| `label` | string | ✓ | full-text | Term label |

#### `alias`
Alternative name for any entity.

| Property | Type | Required | Indexed | Description |
|----------|------|----------|---------|-------------|
| `id` | string | ✓ | unique | Hash of name text |
| `name` | string | ✓ | full-text | Alias text |

### Composite Nodes

#### `cell_state_program`
Cell-state transcriptomic program.

| Property | Type | Required | Indexed | Description |
|----------|------|----------|---------|-------------|
| `id` | string | ✓ | unique | Program ID |
| `name` | string | ✓ | ✓ | Program name |
| `genes` | list[string] | ✓ | | Signature genes |
| `source` | string | ✓ | | Discovery source |

#### `treatment_context`
Contextualized treatment record.

| Property | Type | Required | Indexed | Description |
|----------|------|----------|---------|-------------|
| `id` | string | ✓ | unique | Context hash |
| `drug_name` | string | ✓ | ✓ | Drug/regimen |
| `disease_context` | string | ✓ | ✓ | Disease where applied |
| `response_rate` | float | | | Objective response rate |
| `line_of_therapy` | integer | | | 1st line, 2nd line, etc. |

---

## Edge Types

### Ontology Relations

| Edge Type | Source → Target | Description |
|-----------|----------------|-------------|
| `is_a` | disease → disease | Subtype hierarchy |
| `part_of` | anatomical_site → anatomical_site | Anatomical containment |
| `same_family_as` | disease → disease | Same disease family |
| `subtype_of` | histology → histology | Histology hierarchy |
| `maps_to` | ontology_term → ontology_term | Cross-ontology mapping |
| `has_alias` | disease/gene → alias | Alternative name link |

### Molecular Relations

| Edge Type | Source → Target | Weight | Description |
|-----------|----------------|--------|-------------|
| `harbors` | disease/case → variant/fusion/cnv | evidence_count | Molecular alteration |
| `activates` | variant → pathway | tier_weight | Activating mutation |
| `suppresses` | variant → gene | tier_weight | Loss-of-function |
| `amplifies` | cnv → gene | constant | Gene amplification |
| `deletes` | cnv → gene | constant | Gene deletion |
| `fuses_with` | gene → gene | constant | Fusion partners |
| `co_occurs_with` | variant → variant | evidence_count | Co-occurrence |
| `mutually_exclusive_with` | variant → variant | evidence_count | Mutual exclusivity |
| `member_of` | gene → pathway | constant | Pathway membership |
| `interacts_with` | protein → protein | evidence_count | Protein interaction |
| `regulates` | gene → gene | evidence_count | Regulatory relation |
| `expressed_in` | gene → expression_program | similarity | Expression membership |

### Evidence Relations

| Edge Type | Source → Target | Description |
|-----------|----------------|-------------|
| `supports` | evidence_statement → variant/drug | Supporting evidence |
| `contradicts` | evidence_statement → variant/drug | Contradicting evidence |
| `reported_in` | evidence_statement → paper | Publication source |
| `studied_in` | variant/drug → clinical_trial | Trial connection |
| `curated_by` | evidence_statement → (source literal) | Curation provenance |

### Clinical Relations

| Edge Type | Source → Target | Weight | Description |
|-----------|----------------|--------|-------------|
| `sensitive_to` | disease → drug | tier_weight | Drug sensitivity |
| `resistant_to` | disease → drug | tier_weight | Drug resistance |
| `prognostic_in` | variant → disease | tier_weight | Prognostic biomarker |
| `diagnostic_for` | variant → disease | tier_weight | Diagnostic biomarker |
| `treated_with` | case → drug | constant | Treatment record |
| `enrolled_in` | case → clinical_trial | constant | Trial enrollment |

### Preclinical Relations

| Edge Type | Source → Target | Description |
|-----------|----------------|-------------|
| `modeled_by` | disease → cell_line | Cell-line model |
| `dependent_on` | cell_line → gene | Gene dependency |
| `vulnerable_to` | cell_line → drug | Drug sensitivity (in vitro) |

### Similarity Relations (Multi-View)

| Edge Type | Source → Target | Weight | Description |
|-----------|----------------|--------|-------------|
| `similar_to` | disease → disease | similarity_score | Aggregate multi-view similarity |
| `histology_similar` | disease → disease | cosine | Histological feature similarity |
| `pathway_similar` | disease → disease | cosine | Shared pathway activation |
| `lineage_similar` | disease → disease | cosine | Cell-of-origin similarity |
| `biomarker_similar` | disease → disease | jaccard | Shared biomarker profile |
| `cell_state_similar` | disease → disease | cosine | Transcriptomic program similarity |
| `evidence_topology_similar` | disease → disease | structural | Evidence graph neighbourhood |

### Case Relations

| Edge Type | Source → Target | Description |
|-----------|----------------|-------------|
| `diagnosed_as` | case → disease | Case diagnosis |
| `located_at` | case → anatomical_site | Tumour site |
| `in_age_group` | case → age_group | Age classification |
| `has_biomarker` | case → variant/fusion/cnv | Detected biomarker |
| `has_expression` | case → expression_program | Expression profile |
| `has_treatment` | case → treatment_context | Treatment history |
| `missing_data` | case → (type literal) | Missing data annotation |

### Transfer Relations

| Edge Type | Source → Target | Weight | Description |
|-----------|----------------|--------|-------------|
| `donor_for` | disease → disease | confidence | Donor→recipient relation |
| `transfers_to` | treatment_context → disease | confidence | Treatment transfer hypothesis |

---

## Indexing Strategy

### Unique Constraints (enforced in Neo4j)

All node types have a unique constraint on `id`. Additionally:

- `gene.symbol` — unique
- `paper.pmid` — unique
- `clinical_trial.nct_id` — unique
- `cell_line.depmap_id` — unique
- `protein.uniprot_id` — unique

### Composite Indexes

- `(variant.gene_symbol, variant.name)` — fast variant lookup
- `(evidence_statement.source, evidence_statement.source_id)` — deduplication
- `(disease.oncotree_code)` — disease resolution
- `(disease.is_rare, disease.is_pediatric)` — rare/pediatric filtering

### Full-Text Search Indexes

- `disease.primary_name, disease.aliases`
- `gene.name, gene.symbol`
- `paper.title, paper.abstract`
- `drug.name, drug.aliases`
- `clinical_trial.title`

---

## Schema Versioning

The schema version follows semver and is stored as a graph property:

```cypher
MERGE (meta:_SchemaMeta {key: "schema"})
SET meta.version = "2.0.0",
    meta.updated_at = datetime()
```

Breaking changes increment the major version. New node/edge types increment the minor version. Property additions increment the patch version. Migrations are handled by the `GraphBuilder` during the `indexes` phase.
