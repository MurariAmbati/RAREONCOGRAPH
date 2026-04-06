# Data Sources

RareOncoGraph integrates 25+ biomedical data sources spanning disease ontologies, genomic databases, evidence repositories, literature archives, preclinical models, and clinical trial registries.

---

## 1. Disease Ontologies

### 1.1 OncoTree

- **URL**: https://oncotree.info
- **API**: `https://oncotree.info/api/`
- **Data types**: Hierarchical cancer classification (tissue → cancer type → subtype)
- **Access**: Public, no key required
- **Rate limit**: None documented; courtesy limit of 10 req/s
- **Update frequency**: ~Quarterly
- **Used for**: Primary disease classification backbone; ~800 tumour types in hierarchy

### 1.2 NCI Thesaurus (NCIt)

- **URL**: https://ncithesaurus.nci.nih.gov
- **API**: OWL/RDF download or SPARQL endpoint `https://sparql.ncithesaurus.nci.nih.gov/`
- **Data types**: Cancer concept codes, synonyms, parent–child relations, definitions
- **Access**: Public
- **Rate limit**: No explicit limit
- **Update frequency**: Monthly
- **Used for**: Cross-ontology mapping, cancer term normalization, rare-cancer flag annotation

### 1.3 Orphanet

- **URL**: https://www.orpha.net
- **API**: Orphadata downloads `https://www.orphadata.com/`, REST API `https://api.orphacode.org/`
- **Data types**: Rare disease classifications (ORPHAcodes), prevalence data, gene–disease associations
- **Access**: Public; registration required for bulk download
- **Rate limit**: 60 requests/minute for REST API
- **Update frequency**: Semi-annual
- **Used for**: Rare disease identification, prevalence estimates, gene association lists

### 1.4 SEER Rare Cancer Definitions

- **URL**: https://seer.cancer.gov
- **API**: CSV/Excel download; no REST API
- **Data types**: Rare cancer classifications using RARECARE methodology, Tier 1/Tier 2 groupings
- **Access**: Public
- **Rate limit**: N/A (static files)
- **Update frequency**: Annual (with SEER data releases)
- **Used for**: Definitive rare-cancer labelling, incidence thresholds (<15/100K/yr)

---

## 2. Genomic Databases

### 2.1 GDC / TCGA

- **URL**: https://portal.gdc.cancer.gov
- **API**: `https://api.gdc.cancer.gov`
- **Data types**: Somatic mutations (MAF), copy-number variations, gene expression (FPKM/TPM), clinical metadata, methylation
- **Access**: Open access (some controlled access requires dbGaP)
- **Rate limit**: 10 req/s (recommended)
- **Update frequency**: Rolling (new studies added periodically)
- **Used for**: Primary genomic data for 10 TCGA rare-cancer studies + 22 common-cancer donor anchors

### 2.2 cBioPortal

- **URL**: https://www.cbioportal.org
- **API**: `https://www.cbioportal.org/api/` (Swagger documented)
- **Data types**: Somatic mutations, CNAs, RPPA, mRNA/protein expression, clinical data across 300+ studies
- **Access**: Public
- **Rate limit**: 10 req/s
- **Update frequency**: Quarterly
- **Used for**: Cross-validation of TCGA findings, expanded variant frequencies, additional study cohorts

### 2.3 AACR GENIE

- **URL**: https://www.aacr.org/professionals/research/aacr-project-genie/
- **API**: Synapse download (`https://www.synapse.org/#!Synapse:syn7222066`)
- **Data types**: Targeted panel sequencing (mutations, fusions, CNAs), clinical metadata
- **Access**: Requires Synapse account + data use agreement
- **Rate limit**: N/A (bulk download)
- **Update frequency**: Bi-annual releases
- **Used for**: Real-world variant frequencies across multiple institutions, rare-cancer variant discovery

---

## 3. Pediatric Databases

### 3.1 TARGET

- **URL**: https://ocg.cancer.gov/programs/target
- **API**: Via GDC API (`project_id = TARGET-*`)
- **Data types**: WGS/WES mutations, expression, clinical for pediatric cancers
- **Access**: Mix of open and controlled (dbGaP phs000218)
- **Rate limit**: Same as GDC
- **Update frequency**: Rolling
- **Used for**: Neuroblastoma, Wilms, osteosarcoma, paediatric AML/ALL, rhabdoid tumour

### 3.2 St. Jude Cloud

- **URL**: https://www.stjude.cloud
- **API**: REST API for metadata; data download via platform
- **Data types**: WGS, WES, RNA-seq, clinical, for paediatric cancers
- **Access**: Data access agreement required
- **Rate limit**: Rate-limited by platform
- **Update frequency**: Continuous
- **Used for**: Extended paediatric genomic coverage beyond TARGET

### 3.3 OpenPBTA / OpenPedCan

- **URL**: https://github.com/AlexsLemowornade/OpenPBTA-analysis
- **API**: Direct data download from CAVATICA/S3
- **Data types**: Harmonized paediatric brain tumour genomics (mutations, fusions, expression, CNVs)
- **Access**: Public (open data)
- **Rate limit**: N/A
- **Update frequency**: Release-based
- **Used for**: Paediatric brain tumour molecular signatures, validation cohort

### 3.4 PCDC (Pediatric Cancer Data Commons)

- **URL**: https://commons.cri.uchicago.edu/pcdc/
- **API**: GraphQL API
- **Data types**: Harmonized clinical data across paediatric cancer consortia
- **Access**: Public metadata; controlled patient-level
- **Rate limit**: 10 req/s
- **Update frequency**: Quarterly
- **Used for**: Paediatric clinical outcome data, treatment response annotations

---

## 4. Evidence Databases

### 4.1 CIViC (Clinical Interpretations of Variants in Cancer)

- **URL**: https://civicdb.org
- **API**: `https://civicdb.org/api/graphql` (GraphQL)
- **Data types**: Expert-curated variant interpretations: gene–variant–disease–evidence statements with AMP tier, evidence direction, drugs, PubMed references
- **Access**: Public (CC0 license)
- **Rate limit**: 10 req/s
- **Update frequency**: Continuous (community curation)
- **Used for**: Gold-standard clinical evidence, AMP tier labels, transfer evidence grounding

### 4.2 ClinVar

- **URL**: https://www.ncbi.nlm.nih.gov/clinvar/
- **API**: E-utilities + FTP bulk download
- **Data types**: Germline and somatic variant clinical significance, submitter assertions
- **Access**: Public
- **Rate limit**: 3 req/s without API key, 10 with
- **Update frequency**: Weekly
- **Used for**: Variant pathogenicity annotations, germline predisposition markers

### 4.3 ClinGen

- **URL**: https://clinicalgenome.org
- **API**: `https://erepo.clinicalgenome.org/evrepo/api/`
- **Data types**: Gene–disease validity, variant curation, dosage sensitivity
- **Access**: Public
- **Rate limit**: 5 req/s
- **Update frequency**: Continuous
- **Used for**: Gene–disease clinical validity scores, oncogenicity assertions

### 4.4 MetaKB (VICC)

- **URL**: https://search.cancervariants.org
- **API**: `https://search.cancervariants.org/api/v1/`
- **Data types**: Harmonized variant interpretations aggregating CIViC, OncoKB, MolecularMatch, CGI, Jax-CKB, PMKB
- **Access**: Public
- **Rate limit**: 10 req/s
- **Update frequency**: Bi-monthly
- **Used for**: Multi-source evidence harmonization, comprehensive variant interpretation coverage

---

## 5. Literature Sources

### 5.1 PubMed / MEDLINE

- **URL**: https://pubmed.ncbi.nlm.nih.gov
- **API**: `https://eutils.ncbi.nlm.nih.gov/entrez/eutils/` (E-utilities)
- **Data types**: Article abstracts, MeSH terms, author lists, publication dates, PubMed IDs
- **Access**: Public; API key recommended
- **Rate limit**: 3 req/s without key, 10 with key
- **Update frequency**: Daily
- **Used for**: Primary literature search, article metadata, NER-based gene–disease mining

### 5.2 Europe PMC

- **URL**: https://europepmc.org
- **API**: `https://www.ebi.ac.uk/europepmc/webservices/rest/`
- **Data types**: Full-text articles (where available), annotations, text-mined terms, citation graphs
- **Access**: Public
- **Rate limit**: 10 req/s
- **Update frequency**: Daily
- **Used for**: Full-text access, text-mined entity annotations, European publication coverage

### 5.3 LitVar

- **URL**: https://www.ncbi.nlm.nih.gov/research/litvar2/
- **API**: `https://www.ncbi.nlm.nih.gov/research/litvar2-api/`
- **Data types**: Pre-mined variant–publication associations from PubMed
- **Access**: Public
- **Rate limit**: 3 req/s
- **Update frequency**: Monthly
- **Used for**: Pre-computed variant mentions in literature, rapid evidence lookup per variant

---

## 6. Preclinical Databases

### 6.1 DepMap / CCLE

- **URL**: https://depmap.org/portal/
- **API**: `https://depmap.org/portal/api/` + bulk CSV downloads
- **Data types**: CRISPR gene-effect scores (Chronos), drug sensitivity (PRISM), expression, mutations, CNAs across 1800+ cell lines
- **Access**: Public (CC BY 4.0)
- **Rate limit**: Rate-limited per-session
- **Update frequency**: Quarterly releases (e.g., 24Q4)
- **Used for**: Identifying gene dependencies in rare-cancer cell lines, drug sensitivity predictions, preclinical evidence tier

### 6.2 PDC (Proteomics Data Commons)

- **URL**: https://pdc.cancer.gov
- **API**: GraphQL API
- **Data types**: Proteomic data (mass spec) for CPTAC and other cancer proteomics studies
- **Access**: Public (open data)
- **Rate limit**: 5 req/s
- **Update frequency**: Release-based
- **Used for**: Proteomic validation of genomic findings, protein-level biomarker identification

---

## 7. Clinical Trial Registries

### 7.1 ClinicalTrials.gov

- **URL**: https://clinicaltrials.gov
- **API**: `https://clinicaltrials.gov/api/v2/` (v2 REST)
- **Data types**: Trial records: NCT ID, conditions, interventions, eligibility, status, results
- **Access**: Public
- **Rate limit**: 5 req/s recommended
- **Update frequency**: Daily
- **Used for**: Active trials for rare cancers, trial-matching for case analysis, treatment landscape overview

---

## Data Source Summary Table

| # | Source | Category | API Type | Auth | Rate Limit | License |
|---|--------|----------|----------|------|------------|---------|
| 1 | OncoTree | Ontology | REST | None | ~10/s | Custom/Open |
| 2 | NCIt | Ontology | SPARQL/OWL | None | None | Public |
| 3 | Orphanet | Ontology | REST/Download | Optional | 60/min | CC BY 4.0 |
| 4 | SEER | Ontology | Download | None | N/A | Public |
| 5 | GDC/TCGA | Genomic | REST | Optional (dbGaP) | 10/s | Open/Controlled |
| 6 | cBioPortal | Genomic | REST | None | 10/s | Open |
| 7 | GENIE | Genomic | Synapse | DUA | N/A | DUA |
| 8 | TARGET | Pediatric | GDC API | dbGaP | 10/s | Open/Controlled |
| 9 | St. Jude | Pediatric | Platform | DAA | Platform | DAA |
| 10 | OpenPBTA | Pediatric | Download | None | N/A | Open |
| 11 | PCDC | Pediatric | GraphQL | Optional | 10/s | Open/Controlled |
| 12 | CIViC | Evidence | GraphQL | None | 10/s | CC0 |
| 13 | ClinVar | Evidence | E-utils/FTP | API key | 3-10/s | Public |
| 14 | ClinGen | Evidence | REST | None | 5/s | Open |
| 15 | MetaKB | Evidence | REST | None | 10/s | Open |
| 16 | PubMed | Literature | E-utils | API key | 3-10/s | Public |
| 17 | Europe PMC | Literature | REST | None | 10/s | Open |
| 18 | LitVar | Literature | REST | None | 3/s | Public |
| 19 | DepMap/CCLE | Preclinical | REST/Download | None | Session | CC BY 4.0 |
| 20 | PDC | Preclinical | GraphQL | None | 5/s | Open |
| 21 | ClinicalTrials.gov | Trials | REST (v2) | None | 5/s | Public |
| 22 | MSigDB | Pathway | Download | Registration | N/A | CC BY 4.0 |
| 23 | Reactome | Pathway | REST | None | 10/s | CC0 |
| 24 | KEGG | Pathway | REST | Academic | 10/s | Academic |
| 25 | UniProt | Protein | REST | None | 10/s | CC BY 4.0 |

---

## Data Freshness & Update Strategy

| Category | Strategy | Frequency |
|----------|----------|-----------|
| Ontologies | Full reload on release | Quarterly |
| TCGA/GDC genomic | Incremental (new files only) | Monthly |
| Evidence (CIViC, ClinVar) | Incremental delta fetch (`--since`) | Weekly |
| Literature | Scheduled query + new PMID monitoring | Daily |
| Preclinical (DepMap) | Full reload per release | Quarterly |
| Clinical trials | Incremental (status change monitoring) | Weekly |
| Similarity edges | Recomputed after any data update | On demand |
