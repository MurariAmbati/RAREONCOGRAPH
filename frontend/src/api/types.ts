/* ────────────────────────────────────────────────────────────
   RareOncoGraph – shared TypeScript types mirroring backend
   ────────────────────────────────────────────────────────── */

/* ── Core enumerations ───────────────────────────────────── */

export type EvidenceTier = "I" | "II" | "III" | "IV";

export type AnalogType =
  | "molecular"
  | "clinical"
  | "pathway"
  | "therapeutic"
  | "epidemiologic"
  | "histologic";

export type AnalysisStatus =
  | "pending"
  | "running"
  | "completed"
  | "failed"
  | "cancelled";

export type NodeType =
  | "gene"
  | "variant"
  | "disease"
  | "drug"
  | "pathway"
  | "clinical_trial"
  | "publication"
  | "phenotype"
  | "biomarker";

export type EdgeType =
  | "mutation_in"
  | "targets"
  | "treats"
  | "associated_with"
  | "analog_of"
  | "participates_in"
  | "published_in"
  | "has_phenotype"
  | "biomarker_for"
  | "similar_to";

/* ── Molecular data ──────────────────────────────────────── */

export interface Mutation {
  gene: string;
  variant: string;
  hgvs_p?: string;
  hgvs_c?: string;
  vaf?: number;
  classification?: string;
  consequence?: string;
}

export interface CopyNumberVariation {
  gene: string;
  type: "amplification" | "deletion" | "gain" | "loss";
  log2_ratio?: number;
  copies?: number;
}

export interface Fusion {
  gene_5prime: string;
  gene_3prime: string;
  breakpoint_5prime?: string;
  breakpoint_3prime?: string;
  in_frame?: boolean;
}

export interface ExpressionValue {
  gene: string;
  z_score: number;
  percentile?: number;
  source?: string;
}

export interface MolecularProfile {
  mutations: Mutation[];
  cnvs: CopyNumberVariation[];
  fusions: Fusion[];
  expression: ExpressionValue[];
  tmb?: number;
  msi_status?: "MSS" | "MSI-L" | "MSI-H";
}

/* ── Clinical data ───────────────────────────────────────── */

export interface ClinicalFeatures {
  age_at_diagnosis?: number;
  sex?: "male" | "female" | "other";
  stage?: string;
  grade?: string;
  site_of_disease?: string;
  histology?: string;
  prior_treatments?: string[];
  performance_status?: number;
  metastatic_sites?: string[];
}

export interface DiseaseIdentity {
  name: string;
  oncotree_code?: string;
  ncit_code?: string;
  orphanet_id?: string;
  seer_code?: string;
  display_name: string;
}

/* ── Case ────────────────────────────────────────────────── */

export interface Case {
  id: string;
  patient_id?: string;
  disease: DiseaseIdentity;
  molecular_profile: MolecularProfile;
  clinical_features: ClinicalFeatures;
  status: AnalysisStatus;
  created_at: string;
  updated_at: string;
  summary?: string;
}

export interface CaseCreatePayload {
  disease: Partial<DiseaseIdentity>;
  molecular_profile: Partial<MolecularProfile>;
  clinical_features: Partial<ClinicalFeatures>;
  patient_id?: string;
}

export interface CaseListItem {
  id: string;
  patient_id?: string;
  disease_name: string;
  oncotree_code?: string;
  status: AnalysisStatus;
  created_at: string;
  biomarker_count: number;
}

/* ── Transfer / analog results ───────────────────────────── */

export interface AnalogResult {
  disease?: DiseaseIdentity;
  disease_name?: string;
  oncotree_code?: string;
  analog_type?: AnalogType;
  similarity_score?: number;
  similarity?: number;
  confidence?: number;
  evidence_count?: number;
  shared_drivers?: string[];
  shared_pathways?: string[];
  therapeutic_overlap?: string[];
  rationale?: string;
  tier?: EvidenceTier;
}

export interface TransferHypothesis {
  id: string;
  source_analog: DiseaseIdentity;
  hypothesis_type: "drug" | "biomarker" | "mechanism" | "trial";
  description: string;
  confidence: number;
  supporting_evidence: Evidence[];
}

export interface TransferResult {
  case_id: string;
  analogs: AnalogResult[];
  hypotheses: TransferHypothesis[];
  confidence_summary: {
    mean: number;
    min: number;
    max: number;
    tier_distribution: Record<EvidenceTier, number>;
  };
  run_at: string;
}

/* ── Evidence ────────────────────────────────────────────── */

export interface Evidence {
  id: string;
  statement?: string;
  tier: EvidenceTier;
  source: string;
  source_url?: string;
  source_id?: string;
  gene?: string;
  variant?: string;
  drug?: string;
  disease?: string;
  direction: "supports" | "refutes" | "neutral" | "does_not_support";
  significance?: string;
  description?: string;
  publication_id?: string;
  publication_title?: string;
  publication_year?: number;
  score?: number;
}

export interface EvidenceSearchParams {
  gene?: string;
  variant?: string;
  drug?: string;
  disease?: string;
  tier?: EvidenceTier;
  source?: string;
  page?: number;
  page_size?: number;
}

/* ── Graph ───────────────────────────────────────────────── */

export interface GraphNode {
  id: string;
  label: string;
  type: NodeType;
  properties: Record<string, unknown>;
  degree?: number;
  score?: number;
}

export interface GraphEdge {
  id: string;
  source: string;
  target: string;
  type: EdgeType;
  weight?: number;
  evidence_tier?: EvidenceTier;
  properties?: Record<string, unknown>;
}

export interface GraphData {
  nodes: GraphNode[];
  edges: GraphEdge[];
  metadata?: {
    node_count: number;
    edge_count: number;
    density: number;
  };
}

export interface GraphQuery {
  center_id?: string;
  center_type?: NodeType;
  depth?: number;
  node_types?: NodeType[];
  edge_types?: EdgeType[];
  min_evidence_tier?: EvidenceTier;
  limit?: number;
}

/* ── Disease packs ───────────────────────────────────────── */

export interface DiseasePack {
  id: string;
  disease?: DiseaseIdentity;
  name?: string;
  oncotree_code?: string;
  description?: string;
  synonyms?: string[];
  drivers?: DriverGene[];
  driver_genes?: DriverGene[];
  therapeutics: Therapeutic[];
  analogs: AnalogResult[];
  molecular_subtypes: MolecularSubtype[];
  incidence?: number;
  median_age?: number;
  five_year_survival?: number;
  updated_at?: string;
}

export interface DriverGene {
  gene: string;
  alteration_type?: string;
  role?: string;
  frequency: number;
  actionable?: boolean;
  tier: EvidenceTier;
}

export interface Therapeutic {
  drug: string;
  target?: string;
  mechanism?: string;
  approval_status: "approved" | "clinical_trial" | "preclinical" | "off_label" | "trial";
  evidence_tier?: EvidenceTier;
  tier?: EvidenceTier;
  response_rate?: number;
  diseases?: string[];
}

export interface MolecularSubtype {
  name: string;
  frequency?: number;
  prevalence?: number;
  description?: string;
  defining_features: string[];
  prognosis?: string;
}

/* ── Literature ──────────────────────────────────────────── */

export interface Publication {
  id?: string;
  pmid?: string;
  doi?: string;
  title: string;
  authors: string[];
  journal: string;
  year: number;
  abstract?: string;
  relevance_score?: number;
  tier?: EvidenceTier;
  annotations?: Annotation[];
}

export interface Annotation {
  type: string;
  text: string;
  start?: number;
  end?: number;
  normalized_id?: string;
}

export interface LiteratureSearchParams {
  query?: string;
  gene?: string;
  drug?: string;
  genes?: string[];
  diseases?: string[];
  drugs?: string[];
  year_min?: number;
  year_max?: number;
  year_from?: number;
  year_to?: number;
  page?: number;
  page_size?: number;
}

/* ── Benchmarks ──────────────────────────────────────────── */

export interface BenchmarkMetric {
  name: string;
  value: number;
  unit?: string;
  baseline?: number;
  delta?: number;
}

export interface BenchmarkRun {
  id: string;
  name?: string;
  suite?: string;
  status?: string;
  timestamp?: string;
  created_at?: string;
  duration_seconds?: number;
  metrics: Record<string, number>;
  config: Record<string, unknown>;
}

export interface BenchmarkComparison {
  metric: string;
  runs: { run_id: string; value: number; timestamp: string }[];
}

/* ── Ontology search ─────────────────────────────────────── */

export interface OntologyTerm {
  id: string;
  code: string;
  name: string;
  source: "oncotree" | "ncit" | "orphanet" | "seer";
  parent?: string;
  synonyms: string[];
}

/* ── Pagination wrapper ──────────────────────────────────── */

export interface PaginatedResponse<T> {
  items: T[];
  total: number;
  page: number;
  page_size: number;
  pages: number;
}

/* ── System health ───────────────────────────────────────── */

export interface SystemHealth {
  status: "healthy" | "degraded" | "down";
  version: string;
  uptime_seconds: number;
  components: {
    name: string;
    status: "up" | "down";
    latency_ms: number;
  }[];
}

/* ── Notifications ───────────────────────────────────────── */

export interface Notification {
  id: string;
  type: "info" | "success" | "warning" | "error";
  title: string;
  message?: string;
  timestamp: string;
  read: boolean;
}

/* ── Autocomplete suggestion ─────────────────────────────── */

export interface SearchSuggestion {
  type: "gene" | "disease" | "drug" | "variant";
  value: string;
  label: string;
  description?: string;
}
