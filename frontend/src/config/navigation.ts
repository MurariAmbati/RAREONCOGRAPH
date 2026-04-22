import type { LucideIcon } from "lucide-react";
import {
  LayoutDashboard,
  FlaskConical,
  Globe,
  Network,
  FileSearch,
  Package,
  BookOpen,
  BarChart3,
  PersonStanding,
  Pill,
  Zap,
  GitBranch,
  ArrowRightLeft,
  ShieldCheck,
  Layers,
  Route,
  Microscope,
  Grid3X3,
  Clock,
  MessageSquare,
  Stethoscope,
  Heart,
  Baby,
  Database,
  Activity,
  Server,
  Brain,
  Settings,
  ClipboardList,
  Shield,
  TreePine,
} from "lucide-react";

export interface NavItem {
  id: string;
  to: string;
  label: string;
  section: string;
  icon: LucideIcon;
  keywords?: string;
  role?: string[];
}

export interface NavSection {
  title: string;
  items: NavItem[];
}

export const NAV_SECTIONS: NavSection[] = [
  {
    title: "Core",
    items: [
      { id: "dash", to: "/", label: "Dashboard", section: "Navigation", icon: LayoutDashboard, keywords: "home overview" },
      { id: "cases", to: "/cases", label: "Case Analysis", section: "Navigation", icon: FlaskConical, keywords: "patient molecular" },
      { id: "constellation", to: "/constellation", label: "Constellation View", section: "Navigation", icon: Globe, keywords: "3d stars analog" },
      { id: "graph", to: "/graph", label: "Graph Explorer", section: "Navigation", icon: Network, keywords: "knowledge network cytoscape" },
      { id: "evidence", to: "/evidence", label: "Evidence Explorer", section: "Navigation", icon: FileSearch, keywords: "tier search" },
      { id: "disease", to: "/disease-packs", label: "Disease Packs", section: "Navigation", icon: Package, keywords: "rare cancer pack" },
      { id: "lit", to: "/literature", label: "Literature Search", section: "Navigation", icon: BookOpen, keywords: "pubmed paper publication" },
      { id: "bench", to: "/benchmarks", label: "Benchmarks", section: "Navigation", icon: BarChart3, keywords: "accuracy metrics performance" },
    ],
  },
  {
    title: "Analysis",
    items: [
      { id: "digital-twin", to: "/digital-twin", label: "Digital Twin", section: "Analysis", icon: PersonStanding, keywords: "simulation virtual patient" },
      { id: "drug-synergy", to: "/drug-synergy", label: "Drug Synergy", section: "Analysis", icon: Pill, keywords: "combination therapy bliss loewe" },
      { id: "variant-effect", to: "/variant-effect", label: "Variant Effect", section: "Analysis", icon: Zap, keywords: "mutation vep pathogenicity" },
      { id: "causal-inference", to: "/causal-inference", label: "Causal Inference", section: "Analysis", icon: GitBranch, keywords: "dag treatment effect" },
      { id: "transfer", to: "/transfer-analysis", label: "Transfer Analysis", section: "Analysis", icon: ArrowRightLeft, keywords: "disease analog similarity" },
      { id: "immune", to: "/immune-profile", label: "Immune Profile", section: "Analysis", icon: ShieldCheck, keywords: "tcr neoantigen microenvironment" },
      { id: "omics", to: "/multi-omics", label: "Multi-Omics", section: "Analysis", icon: Layers, keywords: "mofa integration methylation" },
      { id: "pathways", to: "/pathways", label: "Pathway Explorer", section: "Analysis", icon: Route, keywords: "wnt signaling" },
    ],
  },
  {
    title: "Omics",
    items: [
      { id: "temporal", to: "/temporal-evolution", label: "Temporal Evolution", section: "Omics", icon: Clock, keywords: "ctdna clonal serial biopsy" },
      { id: "singlecell", to: "/single-cell", label: "Single Cell", section: "Omics", icon: Microscope, keywords: "umap scRNA cell type" },
      { id: "spatial", to: "/spatial-transcriptomics", label: "Spatial Transcriptomics", section: "Omics", icon: Grid3X3, keywords: "visium slide tissue" },
    ],
  },
  {
    title: "Clinical",
    items: [
      { id: "trials", to: "/clinical-trials", label: "Clinical Trials", section: "Clinical", icon: Stethoscope, keywords: "nct match eligibility" },
      { id: "aichat", to: "/ai-chat", label: "AI Chat", section: "Clinical", icon: MessageSquare, keywords: "copilot llm assistant" },
      { id: "rwe", to: "/real-world-evidence", label: "Real-World Evidence", section: "Clinical", icon: Heart, keywords: "registry survival synthetic" },
      { id: "peds", to: "/pediatric-oncology", label: "Pediatric Oncology", section: "Clinical", icon: Baby, keywords: "children pediatric" },
    ],
  },
  {
    title: "Platform",
    items: [
      { id: "ontology", to: "/ontology-browser", label: "Ontology Browser", section: "Platform", icon: TreePine, keywords: "oncotree icd snomed" },
      { id: "datasrc", to: "/data-sources", label: "Data Sources", section: "Platform", icon: Database, keywords: "civic oncoKB clinvar" },
      { id: "pipelines", to: "/pipeline-monitor", label: "Pipelines", section: "Platform", icon: Activity, keywords: "workflow jobs status" },
      { id: "fl", to: "/federated-learning", label: "Federated Learning", section: "Platform", icon: Server, keywords: "privacy institution training" },
      { id: "models", to: "/model-management", label: "Model Management", section: "Platform", icon: Brain, keywords: "distillation quantization deploy" },
    ],
  },
  {
    title: "Admin",
    items: [
      { id: "settings", to: "/settings", label: "Settings", section: "Admin", icon: Settings, keywords: "profile preferences" },
      { id: "audit", to: "/audit-log", label: "Audit Log", section: "Admin", icon: ClipboardList, keywords: "activity history" },
      { id: "admin", to: "/admin", label: "Admin Panel", section: "Admin", icon: Shield, keywords: "system users manage", role: ["admin"] },
    ],
  },
];

export const NAV_ITEMS = NAV_SECTIONS.flatMap((section) => section.items);

export const breadcrumbLabelMap: Record<string, string> = {
  "": "Dashboard",
  ...Object.fromEntries(NAV_ITEMS.map((item) => [item.to.replace(/^\//, ""), item.label])),
};
