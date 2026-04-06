import React, { useState } from "react";
import {
  Database,
  Search,
  Globe,
  Server,
  CheckCircle,
  AlertTriangle,
  RefreshCw,
  ExternalLink,
  Settings,
} from "lucide-react";

/* ── demo data ───────────────────────────────────────────── */

const DATA_SOURCES = [
  { name: "CIViC", category: "Evidence", url: "https://civicdb.org", records: "8,432", lastSync: "2h ago", status: "connected" as const, description: "Clinical Interpretations of Variants in Cancer", api: "REST v2" },
  { name: "OncoKB", category: "Evidence", url: "https://oncokb.org", records: "6,891", lastSync: "4h ago", status: "connected" as const, description: "Precision Oncology Knowledge Base (MSK)", api: "REST v1" },
  { name: "ClinVar", category: "Genomic", url: "https://ncbi.nlm.nih.gov/clinvar", records: "2.1M", lastSync: "1d ago", status: "connected" as const, description: "NCBI archive of variant-condition relationships", api: "E-Utilities" },
  { name: "gnomAD", category: "Genomic", url: "https://gnomad.broadinstitute.org", records: "800M+", lastSync: "7d ago", status: "connected" as const, description: "Genome Aggregation Database — population frequencies", api: "GraphQL" },
  { name: "ClinicalTrials.gov", category: "Trials", url: "https://clinicaltrials.gov", records: "487K", lastSync: "12h ago", status: "connected" as const, description: "US National Library of Medicine trial registry", api: "REST v2" },
  { name: "PubMed", category: "Literature", url: "https://pubmed.ncbi.nlm.nih.gov", records: "36M+", lastSync: "6h ago", status: "connected" as const, description: "Biomedical literature database", api: "E-Utilities" },
  { name: "UniProt", category: "Protein", url: "https://uniprot.org", records: "570K", lastSync: "3d ago", status: "connected" as const, description: "Protein sequence and function database", api: "REST" },
  { name: "AlphaFold DB", category: "Structural", url: "https://alphafold.ebi.ac.uk", records: "200M+", lastSync: "14d ago", status: "connected" as const, description: "AI-predicted protein structures", api: "REST" },
  { name: "ChEMBL", category: "Drug", url: "https://ebi.ac.uk/chembl", records: "2.4M", lastSync: "5d ago", status: "connected" as const, description: "Bioactivity data for drug-like molecules", api: "REST" },
  { name: "DrugBank", category: "Drug", url: "https://drugbank.com", records: "16K", lastSync: "30d ago", status: "stale" as const, description: "Comprehensive drug and drug target database", api: "REST v1" },
  { name: "Reactome", category: "Pathway", url: "https://reactome.org", records: "2,700", lastSync: "7d ago", status: "connected" as const, description: "Curated biological pathway database", api: "REST" },
  { name: "COSMIC", category: "Genomic", url: "https://cancer.sanger.ac.uk/cosmic", records: "38M", lastSync: "14d ago", status: "connected" as const, description: "Catalogue of Somatic Mutations in Cancer", api: "REST" },
  { name: "TCGA (GDC)", category: "Genomic", url: "https://portal.gdc.cancer.gov", records: "84K", lastSync: "3d ago", status: "connected" as const, description: "NCI Genomic Data Commons (TCGA, TARGET)", api: "REST v1" },
  { name: "Orphanet", category: "Rare Disease", url: "https://orpha.net", records: "6,142", lastSync: "7d ago", status: "connected" as const, description: "Rare disease and orphan drug reference portal", api: "REST" },
  { name: "SEER", category: "Registry", url: "https://seer.cancer.gov", records: "42K ACC", lastSync: "30d ago", status: "stale" as const, description: "NCI Surveillance, Epidemiology, and End Results", api: "API (limited)" },
];

const CATEGORIES = [...new Set(DATA_SOURCES.map((s) => s.category))];

export default function DataSourceBrowserPage() {
  const [search, setSearch] = useState("");
  const [categoryFilter, setCategoryFilter] = useState<string>("all");

  const filtered = DATA_SOURCES.filter(
    (s) =>
      (categoryFilter === "all" || s.category === categoryFilter) &&
      (s.name.toLowerCase().includes(search.toLowerCase()) || s.description.toLowerCase().includes(search.toLowerCase()))
  );

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-neutral-900">Data Source Browser</h1>
          <p className="text-sm text-neutral-500 mt-1">Manage all external data source connections, APIs, and sync status</p>
        </div>
      </div>

      <div className="grid grid-cols-4 gap-3">
        {[
          { label: "Total Sources", value: DATA_SOURCES.length.toString() },
          { label: "Connected", value: DATA_SOURCES.filter((s) => s.status === "connected").length.toString() },
          { label: "Stale (>14d)", value: DATA_SOURCES.filter((s) => s.status === "stale").length.toString() },
          { label: "Categories", value: CATEGORIES.length.toString() },
        ].map((k) => (
          <div key={k.label} className="p-3 rounded-lg border border-neutral-200 text-center">
            <p className="text-xl font-bold text-neutral-900">{k.value}</p>
            <p className="text-[10px] text-neutral-500">{k.label}</p>
          </div>
        ))}
      </div>

      <div className="flex gap-2 items-center">
        <div className="relative flex-1">
          <Search className="absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-neutral-400" />
          <input value={search} onChange={(e) => setSearch(e.target.value)} placeholder="Search data sources..." className="w-full pl-10 pr-3 py-2 rounded-lg border border-neutral-200 text-sm focus:outline-none focus:border-neutral-900" />
        </div>
        <div className="flex gap-1">
          <button onClick={() => setCategoryFilter("all")} className={`px-3 py-2 rounded-lg text-xs font-medium ${categoryFilter === "all" ? "bg-neutral-900 text-white" : "bg-neutral-100 text-neutral-600 hover:bg-neutral-200"}`}>All</button>
          {CATEGORIES.map((c) => (
            <button key={c} onClick={() => setCategoryFilter(c)} className={`px-3 py-2 rounded-lg text-xs font-medium ${categoryFilter === c ? "bg-neutral-900 text-white" : "bg-neutral-100 text-neutral-600 hover:bg-neutral-200"}`}>{c}</button>
          ))}
        </div>
      </div>

      <div className="space-y-2">
        {filtered.map((s) => (
          <div key={s.name} className="flex items-center gap-4 p-4 rounded-lg border border-neutral-200 hover:bg-neutral-50 transition-colors">
            <div className={`w-2.5 h-2.5 rounded-full flex-shrink-0 ${s.status === "connected" ? "bg-neutral-900" : "bg-neutral-400"}`} />
            <div className="flex-1">
              <div className="flex items-center gap-2 mb-0.5">
                <span className="text-sm font-semibold text-neutral-900">{s.name}</span>
                <span className="text-[10px] px-1.5 py-0.5 rounded bg-neutral-100 text-neutral-600">{s.category}</span>
                <span className="text-[10px] px-1.5 py-0.5 rounded bg-neutral-100 text-neutral-500">{s.api}</span>
              </div>
              <p className="text-[10px] text-neutral-500">{s.description}</p>
            </div>
            <div className="text-right flex-shrink-0">
              <p className="text-sm font-bold text-neutral-900">{s.records}</p>
              <p className="text-[10px] text-neutral-400">records</p>
            </div>
            <div className="text-right flex-shrink-0 w-20">
              <p className={`text-[10px] font-bold ${s.status === "connected" ? "text-neutral-700" : "text-neutral-400"}`}>{s.status}</p>
              <p className="text-[10px] text-neutral-400">{s.lastSync}</p>
            </div>
            <button className="p-1.5 rounded hover:bg-neutral-100"><RefreshCw className="h-3.5 w-3.5 text-neutral-400" /></button>
            <button className="p-1.5 rounded hover:bg-neutral-100"><Settings className="h-3.5 w-3.5 text-neutral-400" /></button>
          </div>
        ))}
      </div>
    </div>
  );
}
