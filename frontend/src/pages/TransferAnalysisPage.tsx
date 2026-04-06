import React, { useState } from "react";
import {
  ArrowLeftRight,
  Target,
  Dna,
  BarChart3,
  CheckCircle,
  AlertTriangle,
  Lightbulb,
  Search,
  Play,
  Layers,
} from "lucide-react";
import { RadarChart, PolarGrid, PolarAngleAxis, PolarRadiusAxis, Radar, ResponsiveContainer, Tooltip, BarChart, Bar, XAxis, YAxis, CartesianGrid } from "recharts";

/* ── demo data ───────────────────────────────────────────── */

const DONORS = [
  { disease: "Hepatocellular Carcinoma", code: "HCC", similarity: 0.78, type: "molecular", sharedDrivers: ["TP53", "CTNNB1", "Wnt pathway"], sharedPathways: ["Wnt/β-catenin", "p53 signaling", "Cell cycle"], therapeuticOverlap: ["Sorafenib", "Lenvatinib", "Atezolizumab"], evidenceCount: 42, tier: "I" as const },
  { disease: "Pheochromocytoma", code: "PHEO", similarity: 0.65, type: "clinical", sharedDrivers: ["Adrenal origin", "Catecholamine pathway", "SDHB"], sharedPathways: ["HIF signaling", "Catecholamine metabolism"], therapeuticOverlap: ["Temozolomide", "Sunitinib"], evidenceCount: 18, tier: "II" as const },
  { disease: "Soft Tissue Sarcoma", code: "STS", similarity: 0.61, type: "therapeutic", sharedDrivers: ["MDM2 amplification", "CDK4 pathway"], sharedPathways: ["p53 signaling", "RB pathway"], therapeuticOverlap: ["MDM2 inhibitors", "CDK4/6 inhibitors", "Doxorubicin"], evidenceCount: 31, tier: "II" as const },
  { disease: "Ovarian Carcinoma (HGSC)", code: "OV", similarity: 0.52, type: "molecular", sharedDrivers: ["TP53", "BRCA pathway"], sharedPathways: ["p53 signaling", "DNA damage response", "Homologous recombination"], therapeuticOverlap: ["Platinum agents", "PARP inhibitors"], evidenceCount: 56, tier: "I" as const },
  { disease: "Uterine Carcinosarcoma", code: "UCS", similarity: 0.48, type: "histologic", sharedDrivers: ["TP53", "PIK3CA"], sharedPathways: ["p53 signaling", "PI3K/AKT/mTOR"], therapeuticOverlap: ["Pembrolizumab", "Lenvatinib"], evidenceCount: 12, tier: "III" as const },
];

const HYPOTHESES = [
  { id: "h1", type: "drug" as const, description: "MDM2 inhibitor (milademetan) may restore p53 tumor suppressor function in ACC with TP53 GOF + MDM2 amplification", source: "STS analog", confidence: 0.78, tier: "II", status: "active" as const },
  { id: "h2", type: "biomarker" as const, description: "CTNNB1 S45F mutation may serve as predictive biomarker for Wnt pathway inhibitor response, transferred from HCC data", source: "HCC analog", confidence: 0.72, tier: "II", status: "active" as const },
  { id: "h3", type: "mechanism" as const, description: "Wnt/β-catenin pathway drives immune exclusion in ACC analogous to HCC — blocking may synergize with checkpoint inhibitors", source: "HCC analog", confidence: 0.65, tier: "II", status: "active" as const },
  { id: "h4", type: "trial" as const, description: "NCT04979902 (MDM2 inhibitor Phase II) is applicable based on MDM2 amplification shared with STS analog cohort", source: "STS analog", confidence: 0.82, tier: "I", status: "validated" as const },
  { id: "h5", type: "drug" as const, description: "Platinum rechallenge with PARP inhibitor maintenance (transferred from HGSC BRCA-like phenotype)", source: "OV analog", confidence: 0.45, tier: "III", status: "exploratory" as const },
];

const CONFIDENCE_DIST = [
  { tier: "Tier I", count: 8 },
  { tier: "Tier II", count: 15 },
  { tier: "Tier III", count: 22 },
  { tier: "Tier IV", count: 5 },
];

const SIMILARITY_AXES = [
  { axis: "Mutations", A: 78, B: 45, C: 52 },
  { axis: "CNVs", A: 65, B: 30, C: 70 },
  { axis: "Expression", A: 72, B: 55, C: 48 },
  { axis: "Pathways", A: 85, B: 60, C: 65 },
  { axis: "Clinical", A: 42, B: 78, C: 38 },
  { axis: "Therapeutic", A: 55, B: 40, C: 72 },
];

export default function TransferAnalysisPage() {
  const [selectedDonor, setSelectedDonor] = useState(0);
  const [hypothesisFilter, setHypothesisFilter] = useState<string>("all");

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-neutral-900">Transfer Learning Analysis</h1>
          <p className="text-sm text-neutral-500 mt-1">Disease analog discovery, hypothesis generation, and therapeutic transfer for rare cancers</p>
        </div>
        <button className="flex items-center gap-2 rounded-lg bg-neutral-900 px-4 py-2 text-sm font-medium text-white hover:bg-neutral-800 transition-colors">
          <Play className="h-4 w-4" /> Run Analysis
        </button>
      </div>

      {/* ── KPIs ───────────────────────────────────────── */}
      <div className="grid grid-cols-5 gap-3">
        {[
          { label: "Donor Analogs", value: DONORS.length.toString() },
          { label: "Top Similarity", value: `${(DONORS[0].similarity * 100).toFixed(0)}%` },
          { label: "Hypotheses", value: HYPOTHESES.length.toString() },
          { label: "Tier I Evidence", value: "8" },
          { label: "Avg Confidence", value: `${(HYPOTHESES.reduce((s, h) => s + h.confidence, 0) / HYPOTHESES.length * 100).toFixed(0)}%` },
        ].map((kpi) => (
          <div key={kpi.label} className="p-3 rounded-lg border border-neutral-200 text-center">
            <p className="text-xl font-bold text-neutral-900">{kpi.value}</p>
            <p className="text-[10px] text-neutral-500">{kpi.label}</p>
          </div>
        ))}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* ── donor ranking ─────────────────────────────── */}
        <div className="space-y-2">
          <h2 className="text-sm font-semibold text-neutral-900">Disease Analogs (Ranked)</h2>
          {DONORS.map((d, i) => (
            <button key={d.code} onClick={() => setSelectedDonor(i)} className={`w-full text-left p-3 rounded-lg border transition-colors ${i === selectedDonor ? "border-neutral-900 bg-neutral-50" : "border-neutral-200 hover:bg-neutral-50"}`}>
              <div className="flex items-center justify-between mb-1">
                <span className="text-sm font-semibold text-neutral-900">{d.disease}</span>
                <span className="text-lg font-bold text-neutral-900">{(d.similarity * 100).toFixed(0)}%</span>
              </div>
              <div className="flex items-center gap-2">
                <span className="text-[10px] px-1.5 py-0.5 rounded bg-neutral-100 text-neutral-600 capitalize">{d.type}</span>
                <span className="text-[10px] text-neutral-400">{d.evidenceCount} evidence items</span>
                <span className={`text-[10px] font-bold px-1 py-0.5 rounded ${d.tier === "I" ? "bg-neutral-900 text-white" : d.tier === "II" ? "bg-neutral-700 text-white" : "bg-neutral-400 text-white"}`}>T{d.tier}</span>
              </div>
            </button>
          ))}
        </div>

        {/* ── donor detail ─────────────────────────────── */}
        <div className="lg:col-span-2 space-y-4">
          <div className="p-4 rounded-lg border border-neutral-200">
            <h3 className="text-sm font-semibold text-neutral-900 mb-3">{DONORS[selectedDonor].disease} — Similarity Breakdown</h3>
            <div className="h-52">
              <ResponsiveContainer width="100%" height="100%">
                <RadarChart data={SIMILARITY_AXES}>
                  <PolarGrid stroke="#e5e5e5" />
                  <PolarAngleAxis dataKey="axis" tick={{ fontSize: 10 }} />
                  <PolarRadiusAxis tick={{ fontSize: 8 }} domain={[0, 100]} />
                  <Radar name="HCC" dataKey="A" stroke="#171717" fill="#171717" fillOpacity={0.15} />
                  <Radar name="PHEO" dataKey="B" stroke="#525252" fill="#525252" fillOpacity={0.1} />
                  <Radar name="STS" dataKey="C" stroke="#a3a3a3" fill="#a3a3a3" fillOpacity={0.08} />
                  <Tooltip contentStyle={{ fontSize: 11, border: "1px solid #e5e5e5" }} />
                </RadarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* shared features */}
          <div className="grid grid-cols-3 gap-3">
            {[
              { title: "Shared Drivers", items: DONORS[selectedDonor].sharedDrivers },
              { title: "Shared Pathways", items: DONORS[selectedDonor].sharedPathways },
              { title: "Therapeutic Overlap", items: DONORS[selectedDonor].therapeuticOverlap },
            ].map((section) => (
              <div key={section.title} className="p-3 rounded-lg border border-neutral-200">
                <p className="text-xs font-semibold text-neutral-900 mb-2">{section.title}</p>
                <div className="flex flex-wrap gap-1">
                  {section.items.map((item) => (
                    <span key={item} className="px-1.5 py-0.5 rounded bg-neutral-100 text-[10px] text-neutral-700">{item}</span>
                  ))}
                </div>
              </div>
            ))}
          </div>

          <div className="p-4 rounded-lg border border-neutral-200">
            <h3 className="text-xs font-semibold text-neutral-900 mb-2">Evidence Tier Distribution</h3>
            <div className="h-32">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={CONFIDENCE_DIST}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e5e5e5" />
                  <XAxis dataKey="tier" tick={{ fontSize: 10 }} />
                  <YAxis tick={{ fontSize: 10 }} />
                  <Tooltip contentStyle={{ fontSize: 11, border: "1px solid #e5e5e5" }} />
                  <Bar dataKey="count" fill="#171717" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      </div>

      {/* ── hypotheses ─────────────────────────────────── */}
      <div>
        <div className="flex items-center justify-between mb-3">
          <h2 className="text-lg font-bold text-neutral-900">Transfer Hypotheses</h2>
          <div className="flex gap-1">
            {["all", "drug", "biomarker", "mechanism", "trial"].map((f) => (
              <button key={f} onClick={() => setHypothesisFilter(f)} className={`px-3 py-1 rounded-full text-xs font-medium capitalize ${hypothesisFilter === f ? "bg-neutral-900 text-white" : "bg-neutral-100 text-neutral-600 hover:bg-neutral-200"}`}>{f}</button>
            ))}
          </div>
        </div>
        <div className="space-y-2">
          {HYPOTHESES.filter((h) => hypothesisFilter === "all" || h.type === hypothesisFilter).map((h) => (
            <div key={h.id} className="flex items-start gap-3 p-4 rounded-lg border border-neutral-200">
              <Lightbulb className={`h-4 w-4 mt-0.5 flex-shrink-0 ${h.status === "validated" ? "text-neutral-900" : "text-neutral-400"}`} />
              <div className="flex-1">
                <div className="flex items-center gap-2 mb-1">
                  <span className="text-[10px] font-bold uppercase px-1.5 py-0.5 rounded bg-neutral-100 text-neutral-700">{h.type}</span>
                  <span className={`text-[10px] font-bold px-1.5 py-0.5 rounded ${h.status === "validated" ? "bg-neutral-900 text-white" : h.status === "active" ? "bg-neutral-700 text-white" : "bg-neutral-300 text-neutral-700"}`}>{h.status}</span>
                  <span className="text-[10px] text-neutral-400">from {h.source}</span>
                </div>
                <p className="text-sm text-neutral-800">{h.description}</p>
              </div>
              <div className="text-center flex-shrink-0">
                <p className="text-lg font-bold text-neutral-900">{(h.confidence * 100).toFixed(0)}%</p>
                <p className="text-[10px] text-neutral-500">conf</p>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
