import React, { useState } from "react";
import {
  Baby,
  Dna,
  Database,
  FileText,
  Search,
  BarChart3,
  ExternalLink,
} from "lucide-react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  LineChart,
  Line,
} from "recharts";

/* ── demo data ───────────────────────────────────────────── */

const DATA_SOURCES = [
  { name: "OpenPBTA (CBTTC)", samples: 3847, tumors: 45, description: "Pediatric Brain Tumor Atlas — WGS, RNA-Seq, clinical", status: "Connected" },
  { name: "St. Jude Cloud", samples: 12000, tumors: 22, description: "Pediatric Cancer Genome Project — WGS, WES, RNA-Seq", status: "Connected" },
  { name: "PCDC (COG)", samples: 32000, tumors: 15, description: "Pediatric Cancer Data Commons — clinical outcomes", status: "Connected" },
  { name: "TARGET (NCI)", samples: 6200, tumors: 7, description: "Therapeutically Applicable Research — multi-omics", status: "Connected" },
  { name: "INFORM Registry", samples: 2100, tumors: 52, description: "European pediatric precision oncology (DKFZ)", status: "API" },
  { name: "ZERO Childhood Cancer", samples: 850, tumors: 38, description: "Australian pediatric genomics program", status: "Partial" },
];

const PEDIATRIC_CANCERS = [
  { type: "Adrenocortical Carcinoma (pACC)", cases: 42, molecular: "TP53 germline (Li-Fraumeni), IGF2 overexpression, 11p15 LOH", prognosis: "Better than adult ACC" },
  { type: "Adrenocortical Adenoma", cases: 128, molecular: "CTNNB1 mutations less frequent in pediatric", prognosis: "Excellent" },
  { type: "Neuroblastoma (analog)", cases: 3200, molecular: "MYCN amp, ALK, TERT rearrangement", prognosis: "Variable (stage/risk dependent)" },
  { type: "Wilms Tumor (analog)", cases: 1850, molecular: "WT1, CTNNB1, WTX pathway overlap with ACC", prognosis: "Good (>90% survival)" },
  { type: "Rhabdomyosarcoma (analog)", cases: 780, molecular: "PAX-FOXO1, TP53, RAS", prognosis: "Moderate" },
];

const AGE_DISTRIBUTION = [
  { age: "<1", count: 15 },
  { age: "1-2", count: 32 },
  { age: "2-5", count: 58 },
  { age: "5-10", count: 25 },
  { age: "10-15", count: 18 },
  { age: "15-18", count: 12 },
];

const PEDIATRIC_VS_ADULT = [
  { feature: "TP53 germline", pediatric: 78, adult: 12 },
  { feature: "IGF2 overexpr", pediatric: 85, adult: 45 },
  { feature: "11p15 LOH", pediatric: 90, adult: 55 },
  { feature: "CTNNB1 mut", pediatric: 15, adult: 42 },
  { feature: "Wnt activation", pediatric: 20, adult: 65 },
  { feature: "Virilization", pediatric: 72, adult: 35 },
];

const SURVIVAL_DATA = [
  { month: 0, pediatric: 100, adult: 100 },
  { month: 12, pediatric: 88, adult: 62 },
  { month: 24, pediatric: 78, adult: 42 },
  { month: 36, pediatric: 72, adult: 30 },
  { month: 48, pediatric: 68, adult: 22 },
  { month: 60, pediatric: 65, adult: 18 },
];

export default function PediatricOncologyPage() {
  const [tab, setTab] = useState<"sources" | "cancers" | "comparison" | "survival">("sources");

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-neutral-900">Pediatric Oncology</h1>
          <p className="text-sm text-neutral-500 mt-1">OpenPBTA, St. Jude, PCDC data integration and pediatric-specific molecular profiling</p>
        </div>
      </div>

      <div className="grid grid-cols-5 gap-3">
        {[
          { label: "Data Sources", value: DATA_SOURCES.length.toString() },
          { label: "Total Samples", value: "57K+" },
          { label: "pACC Cases", value: "42" },
          { label: "Tumor Types", value: "52+" },
          { label: "TP53 Germline", value: "78%" },
        ].map((k) => (
          <div key={k.label} className="p-3 rounded-lg border border-neutral-200 text-center">
            <p className="text-xl font-bold text-neutral-900">{k.value}</p>
            <p className="text-[10px] text-neutral-500">{k.label}</p>
          </div>
        ))}
      </div>

      <div className="flex gap-1 border-b border-neutral-200 pb-px">
        {(["sources", "cancers", "comparison", "survival"] as const).map((t) => (
          <button key={t} onClick={() => setTab(t)} className={`px-4 py-2 text-xs font-medium rounded-t-lg capitalize ${tab === t ? "bg-neutral-900 text-white" : "text-neutral-500 hover:bg-neutral-100"}`}>{t === "sources" ? "Data Sources" : t === "cancers" ? "Pediatric Cancers" : t === "comparison" ? "Pediatric vs Adult" : "Survival"}</button>
        ))}
      </div>

      {tab === "sources" && (
        <div className="space-y-4">
          <div className="p-4 rounded-lg border border-neutral-200">
            <div className="overflow-auto">
              <table className="w-full text-xs">
                <thead>
                  <tr className="border-b border-neutral-200 text-neutral-500">
                    <th className="text-left pb-2">Source</th>
                    <th className="text-right pb-2">Samples</th>
                    <th className="text-right pb-2">Tumor Types</th>
                    <th className="text-left pb-2">Description</th>
                    <th className="text-left pb-2">Status</th>
                  </tr>
                </thead>
                <tbody>
                  {DATA_SOURCES.map((s) => (
                    <tr key={s.name} className="border-b border-neutral-100">
                      <td className="py-2 font-medium text-neutral-900">{s.name}</td>
                      <td className="text-right py-2">{s.samples.toLocaleString()}</td>
                      <td className="text-right py-2">{s.tumors}</td>
                      <td className="py-2 text-neutral-500">{s.description}</td>
                      <td className="py-2"><span className={`px-1.5 py-0.5 rounded text-[10px] font-bold ${s.status === "Connected" ? "bg-neutral-900 text-white" : s.status === "API" ? "bg-neutral-700 text-white" : "bg-neutral-300 text-neutral-700"}`}>{s.status}</span></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
          <div className="p-4 rounded-lg border border-neutral-200">
            <h3 className="text-xs font-semibold text-neutral-900 mb-2">pACC Age Distribution</h3>
            <div className="h-32">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={AGE_DISTRIBUTION}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e5e5e5" />
                  <XAxis dataKey="age" tick={{ fontSize: 10 }} />
                  <YAxis tick={{ fontSize: 10 }} />
                  <Tooltip contentStyle={{ fontSize: 11, border: "1px solid #e5e5e5" }} />
                  <Bar dataKey="count" fill="#171717" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}

      {tab === "cancers" && (
        <div className="p-4 rounded-lg border border-neutral-200">
          <div className="space-y-3">
            {PEDIATRIC_CANCERS.map((c) => (
              <div key={c.type} className="p-3 rounded border border-neutral-200">
                <div className="flex items-center justify-between mb-1">
                  <span className="text-sm font-semibold text-neutral-900">{c.type}</span>
                  <span className="text-xs font-bold text-neutral-900">{c.cases} cases</span>
                </div>
                <p className="text-[10px] text-neutral-600 mb-1"><strong>Molecular:</strong> {c.molecular}</p>
                <p className="text-[10px] text-neutral-500"><strong>Prognosis:</strong> {c.prognosis}</p>
              </div>
            ))}
          </div>
        </div>
      )}

      {tab === "comparison" && (
        <div className="p-4 rounded-lg border border-neutral-200">
          <h3 className="text-sm font-semibold text-neutral-900 mb-3">Pediatric vs Adult ACC Molecular Features (%)</h3>
          <div className="h-52">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={PEDIATRIC_VS_ADULT} layout="vertical">
                <CartesianGrid strokeDasharray="3 3" stroke="#e5e5e5" />
                <XAxis type="number" tick={{ fontSize: 10 }} domain={[0, 100]} />
                <YAxis type="category" dataKey="feature" tick={{ fontSize: 9 }} width={100} />
                <Tooltip contentStyle={{ fontSize: 11, border: "1px solid #e5e5e5" }} />
                <Bar dataKey="pediatric" fill="#171717" name="Pediatric" />
                <Bar dataKey="adult" fill="#a3a3a3" name="Adult" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {tab === "survival" && (
        <div className="p-4 rounded-lg border border-neutral-200">
          <h3 className="text-sm font-semibold text-neutral-900 mb-3">Overall Survival: Pediatric vs Adult ACC</h3>
          <div className="h-52">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={SURVIVAL_DATA}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e5e5e5" />
                <XAxis dataKey="month" tick={{ fontSize: 10 }} label={{ value: "Months", position: "insideBottom", offset: -5, fontSize: 10 }} />
                <YAxis tick={{ fontSize: 10 }} domain={[0, 100]} label={{ value: "Survival %", angle: -90, position: "insideLeft", fontSize: 10 }} />
                <Tooltip contentStyle={{ fontSize: 11, border: "1px solid #e5e5e5" }} />
                <Line type="stepAfter" dataKey="pediatric" stroke="#171717" strokeWidth={2} name="Pediatric" dot />
                <Line type="stepAfter" dataKey="adult" stroke="#a3a3a3" strokeWidth={2} name="Adult" dot />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}
    </div>
  );
}
