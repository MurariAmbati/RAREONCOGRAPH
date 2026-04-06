import React, { useState } from "react";
import {
  Database,
  FileText,
  Users,
  BarChart3,
  Search,
  Shield,
  Activity,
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

const RWE_SOURCES = [
  { name: "SEER Registry", type: "Registry", patients: 42580, years: "1975–2024", acc: 2841, status: "Connected" },
  { name: "NCDB (CoC)", type: "Registry", patients: 18920, years: "2004–2024", acc: 1245, status: "Connected" },
  { name: "ENSAT Registry", type: "European Registry", patients: 3200, years: "2006–2024", acc: 3200, status: "Connected" },
  { name: "Flatiron Health", type: "EHR", patients: 285000, years: "2015–2024", acc: 342, status: "Connected" },
  { name: "OHDSI/OMOP", type: "Federated EHR", patients: 2100000, years: "2010–2024", acc: 856, status: "Partial" },
  { name: "Tempus", type: "Genomic + Clinical", patients: 180000, years: "2018–2024", acc: 215, status: "API" },
];

const SURVIVAL_BY_STAGE = [
  { month: 0, stageI: 100, stageII: 100, stageIII: 100, stageIV: 100 },
  { month: 12, stageI: 92, stageII: 78, stageIII: 55, stageIV: 28 },
  { month: 24, stageI: 85, stageII: 62, stageIII: 35, stageIV: 12 },
  { month: 36, stageI: 78, stageII: 52, stageIII: 22, stageIV: 5 },
  { month: 48, stageI: 72, stageII: 45, stageIII: 15, stageIV: 2 },
  { month: 60, stageI: 68, stageII: 40, stageIII: 10, stageIV: 1 },
];

const TREATMENT_OUTCOMES = [
  { regimen: "Surgery alone", n: 856, mos: 72, orr: null, pfs: 42 },
  { regimen: "Surgery + Adjuvant Mitotane", n: 542, mos: 58, orr: null, pfs: 35 },
  { regimen: "EDP-Mitotane", n: 312, mos: 14.8, orr: 23.2, pfs: 5.1 },
  { regimen: "Gemcitabine + Capecitabine", n: 125, mos: 9.2, orr: 8.5, pfs: 3.2 },
  { regimen: "Anti-PD-1 monotherapy", n: 68, mos: 11.5, orr: 6.0, pfs: 2.8 },
  { regimen: "Anti-PD-1 + Anti-CTLA-4", n: 42, mos: 15.2, orr: 12.0, pfs: 4.5 },
  { regimen: "Lenvatinib + Pembrolizumab", n: 18, mos: "NR", orr: 22.0, pfs: 6.8 },
];

const SYNTHETIC_CONTROLS = [
  { arm: "Matched External Control", n: 48, method: "Propensity Score + IPW", covariates: "Age, Stage, Ki67, TP53, Functional status", mos: 12.5, bias: "Low (SMD < 0.1)" },
  { arm: "Digital Twin Control", n: 48, method: "Digital Twin (ML sim)", covariates: "Full molecular + clinical profile", mos: 13.1, bias: "Unknown (validation pending)" },
  { arm: "Historical Registry", n: 2841, method: "SEER stage-matched", covariates: "Age, Stage, Year", mos: 14.2, bias: "Moderate (confounding)" },
];

const INCIDENCE_TREND = [
  { year: 2000, rate: 0.7 },
  { year: 2005, rate: 0.8 },
  { year: 2010, rate: 0.9 },
  { year: 2015, rate: 1.0 },
  { year: 2020, rate: 1.1 },
  { year: 2024, rate: 1.2 },
];

export default function RealWorldEvidencePage() {
  const [tab, setTab] = useState<"sources" | "outcomes" | "survival" | "synthetic">("sources");

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-neutral-900">Real-World Evidence</h1>
          <p className="text-sm text-neutral-500 mt-1">EHR integration, registry analysis, synthetic control arms, and population-level outcome data</p>
        </div>
      </div>

      {/* ── KPIs ───────────────────────────────────────── */}
      <div className="grid grid-cols-5 gap-3">
        {[
          { label: "Total ACC Patients", value: "8,699" },
          { label: "Data Sources", value: RWE_SOURCES.length.toString() },
          { label: "Median Follow-up", value: "38 mo" },
          { label: "Incidence Rate", value: "1.2/M/yr" },
          { label: "5yr Survival (all)", value: "35%" },
        ].map((k) => (
          <div key={k.label} className="p-3 rounded-lg border border-neutral-200 text-center">
            <p className="text-xl font-bold text-neutral-900">{k.value}</p>
            <p className="text-[10px] text-neutral-500">{k.label}</p>
          </div>
        ))}
      </div>

      <div className="flex gap-1 border-b border-neutral-200 pb-px">
        {(["sources", "outcomes", "survival", "synthetic"] as const).map((t) => (
          <button key={t} onClick={() => setTab(t)} className={`px-4 py-2 text-xs font-medium rounded-t-lg capitalize ${tab === t ? "bg-neutral-900 text-white" : "text-neutral-500 hover:bg-neutral-100"}`}>{t === "sources" ? "Data Sources" : t === "outcomes" ? "Treatment Outcomes" : t === "survival" ? "Survival Analysis" : "Synthetic Controls"}</button>
        ))}
      </div>

      {/* ── sources ───────────────────────────────────── */}
      {tab === "sources" && (
        <div className="p-4 rounded-lg border border-neutral-200">
          <h3 className="text-sm font-semibold text-neutral-900 mb-3">Connected Data Sources</h3>
          <div className="overflow-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-neutral-200 text-neutral-500">
                  <th className="text-left pb-2">Source</th>
                  <th className="text-left pb-2">Type</th>
                  <th className="text-right pb-2">Total Patients</th>
                  <th className="text-right pb-2">ACC Cases</th>
                  <th className="text-left pb-2">Coverage</th>
                  <th className="text-left pb-2">Status</th>
                </tr>
              </thead>
              <tbody>
                {RWE_SOURCES.map((s) => (
                  <tr key={s.name} className="border-b border-neutral-100">
                    <td className="py-2 font-medium text-neutral-900">{s.name}</td>
                    <td className="py-2 text-neutral-600">{s.type}</td>
                    <td className="text-right py-2">{s.patients.toLocaleString()}</td>
                    <td className="text-right py-2 font-bold">{s.acc.toLocaleString()}</td>
                    <td className="py-2 text-neutral-500">{s.years}</td>
                    <td className="py-2"><span className={`px-1.5 py-0.5 rounded text-[10px] font-bold ${s.status === "Connected" ? "bg-neutral-900 text-white" : s.status === "API" ? "bg-neutral-700 text-white" : "bg-neutral-300 text-neutral-700"}`}>{s.status}</span></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="mt-4">
            <h4 className="text-xs font-semibold text-neutral-900 mb-2">ACC Incidence Trend (per million/year)</h4>
            <div className="h-32">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={INCIDENCE_TREND}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e5e5e5" />
                  <XAxis dataKey="year" tick={{ fontSize: 10 }} />
                  <YAxis tick={{ fontSize: 10 }} domain={[0, 1.5]} />
                  <Tooltip contentStyle={{ fontSize: 11, border: "1px solid #e5e5e5" }} />
                  <Line type="monotone" dataKey="rate" stroke="#171717" strokeWidth={2} dot />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}

      {/* ── outcomes ──────────────────────────────────── */}
      {tab === "outcomes" && (
        <div className="p-4 rounded-lg border border-neutral-200">
          <h3 className="text-sm font-semibold text-neutral-900 mb-3">Treatment Outcomes (RWE Aggregated)</h3>
          <div className="overflow-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-neutral-200 text-neutral-500">
                  <th className="text-left pb-2">Regimen</th>
                  <th className="text-right pb-2">N</th>
                  <th className="text-right pb-2">mOS (mo)</th>
                  <th className="text-right pb-2">ORR (%)</th>
                  <th className="text-right pb-2">mPFS (mo)</th>
                </tr>
              </thead>
              <tbody>
                {TREATMENT_OUTCOMES.map((t) => (
                  <tr key={t.regimen} className="border-b border-neutral-100">
                    <td className="py-2 font-medium text-neutral-900">{t.regimen}</td>
                    <td className="text-right py-2">{t.n}</td>
                    <td className="text-right py-2 font-bold">{t.mos}</td>
                    <td className="text-right py-2">{t.orr !== null ? t.orr.toFixed(1) : "—"}</td>
                    <td className="text-right py-2">{t.pfs}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* ── survival ──────────────────────────────────── */}
      {tab === "survival" && (
        <div className="p-4 rounded-lg border border-neutral-200">
          <h3 className="text-sm font-semibold text-neutral-900 mb-3">Overall Survival by ENSAT Stage (SEER + ENSAT)</h3>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={SURVIVAL_BY_STAGE}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e5e5e5" />
                <XAxis dataKey="month" tick={{ fontSize: 10 }} label={{ value: "Months", position: "insideBottom", offset: -5, fontSize: 10 }} />
                <YAxis tick={{ fontSize: 10 }} domain={[0, 100]} label={{ value: "Survival %", angle: -90, position: "insideLeft", fontSize: 10 }} />
                <Tooltip contentStyle={{ fontSize: 11, border: "1px solid #e5e5e5" }} />
                <Line type="stepAfter" dataKey="stageI" stroke="#171717" strokeWidth={2} name="Stage I" dot />
                <Line type="stepAfter" dataKey="stageII" stroke="#525252" strokeWidth={2} name="Stage II" dot />
                <Line type="stepAfter" dataKey="stageIII" stroke="#a3a3a3" strokeWidth={2} name="Stage III" dot />
                <Line type="stepAfter" dataKey="stageIV" stroke="#d4d4d4" strokeWidth={2} name="Stage IV" dot />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {/* ── synthetic ─────────────────────────────────── */}
      {tab === "synthetic" && (
        <div className="p-4 rounded-lg border border-neutral-200">
          <h3 className="text-sm font-semibold text-neutral-900 mb-3">Synthetic Control Arm Comparison</h3>
          <div className="space-y-3">
            {SYNTHETIC_CONTROLS.map((c) => (
              <div key={c.arm} className="p-3 rounded border border-neutral-200">
                <div className="flex items-center justify-between mb-2">
                  <span className="text-sm font-semibold text-neutral-900">{c.arm}</span>
                  <span className="text-sm font-bold text-neutral-900">mOS {c.mos} mo</span>
                </div>
                <div className="grid grid-cols-4 gap-2 text-[10px] text-neutral-600">
                  <div><strong>N:</strong> {c.n}</div>
                  <div><strong>Method:</strong> {c.method}</div>
                  <div><strong>Covariates:</strong> {c.covariates}</div>
                  <div><strong>Bias risk:</strong> {c.bias}</div>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
