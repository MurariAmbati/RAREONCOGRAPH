import React, { useState } from "react";
import {
  Clock,
  GitBranch,
  Droplets,
  BarChart3,
  TrendingUp,
  AlertTriangle,
} from "lucide-react";
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  AreaChart,
  Area,
  BarChart,
  Bar,
} from "recharts";

/* ── demo data ───────────────────────────────────────────── */

const SERIAL_BIOPSIES = [
  { timepoint: "Diagnosis", date: "2023-01-15", type: "Primary resection", tmb: 4.2, msi: "MSS", ploidy: 2.1 },
  { timepoint: "6 mo post-op", date: "2023-07-20", type: "ctDNA liquid biopsy", tmb: null, msi: null, ploidy: null },
  { timepoint: "Recurrence", date: "2024-02-10", type: "Liver met biopsy", tmb: 6.8, msi: "MSS", ploidy: 3.2 },
  { timepoint: "Post-EDP C2", date: "2024-06-15", type: "ctDNA liquid biopsy", tmb: null, msi: null, ploidy: null },
  { timepoint: "Progression", date: "2024-11-01", type: "Lung met biopsy", tmb: 8.1, msi: "MSS", ploidy: 3.8 },
];

const CTDNA_TRACKING = [
  { month: "Jan 23", vaf: 0, ctdna: 0, event: "Resection" },
  { month: "Apr 23", vaf: 0, ctdna: 0 },
  { month: "Jul 23", vaf: 0.2, ctdna: 0.05, event: "First detection" },
  { month: "Oct 23", vaf: 0.8, ctdna: 0.15 },
  { month: "Jan 24", vaf: 2.1, ctdna: 0.42, event: "Molecular relapse" },
  { month: "Feb 24", vaf: 3.5, ctdna: 0.68, event: "Clinical recurrence" },
  { month: "Apr 24", vaf: 2.8, ctdna: 0.52, event: "Start EDP-M" },
  { month: "Jun 24", vaf: 1.2, ctdna: 0.28, event: "Partial response" },
  { month: "Sep 24", vaf: 1.8, ctdna: 0.35 },
  { month: "Nov 24", vaf: 4.2, ctdna: 0.85, event: "Progression" },
];

const CLONAL_EVOLUTION = [
  { timepoint: "Dx", founder: 100, subclone1: 0, subclone2: 0, subclone3: 0 },
  { timepoint: "Recurrence", founder: 65, subclone1: 25, subclone2: 10, subclone3: 0 },
  { timepoint: "Post-EDP", founder: 40, subclone1: 15, subclone2: 5, subclone3: 35 },
  { timepoint: "Progression", founder: 30, subclone1: 8, subclone2: 2, subclone3: 60 },
];

const MUTATION_TIMELINE = [
  { gene: "TP53 R273H", dx: true, recurrence: true, progression: true, type: "Founder" },
  { gene: "CTNNB1 S45F", dx: true, recurrence: true, progression: true, type: "Founder" },
  { gene: "ZNRF3 E120*", dx: true, recurrence: true, progression: true, type: "Founder" },
  { gene: "NF1 L847P", dx: false, recurrence: true, progression: true, type: "Subclone 1" },
  { gene: "RB1 splice", dx: false, recurrence: false, progression: true, type: "Subclone 3" },
  { gene: "ABCB1 amp", dx: false, recurrence: false, progression: true, type: "Resistance" },
  { gene: "MDM2 amp", dx: true, recurrence: true, progression: true, type: "Founder" },
  { gene: "CDK4 gain", dx: false, recurrence: true, progression: true, type: "Subclone 1" },
];

export default function TemporalEvolutionPage() {
  const [tab, setTab] = useState<"ctdna" | "clonal" | "mutations">("ctdna");

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-neutral-900">Temporal Evolution</h1>
          <p className="text-sm text-neutral-500 mt-1">Serial biopsy tracking, ctDNA monitoring, and clonal phylogenetic reconstruction</p>
        </div>
      </div>

      {/* ── timeline ──────────────────────────────────── */}
      <div className="relative">
        <div className="absolute top-4 left-0 right-0 h-0.5 bg-neutral-200" />
        <div className="flex justify-between relative">
          {SERIAL_BIOPSIES.map((b, i) => (
            <div key={b.timepoint} className="flex flex-col items-center z-10">
              <div className="w-8 h-8 rounded-full bg-neutral-900 text-white flex items-center justify-center text-xs font-bold mb-1">{i + 1}</div>
              <p className="text-[10px] font-semibold text-neutral-900">{b.timepoint}</p>
              <p className="text-[10px] text-neutral-500">{b.date}</p>
              <p className="text-[10px] text-neutral-400">{b.type}</p>
              {b.tmb && <p className="text-[10px] text-neutral-600 mt-1">TMB: {b.tmb}</p>}
            </div>
          ))}
        </div>
      </div>

      <div className="flex gap-1 border-b border-neutral-200 pb-px">
        {(["ctdna", "clonal", "mutations"] as const).map((t) => (
          <button key={t} onClick={() => setTab(t)} className={`px-4 py-2 text-xs font-medium rounded-t-lg ${tab === t ? "bg-neutral-900 text-white" : "text-neutral-500 hover:bg-neutral-100"}`}>{t === "ctdna" ? "ctDNA Monitoring" : t === "clonal" ? "Clonal Evolution" : "Mutation Timeline"}</button>
        ))}
      </div>

      {/* ── ctDNA ─────────────────────────────────────── */}
      {tab === "ctdna" && (
        <div className="space-y-4">
          <div className="p-4 rounded-lg border border-neutral-200">
            <h3 className="text-sm font-semibold text-neutral-900 mb-3">ctDNA Variant Allele Frequency & Tumor Fraction</h3>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={CTDNA_TRACKING}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e5e5e5" />
                  <XAxis dataKey="month" tick={{ fontSize: 9 }} />
                  <YAxis tick={{ fontSize: 10 }} />
                  <Tooltip contentStyle={{ fontSize: 11, border: "1px solid #e5e5e5" }} />
                  <Area type="monotone" dataKey="vaf" stroke="#171717" fill="#171717" fillOpacity={0.12} name="VAF (%)" />
                  <Area type="monotone" dataKey="ctdna" stroke="#737373" fill="#737373" fillOpacity={0.08} name="ctDNA fraction" />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </div>
          <div className="grid grid-cols-4 gap-3">
            {[
              { label: "Lead time to recurrence", value: "4.5 mo", note: "ctDNA detected before imaging" },
              { label: "Molecular response", value: "−66%", note: "VAF drop on EDP-M" },
              { label: "Doubling time", value: "42 days", note: "Post-progression" },
              { label: "Clearance", value: "Not achieved", note: "Persistent MRD" },
            ].map((k) => (
              <div key={k.label} className="p-3 rounded-lg border border-neutral-200">
                <p className="text-lg font-bold text-neutral-900">{k.value}</p>
                <p className="text-[10px] font-semibold text-neutral-700">{k.label}</p>
                <p className="text-[10px] text-neutral-400">{k.note}</p>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* ── clonal ────────────────────────────────────── */}
      {tab === "clonal" && (
        <div className="p-4 rounded-lg border border-neutral-200">
          <h3 className="text-sm font-semibold text-neutral-900 mb-3">Clonal Population Dynamics</h3>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={CLONAL_EVOLUTION}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e5e5e5" />
                <XAxis dataKey="timepoint" tick={{ fontSize: 10 }} />
                <YAxis tick={{ fontSize: 10 }} domain={[0, 100]} unit="%" />
                <Tooltip contentStyle={{ fontSize: 11, border: "1px solid #e5e5e5" }} />
                <Area type="monotone" dataKey="founder" stackId="1" stroke="#171717" fill="#171717" fillOpacity={0.6} name="Founder clone" />
                <Area type="monotone" dataKey="subclone1" stackId="1" stroke="#525252" fill="#525252" fillOpacity={0.4} name="Subclone 1 (NF1)" />
                <Area type="monotone" dataKey="subclone2" stackId="1" stroke="#a3a3a3" fill="#a3a3a3" fillOpacity={0.3} name="Subclone 2" />
                <Area type="monotone" dataKey="subclone3" stackId="1" stroke="#d4d4d4" fill="#d4d4d4" fillOpacity={0.2} name="Subclone 3 (RB1-resistant)" />
              </AreaChart>
            </ResponsiveContainer>
          </div>
          <div className="mt-3 p-3 rounded bg-neutral-50 border border-neutral-200">
            <p className="text-xs text-neutral-700"><strong>Interpretation:</strong> Treatment-resistant subclone 3 (RB1 splice + ABCB1 amplification) expanded from undetectable at diagnosis to dominant (60%) at progression. This clone likely mediates EDP resistance via both RB1 loss (proliferation) and ABCB1-mediated drug efflux.</p>
          </div>
        </div>
      )}

      {/* ── mutations ─────────────────────────────────── */}
      {tab === "mutations" && (
        <div className="p-4 rounded-lg border border-neutral-200">
          <h3 className="text-sm font-semibold text-neutral-900 mb-3">Mutation Presence Across Timepoints</h3>
          <div className="overflow-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-neutral-200 text-neutral-500">
                  <th className="text-left pb-2">Gene/Alteration</th>
                  <th className="text-center pb-2">Diagnosis</th>
                  <th className="text-center pb-2">Recurrence</th>
                  <th className="text-center pb-2">Progression</th>
                  <th className="text-left pb-2">Category</th>
                </tr>
              </thead>
              <tbody>
                {MUTATION_TIMELINE.map((m) => (
                  <tr key={m.gene} className="border-b border-neutral-100">
                    <td className="py-2 font-mono text-[10px] font-bold">{m.gene}</td>
                    {[m.dx, m.recurrence, m.progression].map((present, i) => (
                      <td key={i} className="text-center py-2">
                        <span className={`inline-block w-4 h-4 rounded ${present ? "bg-neutral-900" : "bg-neutral-100"}`} />
                      </td>
                    ))}
                    <td className="py-2"><span className={`text-[10px] px-1.5 py-0.5 rounded ${m.type === "Founder" ? "bg-neutral-900 text-white" : m.type === "Resistance" ? "bg-neutral-500 text-white" : "bg-neutral-200 text-neutral-700"}`}>{m.type}</span></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
