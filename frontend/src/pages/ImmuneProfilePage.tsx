import React, { useState } from "react";
import {
  Shield,
  Dna,
  Activity,
  Search,
  BarChart3,
  Layers,
  Zap,
  Target,
} from "lucide-react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  RadarChart,
  PolarGrid,
  PolarAngleAxis,
  PolarRadiusAxis,
  Radar,
  AreaChart,
  Area,
} from "recharts";

/* ── demo data ───────────────────────────────────────────── */

const TCR_CLONOTYPES = [
  { id: "CDR3β-CASSLGQAYEQYF", frequency: 0.142, vgene: "TRBV6-1", jgene: "TRBJ2-7", expanded: true, neoantigen: "TP53_R273H" },
  { id: "CDR3β-CASSYRGTEAFF", frequency: 0.098, vgene: "TRBV12-3", jgene: "TRBJ1-1", expanded: true, neoantigen: "CTNNB1_S45F" },
  { id: "CDR3β-CSVGTGGTNEKLFF", frequency: 0.067, vgene: "TRBV29-1", jgene: "TRBJ1-4", expanded: true, neoantigen: null },
  { id: "CDR3β-CASSLEETQYF", frequency: 0.041, vgene: "TRBV7-2", jgene: "TRBJ2-5", expanded: false, neoantigen: null },
  { id: "CDR3β-CASSYSGGANEQFF", frequency: 0.035, vgene: "TRBV6-5", jgene: "TRBJ2-1", expanded: false, neoantigen: "NF1_L847P" },
  { id: "CDR3β-CASSLAGGTDTQYF", frequency: 0.028, vgene: "TRBV5-1", jgene: "TRBJ2-3", expanded: false, neoantigen: null },
];

const NEOANTIGENS = [
  { peptide: "HMTEVVRHC", gene: "TP53", mutation: "R273H", hlaBinder: "HLA-A*02:01", affinity: 12.5, immunogenicity: 0.88, agretopicity: 1.42 },
  { peptide: "SYHPHGATF", gene: "CTNNB1", mutation: "S45F", hlaBinder: "HLA-B*07:02", affinity: 28.3, immunogenicity: 0.71, agretopicity: 1.15 },
  { peptide: "KLLPETGLF", gene: "NF1", mutation: "L847P", hlaBinder: "HLA-A*02:01", affinity: 45.2, immunogenicity: 0.52, agretopicity: 0.92 },
  { peptide: "FVHQLAVEY", gene: "PRKAR1A", mutation: "Q163*", hlaBinder: "HLA-A*01:01", affinity: 18.7, immunogenicity: 0.65, agretopicity: 1.28 },
];

const TME_CELLS = [
  { cell: "CD8+ T cells", fraction: 0.08 },
  { cell: "CD4+ T cells", fraction: 0.12 },
  { cell: "Tregs", fraction: 0.09 },
  { cell: "Macrophages M1", fraction: 0.05 },
  { cell: "Macrophages M2", fraction: 0.15 },
  { cell: "NK cells", fraction: 0.03 },
  { cell: "B cells", fraction: 0.04 },
  { cell: "Dendritic cells", fraction: 0.02 },
  { cell: "Fibroblasts", fraction: 0.22 },
  { cell: "Endothelial", fraction: 0.06 },
];

const IMMUNE_AXES = [
  { axis: "TMB", value: 62 },
  { axis: "CYT Score", value: 35 },
  { axis: "IFNγ Sig", value: 28 },
  { axis: "TCR Diversity", value: 55 },
  { axis: "PD-L1 Expr", value: 42 },
  { axis: "TIL Density", value: 30 },
  { axis: "Neoag Load", value: 48 },
  { axis: "HLA LOH", value: 70 },
];

const DIVERSITY_OVER_TIME = [
  { timepoint: "Dx", shannon: 3.8, clonality: 0.22, richness: 450 },
  { timepoint: "Cycle 2", shannon: 3.2, clonality: 0.35, richness: 380 },
  { timepoint: "Cycle 4", shannon: 2.8, clonality: 0.42, richness: 310 },
  { timepoint: "Recurrence", shannon: 2.1, clonality: 0.58, richness: 220 },
];

export default function ImmuneProfilePage() {
  const [tab, setTab] = useState<"tcr" | "neoantigen" | "tme" | "signature">("tcr");

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-neutral-900">Immune Repertoire Profiling</h1>
          <p className="text-sm text-neutral-500 mt-1">TCR repertoire analysis, neoantigen prediction, and tumor microenvironment deconvolution</p>
        </div>
      </div>

      {/* ── KPIs ───────────────────────────────────────── */}
      <div className="grid grid-cols-6 gap-3">
        {[
          { label: "TCR Clonotypes", value: "1,247" },
          { label: "Shannon Diversity", value: "3.8" },
          { label: "Clonality Index", value: "0.22" },
          { label: "Neoantigens", value: NEOANTIGENS.length.toString() },
          { label: "TMB", value: "4.2 mut/Mb" },
          { label: "PD-L1 CPS", value: "15" },
        ].map((k) => (
          <div key={k.label} className="p-3 rounded-lg border border-neutral-200 text-center">
            <p className="text-lg font-bold text-neutral-900">{k.value}</p>
            <p className="text-[10px] text-neutral-500">{k.label}</p>
          </div>
        ))}
      </div>

      {/* ── nav tabs ───────────────────────────────────── */}
      <div className="flex gap-1 border-b border-neutral-200 pb-px">
        {(["tcr", "neoantigen", "tme", "signature"] as const).map((t) => (
          <button key={t} onClick={() => setTab(t)} className={`px-4 py-2 text-xs font-medium capitalize rounded-t-lg ${tab === t ? "bg-neutral-900 text-white" : "text-neutral-500 hover:bg-neutral-100"}`}>{t === "tcr" ? "TCR Repertoire" : t === "neoantigen" ? "Neoantigen Prediction" : t === "tme" ? "Microenvironment" : "Immune Signatures"}</button>
        ))}
      </div>

      {/* ── TCR ────────────────────────────────────────── */}
      {tab === "tcr" && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="p-4 rounded-lg border border-neutral-200">
            <h3 className="text-sm font-semibold text-neutral-900 mb-3">Top Clonotypes</h3>
            <div className="overflow-auto">
              <table className="w-full text-xs">
                <thead>
                  <tr className="border-b border-neutral-200 text-neutral-500">
                    <th className="text-left pb-2">CDR3β</th>
                    <th className="text-right pb-2">Freq</th>
                    <th className="text-left pb-2">V gene</th>
                    <th className="text-left pb-2">Neoantigen</th>
                  </tr>
                </thead>
                <tbody>
                  {TCR_CLONOTYPES.map((c) => (
                    <tr key={c.id} className="border-b border-neutral-100">
                      <td className="py-2 font-mono text-[10px]">{c.id.replace("CDR3β-", "")}</td>
                      <td className="text-right py-2 font-bold">{(c.frequency * 100).toFixed(1)}%</td>
                      <td className="py-2">{c.vgene}</td>
                      <td className="py-2">{c.neoantigen ? <span className="px-1.5 py-0.5 rounded bg-neutral-900 text-white text-[10px]">{c.neoantigen}</span> : <span className="text-neutral-400">—</span>}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
          <div className="p-4 rounded-lg border border-neutral-200">
            <h3 className="text-sm font-semibold text-neutral-900 mb-3">TCR Diversity Over Time</h3>
            <div className="h-52">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={DIVERSITY_OVER_TIME}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e5e5e5" />
                  <XAxis dataKey="timepoint" tick={{ fontSize: 10 }} />
                  <YAxis tick={{ fontSize: 10 }} />
                  <Tooltip contentStyle={{ fontSize: 11, border: "1px solid #e5e5e5" }} />
                  <Area type="monotone" dataKey="shannon" stroke="#171717" fill="#171717" fillOpacity={0.1} name="Shannon" />
                  <Area type="monotone" dataKey="clonality" stroke="#737373" fill="#737373" fillOpacity={0.08} name="Clonality" />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}

      {/* ── Neoantigens ───────────────────────────────── */}
      {tab === "neoantigen" && (
        <div className="p-4 rounded-lg border border-neutral-200">
          <h3 className="text-sm font-semibold text-neutral-900 mb-3">Predicted Neoantigens</h3>
          <div className="overflow-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-neutral-200 text-neutral-500">
                  <th className="text-left pb-2">Peptide</th>
                  <th className="text-left pb-2">Gene</th>
                  <th className="text-left pb-2">Mutation</th>
                  <th className="text-left pb-2">HLA</th>
                  <th className="text-right pb-2">IC50 (nM)</th>
                  <th className="text-right pb-2">Immunogenicity</th>
                  <th className="text-right pb-2">Agretopicity</th>
                </tr>
              </thead>
              <tbody>
                {NEOANTIGENS.map((n) => (
                  <tr key={n.peptide} className="border-b border-neutral-100">
                    <td className="py-2 font-mono text-[10px] font-bold">{n.peptide}</td>
                    <td className="py-2">{n.gene}</td>
                    <td className="py-2">{n.mutation}</td>
                    <td className="py-2 font-mono text-[10px]">{n.hlaBinder}</td>
                    <td className="text-right py-2">{n.affinity}</td>
                    <td className="text-right py-2 font-bold">{n.immunogenicity.toFixed(2)}</td>
                    <td className="text-right py-2">{n.agretopicity.toFixed(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="text-[10px] text-neutral-400 mt-3">IC50 &lt; 50 nM = strong binder · Agretopicity &gt; 1.0 = differential binding vs. wild-type</p>
        </div>
      )}

      {/* ── TME ───────────────────────────────────────── */}
      {tab === "tme" && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="p-4 rounded-lg border border-neutral-200">
            <h3 className="text-sm font-semibold text-neutral-900 mb-3">TME Cell Fractions (CIBERSORTx)</h3>
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={TME_CELLS} layout="vertical">
                  <CartesianGrid strokeDasharray="3 3" stroke="#e5e5e5" />
                  <XAxis type="number" tick={{ fontSize: 10 }} domain={[0, 0.25]} tickFormatter={(v: number) => `${(v * 100).toFixed(0)}%`} />
                  <YAxis type="category" dataKey="cell" tick={{ fontSize: 9 }} width={100} />
                  <Tooltip contentStyle={{ fontSize: 11, border: "1px solid #e5e5e5" }} formatter={(v: number) => `${(v * 100).toFixed(1)}%`} />
                  <Bar dataKey="fraction" fill="#171717" radius={[0, 4, 4, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
          <div className="space-y-4">
            <div className="p-4 rounded-lg border border-neutral-200">
              <h3 className="text-sm font-semibold text-neutral-900 mb-2">TME Summary</h3>
              <div className="text-xs text-neutral-700 space-y-2">
                <p><strong>Immune phenotype:</strong> Immune-excluded (cold)</p>
                <p><strong>Dominant population:</strong> Cancer-associated fibroblasts (22%) and M2-polarized macrophages (15%)</p>
                <p><strong>CD8/Treg ratio:</strong> 0.89 (unfavorable — below threshold of 1.5)</p>
                <p><strong>M1/M2 ratio:</strong> 0.33 (immunosuppressive)</p>
                <p><strong>Clinical implication:</strong> Low likelihood of single-agent checkpoint inhibitor response. Consider combination with anti-CTLA-4 or oncolytic virus to promote immune infiltration.</p>
              </div>
            </div>
            <div className="p-4 rounded-lg border border-neutral-200">
              <h3 className="text-xs font-semibold text-neutral-900 mb-2">Therapeutic Implications</h3>
              <div className="space-y-1">
                {[
                  { strategy: "Anti-PD-1 monotherapy", prediction: "Low response", score: 0.2 },
                  { strategy: "Anti-PD-1 + Anti-CTLA-4", prediction: "Moderate", score: 0.45 },
                  { strategy: "Anti-PD-1 + anti-VEGF", prediction: "Moderate-High", score: 0.55 },
                  { strategy: "CAR-T (anti-GPC3)", prediction: "Experimental", score: 0.35 },
                ].map((t) => (
                  <div key={t.strategy} className="flex items-center gap-2">
                    <div className="flex-1 text-[10px] text-neutral-700">{t.strategy}</div>
                    <div className="w-28 h-2 bg-neutral-100 rounded-full overflow-hidden">
                      <div className="h-full bg-neutral-900 rounded-full" style={{ width: `${t.score * 100}%` }} />
                    </div>
                    <span className="text-[10px] text-neutral-500 w-8 text-right">{(t.score * 100).toFixed(0)}%</span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* ── Immune Signatures ─────────────────────────── */}
      {tab === "signature" && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="p-4 rounded-lg border border-neutral-200">
            <h3 className="text-sm font-semibold text-neutral-900 mb-3">Immune Feature Radar</h3>
            <div className="h-60">
              <ResponsiveContainer width="100%" height="100%">
                <RadarChart data={IMMUNE_AXES}>
                  <PolarGrid stroke="#e5e5e5" />
                  <PolarAngleAxis dataKey="axis" tick={{ fontSize: 9 }} />
                  <PolarRadiusAxis tick={{ fontSize: 8 }} domain={[0, 100]} />
                  <Radar dataKey="value" stroke="#171717" fill="#171717" fillOpacity={0.12} />
                  <Tooltip contentStyle={{ fontSize: 11, border: "1px solid #e5e5e5" }} />
                </RadarChart>
              </ResponsiveContainer>
            </div>
          </div>
          <div className="p-4 rounded-lg border border-neutral-200">
            <h3 className="text-sm font-semibold text-neutral-900 mb-3">Signature Scores</h3>
            <div className="space-y-2">
              {[
                { name: "T-cell Inflamed GEP (Ayers)", score: 28, percentile: 22, interpretation: "Low — immune desert" },
                { name: "TIDE Score", score: 1.8, percentile: 75, interpretation: "High dysfunction — poor ICI response" },
                { name: "IFNγ Signature", score: -0.42, percentile: 18, interpretation: "Below median — suppressed" },
                { name: "Cytolytic Activity (CYT)", score: 2.1, percentile: 15, interpretation: "Low GZMA/PRF1 expression" },
                { name: "TGF-β Signature", score: 0.85, percentile: 82, interpretation: "High — immune exclusion driver" },
                { name: "Angiogenesis Score", score: 0.62, percentile: 68, interpretation: "Moderate — VEGF targetable" },
              ].map((s) => (
                <div key={s.name} className="p-2 rounded border border-neutral-100">
                  <div className="flex items-center justify-between mb-1">
                    <span className="text-xs font-medium text-neutral-900">{s.name}</span>
                    <span className="text-xs font-bold text-neutral-900">{s.score}</span>
                  </div>
                  <div className="w-full h-1.5 bg-neutral-100 rounded-full mb-1">
                    <div className="h-full bg-neutral-700 rounded-full" style={{ width: `${s.percentile}%` }} />
                  </div>
                  <p className="text-[10px] text-neutral-500">{s.interpretation} (P{s.percentile})</p>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
