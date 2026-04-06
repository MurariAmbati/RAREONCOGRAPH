import React, { useState } from "react";
import {
  Layers,
  Dna,
  FlaskConical,
  Network,
  BarChart3,
  Activity,
  FileText,
} from "lucide-react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  ScatterChart,
  Scatter,
  LineChart,
  Line,
  RadarChart,
  PolarGrid,
  PolarAngleAxis,
  PolarRadiusAxis,
  Radar,
} from "recharts";

/* ── demo data ───────────────────────────────────────────── */

const OMICS_LAYERS = [
  { name: "Whole Exome", status: "complete" as const, variants: 142, drivers: 5, tmb: 4.2 },
  { name: "RNA-Seq", status: "complete" as const, variants: null, drivers: null, tmb: null, deGenes: 1247, pathways: 18 },
  { name: "Methylation (450K)", status: "complete" as const, variants: null, drivers: null, tmb: null, dmrs: 3421, promoterSilenced: 12 },
  { name: "Proteomics (TMT)", status: "processing" as const, variants: null, drivers: null, tmb: null, proteins: 6800, diffExpr: 342 },
  { name: "Metabolomics", status: "pending" as const },
  { name: "ATAC-Seq", status: "pending" as const },
];

const MOFA_FACTORS = [
  { factor: "Factor 1", genomic: 0.42, transcriptomic: 0.78, epigenomic: 0.65, proteomic: 0.31, label: "Wnt/β-catenin" },
  { factor: "Factor 2", genomic: 0.81, transcriptomic: 0.55, epigenomic: 0.20, proteomic: 0.68, label: "p53 Signaling" },
  { factor: "Factor 3", genomic: 0.15, transcriptomic: 0.62, epigenomic: 0.82, proteomic: 0.41, label: "Steroidogenesis" },
  { factor: "Factor 4", genomic: 0.35, transcriptomic: 0.45, epigenomic: 0.38, proteomic: 0.72, label: "Immune Evasion" },
  { factor: "Factor 5", genomic: 0.58, transcriptomic: 0.28, epigenomic: 0.52, proteomic: 0.25, label: "Cell Cycle" },
];

const PATHWAY_ACTIVITY = [
  { pathway: "Wnt/β-catenin", genomic: 85, transcriptomic: 78, proteomic: 62, consensus: 75 },
  { pathway: "p53 signaling", genomic: 92, transcriptomic: 88, proteomic: 84, consensus: 88 },
  { pathway: "Steroidogenesis", genomic: 30, transcriptomic: 72, proteomic: 65, consensus: 56 },
  { pathway: "PI3K/AKT/mTOR", genomic: 45, transcriptomic: 55, proteomic: 70, consensus: 57 },
  { pathway: "DNA Damage Response", genomic: 60, transcriptomic: 42, proteomic: 38, consensus: 47 },
  { pathway: "Cell Cycle", genomic: 72, transcriptomic: 68, proteomic: 58, consensus: 66 },
  { pathway: "IGF Signaling", genomic: 25, transcriptomic: 80, proteomic: 75, consensus: 60 },
  { pathway: "Notch Pathway", genomic: 15, transcriptomic: 32, proteomic: 28, consensus: 25 },
];

const SNF_CLUSTERS = [
  { x: 12, y: 8, cluster: "A", size: 15, samples: 23, label: "Wnt-high / steroid-low" },
  { x: 28, y: 22, cluster: "A", size: 12, samples: 23, label: "Wnt-high / steroid-low" },
  { x: 55, y: 45, cluster: "B", size: 18, samples: 31, label: "p53-mutant / proliferative" },
  { x: 62, y: 52, cluster: "B", size: 14, samples: 31, label: "p53-mutant / proliferative" },
  { x: 40, y: 70, cluster: "C", size: 10, samples: 12, label: "Immune-enriched" },
  { x: 35, y: 65, cluster: "C", size: 8, samples: 12, label: "Immune-enriched" },
  { x: 78, y: 30, cluster: "D", size: 16, samples: 8, label: "Steroid-high / quiescent" },
];

const METHYLATION_PROFILE = [
  { region: "RASSF1A promoter", status: "Hypermethylated", beta: 0.85, consequence: "Tumor suppressor silencing" },
  { region: "CDKN2A promoter", status: "Hypermethylated", beta: 0.78, consequence: "p16 loss → CDK4/6 activation" },
  { region: "IGF2/H19 ICR", status: "Hypomethylated", beta: 0.22, consequence: "IGF2 overexpression (LOI)" },
  { region: "MLH1 promoter", status: "Normal", beta: 0.12, consequence: "MMR intact" },
  { region: "MGMT promoter", status: "Normal", beta: 0.08, consequence: "TMZ sensitivity maintained" },
  { region: "Global LINE-1", status: "Hypomethylated", beta: 0.35, consequence: "Chromosomal instability" },
];

export default function MultiOmicsPage() {
  const [tab, setTab] = useState<"integration" | "pathways" | "methylation" | "clusters">("integration");

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-neutral-900">Multi-Omics Integration</h1>
          <p className="text-sm text-neutral-500 mt-1">MOFA+, SNF clustering, pathway consensus, and cross-layer methylation analysis</p>
        </div>
      </div>

      {/* ── data layer status ─────────────────────────── */}
      <div className="grid grid-cols-6 gap-2">
        {OMICS_LAYERS.map((l) => (
          <div key={l.name} className={`p-3 rounded-lg border ${l.status === "complete" ? "border-neutral-900 bg-neutral-50" : l.status === "processing" ? "border-neutral-400 bg-neutral-50" : "border-neutral-200"}`}>
            <div className="flex items-center gap-1 mb-1">
              <div className={`w-2 h-2 rounded-full ${l.status === "complete" ? "bg-neutral-900" : l.status === "processing" ? "bg-neutral-500 animate-pulse" : "bg-neutral-300"}`} />
              <span className="text-[10px] font-semibold text-neutral-700 capitalize">{l.status}</span>
            </div>
            <p className="text-xs font-bold text-neutral-900">{l.name}</p>
          </div>
        ))}
      </div>

      <div className="flex gap-1 border-b border-neutral-200 pb-px">
        {(["integration", "pathways", "methylation", "clusters"] as const).map((t) => (
          <button key={t} onClick={() => setTab(t)} className={`px-4 py-2 text-xs font-medium capitalize rounded-t-lg ${tab === t ? "bg-neutral-900 text-white" : "text-neutral-500 hover:bg-neutral-100"}`}>{t === "integration" ? "MOFA+ Factors" : t === "pathways" ? "Pathway Activity" : t === "methylation" ? "Methylation" : "Patient Clusters"}</button>
        ))}
      </div>

      {/* ── MOFA Factors ──────────────────────────────── */}
      {tab === "integration" && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="p-4 rounded-lg border border-neutral-200">
            <h3 className="text-sm font-semibold text-neutral-900 mb-3">Factor Weights by Omics Layer</h3>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={MOFA_FACTORS}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e5e5e5" />
                  <XAxis dataKey="factor" tick={{ fontSize: 10 }} />
                  <YAxis tick={{ fontSize: 10 }} domain={[0, 1]} />
                  <Tooltip contentStyle={{ fontSize: 11, border: "1px solid #e5e5e5" }} />
                  <Bar dataKey="genomic" fill="#171717" name="Genomic" />
                  <Bar dataKey="transcriptomic" fill="#525252" name="Transcriptomic" />
                  <Bar dataKey="epigenomic" fill="#a3a3a3" name="Epigenomic" />
                  <Bar dataKey="proteomic" fill="#d4d4d4" name="Proteomic" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
          <div className="p-4 rounded-lg border border-neutral-200">
            <h3 className="text-sm font-semibold text-neutral-900 mb-3">Factor Interpretation</h3>
            <div className="space-y-2">
              {MOFA_FACTORS.map((f) => (
                <div key={f.factor} className="flex items-center gap-3 p-2 rounded border border-neutral-100">
                  <div className="w-8 h-8 rounded bg-neutral-900 text-white flex items-center justify-center text-xs font-bold">{f.factor.split(" ")[1]}</div>
                  <div className="flex-1">
                    <p className="text-xs font-semibold text-neutral-900">{f.label}</p>
                    <p className="text-[10px] text-neutral-500">Dominant layer: {["genomic", "transcriptomic", "epigenomic", "proteomic"].reduce((max, key) => (f[key as keyof typeof f] as number) > (f[max as keyof typeof f] as number) ? key : max, "genomic")}</p>
                  </div>
                  <div className="text-right">
                    <p className="text-sm font-bold text-neutral-900">{Math.max(f.genomic, f.transcriptomic, f.epigenomic, f.proteomic).toFixed(2)}</p>
                    <p className="text-[10px] text-neutral-500">max weight</p>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* ── Pathway Consensus ─────────────────────────── */}
      {tab === "pathways" && (
        <div className="p-4 rounded-lg border border-neutral-200">
          <h3 className="text-sm font-semibold text-neutral-900 mb-3">Cross-Omics Pathway Activity (%)</h3>
          <div className="overflow-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-neutral-200 text-neutral-500">
                  <th className="text-left pb-2">Pathway</th>
                  <th className="text-right pb-2">Genomic</th>
                  <th className="text-right pb-2">Transcriptomic</th>
                  <th className="text-right pb-2">Proteomic</th>
                  <th className="text-right pb-2">Consensus</th>
                  <th className="pb-2 w-32">Level</th>
                </tr>
              </thead>
              <tbody>
                {PATHWAY_ACTIVITY.sort((a, b) => b.consensus - a.consensus).map((p) => (
                  <tr key={p.pathway} className="border-b border-neutral-100">
                    <td className="py-2 font-medium text-neutral-900">{p.pathway}</td>
                    <td className="text-right py-2">{p.genomic}</td>
                    <td className="text-right py-2">{p.transcriptomic}</td>
                    <td className="text-right py-2">{p.proteomic}</td>
                    <td className="text-right py-2 font-bold">{p.consensus}</td>
                    <td className="py-2">
                      <div className="w-full h-2 bg-neutral-100 rounded-full overflow-hidden">
                        <div className="h-full bg-neutral-900 rounded-full" style={{ width: `${p.consensus}%` }} />
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* ── Methylation ───────────────────────────────── */}
      {tab === "methylation" && (
        <div className="p-4 rounded-lg border border-neutral-200">
          <h3 className="text-sm font-semibold text-neutral-900 mb-3">Key Methylation Sites</h3>
          <div className="overflow-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-neutral-200 text-neutral-500">
                  <th className="text-left pb-2">Region</th>
                  <th className="text-left pb-2">Status</th>
                  <th className="text-right pb-2">β-value</th>
                  <th className="text-left pb-2">Consequence</th>
                </tr>
              </thead>
              <tbody>
                {METHYLATION_PROFILE.map((m) => (
                  <tr key={m.region} className="border-b border-neutral-100">
                    <td className="py-2 font-mono text-[10px] font-medium">{m.region}</td>
                    <td className="py-2"><span className={`px-1.5 py-0.5 rounded text-[10px] ${m.status === "Hypermethylated" ? "bg-neutral-900 text-white" : m.status === "Hypomethylated" ? "bg-neutral-700 text-white" : "bg-neutral-200 text-neutral-700"}`}>{m.status}</span></td>
                    <td className="text-right py-2 font-bold">{m.beta.toFixed(2)}</td>
                    <td className="py-2 text-neutral-600">{m.consequence}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* ── Patient Clusters ──────────────────────────── */}
      {tab === "clusters" && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="p-4 rounded-lg border border-neutral-200">
            <h3 className="text-sm font-semibold text-neutral-900 mb-3">SNF Patient Clusters (t-SNE)</h3>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <ScatterChart>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e5e5e5" />
                  <XAxis type="number" dataKey="x" tick={{ fontSize: 10 }} name="t-SNE 1" />
                  <YAxis type="number" dataKey="y" tick={{ fontSize: 10 }} name="t-SNE 2" />
                  <Tooltip contentStyle={{ fontSize: 11, border: "1px solid #e5e5e5" }} formatter={(v: number, name: string) => [v, name]} />
                  <Scatter name="Cluster A" data={SNF_CLUSTERS.filter((c) => c.cluster === "A")} fill="#171717" />
                  <Scatter name="Cluster B" data={SNF_CLUSTERS.filter((c) => c.cluster === "B")} fill="#525252" />
                  <Scatter name="Cluster C" data={SNF_CLUSTERS.filter((c) => c.cluster === "C")} fill="#a3a3a3" />
                  <Scatter name="Cluster D" data={SNF_CLUSTERS.filter((c) => c.cluster === "D")} fill="#d4d4d4" />
                </ScatterChart>
              </ResponsiveContainer>
            </div>
          </div>
          <div className="p-4 rounded-lg border border-neutral-200">
            <h3 className="text-sm font-semibold text-neutral-900 mb-3">Cluster Annotations</h3>
            <div className="space-y-2">
              {[
                { id: "A", label: "Wnt-high / steroid-low", samples: 23, survival: "18.2 mo", response: "Mitotane sensitive" },
                { id: "B", label: "p53-mutant / proliferative", samples: 31, survival: "8.4 mo", response: "EDP-Mitotane" },
                { id: "C", label: "Immune-enriched", samples: 12, survival: "24.1 mo", response: "ICI candidates" },
                { id: "D", label: "Steroid-high / quiescent", samples: 8, survival: "32.5 mo", response: "Observation" },
              ].map((c) => (
                <div key={c.id} className="p-3 rounded border border-neutral-200">
                  <div className="flex items-center gap-2 mb-1">
                    <span className="w-6 h-6 rounded bg-neutral-900 text-white flex items-center justify-center text-xs font-bold">{c.id}</span>
                    <span className="text-xs font-semibold text-neutral-900">{c.label}</span>
                  </div>
                  <div className="grid grid-cols-3 gap-2 text-[10px] text-neutral-600">
                    <span>n = {c.samples}</span>
                    <span>mOS {c.survival}</span>
                    <span>{c.response}</span>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
