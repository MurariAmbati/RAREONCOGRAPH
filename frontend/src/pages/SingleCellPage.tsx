import React, { useState } from "react";
import {
  Circle,
  Layers,
  Target,
  BarChart3,
  Search,
  Filter,
} from "lucide-react";
import {
  ScatterChart,
  Scatter,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  BarChart,
  Bar,
  RadarChart,
  PolarGrid,
  PolarAngleAxis,
  PolarRadiusAxis,
  Radar,
} from "recharts";

/* ── demo data ───────────────────────────────────────────── */

const CELL_CLUSTERS = [
  { x: 5, y: 12, cluster: "Malignant", cells: 3421, markers: "SF1+, STAR+, CYP11B1+", color: "#171717" },
  { x: 8, y: 15, cluster: "Malignant", cells: 3421, markers: "SF1+, STAR+, CYP11B1+", color: "#171717" },
  { x: 12, y: 10, cluster: "Malignant", cells: 3421, markers: "SF1+, STAR+, CYP11B1+", color: "#171717" },
  { x: 35, y: 40, cluster: "CD8+ T cell", cells: 412, markers: "CD3+, CD8A+, GZMA+", color: "#525252" },
  { x: 38, y: 45, cluster: "CD8+ T cell", cells: 412, markers: "CD3+, CD8A+, GZMA+", color: "#525252" },
  { x: 28, y: 55, cluster: "Treg", cells: 389, markers: "CD4+, FOXP3+, IL2RA+", color: "#737373" },
  { x: 60, y: 25, cluster: "Macrophage M2", cells: 856, markers: "CD68+, CD163+, MRC1+", color: "#a3a3a3" },
  { x: 65, y: 28, cluster: "Macrophage M2", cells: 856, markers: "CD68+, CD163+, MRC1+", color: "#a3a3a3" },
  { x: 55, y: 65, cluster: "Fibroblast", cells: 1102, markers: "ACTA2+, FAP+, COL1A1+", color: "#d4d4d4" },
  { x: 58, y: 70, cluster: "Fibroblast", cells: 1102, markers: "ACTA2+, FAP+, COL1A1+", color: "#d4d4d4" },
  { x: 80, y: 50, cluster: "Endothelial", cells: 298, markers: "PECAM1+, CDH5+", color: "#e5e5e5" },
];

const CELL_TYPES = [
  { type: "Malignant (ACC)", count: 3421, fraction: 0.48, subtype: "Steroidogenic" },
  { type: "Cancer-Associated Fibroblasts", count: 1102, fraction: 0.155, subtype: "Myofibroblast" },
  { type: "Macrophage M2", count: 856, fraction: 0.12, subtype: "TAM / immunosuppressive" },
  { type: "CD8+ T cells", count: 412, fraction: 0.058, subtype: "Exhausted (PD1+/TIM3+)" },
  { type: "Regulatory T cells", count: 389, fraction: 0.055, subtype: "Effector Treg" },
  { type: "Endothelial cells", count: 298, fraction: 0.042, subtype: "Tumor vasculature" },
  { type: "NK cells", count: 145, fraction: 0.020, subtype: "CD56dim" },
  { type: "B cells", count: 112, fraction: 0.016, subtype: "Naive" },
  { type: "Dendritic cells", count: 89, fraction: 0.012, subtype: "cDC2" },
  { type: "Mast cells", count: 67, fraction: 0.009, subtype: null },
];

const DE_GENES = [
  { gene: "SF1 (NR5A1)", logFC: 4.2, pAdj: 1.2e-42, cluster: "Malignant", direction: "up" as const },
  { gene: "STAR", logFC: 3.8, pAdj: 3.5e-38, cluster: "Malignant", direction: "up" as const },
  { gene: "CYP11B1", logFC: 3.5, pAdj: 8.1e-35, cluster: "Malignant", direction: "up" as const },
  { gene: "PDCD1 (PD-1)", logFC: 2.8, pAdj: 1.4e-22, cluster: "CD8+ T cell", direction: "up" as const },
  { gene: "HAVCR2 (TIM-3)", logFC: 2.1, pAdj: 5.6e-18, cluster: "CD8+ T cell", direction: "up" as const },
  { gene: "FOXP3", logFC: 3.2, pAdj: 2.3e-28, cluster: "Treg", direction: "up" as const },
  { gene: "CD163", logFC: 2.9, pAdj: 4.7e-25, cluster: "Macrophage M2", direction: "up" as const },
  { gene: "FAP", logFC: 3.1, pAdj: 1.8e-27, cluster: "Fibroblast", direction: "up" as const },
  { gene: "GZMB", logFC: -1.8, pAdj: 3.2e-15, cluster: "CD8+ T cell", direction: "down" as const },
  { gene: "PRF1", logFC: -1.5, pAdj: 7.4e-12, cluster: "CD8+ T cell", direction: "down" as const },
];

const EXHAUSTION_RADAR = [
  { axis: "PD-1", value: 82 },
  { axis: "TIM-3", value: 68 },
  { axis: "LAG-3", value: 45 },
  { axis: "CTLA-4", value: 55 },
  { axis: "TIGIT", value: 72 },
  { axis: "TOX", value: 78 },
];

export default function SingleCellPage() {
  const [tab, setTab] = useState<"umap" | "types" | "markers" | "exhaustion">("umap");

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-neutral-900">Single-Cell Analysis</h1>
          <p className="text-sm text-neutral-500 mt-1">scRNA-seq cell type annotation, TME deconvolution, and T-cell exhaustion profiling</p>
        </div>
      </div>

      {/* ── KPIs ───────────────────────────────────────── */}
      <div className="grid grid-cols-5 gap-3">
        {[
          { label: "Total Cells", value: "7,112" },
          { label: "Cell Types", value: CELL_TYPES.length.toString() },
          { label: "Malignant %", value: "48.1%" },
          { label: "Immune %", value: "26.3%" },
          { label: "Stromal %", value: "25.6%" },
        ].map((k) => (
          <div key={k.label} className="p-3 rounded-lg border border-neutral-200 text-center">
            <p className="text-xl font-bold text-neutral-900">{k.value}</p>
            <p className="text-[10px] text-neutral-500">{k.label}</p>
          </div>
        ))}
      </div>

      <div className="flex gap-1 border-b border-neutral-200 pb-px">
        {(["umap", "types", "markers", "exhaustion"] as const).map((t) => (
          <button key={t} onClick={() => setTab(t)} className={`px-4 py-2 text-xs font-medium rounded-t-lg ${tab === t ? "bg-neutral-900 text-white" : "text-neutral-500 hover:bg-neutral-100"}`}>{t === "umap" ? "UMAP Projection" : t === "types" ? "Cell Types" : t === "markers" ? "DE Markers" : "T-cell Exhaustion"}</button>
        ))}
      </div>

      {/* ── UMAP ──────────────────────────────────────── */}
      {tab === "umap" && (
        <div className="p-4 rounded-lg border border-neutral-200">
          <h3 className="text-sm font-semibold text-neutral-900 mb-3">UMAP Embedding — Annotated Cell Clusters</h3>
          <div className="h-80">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart>
                <CartesianGrid strokeDasharray="3 3" stroke="#e5e5e5" />
                <XAxis type="number" dataKey="x" tick={{ fontSize: 10 }} name="UMAP1" />
                <YAxis type="number" dataKey="y" tick={{ fontSize: 10 }} name="UMAP2" />
                <Tooltip contentStyle={{ fontSize: 11, border: "1px solid #e5e5e5" }} />
                <Scatter name="Malignant" data={CELL_CLUSTERS.filter((c) => c.cluster === "Malignant")} fill="#171717" />
                <Scatter name="CD8+ T" data={CELL_CLUSTERS.filter((c) => c.cluster === "CD8+ T cell")} fill="#525252" />
                <Scatter name="Treg" data={CELL_CLUSTERS.filter((c) => c.cluster === "Treg")} fill="#737373" />
                <Scatter name="Macrophage M2" data={CELL_CLUSTERS.filter((c) => c.cluster === "Macrophage M2")} fill="#a3a3a3" />
                <Scatter name="Fibroblast" data={CELL_CLUSTERS.filter((c) => c.cluster === "Fibroblast")} fill="#d4d4d4" />
                <Scatter name="Endothelial" data={CELL_CLUSTERS.filter((c) => c.cluster === "Endothelial")} fill="#e5e5e5" />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
          <div className="flex flex-wrap gap-3 mt-3">
            {["Malignant", "CD8+ T cell", "Treg", "Macrophage M2", "Fibroblast", "Endothelial"].map((c, i) => (
              <div key={c} className="flex items-center gap-1.5 text-[10px] text-neutral-600">
                <div className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: ["#171717", "#525252", "#737373", "#a3a3a3", "#d4d4d4", "#e5e5e5"][i] }} />
                {c}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* ── cell types ────────────────────────────────── */}
      {tab === "types" && (
        <div className="p-4 rounded-lg border border-neutral-200">
          <h3 className="text-sm font-semibold text-neutral-900 mb-3">Cell Type Composition</h3>
          <div className="overflow-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-neutral-200 text-neutral-500">
                  <th className="text-left pb-2">Cell Type</th>
                  <th className="text-right pb-2">Count</th>
                  <th className="text-right pb-2">Fraction</th>
                  <th className="pb-2 w-32">Bar</th>
                  <th className="text-left pb-2">Subtype</th>
                </tr>
              </thead>
              <tbody>
                {CELL_TYPES.map((c) => (
                  <tr key={c.type} className="border-b border-neutral-100">
                    <td className="py-2 font-medium text-neutral-900">{c.type}</td>
                    <td className="text-right py-2">{c.count.toLocaleString()}</td>
                    <td className="text-right py-2 font-bold">{(c.fraction * 100).toFixed(1)}%</td>
                    <td className="py-2">
                      <div className="w-full h-2 bg-neutral-100 rounded-full overflow-hidden">
                        <div className="h-full bg-neutral-900 rounded-full" style={{ width: `${(c.fraction / CELL_TYPES[0].fraction) * 100}%` }} />
                      </div>
                    </td>
                    <td className="py-2 text-neutral-500">{c.subtype || "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* ── DE markers ────────────────────────────────── */}
      {tab === "markers" && (
        <div className="p-4 rounded-lg border border-neutral-200">
          <h3 className="text-sm font-semibold text-neutral-900 mb-3">Differentially Expressed Marker Genes</h3>
          <div className="overflow-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-neutral-200 text-neutral-500">
                  <th className="text-left pb-2">Gene</th>
                  <th className="text-right pb-2">log₂FC</th>
                  <th className="text-right pb-2">p-adj</th>
                  <th className="text-left pb-2">Cluster</th>
                  <th className="text-center pb-2">Direction</th>
                </tr>
              </thead>
              <tbody>
                {DE_GENES.map((g) => (
                  <tr key={g.gene} className="border-b border-neutral-100">
                    <td className="py-2 font-mono text-[10px] font-bold">{g.gene}</td>
                    <td className="text-right py-2">{g.logFC > 0 ? "+" : ""}{g.logFC.toFixed(1)}</td>
                    <td className="text-right py-2 font-mono text-[10px]">{g.pAdj.toExponential(1)}</td>
                    <td className="py-2 text-neutral-600">{g.cluster}</td>
                    <td className="text-center py-2"><span className={`px-1.5 py-0.5 rounded text-[10px] font-bold ${g.direction === "up" ? "bg-neutral-900 text-white" : "bg-neutral-300 text-neutral-700"}`}>{g.direction === "up" ? "↑" : "↓"}</span></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* ── exhaustion ────────────────────────────────── */}
      {tab === "exhaustion" && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="p-4 rounded-lg border border-neutral-200">
            <h3 className="text-sm font-semibold text-neutral-900 mb-3">CD8+ T-cell Exhaustion Markers</h3>
            <div className="h-60">
              <ResponsiveContainer width="100%" height="100%">
                <RadarChart data={EXHAUSTION_RADAR}>
                  <PolarGrid stroke="#e5e5e5" />
                  <PolarAngleAxis dataKey="axis" tick={{ fontSize: 10 }} />
                  <PolarRadiusAxis tick={{ fontSize: 8 }} domain={[0, 100]} />
                  <Radar dataKey="value" stroke="#171717" fill="#171717" fillOpacity={0.12} />
                  <Tooltip contentStyle={{ fontSize: 11, border: "1px solid #e5e5e5" }} />
                </RadarChart>
              </ResponsiveContainer>
            </div>
          </div>
          <div className="p-4 rounded-lg border border-neutral-200">
            <h3 className="text-sm font-semibold text-neutral-900 mb-3">Clinical Interpretation</h3>
            <div className="space-y-3 text-xs text-neutral-700">
              <p><strong>Exhaustion phenotype:</strong> CD8+ TILs show high co-expression of PD-1 (82%), TIGIT (72%), and TOX (78%), consistent with terminal exhaustion.</p>
              <p><strong>Functional deficit:</strong> Low GZMB (logFC −1.8) and PRF1 (logFC −1.5) indicate severely impaired cytotoxic function.</p>
              <p><strong>Therapeutic implications:</strong></p>
              <ul className="list-disc list-inside space-y-1 pl-2">
                <li>Anti-PD-1 alone unlikely to rescue terminally exhausted cells</li>
                <li>Anti-TIGIT + anti-PD-1 combination may reactivate progenitor-exhausted subset</li>
                <li>IL-15 agonist (eg. N-803) could expand less-exhausted memory precursors</li>
                <li>Adoptive cell therapy (TIL or neoantigen TCR-T) may bypass exhaustion</li>
              </ul>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
