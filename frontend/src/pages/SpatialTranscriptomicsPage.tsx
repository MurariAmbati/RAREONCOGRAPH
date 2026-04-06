import React, { useState } from "react";
import {
  MapPin,
  Layers,
  Target,
  Microscope,
  BarChart3,
  Grid,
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
} from "recharts";

/* ── demo data ───────────────────────────────────────────── */

const SPATIAL_SPOTS = Array.from({ length: 40 }, (_, i) => ({
  x: Math.random() * 100,
  y: Math.random() * 100,
  region: ["Tumor core", "Tumor periphery", "Immune niche", "Stromal", "Necrotic"][Math.floor(Math.random() * 5)],
  gene: ["SF1", "STAR", "CD8A", "CD163", "FAP", "PECAM1"][Math.floor(Math.random() * 6)],
  expression: Math.random() * 10,
}));

const REGIONS = [
  { name: "Tumor Core", spots: 1245, dominantCell: "Malignant (ACC)", markers: "SF1+, CYP11B1+, Ki67 high", immune: "Immune desert" },
  { name: "Tumor Periphery", spots: 856, dominantCell: "Mixed malignant + CAF", markers: "SF1+, FAP+, ACTA2+", immune: "CAF barrier" },
  { name: "Immune Niche", spots: 342, dominantCell: "CD8+ T, Treg, DC", markers: "CD3+, FOXP3+, CD11c+", immune: "Tertiary lymphoid structure" },
  { name: "Stromal Band", spots: 567, dominantCell: "Fibroblasts + Endothelial", markers: "COL1A1+, PECAM1+", immune: "Excluded" },
  { name: "Necrotic Zone", spots: 189, dominantCell: "Debris / apoptotic", markers: "CASP3+, HMGB1+", immune: "None" },
];

const LR_INTERACTIONS = [
  { ligand: "PD-L1 (CD274)", receptor: "PD-1 (PDCD1)", sender: "Malignant", receiver: "CD8+ T cell", score: 0.92, significance: "***" },
  { ligand: "CXCL12", receptor: "CXCR4", sender: "Fibroblast", receiver: "Malignant", score: 0.85, significance: "***" },
  { ligand: "TGF-β1", receptor: "TGFBR2", sender: "Macrophage M2", receiver: "Fibroblast", score: 0.81, significance: "***" },
  { ligand: "VEGFA", receptor: "KDR", sender: "Malignant", receiver: "Endothelial", score: 0.78, significance: "**" },
  { ligand: "WNT5A", receptor: "FZD5", sender: "Malignant", receiver: "Malignant (auto)", score: 0.74, significance: "**" },
  { ligand: "CCL2", receptor: "CCR2", sender: "Malignant", receiver: "Macrophage", score: 0.71, significance: "**" },
  { ligand: "IL-10", receptor: "IL10RA", sender: "Treg", receiver: "Macrophage M2", score: 0.68, significance: "**" },
  { ligand: "CXCL9", receptor: "CXCR3", sender: "DC", receiver: "CD8+ T cell", score: 0.55, significance: "*" },
];

const DISTANCE_ANALYSIS = [
  { pair: "CD8 ↔ Malignant", median: 85, unit: "μm", interpretation: "Excluded — T cells distant from tumor" },
  { pair: "Treg ↔ CD8", median: 22, unit: "μm", interpretation: "Close proximity — active suppression" },
  { pair: "M2 Mac ↔ Malignant", median: 35, unit: "μm", interpretation: "Peritumoral — immunosuppressive niche" },
  { pair: "CAF ↔ CD8", median: 18, unit: "μm", interpretation: "CAFs form physical barrier to T cells" },
  { pair: "DC ↔ CD8", median: 15, unit: "μm", interpretation: "Co-localized in TLS — antigen presentation" },
];

export default function SpatialTranscriptomicsPage() {
  const [tab, setTab] = useState<"map" | "regions" | "interactions" | "distances">("map");

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-neutral-900">Spatial Transcriptomics</h1>
          <p className="text-sm text-neutral-500 mt-1">10x Visium spatial gene expression, region detection, and ligand-receptor interaction analysis</p>
        </div>
      </div>

      {/* ── KPIs ───────────────────────────────────────── */}
      <div className="grid grid-cols-5 gap-3">
        {[
          { label: "Total Spots", value: "3,199" },
          { label: "Regions Detected", value: REGIONS.length.toString() },
          { label: "L-R Interactions", value: LR_INTERACTIONS.length.toString() },
          { label: "Genes Detected", value: "18,421" },
          { label: "Resolution", value: "55 μm" },
        ].map((k) => (
          <div key={k.label} className="p-3 rounded-lg border border-neutral-200 text-center">
            <p className="text-xl font-bold text-neutral-900">{k.value}</p>
            <p className="text-[10px] text-neutral-500">{k.label}</p>
          </div>
        ))}
      </div>

      <div className="flex gap-1 border-b border-neutral-200 pb-px">
        {(["map", "regions", "interactions", "distances"] as const).map((t) => (
          <button key={t} onClick={() => setTab(t)} className={`px-4 py-2 text-xs font-medium rounded-t-lg ${tab === t ? "bg-neutral-900 text-white" : "text-neutral-500 hover:bg-neutral-100"}`}>{t === "map" ? "Spatial Map" : t === "regions" ? "Tissue Regions" : t === "interactions" ? "L-R Interactions" : "Distance Analysis"}</button>
        ))}
      </div>

      {/* ── map ───────────────────────────────────────── */}
      {tab === "map" && (
        <div className="p-4 rounded-lg border border-neutral-200">
          <h3 className="text-sm font-semibold text-neutral-900 mb-3">Spatial Gene Expression Map</h3>
          <div className="h-80">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart>
                <CartesianGrid strokeDasharray="3 3" stroke="#e5e5e5" />
                <XAxis type="number" dataKey="x" tick={{ fontSize: 10 }} name="X (μm)" domain={[0, 100]} />
                <YAxis type="number" dataKey="y" tick={{ fontSize: 10 }} name="Y (μm)" domain={[0, 100]} />
                <Tooltip contentStyle={{ fontSize: 11, border: "1px solid #e5e5e5" }} formatter={(v: number, name: string) => [typeof v === "number" ? v.toFixed(1) : v, name]} />
                <Scatter name="Tumor core" data={SPATIAL_SPOTS.filter((s) => s.region === "Tumor core")} fill="#171717" />
                <Scatter name="Periphery" data={SPATIAL_SPOTS.filter((s) => s.region === "Tumor periphery")} fill="#525252" />
                <Scatter name="Immune" data={SPATIAL_SPOTS.filter((s) => s.region === "Immune niche")} fill="#737373" />
                <Scatter name="Stromal" data={SPATIAL_SPOTS.filter((s) => s.region === "Stromal")} fill="#a3a3a3" />
                <Scatter name="Necrotic" data={SPATIAL_SPOTS.filter((s) => s.region === "Necrotic")} fill="#d4d4d4" />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
          <div className="flex flex-wrap gap-3 mt-3">
            {["Tumor core", "Tumor periphery", "Immune niche", "Stromal", "Necrotic"].map((r, i) => (
              <div key={r} className="flex items-center gap-1.5 text-[10px] text-neutral-600">
                <div className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: ["#171717", "#525252", "#737373", "#a3a3a3", "#d4d4d4"][i] }} />
                {r}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* ── regions ───────────────────────────────────── */}
      {tab === "regions" && (
        <div className="p-4 rounded-lg border border-neutral-200">
          <h3 className="text-sm font-semibold text-neutral-900 mb-3">Detected Tissue Regions</h3>
          <div className="space-y-2">
            {REGIONS.map((r) => (
              <div key={r.name} className="p-3 rounded border border-neutral-200">
                <div className="flex items-center justify-between mb-1">
                  <span className="text-sm font-semibold text-neutral-900">{r.name}</span>
                  <span className="text-xs text-neutral-500">{r.spots} spots</span>
                </div>
                <div className="grid grid-cols-3 gap-2 text-[10px] text-neutral-600">
                  <div><strong>Dominant:</strong> {r.dominantCell}</div>
                  <div><strong>Markers:</strong> {r.markers}</div>
                  <div><strong>Immune:</strong> {r.immune}</div>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* ── L-R interactions ──────────────────────────── */}
      {tab === "interactions" && (
        <div className="p-4 rounded-lg border border-neutral-200">
          <h3 className="text-sm font-semibold text-neutral-900 mb-3">Ligand-Receptor Interactions (CellChat)</h3>
          <div className="overflow-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-neutral-200 text-neutral-500">
                  <th className="text-left pb-2">Ligand</th>
                  <th className="text-left pb-2">Receptor</th>
                  <th className="text-left pb-2">Sender</th>
                  <th className="text-left pb-2">Receiver</th>
                  <th className="text-right pb-2">Score</th>
                  <th className="text-center pb-2">Sig.</th>
                </tr>
              </thead>
              <tbody>
                {LR_INTERACTIONS.map((lr) => (
                  <tr key={`${lr.ligand}-${lr.receptor}`} className="border-b border-neutral-100">
                    <td className="py-2 font-mono text-[10px]">{lr.ligand}</td>
                    <td className="py-2 font-mono text-[10px]">{lr.receptor}</td>
                    <td className="py-2 text-neutral-600">{lr.sender}</td>
                    <td className="py-2 text-neutral-600">{lr.receiver}</td>
                    <td className="text-right py-2 font-bold">{lr.score.toFixed(2)}</td>
                    <td className="text-center py-2 text-neutral-500">{lr.significance}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* ── distances ─────────────────────────────────── */}
      {tab === "distances" && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="p-4 rounded-lg border border-neutral-200">
            <h3 className="text-sm font-semibold text-neutral-900 mb-3">Cell-Cell Distance Analysis</h3>
            <div className="h-52">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={DISTANCE_ANALYSIS} layout="vertical">
                  <CartesianGrid strokeDasharray="3 3" stroke="#e5e5e5" />
                  <XAxis type="number" tick={{ fontSize: 10 }} unit=" μm" />
                  <YAxis type="category" dataKey="pair" tick={{ fontSize: 9 }} width={110} />
                  <Tooltip contentStyle={{ fontSize: 11, border: "1px solid #e5e5e5" }} formatter={(v: number) => `${v} μm`} />
                  <Bar dataKey="median" fill="#171717" radius={[0, 4, 4, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
          <div className="p-4 rounded-lg border border-neutral-200">
            <h3 className="text-sm font-semibold text-neutral-900 mb-3">Spatial Interpretation</h3>
            <div className="space-y-2">
              {DISTANCE_ANALYSIS.map((d) => (
                <div key={d.pair} className="flex items-start gap-2 p-2 rounded border border-neutral-100">
                  <MapPin className="h-3 w-3 text-neutral-400 mt-0.5 flex-shrink-0" />
                  <div>
                    <p className="text-xs font-medium text-neutral-900">{d.pair} — {d.median} {d.unit}</p>
                    <p className="text-[10px] text-neutral-500">{d.interpretation}</p>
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
