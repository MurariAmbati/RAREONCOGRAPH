import React, { useState } from "react";
import {
  Dna,
  Search,
  AlertTriangle,
  CheckCircle,
  HelpCircle,
  ChevronDown,
  Filter,
  ExternalLink,
  BarChart3,
  Layers,
  Target,
  Pill,
} from "lucide-react";
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, RadarChart, PolarGrid, PolarAngleAxis, PolarRadiusAxis, Radar } from "recharts";

/* ── demo data ───────────────────────────────────────────── */

const VARIANTS = [
  { gene: "TP53", variant: "R273H", hgvs: "p.Arg273His", consequence: "Missense", classification: "Pathogenic", tier: "I", acmg: "Pathogenic (PS1, PM1, PM2, PM5, PP3)", revel: 0.96, cadd: 32.1, alphaMissense: 0.98, conservation: 0.99, drugSensitivity: ["MDM2 inhibitors (gain-of-function context)", "Platinum agents (reduced)"], structuralImpact: "Disrupts DNA-binding loop L3, abolishes DNA contact at major groove", vus: false, frequency: 0.45 },
  { gene: "CTNNB1", variant: "S45F", hgvs: "p.Ser45Phe", consequence: "Missense", classification: "Pathogenic", tier: "II", acmg: "Likely Pathogenic (PS1, PM1, PM5, PP3)", revel: 0.91, cadd: 28.5, alphaMissense: 0.94, conservation: 0.97, drugSensitivity: ["Wnt/β-catenin pathway inhibitors", "PORCN inhibitors"], structuralImpact: "Removes phosphorylation site for GSK-3β-mediated degradation", vus: false, frequency: 0.32 },
  { gene: "ZNRF3", variant: "E120*", hgvs: "p.Glu120Ter", consequence: "Nonsense", classification: "Pathogenic", tier: "III", acmg: "Pathogenic (PVS1, PM2)", revel: null, cadd: 40.0, alphaMissense: null, conservation: 0.88, drugSensitivity: ["Wnt pathway inhibitors (loss of Wnt suppressor)"], structuralImpact: "Truncation removes transmembrane and RING domains → loss of Wnt pathway suppression", vus: false, frequency: 0.28 },
  { gene: "PRKAR1A", variant: "Q163*", hgvs: "p.Gln163Ter", consequence: "Nonsense", classification: "Likely Pathogenic", tier: "III", acmg: "Likely Pathogenic (PVS1, PM2)", revel: null, cadd: 38.7, alphaMissense: null, conservation: 0.82, drugSensitivity: ["PKA pathway inhibitors"], structuralImpact: "Loss of regulatory subunit → constitutive PKA activation", vus: false, frequency: 0.15 },
  { gene: "NF1", variant: "L847P", hgvs: "p.Leu847Pro", consequence: "Missense", classification: "VUS", tier: "III", acmg: "Uncertain Significance (PM2, PP3)", revel: 0.72, cadd: 24.3, alphaMissense: 0.68, conservation: 0.75, drugSensitivity: ["MEK inhibitors (if loss-of-function confirmed)"], structuralImpact: "Located in GRD domain; proline may disrupt helix and impair RAS-GAP activity", vus: true, frequency: 0.08 },
  { gene: "ARID1A", variant: "R1722Q", hgvs: "p.Arg1722Gln", consequence: "Missense", classification: "VUS", tier: "IV", acmg: "Uncertain Significance (PM2, BP4)", revel: 0.45, cadd: 18.2, alphaMissense: 0.42, conservation: 0.60, drugSensitivity: ["EZH2 inhibitors (if loss-of-function confirmed)", "ATR inhibitors"], structuralImpact: "Located near ARID domain; functional impact uncertain", vus: true, frequency: 0.05 },
];

const IMPACT_RADAR = [
  { metric: "REVEL", value: 96 },
  { metric: "CADD", value: 80 },
  { metric: "AlphaMissense", value: 98 },
  { metric: "Conservation", value: 99 },
  { metric: "Structural", value: 92 },
  { metric: "Functional", value: 88 },
];

const RECLASSIFICATION = [
  { gene: "NF1 L847P", from: "VUS", to: "Likely Pathogenic", evidence: "AlphaFold structure shows severe steric clash; 3 functional studies support LOF", confidence: 0.72 },
  { gene: "ARID1A R1722Q", from: "VUS", to: "Likely Benign", evidence: "Tolerated in multiple species; no impact on SWI/SNF complex assembly in vitro", confidence: 0.58 },
];

export default function VariantEffectPage() {
  const [selectedVariant, setSelectedVariant] = useState(0);
  const [showVUSOnly, setShowVUSOnly] = useState(false);
  const [search, setSearch] = useState("");

  const filtered = VARIANTS.filter((v) => {
    if (showVUSOnly && !v.vus) return false;
    if (search) {
      const q = search.toLowerCase();
      return v.gene.toLowerCase().includes(q) || v.variant.toLowerCase().includes(q);
    }
    return true;
  });

  const variant = VARIANTS[selectedVariant];

  const classIcon = (cls: string) => {
    if (cls === "Pathogenic") return <AlertTriangle className="h-3.5 w-3.5 text-neutral-900" />;
    if (cls.includes("Likely")) return <AlertTriangle className="h-3.5 w-3.5 text-neutral-500" />;
    return <HelpCircle className="h-3.5 w-3.5 text-neutral-400" />;
  };

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-neutral-900">Variant Effect Predictor</h1>
          <p className="text-sm text-neutral-500 mt-1">AlphaFold structural analysis, functional impact prediction, and VUS reclassification</p>
        </div>
        <label className="flex items-center gap-2 text-xs text-neutral-600 cursor-pointer">
          <input type="checkbox" checked={showVUSOnly} onChange={() => setShowVUSOnly(!showVUSOnly)} className="h-3.5 w-3.5 rounded border-neutral-300 text-neutral-900 focus:ring-neutral-900" />
          VUS only
        </label>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* ── variant list ─────────────────────────────── */}
        <div className="space-y-2">
          <div className="relative mb-3">
            <Search className="absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-neutral-400" />
            <input type="text" value={search} onChange={(e) => setSearch(e.target.value)} placeholder="Search gene or variant…" className="w-full rounded-lg border border-neutral-200 pl-9 pr-3 py-2 text-sm focus:border-neutral-900 focus:ring-1 focus:ring-neutral-900 outline-none" />
          </div>
          {filtered.map((v, i) => {
            const origIdx = VARIANTS.indexOf(v);
            return (
              <button key={`${v.gene}-${v.variant}`} onClick={() => setSelectedVariant(origIdx)} className={`w-full text-left p-3 rounded-lg border transition-colors ${origIdx === selectedVariant ? "border-neutral-900 bg-neutral-50" : "border-neutral-200 hover:bg-neutral-50"}`}>
                <div className="flex items-center justify-between">
                  <span className="text-sm font-mono font-bold text-neutral-900">{v.gene} {v.variant}</span>
                  <span className={`text-[10px] font-bold px-1.5 py-0.5 rounded ${v.tier === "I" ? "bg-neutral-900 text-white" : v.tier === "II" ? "bg-neutral-700 text-white" : v.tier === "III" ? "bg-neutral-400 text-white" : "bg-neutral-200 text-neutral-600"}`}>
                    Tier {v.tier}
                  </span>
                </div>
                <div className="flex items-center gap-2 mt-1">
                  {classIcon(v.classification)}
                  <span className="text-xs text-neutral-600">{v.classification}</span>
                  <span className="text-[10px] text-neutral-400">VAF {(v.frequency * 100).toFixed(0)}%</span>
                </div>
              </button>
            );
          })}
        </div>

        {/* ── detail panel ─────────────────────────────── */}
        <div className="lg:col-span-2 space-y-4">
          {/* header */}
          <div className="p-4 rounded-lg border border-neutral-200">
            <div className="flex items-center justify-between mb-3">
              <div>
                <h2 className="text-lg font-bold font-mono text-neutral-900">{variant.gene} {variant.variant}</h2>
                <p className="text-xs text-neutral-500">{variant.hgvs} &middot; {variant.consequence}</p>
              </div>
              <div className="text-right">
                <span className={`text-xs font-bold px-2 py-1 rounded ${variant.classification === "Pathogenic" ? "bg-neutral-900 text-white" : variant.vus ? "bg-neutral-300 text-neutral-800" : "bg-neutral-700 text-white"}`}>
                  {variant.classification}
                </span>
                <p className="text-[10px] text-neutral-500 mt-1">{variant.acmg}</p>
              </div>
            </div>

            {/* scores grid */}
            <div className="grid grid-cols-5 gap-2">
              {[
                { label: "REVEL", value: variant.revel?.toFixed(2) ?? "N/A" },
                { label: "CADD", value: variant.cadd.toFixed(1) },
                { label: "AlphaMissense", value: variant.alphaMissense?.toFixed(2) ?? "N/A" },
                { label: "Conservation", value: variant.conservation.toFixed(2) },
                { label: "VAF", value: `${(variant.frequency * 100).toFixed(0)}%` },
              ].map((s) => (
                <div key={s.label} className="text-center p-2 rounded bg-neutral-50">
                  <p className="text-sm font-bold text-neutral-900">{s.value}</p>
                  <p className="text-[10px] text-neutral-500">{s.label}</p>
                </div>
              ))}
            </div>
          </div>

          {/* structural impact */}
          <div className="p-4 rounded-lg border border-neutral-200">
            <div className="flex items-center gap-2 mb-2">
              <Layers className="h-4 w-4 text-neutral-400" />
              <h3 className="text-xs font-semibold text-neutral-900">Structural Impact (AlphaFold)</h3>
            </div>
            <p className="text-sm text-neutral-700">{variant.structuralImpact}</p>
            <div className="mt-3 h-40 rounded-lg bg-neutral-100 flex items-center justify-center text-xs text-neutral-400">
              [3D Protein Structure Viewer — AlphaFold predicted structure with variant highlighted]
            </div>
          </div>

          {/* drug sensitivity */}
          <div className="p-4 rounded-lg border border-neutral-200">
            <div className="flex items-center gap-2 mb-2">
              <Pill className="h-4 w-4 text-neutral-400" />
              <h3 className="text-xs font-semibold text-neutral-900">Drug Sensitivity Implications</h3>
            </div>
            <div className="space-y-1.5">
              {variant.drugSensitivity.map((d) => (
                <div key={d} className="flex items-center gap-2 p-2 rounded bg-neutral-50">
                  <Target className="h-3.5 w-3.5 text-neutral-400" />
                  <span className="text-sm text-neutral-700">{d}</span>
                </div>
              ))}
            </div>
          </div>

          {/* impact radar */}
          <div className="p-4 rounded-lg border border-neutral-200">
            <h3 className="text-xs font-semibold text-neutral-900 mb-2">Impact Score Radar</h3>
            <div className="h-48">
              <ResponsiveContainer width="100%" height="100%">
                <RadarChart data={IMPACT_RADAR}>
                  <PolarGrid stroke="#e5e5e5" />
                  <PolarAngleAxis dataKey="metric" tick={{ fontSize: 10 }} />
                  <PolarRadiusAxis tick={{ fontSize: 8 }} domain={[0, 100]} />
                  <Radar dataKey="value" stroke="#171717" fill="#171717" fillOpacity={0.15} />
                  <Tooltip contentStyle={{ fontSize: 11, border: "1px solid #e5e5e5" }} />
                </RadarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      </div>

      {/* ── VUS reclassification ────────────────────────── */}
      <div>
        <h2 className="text-lg font-bold text-neutral-900 mb-3">VUS Reclassification Candidates</h2>
        <div className="space-y-2">
          {RECLASSIFICATION.map((r) => (
            <div key={r.gene} className="flex items-center justify-between p-4 rounded-lg border border-neutral-200">
              <div className="flex-1">
                <div className="flex items-center gap-3 mb-1">
                  <span className="font-mono font-bold text-sm text-neutral-900">{r.gene}</span>
                  <span className="text-xs px-2 py-0.5 rounded-full bg-neutral-200 text-neutral-600">{r.from}</span>
                  <span className="text-neutral-400">→</span>
                  <span className={`text-xs px-2 py-0.5 rounded-full font-medium ${r.to.includes("Pathogenic") ? "bg-neutral-900 text-white" : "bg-neutral-100 text-neutral-700"}`}>{r.to}</span>
                </div>
                <p className="text-xs text-neutral-600">{r.evidence}</p>
              </div>
              <div className="text-center ml-4">
                <p className="text-lg font-bold text-neutral-900">{(r.confidence * 100).toFixed(0)}%</p>
                <p className="text-[10px] text-neutral-500">Confidence</p>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
