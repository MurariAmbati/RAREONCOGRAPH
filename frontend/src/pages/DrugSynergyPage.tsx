import React, { useState } from "react";
import {
  Pill,
  FlaskConical,
  Target,
  TrendingUp,
  BarChart3,
  Info,
  Search,
  Filter,
} from "lucide-react";
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, ScatterChart, Scatter, ZAxis, RadarChart, PolarGrid, PolarAngleAxis, PolarRadiusAxis, Radar } from "recharts";

/* ── demo data ───────────────────────────────────────────── */

const SYNERGY_COMBOS = [
  { id: 1, drug1: "Milademetan (MDM2i)", drug2: "Pembrolizumab", target1: "MDM2", target2: "PD-1", bliss: 0.72, loewe: 0.68, hsa: 0.75, zip: 0.70, mechanism: "MDM2 inhibition restores p53 → increases neoantigen presentation → synergizes with immune checkpoint blockade", confidence: 0.78, predictedBenefit: "35% ORR improvement" },
  { id: 2, drug1: "Milademetan (MDM2i)", drug2: "Cisplatin", target1: "MDM2", target2: "DNA", bliss: 0.58, loewe: 0.55, hsa: 0.60, zip: 0.57, mechanism: "p53 reactivation sensitizes tumor cells to DNA-damaging agents", confidence: 0.82, predictedBenefit: "22% PFS increase" },
  { id: 3, drug1: "CGX1321 (Wnt inh)", drug2: "Pembrolizumab", target1: "PORCN/Wnt", target2: "PD-1", bliss: 0.65, loewe: 0.62, hsa: 0.68, zip: 0.64, mechanism: "Wnt blockade reverses β-catenin-mediated immune exclusion", confidence: 0.65, predictedBenefit: "28% ORR improvement" },
  { id: 4, drug1: "Mitotane", drug2: "Etoposide", target1: "CYP11A1", target2: "TOP2", bliss: 0.45, loewe: 0.48, hsa: 0.42, zip: 0.46, mechanism: "Adrenolytic + topoisomerase II inhibition (established EDP backbone)", confidence: 0.92, predictedBenefit: "Standard of care" },
  { id: 5, drug1: "CDK4/6 inhibitor", drug2: "MDM2 inhibitor", target1: "CDK4/6", target2: "MDM2", bliss: 0.69, loewe: 0.66, hsa: 0.71, zip: 0.68, mechanism: "Dual targeting of RB and p53 pathways in MDM2-amplified + CDKN2A-deleted setting", confidence: 0.60, predictedBenefit: "31% tumor reduction" },
  { id: 6, drug1: "Dabrafenib", drug2: "Trametinib", target1: "BRAF", target2: "MEK", bliss: 0.82, loewe: 0.79, hsa: 0.85, zip: 0.81, mechanism: "Vertical MAPK pathway blockade (transferred from melanoma analog)", confidence: 0.55, predictedBenefit: "Analog-transferred" },
];

const DOSE_RESPONSE = Array.from({ length: 10 }, (_, i) => ({
  dose: Math.pow(10, -3 + i * 0.5),
  drug1Alone: Math.round((100 / (1 + Math.pow(10, 1 - i * 0.5))) * 10) / 10,
  drug2Alone: Math.round((100 / (1 + Math.pow(10, 1.5 - i * 0.5))) * 10) / 10,
  combination: Math.round(Math.min(100, (100 / (1 + Math.pow(10, 0.5 - i * 0.5))) * 1.15) * 10) / 10,
  expected: Math.round((100 / (1 + Math.pow(10, 0.8 - i * 0.5))) * 10) / 10,
}));

const RADAR_DATA = [
  { metric: "Bliss", A: 72, B: 58, C: 65 },
  { metric: "Loewe", A: 68, B: 55, C: 62 },
  { metric: "HSA", A: 75, B: 60, C: 68 },
  { metric: "ZIP", A: 70, B: 57, C: 64 },
  { metric: "Confidence", A: 78, B: 82, C: 65 },
  { metric: "Selectivity", A: 65, B: 70, C: 72 },
];

export default function DrugSynergyPage() {
  const [selectedCombo, setSelectedCombo] = useState(0);
  const [search, setSearch] = useState("");

  const combo = SYNERGY_COMBOS[selectedCombo];

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-neutral-900">Drug Synergy Prediction</h1>
          <p className="text-sm text-neutral-500 mt-1">GNN-based drug combination analysis with dose-response modeling and mechanism inference</p>
        </div>
        <button className="flex items-center gap-2 rounded-lg bg-neutral-900 px-4 py-2 text-sm font-medium text-white hover:bg-neutral-800 transition-colors">
          <FlaskConical className="h-4 w-4" /> New Prediction
        </button>
      </div>

      {/* ── synergy scores overview ────────────────────── */}
      <div className="grid grid-cols-4 gap-3">
        {[
          { label: "Top Synergy Score", value: `${(SYNERGY_COMBOS[0].bliss * 100).toFixed(0)}%`, sub: `${SYNERGY_COMBOS[0].drug1} + ${SYNERGY_COMBOS[0].drug2}` },
          { label: "Combos Tested", value: SYNERGY_COMBOS.length.toString(), sub: "Active predictions" },
          { label: "Avg Confidence", value: `${(SYNERGY_COMBOS.reduce((s, c) => s + c.confidence, 0) / SYNERGY_COMBOS.length * 100).toFixed(0)}%`, sub: "Model certainty" },
          { label: "Transferred", value: "2", sub: "From common cancer analogs" },
        ].map((kpi) => (
          <div key={kpi.label} className="p-3 rounded-lg border border-neutral-200">
            <p className="text-[10px] text-neutral-500 uppercase font-medium">{kpi.label}</p>
            <p className="text-xl font-bold text-neutral-900 mt-1">{kpi.value}</p>
            <p className="text-[10px] text-neutral-500 mt-0.5">{kpi.sub}</p>
          </div>
        ))}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* ── combo list ───────────────────────────────── */}
        <div className="space-y-3">
          <div className="relative">
            <Search className="absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-neutral-400" />
            <input type="text" value={search} onChange={(e) => setSearch(e.target.value)} placeholder="Search combinations…" className="w-full rounded-lg border border-neutral-200 pl-9 pr-3 py-2 text-sm focus:border-neutral-900 focus:ring-1 focus:ring-neutral-900 outline-none" />
          </div>
          {SYNERGY_COMBOS.filter((c) => !search || c.drug1.toLowerCase().includes(search.toLowerCase()) || c.drug2.toLowerCase().includes(search.toLowerCase())).map((c, i) => (
            <button
              key={c.id}
              onClick={() => setSelectedCombo(i)}
              className={`w-full text-left p-3 rounded-lg border transition-colors ${
                i === selectedCombo ? "border-neutral-900 bg-neutral-50" : "border-neutral-200 hover:bg-neutral-50"
              }`}
            >
              <div className="flex items-center justify-between mb-1">
                <span className="text-sm font-semibold text-neutral-900">{c.drug1}</span>
                <span className="text-lg font-bold text-neutral-900">{(c.bliss * 100).toFixed(0)}%</span>
              </div>
              <div className="flex items-center gap-1 text-xs text-neutral-500">
                <span>+</span>
                <span className="font-medium text-neutral-700">{c.drug2}</span>
              </div>
              <div className="flex items-center gap-2 mt-2">
                <span className="px-1.5 py-0.5 rounded bg-neutral-100 text-[10px] text-neutral-600">{c.target1}</span>
                <span className="px-1.5 py-0.5 rounded bg-neutral-100 text-[10px] text-neutral-600">{c.target2}</span>
                <span className="ml-auto text-[10px] text-neutral-400">{(c.confidence * 100).toFixed(0)}% conf</span>
              </div>
            </button>
          ))}
        </div>

        {/* ── detail panel ─────────────────────────────── */}
        <div className="lg:col-span-2 space-y-4">
          {/* mechanism */}
          <div className="p-4 rounded-lg border border-neutral-200">
            <h3 className="text-sm font-semibold text-neutral-900 mb-2">
              {combo.drug1} + {combo.drug2}
            </h3>
            <p className="text-xs text-neutral-600 leading-relaxed mb-3">{combo.mechanism}</p>
            <div className="grid grid-cols-4 gap-3">
              {[
                { label: "Bliss", value: combo.bliss },
                { label: "Loewe", value: combo.loewe },
                { label: "HSA", value: combo.hsa },
                { label: "ZIP", value: combo.zip },
              ].map((score) => (
                <div key={score.label} className="text-center p-2 rounded bg-neutral-50">
                  <p className="text-lg font-bold text-neutral-900">{(score.value * 100).toFixed(0)}</p>
                  <p className="text-[10px] text-neutral-500">{score.label}</p>
                </div>
              ))}
            </div>
            <div className="mt-3 p-2 rounded bg-neutral-50 text-xs text-neutral-600">
              <span className="font-medium text-neutral-900">Predicted benefit:</span> {combo.predictedBenefit}
            </div>
          </div>

          {/* radar chart */}
          <div className="p-4 rounded-lg border border-neutral-200">
            <h3 className="text-xs font-semibold text-neutral-900 mb-2">Synergy Score Comparison (Top 3)</h3>
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <RadarChart data={RADAR_DATA}>
                  <PolarGrid stroke="#e5e5e5" />
                  <PolarAngleAxis dataKey="metric" tick={{ fontSize: 10 }} />
                  <PolarRadiusAxis tick={{ fontSize: 8 }} domain={[0, 100]} />
                  <Radar name={SYNERGY_COMBOS[0].drug1} dataKey="A" stroke="#171717" fill="#171717" fillOpacity={0.15} />
                  <Radar name={SYNERGY_COMBOS[1].drug1} dataKey="B" stroke="#525252" fill="#525252" fillOpacity={0.1} />
                  <Radar name={SYNERGY_COMBOS[2].drug1} dataKey="C" stroke="#a3a3a3" fill="#a3a3a3" fillOpacity={0.08} />
                  <Tooltip contentStyle={{ fontSize: 11, border: "1px solid #e5e5e5" }} />
                </RadarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* dose-response */}
          <div className="p-4 rounded-lg border border-neutral-200">
            <h3 className="text-xs font-semibold text-neutral-900 mb-2">Dose-Response Curve</h3>
            <div className="h-48">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={DOSE_RESPONSE}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e5e5e5" />
                  <XAxis dataKey="dose" tick={{ fontSize: 9 }} />
                  <YAxis tick={{ fontSize: 9 }} label={{ value: "% Inhibition", angle: -90, position: "insideLeft", fontSize: 9 }} />
                  <Tooltip contentStyle={{ fontSize: 11, border: "1px solid #e5e5e5" }} />
                  <Bar dataKey="drug1Alone" fill="#d4d4d4" name="Drug 1 alone" />
                  <Bar dataKey="drug2Alone" fill="#a3a3a3" name="Drug 2 alone" />
                  <Bar dataKey="combination" fill="#171717" name="Combination" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
