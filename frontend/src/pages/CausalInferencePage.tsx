import React, { useState } from "react";
import {
  GitBranch,
  ArrowRight,
  Target,
  Zap,
  HelpCircle,
  BarChart3,
  Filter,
  Play,
  Layers,
  AlertTriangle,
} from "lucide-react";
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, BarChart, Bar, ScatterChart, Scatter, ZAxis } from "recharts";

/* ── demo data ───────────────────────────────────────────── */

const CAUSAL_MODELS = [
  {
    id: "cm1",
    name: "TP53 → Wnt Activation → Immune Evasion",
    type: "Structural Causal Model",
    nodes: ["TP53 LOF", "β-catenin accumulation", "Wnt target activation", "T-cell exclusion", "Immune evasion"],
    edges: [
      { from: "TP53 LOF", to: "β-catenin accumulation", strength: 0.85, mechanism: "p53 normally promotes β-catenin degradation" },
      { from: "β-catenin accumulation", to: "Wnt target activation", strength: 0.92, mechanism: "Nuclear β-catenin acts as transcriptional co-activator" },
      { from: "Wnt target activation", to: "T-cell exclusion", strength: 0.68, mechanism: "Wnt signaling suppresses DC maturation and T-cell recruitment" },
      { from: "T-cell exclusion", to: "Immune evasion", strength: 0.78, mechanism: "Reduced TIL infiltration enables tumor escape" },
    ],
    confidence: 0.82,
    pValue: 0.003,
  },
  {
    id: "cm2",
    name: "MDM2 Amplification → p53 Degradation → Chemo Resistance",
    type: "Structural Causal Model",
    nodes: ["MDM2 amp", "p53 degradation", "Apoptosis block", "DNA repair upregulation", "Cisplatin resistance"],
    edges: [
      { from: "MDM2 amp", to: "p53 degradation", strength: 0.95, mechanism: "MDM2 ubiquitinates p53 for proteasomal degradation" },
      { from: "p53 degradation", to: "Apoptosis block", strength: 0.88, mechanism: "Loss of p53-mediated BAX/PUMA induction" },
      { from: "p53 degradation", to: "DNA repair upregulation", strength: 0.65, mechanism: "Compensatory NER pathway activation" },
      { from: "Apoptosis block", to: "Cisplatin resistance", strength: 0.72, mechanism: "Cells survive DNA damage without apoptotic response" },
    ],
    confidence: 0.88,
    pValue: 0.001,
  },
  {
    id: "cm3",
    name: "CDKN2A Del → CDK4/6 Activation → Cell Cycle Dysregulation",
    type: "Mendelian Randomization",
    nodes: ["CDKN2A deletion", "p16 loss", "CDK4/6 activation", "RB phosphorylation", "G1/S checkpoint loss"],
    edges: [
      { from: "CDKN2A deletion", to: "p16 loss", strength: 0.98, mechanism: "Loss of coding gene" },
      { from: "p16 loss", to: "CDK4/6 activation", strength: 0.90, mechanism: "p16 is endogenous CDK4/6 inhibitor" },
      { from: "CDK4/6 activation", to: "RB phosphorylation", strength: 0.85, mechanism: "CDK4/6 phosphorylates RB protein" },
      { from: "RB phosphorylation", to: "G1/S checkpoint loss", strength: 0.80, mechanism: "Hyperphospho-RB releases E2F transcription factors" },
    ],
    confidence: 0.91,
    pValue: 0.0005,
  },
];

const COUNTERFACTUALS = [
  { scenario: "What if TP53 were wild-type?", outcome: "Predicted 42% reduction in Wnt pathway activity, improved immunotherapy response (HR 0.65)", confidence: 0.75 },
  { scenario: "What if MDM2 were not amplified?", outcome: "Predicted restored p53 function, 3.2x increased sensitivity to cisplatin", confidence: 0.82 },
  { scenario: "What if CDK4/6 inhibitor is added?", outcome: "Predicted G1 arrest in 58% of tumor cells, synergy with MDM2 inhibitor (CI=0.45)", confidence: 0.68 },
  { scenario: "What if Wnt pathway were blocked?", outcome: "Predicted 35% increase in CD8+ TIL infiltration, improved pembrolizumab response", confidence: 0.62 },
];

const INTERVENTION_SCORES = [
  { target: "MDM2", intervention: "MDM2 inhibitor", causalEffect: 0.85, directEffect: 0.72, mediated: 0.13 },
  { target: "PD-1", intervention: "Pembrolizumab", causalEffect: 0.45, directEffect: 0.35, mediated: 0.10 },
  { target: "Wnt/PORCN", intervention: "CGX1321", causalEffect: 0.62, directEffect: 0.48, mediated: 0.14 },
  { target: "CDK4/6", intervention: "Palbociclib", causalEffect: 0.58, directEffect: 0.52, mediated: 0.06 },
  { target: "p53 (gene therapy)", intervention: "Restore TP53", causalEffect: 0.92, directEffect: 0.78, mediated: 0.14 },
];

const MEDIATION_DATA = Array.from({ length: 8 }, (_, i) => ({
  mediator: ["Wnt activity", "p53 level", "Apoptosis", "Cell cycle", "DNA repair", "Immune infiltrate", "Angiogenesis", "Metabolic shift"][i],
  direct: Math.round(Math.random() * 40 + 20),
  indirect: Math.round(Math.random() * 30 + 10),
  total: 0,
})).map((d) => ({ ...d, total: d.direct + d.indirect }));

export default function CausalInferencePage() {
  const [selectedModel, setSelectedModel] = useState(0);

  const model = CAUSAL_MODELS[selectedModel];

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-neutral-900">Causal Inference Engine</h1>
          <p className="text-sm text-neutral-500 mt-1">Structural causal models, counterfactual reasoning, and intervention planning for rare cancers</p>
        </div>
        <button className="flex items-center gap-2 rounded-lg bg-neutral-900 px-4 py-2 text-sm font-medium text-white hover:bg-neutral-800 transition-colors">
          <Play className="h-4 w-4" /> Run Discovery
        </button>
      </div>

      {/* ── model selector ─────────────────────────────── */}
      <div className="flex gap-3">
        {CAUSAL_MODELS.map((m, i) => (
          <button
            key={m.id}
            onClick={() => setSelectedModel(i)}
            className={`flex-1 p-3 rounded-lg border text-left transition-colors ${
              i === selectedModel ? "border-neutral-900 bg-neutral-50" : "border-neutral-200 hover:bg-neutral-50"
            }`}
          >
            <p className="text-xs font-semibold text-neutral-900 truncate">{m.name}</p>
            <p className="text-[10px] text-neutral-500">{m.type} &middot; p={m.pValue}</p>
          </button>
        ))}
      </div>

      {/* ── causal DAG ─────────────────────────────────── */}
      <div className="p-4 rounded-lg border border-neutral-200">
        <div className="flex items-center justify-between mb-4">
          <div className="flex items-center gap-2">
            <GitBranch className="h-4 w-4 text-neutral-400" />
            <h2 className="text-sm font-semibold text-neutral-900">{model.name}</h2>
          </div>
          <span className="text-xs text-neutral-500">Confidence: <span className="font-bold text-neutral-900">{(model.confidence * 100).toFixed(0)}%</span></span>
        </div>

        {/* DAG visualization */}
        <div className="flex items-center justify-center gap-2 py-6 overflow-x-auto">
          {model.nodes.map((node, i) => (
            <React.Fragment key={node}>
              <div className="flex flex-col items-center">
                <div className={`px-3 py-2 rounded-lg border text-center min-w-[100px] ${
                  i === 0 ? "bg-neutral-900 text-white border-neutral-900" :
                  i === model.nodes.length - 1 ? "bg-neutral-100 border-neutral-300" :
                  "bg-white border-neutral-200"
                }`}>
                  <p className="text-xs font-medium">{node}</p>
                </div>
                {model.edges[i] && (
                  <p className="text-[9px] text-neutral-400 mt-1 max-w-[100px] text-center leading-tight">{model.edges[i].mechanism.slice(0, 50)}…</p>
                )}
              </div>
              {i < model.nodes.length - 1 && (
                <div className="flex flex-col items-center">
                  <ArrowRight className="h-4 w-4 text-neutral-400" />
                  <span className="text-[9px] font-bold text-neutral-900">{model.edges[i]?.strength.toFixed(2)}</span>
                </div>
              )}
            </React.Fragment>
          ))}
        </div>

        {/* edge details */}
        <div className="border-t border-neutral-200 pt-3 mt-3">
          <h3 className="text-xs font-semibold text-neutral-900 mb-2">Causal Edge Details</h3>
          <div className="space-y-1.5">
            {model.edges.map((edge, i) => (
              <div key={i} className="flex items-center gap-3 p-2 rounded bg-neutral-50 text-xs">
                <span className="font-medium text-neutral-900 min-w-[120px]">{edge.from} → {edge.to}</span>
                <div className="flex-1">
                  <div className="w-full h-1.5 rounded-full bg-neutral-200">
                    <div className="h-full rounded-full bg-neutral-900" style={{ width: `${edge.strength * 100}%` }} />
                  </div>
                </div>
                <span className="text-neutral-500 min-w-[30px] text-right">{(edge.strength * 100).toFixed(0)}%</span>
              </div>
            ))}
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* ── counterfactuals ──────────────────────────── */}
        <div>
          <h2 className="text-lg font-bold text-neutral-900 mb-3">Counterfactual Analysis</h2>
          <div className="space-y-2">
            {COUNTERFACTUALS.map((cf, i) => (
              <div key={i} className="p-3 rounded-lg border border-neutral-200">
                <div className="flex items-start gap-2">
                  <HelpCircle className="h-4 w-4 text-neutral-400 mt-0.5 flex-shrink-0" />
                  <div className="flex-1">
                    <p className="text-sm font-medium text-neutral-900">{cf.scenario}</p>
                    <p className="text-xs text-neutral-600 mt-1">{cf.outcome}</p>
                    <div className="flex items-center gap-2 mt-2">
                      <div className="w-20 h-1.5 rounded-full bg-neutral-200">
                        <div className="h-full rounded-full bg-neutral-900" style={{ width: `${cf.confidence * 100}%` }} />
                      </div>
                      <span className="text-[10px] text-neutral-500">{(cf.confidence * 100).toFixed(0)}% confidence</span>
                    </div>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* ── intervention ranking ─────────────────────── */}
        <div>
          <h2 className="text-lg font-bold text-neutral-900 mb-3">Intervention Ranking</h2>
          <div className="border border-neutral-200 rounded-lg overflow-hidden">
            <table className="w-full text-sm">
              <thead>
                <tr className="bg-neutral-50 border-b border-neutral-200 text-xs text-neutral-500 text-left">
                  <th className="px-3 py-2 font-medium">Target</th>
                  <th className="px-3 py-2 font-medium">Intervention</th>
                  <th className="px-3 py-2 font-medium">Total</th>
                  <th className="px-3 py-2 font-medium">Direct</th>
                  <th className="px-3 py-2 font-medium">Mediated</th>
                </tr>
              </thead>
              <tbody>
                {INTERVENTION_SCORES.sort((a, b) => b.causalEffect - a.causalEffect).map((iv) => (
                  <tr key={iv.target} className="border-b border-neutral-100">
                    <td className="px-3 py-2 font-mono font-semibold text-neutral-900 text-xs">{iv.target}</td>
                    <td className="px-3 py-2 text-xs text-neutral-700">{iv.intervention}</td>
                    <td className="px-3 py-2">
                      <div className="flex items-center gap-1">
                        <div className="w-12 h-1.5 rounded-full bg-neutral-200"><div className="h-full rounded-full bg-neutral-900" style={{ width: `${iv.causalEffect * 100}%` }} /></div>
                        <span className="text-xs font-bold text-neutral-900">{(iv.causalEffect * 100).toFixed(0)}%</span>
                      </div>
                    </td>
                    <td className="px-3 py-2 text-xs text-neutral-600">{(iv.directEffect * 100).toFixed(0)}%</td>
                    <td className="px-3 py-2 text-xs text-neutral-400">{(iv.mediated * 100).toFixed(0)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* ── mediation analysis ─────────────────────────── */}
      <div className="p-4 rounded-lg border border-neutral-200">
        <h2 className="text-sm font-semibold text-neutral-900 mb-3">Mediation Analysis</h2>
        <div className="h-48">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={MEDIATION_DATA} layout="vertical">
              <CartesianGrid strokeDasharray="3 3" stroke="#e5e5e5" />
              <XAxis type="number" tick={{ fontSize: 9 }} />
              <YAxis type="category" dataKey="mediator" tick={{ fontSize: 9 }} width={100} />
              <Tooltip contentStyle={{ fontSize: 11, border: "1px solid #e5e5e5" }} />
              <Bar dataKey="direct" stackId="a" fill="#171717" name="Direct Effect" />
              <Bar dataKey="indirect" stackId="a" fill="#a3a3a3" name="Indirect Effect" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}
