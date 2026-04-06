import React, { useState } from "react";
import {
  Network,
  Search,
  Layers,
  Target,
  ZoomIn,
  ZoomOut,
  Maximize,
} from "lucide-react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from "recharts";

/* ── demo data ───────────────────────────────────────────── */

interface PathwayNode {
  id: string;
  label: string;
  type: "gene" | "complex" | "process" | "drug";
  altered: boolean;
  alteration?: string;
}

interface PathwayEdge {
  source: string;
  target: string;
  type: "activation" | "inhibition" | "phosphorylation" | "transcription";
}

const WNT_PATHWAY: { nodes: PathwayNode[]; edges: PathwayEdge[] } = {
  nodes: [
    { id: "wnt5a", label: "WNT5A", type: "gene", altered: false },
    { id: "fzd", label: "Frizzled", type: "complex", altered: false },
    { id: "dvl", label: "Dishevelled", type: "gene", altered: false },
    { id: "gsk3b", label: "GSK-3β", type: "gene", altered: false },
    { id: "apc", label: "APC", type: "gene", altered: false },
    { id: "axin", label: "Axin", type: "gene", altered: false },
    { id: "ctnnb1", label: "β-catenin", type: "gene", altered: true, alteration: "CTNNB1 S45F (activating)" },
    { id: "znrf3", label: "ZNRF3", type: "gene", altered: true, alteration: "ZNRF3 E120* (LOF)" },
    { id: "tcf", label: "TCF/LEF", type: "complex", altered: false },
    { id: "targets", label: "Wnt targets (MYC, AXIN2, CCND1)", type: "process", altered: false },
    { id: "wnt974", label: "WNT974 (Porcupine inh.)", type: "drug", altered: false },
  ],
  edges: [
    { source: "wnt5a", target: "fzd", type: "activation" },
    { source: "fzd", target: "dvl", type: "activation" },
    { source: "dvl", target: "gsk3b", type: "inhibition" },
    { source: "gsk3b", target: "ctnnb1", type: "inhibition" },
    { source: "apc", target: "ctnnb1", type: "inhibition" },
    { source: "axin", target: "ctnnb1", type: "inhibition" },
    { source: "znrf3", target: "fzd", type: "inhibition" },
    { source: "ctnnb1", target: "tcf", type: "activation" },
    { source: "tcf", target: "targets", type: "transcription" },
    { source: "wnt974", target: "wnt5a", type: "inhibition" },
  ],
};

const PATHWAYS = [
  { name: "Wnt/β-catenin", genes: 14, altered: 3, activity: 85, drugs: ["WNT974", "Porcupine inhibitors"] },
  { name: "p53 Signaling", genes: 12, altered: 2, activity: 92, drugs: ["Milademetan (MDM2i)", "APR-246"] },
  { name: "PI3K/AKT/mTOR", genes: 18, altered: 1, activity: 57, drugs: ["Everolimus", "Alpelisib"] },
  { name: "Cell Cycle", genes: 10, altered: 2, activity: 66, drugs: ["Abemaciclib (CDK4/6i)", "Palbociclib"] },
  { name: "Steroidogenesis", genes: 8, altered: 0, activity: 78, drugs: ["Mitotane", "Osilodrostat"] },
  { name: "IGF Signaling", genes: 9, altered: 1, activity: 60, drugs: ["Linsitinib (IGF-1Ri)"] },
  { name: "DNA Damage Response", genes: 15, altered: 0, activity: 47, drugs: ["Olaparib (PARPi)"] },
  { name: "Immune Checkpoint", genes: 8, altered: 0, activity: 35, drugs: ["Pembrolizumab", "Ipilimumab"] },
  { name: "Notch Pathway", genes: 6, altered: 0, activity: 25, drugs: ["γ-secretase inhibitors"] },
  { name: "Hedgehog Pathway", genes: 5, altered: 0, activity: 12, drugs: ["Vismodegib"] },
];

const EVIDENCE_LANDSCAPE = PATHWAYS.map((p) => ({ pathway: p.name.split("/")[0].split(" ")[0], activity: p.activity }));

export default function PathwayExplorerPage() {
  const [selectedPathway, setSelectedPathway] = useState(0);
  const [search, setSearch] = useState("");

  const filtered = PATHWAYS.filter((p) => p.name.toLowerCase().includes(search.toLowerCase()));

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-neutral-900">Pathway Explorer</h1>
          <p className="text-sm text-neutral-500 mt-1">Interactive pathway maps, alteration mapping, and therapeutic target identification</p>
        </div>
      </div>

      {/* ── activity overview ─────────────────────────── */}
      <div className="p-4 rounded-lg border border-neutral-200">
        <h3 className="text-xs font-semibold text-neutral-900 mb-2">Pathway Activity Landscape</h3>
        <div className="h-32">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={EVIDENCE_LANDSCAPE}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e5e5e5" />
              <XAxis dataKey="pathway" tick={{ fontSize: 8 }} />
              <YAxis tick={{ fontSize: 10 }} domain={[0, 100]} />
              <Tooltip contentStyle={{ fontSize: 11, border: "1px solid #e5e5e5" }} />
              <Bar dataKey="activity" fill="#171717" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="flex gap-2 items-center">
        <div className="relative flex-1">
          <Search className="absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-neutral-400" />
          <input value={search} onChange={(e) => setSearch(e.target.value)} placeholder="Search pathways..." className="w-full pl-10 pr-3 py-2 rounded-lg border border-neutral-200 text-sm focus:outline-none focus:border-neutral-900" />
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* ── pathway list ─────────────────────────────── */}
        <div className="space-y-1 max-h-[500px] overflow-auto">
          {filtered.map((p, i) => (
            <button key={p.name} onClick={() => setSelectedPathway(i)} className={`w-full text-left p-3 rounded-lg border transition-colors ${i === selectedPathway ? "border-neutral-900 bg-neutral-50" : "border-neutral-200 hover:bg-neutral-50"}`}>
              <div className="flex items-center justify-between mb-1">
                <span className="text-xs font-semibold text-neutral-900">{p.name}</span>
                <span className="text-sm font-bold text-neutral-900">{p.activity}%</span>
              </div>
              <div className="flex items-center gap-2 text-[10px] text-neutral-500">
                <span>{p.genes} genes</span>
                {p.altered > 0 && <span className="px-1 py-0.5 rounded bg-neutral-900 text-white font-bold">{p.altered} altered</span>}
              </div>
            </button>
          ))}
        </div>

        {/* ── detail ───────────────────────────────────── */}
        <div className="lg:col-span-2 space-y-4">
          <div className="p-4 rounded-lg border border-neutral-200">
            <h3 className="text-lg font-bold text-neutral-900 mb-1">{PATHWAYS[selectedPathway].name}</h3>
            <div className="grid grid-cols-4 gap-3 mb-4">
              <div className="text-center p-2 rounded bg-neutral-50">
                <p className="text-lg font-bold text-neutral-900">{PATHWAYS[selectedPathway].genes}</p>
                <p className="text-[10px] text-neutral-500">Genes</p>
              </div>
              <div className="text-center p-2 rounded bg-neutral-50">
                <p className="text-lg font-bold text-neutral-900">{PATHWAYS[selectedPathway].altered}</p>
                <p className="text-[10px] text-neutral-500">Altered</p>
              </div>
              <div className="text-center p-2 rounded bg-neutral-50">
                <p className="text-lg font-bold text-neutral-900">{PATHWAYS[selectedPathway].activity}%</p>
                <p className="text-[10px] text-neutral-500">Activity</p>
              </div>
              <div className="text-center p-2 rounded bg-neutral-50">
                <p className="text-lg font-bold text-neutral-900">{PATHWAYS[selectedPathway].drugs.length}</p>
                <p className="text-[10px] text-neutral-500">Drugs</p>
              </div>
            </div>

            {/* pathway nodes visualization */}
            {selectedPathway === 0 && (
              <div>
                <h4 className="text-xs font-semibold text-neutral-900 mb-2">Pathway Components</h4>
                <div className="grid grid-cols-4 gap-2 mb-3">
                  {WNT_PATHWAY.nodes.map((n) => (
                    <div key={n.id} className={`p-2 rounded border text-center ${n.altered ? "border-neutral-900 bg-neutral-900 text-white" : n.type === "drug" ? "border-neutral-400 bg-neutral-100" : "border-neutral-200"}`}>
                      <p className={`text-[10px] font-bold ${n.altered ? "text-white" : n.type === "drug" ? "text-neutral-700" : "text-neutral-900"}`}>{n.label}</p>
                      {n.alteration && <p className="text-[9px] text-neutral-300 mt-0.5">{n.alteration}</p>}
                      <p className={`text-[9px] mt-0.5 ${n.altered ? "text-neutral-300" : "text-neutral-400"}`}>{n.type}</p>
                    </div>
                  ))}
                </div>
                <div className="space-y-1">
                  <p className="text-[10px] font-semibold text-neutral-500">Key Interactions:</p>
                  {WNT_PATHWAY.edges.map((e, i) => (
                    <div key={i} className="flex items-center gap-2 text-[10px] text-neutral-600">
                      <span className="font-mono">{e.source}</span>
                      <span className={`px-1 py-0.5 rounded text-[9px] ${e.type === "activation" ? "bg-neutral-900 text-white" : e.type === "inhibition" ? "bg-neutral-400 text-white" : "bg-neutral-200 text-neutral-700"}`}>{e.type === "activation" ? "→" : e.type === "inhibition" ? "⊣" : "→"} {e.type}</span>
                      <span className="font-mono">{e.target}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>

          {/* drugs */}
          <div className="p-4 rounded-lg border border-neutral-200">
            <h3 className="text-xs font-semibold text-neutral-900 mb-2">Targetable Drugs</h3>
            <div className="flex flex-wrap gap-2">
              {PATHWAYS[selectedPathway].drugs.map((d) => (
                <span key={d} className="px-3 py-1.5 rounded-full border border-neutral-900 text-xs font-medium text-neutral-900">{d}</span>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
