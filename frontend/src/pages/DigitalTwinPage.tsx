import React, { useState } from "react";
import {
  Brain,
  Play,
  Pause,
  RotateCcw,
  Sliders,
  Activity,
  TrendingUp,
  Pill,
  Dna,
  BarChart3,
  Layers,
  Clock,
  ChevronDown,
} from "lucide-react";
import { AreaChart, Area, LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, BarChart, Bar } from "recharts";

/* ── demo data ───────────────────────────────────────────── */

const TUMOR_GROWTH = Array.from({ length: 30 }, (_, i) => ({
  day: i * 7,
  untreated: Math.round(100 * Math.exp(0.03 * i * 7) * (1 + Math.random() * 0.1)),
  treated: Math.round(100 * Math.exp(0.01 * i * 7) * (0.8 + Math.random() * 0.1)),
  twin: Math.round(100 * Math.exp(0.005 * i * 7) * (0.7 + Math.random() * 0.1)),
}));

const IMMUNE_DYNAMICS = Array.from({ length: 20 }, (_, i) => ({
  day: i * 10,
  cd8: Math.round(50 + 30 * Math.sin(i * 0.3) + Math.random() * 10),
  cd4: Math.round(40 + 20 * Math.cos(i * 0.2) + Math.random() * 8),
  treg: Math.round(15 + 10 * Math.sin(i * 0.15) + Math.random() * 5),
  nk: Math.round(25 + 15 * Math.cos(i * 0.25) + Math.random() * 7),
}));

const CLONAL_EVOLUTION = [
  { clone: "Clone A (TP53 R273H)", freq0: 0.45, freq1: 0.38, freq2: 0.32, freq3: 0.25 },
  { clone: "Clone B (CTNNB1 S45F)", freq0: 0.32, freq1: 0.35, freq2: 0.28, freq3: 0.22 },
  { clone: "Clone C (MDM2 amp)", freq0: 0.15, freq1: 0.18, freq2: 0.25, freq3: 0.35 },
  { clone: "Clone D (PRKAR1A Q163*)", freq0: 0.08, freq1: 0.09, freq2: 0.15, freq3: 0.18 },
];

const TREATMENT_SIMS = [
  { regimen: "MDM2 inhibitor", predictedResponse: "Partial Response", confidence: 0.72, pfs: 8.5, os: 18.2, toxicity: "Grade 2" },
  { regimen: "Pembrolizumab", predictedResponse: "Stable Disease", confidence: 0.58, pfs: 5.2, os: 14.1, toxicity: "Grade 1" },
  { regimen: "EDP + Mitotane", predictedResponse: "Mixed Response", confidence: 0.82, pfs: 4.8, os: 12.5, toxicity: "Grade 3" },
  { regimen: "MDM2i + Pembrolizumab", predictedResponse: "Partial Response", confidence: 0.65, pfs: 10.1, os: 22.4, toxicity: "Grade 2" },
  { regimen: "Wnt inhibitor", predictedResponse: "Stable Disease", confidence: 0.48, pfs: 4.2, os: 11.8, toxicity: "Grade 1" },
];

const PK_DATA = Array.from({ length: 48 }, (_, i) => ({
  hour: i,
  plasma: Math.round(100 * Math.exp(-0.05 * i) * (i < 2 ? i / 2 : 1) * 100) / 100,
  tumor: Math.round(80 * Math.exp(-0.03 * i) * Math.min(1, i / 4) * 100) / 100,
  threshold: 25,
}));

/* ── component ───────────────────────────────────────────── */

export default function DigitalTwinPage() {
  const [activeScenario, setActiveScenario] = useState(0);
  const [simRunning, setSimRunning] = useState(false);
  const [simTab, setSimTab] = useState<"growth" | "immune" | "clonal" | "pk">("growth");

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-neutral-900">Digital Twin Simulator</h1>
          <p className="text-sm text-neutral-500 mt-1">Computational tumor modeling, treatment simulation, and response prediction</p>
        </div>
        <div className="flex items-center gap-2">
          <button
            onClick={() => setSimRunning(!simRunning)}
            className={`flex items-center gap-2 rounded-lg px-4 py-2 text-sm font-medium transition-colors ${
              simRunning ? "bg-neutral-200 text-neutral-700" : "bg-neutral-900 text-white hover:bg-neutral-800"
            }`}
          >
            {simRunning ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />}
            {simRunning ? "Pause" : "Run Simulation"}
          </button>
          <button className="p-2 rounded-lg border border-neutral-200 hover:bg-neutral-50 transition-colors">
            <RotateCcw className="h-4 w-4 text-neutral-500" />
          </button>
        </div>
      </div>

      {/* ── KPI cards ──────────────────────────────────── */}
      <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
        {[
          { label: "Tumor Volume", value: "142 cm³", sub: "↓ 18% from baseline", icon: Activity },
          { label: "Doubling Time", value: "68 days", sub: "vs. 42d untreated", icon: TrendingUp },
          { label: "Immune Score", value: "7.2 / 10", sub: "Moderate infiltration", icon: Brain },
          { label: "Clone Diversity", value: "4 clones", sub: "Shannon H=1.21", icon: Layers },
          { label: "Sim Time", value: "210 days", sub: "30 weeks projected", icon: Clock },
        ].map((kpi) => (
          <div key={kpi.label} className="p-3 rounded-lg border border-neutral-200">
            <div className="flex items-center gap-1.5 mb-1">
              <kpi.icon className="h-3.5 w-3.5 text-neutral-400" />
              <span className="text-[10px] text-neutral-500 uppercase font-medium">{kpi.label}</span>
            </div>
            <p className="text-lg font-bold text-neutral-900">{kpi.value}</p>
            <p className="text-[10px] text-neutral-500">{kpi.sub}</p>
          </div>
        ))}
      </div>

      {/* ── simulation charts ──────────────────────────── */}
      <div className="border border-neutral-200 rounded-lg overflow-hidden">
        <div className="flex border-b border-neutral-200 bg-neutral-50">
          {(["growth", "immune", "clonal", "pk"] as const).map((tab) => (
            <button
              key={tab}
              onClick={() => setSimTab(tab)}
              className={`px-4 py-2.5 text-xs font-medium capitalize transition-colors ${
                simTab === tab ? "bg-white text-neutral-900 border-b-2 border-neutral-900" : "text-neutral-500 hover:text-neutral-700"
              }`}
            >
              {tab === "pk" ? "Pharmacokinetics" : tab === "growth" ? "Tumor Growth" : tab === "immune" ? "Immune Dynamics" : "Clonal Evolution"}
            </button>
          ))}
        </div>
        <div className="p-4 h-72">
          {simTab === "growth" && (
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={TUMOR_GROWTH}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e5e5e5" />
                <XAxis dataKey="day" tick={{ fontSize: 10 }} label={{ value: "Days", position: "bottom", fontSize: 10 }} />
                <YAxis tick={{ fontSize: 10 }} label={{ value: "Volume (cm³)", angle: -90, position: "insideLeft", fontSize: 10 }} />
                <Tooltip contentStyle={{ fontSize: 11, border: "1px solid #e5e5e5" }} />
                <Line type="monotone" dataKey="untreated" stroke="#a3a3a3" strokeDasharray="5 5" name="Untreated" dot={false} />
                <Line type="monotone" dataKey="treated" stroke="#525252" name="Current Tx" dot={false} />
                <Line type="monotone" dataKey="twin" stroke="#171717" strokeWidth={2} name="Digital Twin" dot={false} />
              </LineChart>
            </ResponsiveContainer>
          )}
          {simTab === "immune" && (
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={IMMUNE_DYNAMICS}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e5e5e5" />
                <XAxis dataKey="day" tick={{ fontSize: 10 }} />
                <YAxis tick={{ fontSize: 10 }} />
                <Tooltip contentStyle={{ fontSize: 11, border: "1px solid #e5e5e5" }} />
                <Area type="monotone" dataKey="cd8" stackId="1" stroke="#171717" fill="#171717" fillOpacity={0.3} name="CD8+ T cells" />
                <Area type="monotone" dataKey="cd4" stackId="1" stroke="#525252" fill="#525252" fillOpacity={0.2} name="CD4+ T cells" />
                <Area type="monotone" dataKey="nk" stackId="1" stroke="#737373" fill="#737373" fillOpacity={0.15} name="NK cells" />
                <Area type="monotone" dataKey="treg" stackId="1" stroke="#a3a3a3" fill="#a3a3a3" fillOpacity={0.1} name="Treg cells" />
              </AreaChart>
            </ResponsiveContainer>
          )}
          {simTab === "clonal" && (
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={CLONAL_EVOLUTION} layout="vertical">
                <CartesianGrid strokeDasharray="3 3" stroke="#e5e5e5" />
                <XAxis type="number" domain={[0, 0.5]} tick={{ fontSize: 10 }} />
                <YAxis type="category" dataKey="clone" tick={{ fontSize: 9 }} width={140} />
                <Tooltip contentStyle={{ fontSize: 11, border: "1px solid #e5e5e5" }} />
                <Bar dataKey="freq0" fill="#d4d4d4" name="Baseline" />
                <Bar dataKey="freq1" fill="#a3a3a3" name="Month 1" />
                <Bar dataKey="freq2" fill="#525252" name="Month 2" />
                <Bar dataKey="freq3" fill="#171717" name="Month 3" />
              </BarChart>
            </ResponsiveContainer>
          )}
          {simTab === "pk" && (
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={PK_DATA}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e5e5e5" />
                <XAxis dataKey="hour" tick={{ fontSize: 10 }} label={{ value: "Hours", position: "bottom", fontSize: 10 }} />
                <YAxis tick={{ fontSize: 10 }} />
                <Tooltip contentStyle={{ fontSize: 11, border: "1px solid #e5e5e5" }} />
                <Line type="monotone" dataKey="plasma" stroke="#171717" strokeWidth={2} name="Plasma" dot={false} />
                <Line type="monotone" dataKey="tumor" stroke="#525252" name="Tumor" dot={false} />
                <Line type="monotone" dataKey="threshold" stroke="#a3a3a3" strokeDasharray="5 5" name="IC50 Threshold" dot={false} />
              </LineChart>
            </ResponsiveContainer>
          )}
        </div>
      </div>

      {/* ── treatment simulation table ─────────────────── */}
      <div>
        <h2 className="text-lg font-bold text-neutral-900 mb-3">Treatment Simulations</h2>
        <div className="border border-neutral-200 rounded-lg overflow-hidden">
          <table className="w-full text-sm">
            <thead>
              <tr className="bg-neutral-50 border-b border-neutral-200 text-xs text-neutral-500 text-left">
                <th className="px-4 py-3 font-medium">Regimen</th>
                <th className="px-4 py-3 font-medium">Predicted Response</th>
                <th className="px-4 py-3 font-medium">Confidence</th>
                <th className="px-4 py-3 font-medium">PFS (mo)</th>
                <th className="px-4 py-3 font-medium">OS (mo)</th>
                <th className="px-4 py-3 font-medium">Toxicity</th>
              </tr>
            </thead>
            <tbody>
              {TREATMENT_SIMS.map((sim, i) => (
                <tr key={sim.regimen} onClick={() => setActiveScenario(i)} className={`border-b border-neutral-100 cursor-pointer transition-colors ${i === activeScenario ? "bg-neutral-50" : "hover:bg-neutral-50"}`}>
                  <td className="px-4 py-3 font-medium text-neutral-900">{sim.regimen}</td>
                  <td className="px-4 py-3"><span className="px-2 py-0.5 rounded-full bg-neutral-100 text-xs text-neutral-700">{sim.predictedResponse}</span></td>
                  <td className="px-4 py-3">
                    <div className="flex items-center gap-2">
                      <div className="w-16 h-1.5 rounded-full bg-neutral-200"><div className="h-full rounded-full bg-neutral-900" style={{ width: `${sim.confidence * 100}%` }} /></div>
                      <span className="text-xs text-neutral-600">{(sim.confidence * 100).toFixed(0)}%</span>
                    </div>
                  </td>
                  <td className="px-4 py-3 text-neutral-700">{sim.pfs}</td>
                  <td className="px-4 py-3 text-neutral-700">{sim.os}</td>
                  <td className="px-4 py-3"><span className="text-xs text-neutral-500">{sim.toxicity}</span></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* ── sim params ─────────────────────────────────── */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {[
          { title: "Tumor Parameters", params: [{ l: "Initial Volume", v: "100 cm³" }, { l: "Growth Rate (k)", v: "0.03/day" }, { l: "Carrying Capacity", v: "5000 cm³" }, { l: "Drug Sensitivity", v: "0.72" }] },
          { title: "Immune Parameters", params: [{ l: "CD8+ Baseline", v: "50 cells/μL" }, { l: "Infiltration Rate", v: "0.15/day" }, { l: "Exhaustion Half-life", v: "14 days" }, { l: "Checkpoint Level", v: "High" }] },
          { title: "PK Parameters", params: [{ l: "Cmax", v: "98 ng/mL" }, { l: "Tmax", v: "2.1 hr" }, { l: "Half-life", v: "14.2 hr" }, { l: "Bioavailability", v: "78%" }] },
        ].map((section) => (
          <div key={section.title} className="p-4 rounded-lg border border-neutral-200">
            <div className="flex items-center gap-2 mb-3">
              <Sliders className="h-4 w-4 text-neutral-400" />
              <h3 className="text-xs font-semibold text-neutral-900">{section.title}</h3>
            </div>
            <dl className="space-y-2">
              {section.params.map((p) => (
                <div key={p.l} className="flex justify-between text-xs">
                  <dt className="text-neutral-500">{p.l}</dt>
                  <dd className="font-medium text-neutral-900">{p.v}</dd>
                </div>
              ))}
            </dl>
          </div>
        ))}
      </div>
    </div>
  );
}
