import React, { useState } from "react";
import {
  Shield,
  Server,
  Users,
  BarChart3,
  Lock,
  Globe,
  Activity,
} from "lucide-react";
import {
  LineChart,
  Line,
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

const INSTITUTIONS = [
  { name: "MD Anderson Cancer Center", location: "Houston, TX", patients: 142, status: "active" as const, lastSync: "2 min ago", contribution: 28 },
  { name: "Memorial Sloan Kettering", location: "New York, NY", patients: 98, status: "active" as const, lastSync: "5 min ago", contribution: 22 },
  { name: "NIH Clinical Center", location: "Bethesda, MD", patients: 67, status: "active" as const, lastSync: "8 min ago", contribution: 15 },
  { name: "University of Michigan", location: "Ann Arbor, MI", patients: 85, status: "active" as const, lastSync: "12 min ago", contribution: 18 },
  { name: "Gustave Roussy", location: "Paris, France", patients: 52, status: "syncing" as const, lastSync: "1h ago", contribution: 10 },
  { name: "Karolinska Institute", location: "Stockholm, Sweden", patients: 34, status: "offline" as const, lastSync: "3h ago", contribution: 7 },
];

const TRAINING_ROUNDS = [
  { round: 1, globalLoss: 0.82, accuracy: 62, participants: 4 },
  { round: 5, globalLoss: 0.58, accuracy: 71, participants: 5 },
  { round: 10, globalLoss: 0.42, accuracy: 78, participants: 6 },
  { round: 15, globalLoss: 0.35, accuracy: 82, participants: 6 },
  { round: 20, globalLoss: 0.28, accuracy: 85, participants: 5 },
  { round: 25, globalLoss: 0.24, accuracy: 87, participants: 6 },
  { round: 30, globalLoss: 0.21, accuracy: 88, participants: 6 },
];

const MODELS = [
  { name: "ACC Subtype Classifier", task: "Classification", rounds: 30, accuracy: 88, status: "trained", privacy: "DP (ε=3)" },
  { name: "Treatment Response Predictor", task: "Regression", rounds: 22, accuracy: 74, status: "training", privacy: "Secure Aggregation" },
  { name: "Survival Estimator", task: "Survival", rounds: 18, accuracy: 76, status: "training", privacy: "DP (ε=5)" },
  { name: "Neoantigen Binding Predictor", task: "Classification", rounds: 45, accuracy: 91, status: "trained", privacy: "DP (ε=2) + SA" },
];

const PRIVACY_METRICS = [
  { axis: "ε-DP", value: 72 },
  { axis: "Grad Clip", value: 85 },
  { axis: "Noise Scale", value: 65 },
  { axis: "Secure Agg", value: 90 },
  { axis: "Audit Trail", value: 95 },
  { axis: "Data Never Leaves", value: 100 },
];

export default function FederatedLearningPage() {
  const [tab, setTab] = useState<"overview" | "training" | "models" | "privacy">("overview");

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-neutral-900">Federated Learning</h1>
          <p className="text-sm text-neutral-500 mt-1">Privacy-preserving multi-institutional collaborative model training</p>
        </div>
      </div>

      <div className="grid grid-cols-5 gap-3">
        {[
          { label: "Institutions", value: INSTITUTIONS.length.toString() },
          { label: "Total Patients", value: INSTITUTIONS.reduce((s, i) => s + i.patients, 0).toString() },
          { label: "Active Nodes", value: INSTITUTIONS.filter((i) => i.status === "active").length.toString() },
          { label: "FL Models", value: MODELS.length.toString() },
          { label: "Best Accuracy", value: "91%" },
        ].map((k) => (
          <div key={k.label} className="p-3 rounded-lg border border-neutral-200 text-center">
            <p className="text-xl font-bold text-neutral-900">{k.value}</p>
            <p className="text-[10px] text-neutral-500">{k.label}</p>
          </div>
        ))}
      </div>

      <div className="flex gap-1 border-b border-neutral-200 pb-px">
        {(["overview", "training", "models", "privacy"] as const).map((t) => (
          <button key={t} onClick={() => setTab(t)} className={`px-4 py-2 text-xs font-medium rounded-t-lg capitalize ${tab === t ? "bg-neutral-900 text-white" : "text-neutral-500 hover:bg-neutral-100"}`}>{t}</button>
        ))}
      </div>

      {tab === "overview" && (
        <div className="p-4 rounded-lg border border-neutral-200">
          <h3 className="text-sm font-semibold text-neutral-900 mb-3">Federation Nodes</h3>
          <div className="space-y-2">
            {INSTITUTIONS.map((inst) => (
              <div key={inst.name} className="flex items-center gap-4 p-3 rounded border border-neutral-200">
                <div className={`w-2.5 h-2.5 rounded-full flex-shrink-0 ${inst.status === "active" ? "bg-neutral-900" : inst.status === "syncing" ? "bg-neutral-500 animate-pulse" : "bg-neutral-300"}`} />
                <div className="flex-1">
                  <p className="text-xs font-semibold text-neutral-900">{inst.name}</p>
                  <p className="text-[10px] text-neutral-500">{inst.location}</p>
                </div>
                <div className="text-center">
                  <p className="text-sm font-bold text-neutral-900">{inst.patients}</p>
                  <p className="text-[10px] text-neutral-500">patients</p>
                </div>
                <div className="text-center">
                  <p className="text-sm font-bold text-neutral-900">{inst.contribution}%</p>
                  <p className="text-[10px] text-neutral-500">contribution</p>
                </div>
                <div className="text-right">
                  <span className={`text-[10px] px-1.5 py-0.5 rounded capitalize ${inst.status === "active" ? "bg-neutral-900 text-white" : inst.status === "syncing" ? "bg-neutral-500 text-white" : "bg-neutral-200 text-neutral-600"}`}>{inst.status}</span>
                  <p className="text-[10px] text-neutral-400 mt-0.5">{inst.lastSync}</p>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {tab === "training" && (
        <div className="p-4 rounded-lg border border-neutral-200">
          <h3 className="text-sm font-semibold text-neutral-900 mb-3">Global Training Progress</h3>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={TRAINING_ROUNDS}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e5e5e5" />
                <XAxis dataKey="round" tick={{ fontSize: 10 }} label={{ value: "Round", position: "insideBottom", offset: -5, fontSize: 10 }} />
                <YAxis tick={{ fontSize: 10 }} domain={[0, 100]} />
                <Tooltip contentStyle={{ fontSize: 11, border: "1px solid #e5e5e5" }} />
                <Line type="monotone" dataKey="accuracy" stroke="#171717" strokeWidth={2} name="Accuracy %" dot />
                <Line type="monotone" dataKey="globalLoss" stroke="#a3a3a3" strokeWidth={2} name="Loss (×100)" dot />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {tab === "models" && (
        <div className="p-4 rounded-lg border border-neutral-200">
          <h3 className="text-sm font-semibold text-neutral-900 mb-3">Federated Models</h3>
          <div className="space-y-2">
            {MODELS.map((m) => (
              <div key={m.name} className="flex items-center gap-4 p-3 rounded border border-neutral-200">
                <div className="flex-1">
                  <p className="text-xs font-semibold text-neutral-900">{m.name}</p>
                  <p className="text-[10px] text-neutral-500">{m.task} · {m.rounds} rounds</p>
                </div>
                <div className="text-center">
                  <p className="text-lg font-bold text-neutral-900">{m.accuracy}%</p>
                  <p className="text-[10px] text-neutral-500">accuracy</p>
                </div>
                <span className={`text-[10px] px-1.5 py-0.5 rounded ${m.status === "trained" ? "bg-neutral-900 text-white" : "bg-neutral-500 text-white"}`}>{m.status}</span>
                <span className="text-[10px] px-1.5 py-0.5 rounded bg-neutral-100 text-neutral-600">{m.privacy}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {tab === "privacy" && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="p-4 rounded-lg border border-neutral-200">
            <h3 className="text-sm font-semibold text-neutral-900 mb-3">Privacy Compliance Radar</h3>
            <div className="h-60">
              <ResponsiveContainer width="100%" height="100%">
                <RadarChart data={PRIVACY_METRICS}>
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
            <h3 className="text-sm font-semibold text-neutral-900 mb-3">Privacy Guarantees</h3>
            <div className="space-y-2 text-xs text-neutral-700">
              <div className="p-2 rounded bg-neutral-50 flex items-start gap-2"><Lock className="h-3 w-3 mt-0.5 flex-shrink-0" /><span><strong>Data Never Leaves:</strong> Raw patient data stays at source institution. Only encrypted model gradients are transmitted.</span></div>
              <div className="p-2 rounded bg-neutral-50 flex items-start gap-2"><Shield className="h-3 w-3 mt-0.5 flex-shrink-0" /><span><strong>Differential Privacy:</strong> ε-DP (ε=2–5) with gradient clipping ensures individual patient records cannot be reconstructed.</span></div>
              <div className="p-2 rounded bg-neutral-50 flex items-start gap-2"><Server className="h-3 w-3 mt-0.5 flex-shrink-0" /><span><strong>Secure Aggregation:</strong> Model updates are encrypted during transmission. Aggregation server never sees individual updates.</span></div>
              <div className="p-2 rounded bg-neutral-50 flex items-start gap-2"><Globe className="h-3 w-3 mt-0.5 flex-shrink-0" /><span><strong>IRB Approved:</strong> All participating institutions have IRB approval for federated analytics. HIPAA/GDPR compliant.</span></div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
