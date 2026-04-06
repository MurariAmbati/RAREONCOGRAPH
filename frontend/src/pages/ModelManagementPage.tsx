import React, { useState } from "react";
import {
  Box,
  Cpu,
  Layers,
  Zap,
  Download,
  Upload,
  BarChart3,
  CheckCircle,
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
} from "recharts";

/* ── demo data ───────────────────────────────────────────── */

const MODELS = [
  {
    id: "m-1", name: "ACC Subtype Classifier", version: "v2.3", framework: "PyTorch",
    original: { params: "124M", size: "496 MB", latency: 45, accuracy: 91.2 },
    distilled: { params: "8.2M", size: "33 MB", latency: 8, accuracy: 88.5 },
    quantized: { params: "8.2M", size: "9 MB", latency: 3, accuracy: 87.1 },
    status: "deployed" as const,
  },
  {
    id: "m-2", name: "Treatment Response Predictor", version: "v1.8", framework: "PyTorch",
    original: { params: "86M", size: "344 MB", latency: 32, accuracy: 78.4 },
    distilled: { params: "5.4M", size: "22 MB", latency: 5, accuracy: 75.8 },
    quantized: { params: "5.4M", size: "6 MB", latency: 2, accuracy: 74.2 },
    status: "deployed" as const,
  },
  {
    id: "m-3", name: "Neoantigen Binding (pMHC)", version: "v3.1", framework: "JAX",
    original: { params: "210M", size: "840 MB", latency: 68, accuracy: 93.5 },
    distilled: { params: "14M", size: "56 MB", latency: 12, accuracy: 90.8 },
    quantized: { params: "14M", size: "15 MB", latency: 4, accuracy: 89.5 },
    status: "training" as const,
  },
  {
    id: "m-4", name: "Drug Synergy GNN", version: "v1.2", framework: "PyTorch Geometric",
    original: { params: "45M", size: "180 MB", latency: 22, accuracy: 82.1 },
    distilled: { params: "3.8M", size: "15 MB", latency: 4, accuracy: 79.5 },
    quantized: null,
    status: "deployed" as const,
  },
  {
    id: "m-5", name: "Variant Effect Predictor", version: "v2.0", framework: "PyTorch",
    original: { params: "152M", size: "608 MB", latency: 52, accuracy: 89.8 },
    distilled: null,
    quantized: null,
    status: "distilling" as const,
  },
];

const COMPARISON_RADAR = [
  { metric: "Accuracy", original: 91.2, distilled: 88.5, quantized: 87.1 },
  { metric: "Latency", original: 25, distilled: 82, quantized: 95 },
  { metric: "Size", original: 10, distilled: 85, quantized: 98 },
  { metric: "Memory", original: 15, distilled: 78, quantized: 95 },
  { metric: "Throughput", original: 30, distilled: 75, quantized: 92 },
];

export default function ModelManagementPage() {
  const [selectedModel, setSelectedModel] = useState(0);

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-neutral-900">Model Management</h1>
          <p className="text-sm text-neutral-500 mt-1">Knowledge distillation, model pruning, quantization, and deployment management</p>
        </div>
      </div>

      <div className="grid grid-cols-5 gap-3">
        {[
          { label: "Total Models", value: MODELS.length.toString() },
          { label: "Deployed", value: MODELS.filter((m) => m.status === "deployed").length.toString() },
          { label: "Avg Compression", value: "15×" },
          { label: "Avg Speedup", value: "8.2×" },
          { label: "Accuracy Drop", value: "−2.7%" },
        ].map((k) => (
          <div key={k.label} className="p-3 rounded-lg border border-neutral-200 text-center">
            <p className="text-xl font-bold text-neutral-900">{k.value}</p>
            <p className="text-[10px] text-neutral-500">{k.label}</p>
          </div>
        ))}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* model list */}
        <div className="space-y-2">
          {MODELS.map((m, i) => (
            <button key={m.id} onClick={() => setSelectedModel(i)} className={`w-full text-left p-3 rounded-lg border transition-colors ${i === selectedModel ? "border-neutral-900 bg-neutral-50" : "border-neutral-200 hover:bg-neutral-50"}`}>
              <div className="flex items-center justify-between mb-1">
                <span className="text-xs font-semibold text-neutral-900">{m.name}</span>
                <span className={`text-[10px] px-1.5 py-0.5 rounded ${m.status === "deployed" ? "bg-neutral-900 text-white" : m.status === "training" ? "bg-neutral-500 text-white" : "bg-neutral-300 text-neutral-700"}`}>{m.status}</span>
              </div>
              <div className="flex items-center gap-2 text-[10px] text-neutral-500">
                <span>{m.version}</span>
                <span>{m.framework}</span>
                <span>{m.original.params}</span>
              </div>
            </button>
          ))}
        </div>

        {/* detail */}
        <div className="lg:col-span-2 space-y-4">
          <div className="p-4 rounded-lg border border-neutral-200">
            <h3 className="text-sm font-bold text-neutral-900 mb-3">{MODELS[selectedModel].name} — Compression Pipeline</h3>
            <div className="overflow-auto">
              <table className="w-full text-xs">
                <thead>
                  <tr className="border-b border-neutral-200 text-neutral-500">
                    <th className="text-left pb-2">Variant</th>
                    <th className="text-right pb-2">Parameters</th>
                    <th className="text-right pb-2">Size</th>
                    <th className="text-right pb-2">Latency (ms)</th>
                    <th className="text-right pb-2">Accuracy (%)</th>
                  </tr>
                </thead>
                <tbody>
                  <tr className="border-b border-neutral-100">
                    <td className="py-2 font-medium">Original (Teacher)</td>
                    <td className="text-right py-2">{MODELS[selectedModel].original.params}</td>
                    <td className="text-right py-2">{MODELS[selectedModel].original.size}</td>
                    <td className="text-right py-2">{MODELS[selectedModel].original.latency}</td>
                    <td className="text-right py-2 font-bold">{MODELS[selectedModel].original.accuracy}</td>
                  </tr>
                  {MODELS[selectedModel].distilled && (
                    <tr className="border-b border-neutral-100">
                      <td className="py-2 font-medium">Distilled (Student)</td>
                      <td className="text-right py-2">{MODELS[selectedModel].distilled.params}</td>
                      <td className="text-right py-2">{MODELS[selectedModel].distilled.size}</td>
                      <td className="text-right py-2">{MODELS[selectedModel].distilled.latency}</td>
                      <td className="text-right py-2 font-bold">{MODELS[selectedModel].distilled.accuracy}</td>
                    </tr>
                  )}
                  {MODELS[selectedModel].quantized && (
                    <tr className="border-b border-neutral-100">
                      <td className="py-2 font-medium">Quantized (INT8)</td>
                      <td className="text-right py-2">{MODELS[selectedModel].quantized.params}</td>
                      <td className="text-right py-2">{MODELS[selectedModel].quantized.size}</td>
                      <td className="text-right py-2">{MODELS[selectedModel].quantized.latency}</td>
                      <td className="text-right py-2 font-bold">{MODELS[selectedModel].quantized.accuracy}</td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </div>

          {MODELS[selectedModel].distilled && MODELS[selectedModel].quantized && (
            <div className="p-4 rounded-lg border border-neutral-200">
              <h3 className="text-xs font-semibold text-neutral-900 mb-2">Performance vs. Efficiency Tradeoff</h3>
              <div className="h-52">
                <ResponsiveContainer width="100%" height="100%">
                  <RadarChart data={COMPARISON_RADAR}>
                    <PolarGrid stroke="#e5e5e5" />
                    <PolarAngleAxis dataKey="metric" tick={{ fontSize: 9 }} />
                    <PolarRadiusAxis tick={{ fontSize: 8 }} domain={[0, 100]} />
                    <Radar name="Original" dataKey="original" stroke="#171717" fill="#171717" fillOpacity={0.15} />
                    <Radar name="Distilled" dataKey="distilled" stroke="#525252" fill="#525252" fillOpacity={0.1} />
                    <Radar name="Quantized" dataKey="quantized" stroke="#a3a3a3" fill="#a3a3a3" fillOpacity={0.08} />
                    <Tooltip contentStyle={{ fontSize: 11, border: "1px solid #e5e5e5" }} />
                  </RadarChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
