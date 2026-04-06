import React, { useState } from "react";
import {
  Activity,
  Play,
  Pause,
  CheckCircle,
  AlertTriangle,
  Clock,
  RefreshCw,
  Server,
  Database,
} from "lucide-react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  LineChart,
  Line,
} from "recharts";

/* ── demo data ───────────────────────────────────────────── */

const PIPELINES = [
  { id: "pipe-1", name: "WES Variant Calling", status: "running" as const, progress: 68, stage: "Alignment (BWA-MEM2)", runtime: "2h 14m", eta: "1h 05m", samples: 12, cpu: 78, mem: 42 },
  { id: "pipe-2", name: "RNA-Seq Quantification", status: "completed" as const, progress: 100, stage: "Done", runtime: "4h 32m", eta: "—", samples: 8, cpu: 0, mem: 0 },
  { id: "pipe-3", name: "scRNA-seq Processing", status: "running" as const, progress: 35, stage: "Cell Ranger (count)", runtime: "5h 12m", eta: "9h 30m", samples: 3, cpu: 92, mem: 85 },
  { id: "pipe-4", name: "Methylation Analysis", status: "queued" as const, progress: 0, stage: "Waiting", runtime: "—", eta: "~3h", samples: 6, cpu: 0, mem: 0 },
  { id: "pipe-5", name: "MOFA Integration", status: "failed" as const, progress: 42, stage: "Factor decomposition", runtime: "1h 48m", eta: "—", samples: 4, cpu: 0, mem: 0, error: "Out of memory: requested 64GB, available 48GB" },
  { id: "pipe-6", name: "Digital Twin Update", status: "completed" as const, progress: 100, stage: "Done", runtime: "0h 28m", eta: "—", samples: 1, cpu: 0, mem: 0 },
  { id: "pipe-7", name: "Drug Synergy Prediction", status: "completed" as const, progress: 100, stage: "Done", runtime: "1h 15m", eta: "—", samples: 6, cpu: 0, mem: 0 },
  { id: "pipe-8", name: "Spatial Deconvolution", status: "queued" as const, progress: 0, stage: "Waiting", runtime: "—", eta: "~6h", samples: 2, cpu: 0, mem: 0 },
];

const RESOURCE_HISTORY = [
  { time: "00:00", cpu: 15, memory: 28, gpu: 0 },
  { time: "02:00", cpu: 45, memory: 42, gpu: 20 },
  { time: "04:00", cpu: 72, memory: 58, gpu: 45 },
  { time: "06:00", cpu: 88, memory: 72, gpu: 80 },
  { time: "08:00", cpu: 92, memory: 85, gpu: 92 },
  { time: "10:00", cpu: 78, memory: 68, gpu: 45 },
  { time: "12:00", cpu: 55, memory: 52, gpu: 15 },
];

const JOB_HISTORY = [
  { day: "Mon", completed: 12, failed: 1 },
  { day: "Tue", completed: 8, failed: 0 },
  { day: "Wed", completed: 15, failed: 2 },
  { day: "Thu", completed: 10, failed: 0 },
  { day: "Fri", completed: 6, failed: 1 },
  { day: "Sat", completed: 3, failed: 0 },
  { day: "Sun", completed: 2, failed: 0 },
];

export default function PipelineMonitorPage() {
  const [filter, setFilter] = useState<string>("all");

  const filtered = PIPELINES.filter((p) => filter === "all" || p.status === filter);
  const counts = { running: PIPELINES.filter((p) => p.status === "running").length, completed: PIPELINES.filter((p) => p.status === "completed").length, queued: PIPELINES.filter((p) => p.status === "queued").length, failed: PIPELINES.filter((p) => p.status === "failed").length };

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-neutral-900">Pipeline Monitor</h1>
          <p className="text-sm text-neutral-500 mt-1">Workflow orchestration, resource utilization, and job tracking</p>
        </div>
      </div>

      {/* ── KPIs ───────────────────────────────────────── */}
      <div className="grid grid-cols-4 gap-3">
        {[
          { label: "Running", value: counts.running, icon: Play },
          { label: "Completed", value: counts.completed, icon: CheckCircle },
          { label: "Queued", value: counts.queued, icon: Clock },
          { label: "Failed", value: counts.failed, icon: AlertTriangle },
        ].map((k) => (
          <button key={k.label} onClick={() => setFilter(k.label.toLowerCase())} className={`p-3 rounded-lg border text-center transition-colors ${filter === k.label.toLowerCase() ? "border-neutral-900 bg-neutral-50" : "border-neutral-200 hover:bg-neutral-50"}`}>
            <k.icon className="h-4 w-4 mx-auto mb-1 text-neutral-700" />
            <p className="text-xl font-bold text-neutral-900">{k.value}</p>
            <p className="text-[10px] text-neutral-500">{k.label}</p>
          </button>
        ))}
      </div>

      {/* ── pipeline list ─────────────────────────────── */}
      <div className="space-y-2">
        {filtered.map((p) => (
          <div key={p.id} className="p-4 rounded-lg border border-neutral-200">
            <div className="flex items-center justify-between mb-2">
              <div className="flex items-center gap-2">
                <div className={`w-2.5 h-2.5 rounded-full ${p.status === "running" ? "bg-neutral-900 animate-pulse" : p.status === "completed" ? "bg-neutral-700" : p.status === "queued" ? "bg-neutral-300" : "bg-neutral-400"}`} />
                <span className="text-sm font-semibold text-neutral-900">{p.name}</span>
                <span className={`text-[10px] px-1.5 py-0.5 rounded capitalize ${p.status === "running" ? "bg-neutral-900 text-white" : p.status === "completed" ? "bg-neutral-200 text-neutral-700" : p.status === "failed" ? "bg-neutral-500 text-white" : "bg-neutral-100 text-neutral-500"}`}>{p.status}</span>
              </div>
              <div className="flex items-center gap-4 text-[10px] text-neutral-500">
                <span>{p.samples} samples</span>
                <span>Runtime: {p.runtime}</span>
                <span>ETA: {p.eta}</span>
              </div>
            </div>
            <div className="flex items-center gap-3">
              <div className="flex-1 h-2 bg-neutral-100 rounded-full overflow-hidden">
                <div className={`h-full rounded-full transition-all ${p.status === "failed" ? "bg-neutral-400" : "bg-neutral-900"}`} style={{ width: `${p.progress}%` }} />
              </div>
              <span className="text-xs font-bold text-neutral-900 w-10 text-right">{p.progress}%</span>
            </div>
            {p.status === "running" && (
              <div className="flex items-center gap-4 mt-2 text-[10px] text-neutral-500">
                <span>Stage: {p.stage}</span>
                <span>CPU: {p.cpu}%</span>
                <span>MEM: {p.mem}%</span>
              </div>
            )}
            {p.error && <p className="mt-2 text-[10px] text-neutral-500 bg-neutral-100 rounded p-2">{p.error}</p>}
          </div>
        ))}
      </div>

      {/* ── resource charts ───────────────────────────── */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="p-4 rounded-lg border border-neutral-200">
          <h3 className="text-xs font-semibold text-neutral-900 mb-2">Resource Utilization (24h)</h3>
          <div className="h-40">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={RESOURCE_HISTORY}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e5e5e5" />
                <XAxis dataKey="time" tick={{ fontSize: 10 }} />
                <YAxis tick={{ fontSize: 10 }} domain={[0, 100]} />
                <Tooltip contentStyle={{ fontSize: 11, border: "1px solid #e5e5e5" }} />
                <Line type="monotone" dataKey="cpu" stroke="#171717" strokeWidth={2} name="CPU %" />
                <Line type="monotone" dataKey="memory" stroke="#737373" strokeWidth={2} name="Memory %" />
                <Line type="monotone" dataKey="gpu" stroke="#a3a3a3" strokeWidth={2} name="GPU %" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
        <div className="p-4 rounded-lg border border-neutral-200">
          <h3 className="text-xs font-semibold text-neutral-900 mb-2">Job History (This Week)</h3>
          <div className="h-40">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={JOB_HISTORY}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e5e5e5" />
                <XAxis dataKey="day" tick={{ fontSize: 10 }} />
                <YAxis tick={{ fontSize: 10 }} />
                <Tooltip contentStyle={{ fontSize: 11, border: "1px solid #e5e5e5" }} />
                <Bar dataKey="completed" fill="#171717" name="Completed" radius={[4, 4, 0, 0]} />
                <Bar dataKey="failed" fill="#a3a3a3" name="Failed" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
}
