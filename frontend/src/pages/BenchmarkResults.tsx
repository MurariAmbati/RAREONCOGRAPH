import React, { useState, useMemo } from "react";
import {
  Activity,
  ArrowUpRight,
  ArrowDownRight,
  BarChart3,
  Clock,
  TrendingUp,
} from "lucide-react";
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip as RTooltip,
  Legend,
  RadarChart,
  Radar,
  PolarGrid,
  PolarAngleAxis,
  PolarRadiusAxis,
  BarChart,
  Bar,
} from "recharts";
import LoadingSpinner from "@/components/common/LoadingSpinner";
import ErrorBoundary from "@/components/common/ErrorBoundary";
import { useBenchmarkRuns, useBenchmarkComparison } from "@/api/hooks";
import type { BenchmarkRun, BenchmarkMetric } from "@/api/types";

/* ── Demo benchmark runs ─────────────────────────────────── */
const DEMO_RUNS: BenchmarkRun[] = [
  { id: "run-007", name: "v2.4-transfer-ft", status: "completed", created_at: "2024-06-10T14:30:00Z", duration_seconds: 3842, metrics: { accuracy: 0.891, precision: 0.874, recall: 0.912, f1: 0.893, mrr: 0.845, ndcg: 0.862 }, config: {} },
  { id: "run-006", name: "v2.3-ensemble", status: "completed", created_at: "2024-05-28T09:15:00Z", duration_seconds: 4125, metrics: { accuracy: 0.878, precision: 0.862, recall: 0.895, f1: 0.878, mrr: 0.831, ndcg: 0.848 }, config: {} },
  { id: "run-005", name: "v2.2-causal-aug", status: "completed", created_at: "2024-05-15T11:00:00Z", duration_seconds: 3567, metrics: { accuracy: 0.864, precision: 0.851, recall: 0.881, f1: 0.866, mrr: 0.818, ndcg: 0.835 }, config: {} },
  { id: "run-004", name: "v2.1-graph-emb", status: "completed", created_at: "2024-05-01T16:20:00Z", duration_seconds: 5230, metrics: { accuracy: 0.842, precision: 0.835, recall: 0.858, f1: 0.846, mrr: 0.795, ndcg: 0.812 }, config: {} },
  { id: "run-003", name: "v2.0-base", status: "completed", created_at: "2024-04-18T08:45:00Z", duration_seconds: 2980, metrics: { accuracy: 0.819, precision: 0.808, recall: 0.834, f1: 0.821, mrr: 0.772, ndcg: 0.790 }, config: {} },
  { id: "run-002", name: "v1.1-improved", status: "completed", created_at: "2024-04-05T13:10:00Z", duration_seconds: 2540, metrics: { accuracy: 0.795, precision: 0.782, recall: 0.811, f1: 0.796, mrr: 0.748, ndcg: 0.765 }, config: {} },
  { id: "run-001", name: "v1.0-baseline", status: "completed", created_at: "2024-03-22T10:00:00Z", duration_seconds: 1890, metrics: { accuracy: 0.761, precision: 0.745, recall: 0.779, f1: 0.762, mrr: 0.714, ndcg: 0.731 }, config: {} },
];

/* ── metric stat card ──────────────────────────── */
const MetricCard: React.FC<{
  label: string;
  value: number;
  prevValue?: number;
  unit?: string;
}> = ({ label, value, prevValue, unit = "" }) => {
  const delta = prevValue !== undefined ? value - prevValue : 0;
  const pct = prevValue ? ((delta / prevValue) * 100).toFixed(1) : null;
  const improved = delta >= 0;

  return (
    <div className="card flex flex-col gap-1">
      <p className="text-xxs text-neutral-500 uppercase tracking-wide">{label}</p>
      <div className="flex items-end gap-2">
        <span className="text-2xl font-bold text-neutral-900">
          {value.toFixed(3)}
          {unit && <span className="text-xs text-neutral-500 ml-0.5">{unit}</span>}
        </span>
        {pct !== null && (
          <span
            className={`flex items-center gap-0.5 text-xs font-medium ${
              improved ? "text-neutral-700" : "text-neutral-400"
            }`}
          >
            {improved ? (
              <ArrowUpRight className="h-3.5 w-3.5" />
            ) : (
              <ArrowDownRight className="h-3.5 w-3.5" />
            )}
            {Math.abs(Number(pct))}%
          </span>
        )}
      </div>
    </div>
  );
};

/* ── main page ─────────────────────────────────── */
export default function BenchmarkResults() {
  const { data: liveRuns, isLoading } = useBenchmarkRuns();
  const runs = (liveRuns ?? []).length > 0 ? liveRuns : DEMO_RUNS;
  const isDemo = (liveRuns ?? []).length === 0;
  const [selectedRunA, setSelectedRunA] = useState<string | null>(null);
  const [selectedRunB, setSelectedRunB] = useState<string | null>(null);
  const { data: comparison } = useBenchmarkComparison(selectedRunA ?? "");

  const latestRun = useMemo(() => (runs && runs.length > 0 ? runs[0] : null), [runs]);
  const previousRun = useMemo(() => (runs && runs.length > 1 ? runs[1] : null), [runs]);

  /* build time-series from run history */
  const timeSeries = useMemo(() => {
    if (!runs) return [];
    return [...runs]
      .reverse()
      .map((r: BenchmarkRun) => ({
        date: new Date(r.created_at ?? r.timestamp ?? "").toLocaleDateString("en-US", { month: "short", day: "numeric" }),
        accuracy: r.metrics?.accuracy ?? 0,
        precision: r.metrics?.precision ?? 0,
        recall: r.metrics?.recall ?? 0,
        f1: r.metrics?.f1 ?? 0,
        mrr: r.metrics?.mrr ?? 0,
      }));
  }, [runs]);

  /* radar data */
  const radarData = useMemo(() => {
    if (!latestRun?.metrics) return [];
    const metricKeys = ["accuracy", "precision", "recall", "f1", "mrr", "ndcg"] as const;
    return metricKeys.map((k) => ({
      metric: k.toUpperCase(),
      current: (latestRun.metrics as Record<string, number>)?.[k] ?? 0,
      previous: previousRun
        ? ((previousRun.metrics as Record<string, number>)?.[k] ?? 0)
        : 0,
    }));
  }, [latestRun, previousRun]);

  /* bar comparison data */
  const comparisonBars = useMemo(() => {
    if (!comparison?.runs) return [];
    return comparison.runs.map((r: any) => ({
      metric: comparison.metric,
      run_a: r.value ?? 0,
      run_b: 0,
      delta: 0,
    }));
  }, [comparison]);

  if (isLoading && !isDemo) return <LoadingSpinner message="Loading benchmark results…" />;

  return (
    <div className="flex flex-col gap-6">
      <div className="flex items-center justify-between flex-wrap gap-3">
        <h1 className="text-xl font-bold text-neutral-900 flex items-center gap-3">
          <Activity className="h-6 w-6 text-neutral-500" />
          Benchmark Results
          {isDemo && <span className="ml-2 rounded-full bg-neutral-100 px-2 py-0.5 text-[10px] font-semibold text-neutral-500 ring-1 ring-neutral-300">Demo Data</span>}
        </h1>
        <div className="flex items-center gap-2 text-xxs text-neutral-500">
          <Clock className="h-3.5 w-3.5" />
          {runs?.length ?? 0} runs recorded
        </div>
      </div>

      <ErrorBoundary>
        {/* ── Headline Metrics ─────────────────────────── */}
        {latestRun && (
          <div className="grid gap-4 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-5">
            {(["accuracy", "precision", "recall", "f1", "mrr"] as const).map((k) => (
              <MetricCard
                key={k}
                label={k.toUpperCase()}
                value={(latestRun.metrics as Record<string, number>)?.[k] ?? 0}
                prevValue={previousRun ? ((previousRun.metrics as Record<string, number>)?.[k] ?? 0) : undefined}
              />
            ))}
          </div>
        )}

        {/* ── Performance Over Time ────────────────────── */}
        <div className="card">
          <h3 className="text-sm font-semibold text-neutral-700 mb-4 flex items-center gap-2">
            <TrendingUp className="h-4 w-4 text-neutral-500" />
            Performance Over Time
          </h3>
          <ResponsiveContainer width="100%" height={300}>
            <LineChart data={timeSeries}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e5e5e5" />
              <XAxis dataKey="date" tick={{ fontSize: 10, fill: "#737373" }} />
              <YAxis domain={[0, 1]} tick={{ fontSize: 10, fill: "#737373" }} />
              <RTooltip
                contentStyle={{ backgroundColor: "#ffffff", border: "1px solid #e5e5e5", borderRadius: 8, fontSize: 11 }}
              />
              <Legend wrapperStyle={{ fontSize: 11 }} />
              <Line type="monotone" dataKey="accuracy" stroke="#0a0a0a" strokeWidth={2} dot={false} />
              <Line type="monotone" dataKey="precision" stroke="#525252" strokeWidth={2} dot={false} />
              <Line type="monotone" dataKey="recall" stroke="#a3a3a3" strokeWidth={2} dot={false} />
              <Line type="monotone" dataKey="f1" stroke="#404040" strokeWidth={2} dot={false} strokeDasharray="5 5" />
              <Line type="monotone" dataKey="mrr" stroke="#737373" strokeWidth={2} dot={false} strokeDasharray="3 3" />
            </LineChart>
          </ResponsiveContainer>
        </div>

        {/* row: radar + comparison */}
        <div className="grid gap-6 lg:grid-cols-2">
          {/* ── Radar ──────────────────────────────────── */}
          <div className="card">
            <h3 className="text-sm font-semibold text-neutral-700 mb-4">
              Current vs Previous Run
            </h3>
            <ResponsiveContainer width="100%" height={280}>
              <RadarChart data={radarData}>
                <PolarGrid stroke="#e5e5e5" />
                <PolarAngleAxis dataKey="metric" tick={{ fontSize: 10, fill: "#737373" }} />
                <PolarRadiusAxis domain={[0, 1]} tick={{ fontSize: 9, fill: "#a3a3a3" }} />
                <Radar name="Current" dataKey="current" stroke="#0a0a0a" fill="#0a0a0a" fillOpacity={0.15} />
                <Radar name="Previous" dataKey="previous" stroke="#a3a3a3" fill="#a3a3a3" fillOpacity={0.1} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
              </RadarChart>
            </ResponsiveContainer>
          </div>

          {/* ── Run Comparison ─────────────────────────── */}
          <div className="card">
            <h3 className="text-sm font-semibold text-neutral-700 mb-4 flex items-center gap-2">
              <BarChart3 className="h-4 w-4 text-neutral-500" />
              Run Comparison
            </h3>

            <div className="flex gap-3 mb-4">
              <select
                value={selectedRunA ?? ""}
                onChange={(e) => setSelectedRunA(e.target.value || null)}
                className="input-field text-xs flex-1"
              >
                <option value="">Select Run A</option>
                {(runs ?? []).map((r: BenchmarkRun) => (
                  <option key={r.id} value={r.id}>
                    {r.name ?? r.id} — {new Date(r.created_at ?? r.timestamp ?? "").toLocaleDateString()}
                  </option>
                ))}
              </select>
              <select
                value={selectedRunB ?? ""}
                onChange={(e) => setSelectedRunB(e.target.value || null)}
                className="input-field text-xs flex-1"
              >
                <option value="">Select Run B</option>
                {(runs ?? []).map((r: BenchmarkRun) => (
                  <option key={r.id} value={r.id}>
                    {r.name ?? r.id} — {new Date(r.created_at ?? r.timestamp ?? "").toLocaleDateString()}
                  </option>
                ))}
              </select>
            </div>

            {comparisonBars.length > 0 ? (
              <ResponsiveContainer width="100%" height={220}>
                <BarChart data={comparisonBars} layout="vertical">
                  <CartesianGrid strokeDasharray="3 3" stroke="#e5e5e5" />
                  <XAxis type="number" domain={[0, 1]} tick={{ fontSize: 10, fill: "#737373" }} />
                  <YAxis dataKey="metric" type="category" tick={{ fontSize: 10, fill: "#737373" }} width={70} />
                  <RTooltip
                    contentStyle={{ backgroundColor: "#ffffff", border: "1px solid #e5e5e5", borderRadius: 8, fontSize: 11 }}
                  />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Bar dataKey="run_a" name="Run A" fill="#0a0a0a" radius={[0, 4, 4, 0]} />
                  <Bar dataKey="run_b" name="Run B" fill="#a3a3a3" radius={[0, 4, 4, 0]} />
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <p className="text-xs text-neutral-500 text-center py-8">
                Select two runs to compare metrics
              </p>
            )}
          </div>
        </div>

        {/* ── Run History Table ────────────────────────── */}
        <div className="card overflow-auto">
          <h3 className="text-sm font-semibold text-neutral-700 mb-4">Run History</h3>
          <table className="data-table text-xs w-full">
            <thead>
              <tr>
                <th>Name</th>
                <th>Date</th>
                <th>Status</th>
                <th>Acc</th>
                <th>Prec</th>
                <th>Rec</th>
                <th>F1</th>
                <th>MRR</th>
                <th>Duration</th>
              </tr>
            </thead>
            <tbody>
              {(runs ?? []).slice(0, 30).map((r: BenchmarkRun) => {
                const m = r.metrics as Record<string, number> | undefined;
                return (
                  <tr key={r.id}>
                    <td className="font-medium text-neutral-900">{r.name ?? r.id.slice(0, 8)}</td>
                    <td>{new Date(r.created_at ?? r.timestamp ?? "").toLocaleDateString()}</td>
                    <td>
                      <span
                        className={`inline-block rounded px-1.5 py-0.5 text-xxs font-medium ${
                          r.status === "completed"
                            ? "bg-neutral-900 text-white"
                            : r.status === "running"
                            ? "bg-neutral-200 text-neutral-700"
                            : r.status === "failed"
                            ? "bg-neutral-100 text-neutral-500"
                            : "bg-neutral-100 text-neutral-400"
                        }`}
                      >
                        {r.status}
                      </span>
                    </td>
                    <td>{m?.accuracy?.toFixed(3) ?? "—"}</td>
                    <td>{m?.precision?.toFixed(3) ?? "—"}</td>
                    <td>{m?.recall?.toFixed(3) ?? "—"}</td>
                    <td>{m?.f1?.toFixed(3) ?? "—"}</td>
                    <td>{m?.mrr?.toFixed(3) ?? "—"}</td>
                    <td>{r.duration_seconds ? `${r.duration_seconds.toFixed(0)}s` : "—"}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </ErrorBoundary>
    </div>
  );
}
