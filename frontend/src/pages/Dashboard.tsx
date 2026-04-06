import {
  Activity,
  FlaskConical,
  Network,
  FileSearch,
  Clock,
  CheckCircle,
  Globe,
  Dna,
  ArrowRight,
  GitBranch,
  Users,
  Microscope,
  Pill,
  AlertTriangle,
  TrendingUp,
  Calendar,
  ClipboardList,
  Shield,
} from "lucide-react";
import { useNavigate } from "react-router-dom";
import { useCases, useSystemHealth } from "@/api/hooks";
import CaseCard from "@/components/case/CaseCard";
import LoadingSpinner from "@/components/common/LoadingSpinner";
import { useAppStore } from "@/store/appStore";
import type { AnalysisStatus } from "@/api/types";

/* ── Demo data ─────────────────────────────────────────── */

const DEMO_CASES = [
  { id: "a1b2c3d4-e5f6-7890-abcd-ef1234567890", disease_name: "Adrenocortical Carcinoma", oncotree_code: "ACC", status: "completed" as const, biomarker_count: 6, created_at: "2026-03-28T10:30:00Z" },
  { id: "b2c3d4e5-f6a7-8901-bcde-f12345678901", disease_name: "Cholangiocarcinoma", oncotree_code: "CHOL", status: "completed" as const, biomarker_count: 4, created_at: "2026-03-30T14:15:00Z" },
  { id: "c3d4e5f6-a7b8-9012-cdef-123456789012", disease_name: "Uveal Melanoma", oncotree_code: "UVM", status: "running" as const, biomarker_count: 3, created_at: "2026-04-01T09:00:00Z" },
  { id: "d4e5f6a7-b8c9-0123-defa-234567890123", disease_name: "Mesothelioma", oncotree_code: "MESO", status: "completed" as const, biomarker_count: 5, created_at: "2026-04-02T16:45:00Z" },
];

const DEMO_DRIVERS = [
  { gene: "BRAF", disease: "Cholangiocarcinoma", variant: "V600E", tier: "I" },
  { gene: "FGFR2", disease: "Cholangiocarcinoma", variant: "Fusion", tier: "I" },
  { gene: "GNAQ", disease: "Uveal Melanoma", variant: "Q209L", tier: "I" },
  { gene: "BAP1", disease: "Mesothelioma", variant: "Loss", tier: "II" },
  { gene: "TP53", disease: "Adrenocortical Carcinoma", variant: "R273H", tier: "II" },
];

const DEMO_ANALOGS = [
  { rare: "ACC", analog: "Hepatocellular Carcinoma", similarity: 0.72, type: "molecular" },
  { rare: "CHOL", analog: "Pancreatic Adenocarcinoma", similarity: 0.81, type: "pathway" },
  { rare: "UVM", analog: "Cutaneous Melanoma", similarity: 0.65, type: "histologic" },
];

const DEMO_TRIALS = [
  { id: "NCT04891718", title: "FGFR2 Inhibitor in iCCA", phase: "Phase III", status: "Recruiting", disease: "Cholangiocarcinoma" },
  { id: "NCT05286801", title: "BAP1-directed Immunotherapy", phase: "Phase II", status: "Active", disease: "Mesothelioma" },
  { id: "NCT04631445", title: "Tebentafusp in Uveal Melanoma", phase: "Phase III", status: "Recruiting", disease: "Uveal Melanoma" },
];

const DEMO_BOARD = [
  { patient: "PT-1042", disease: "ACC", variant: "TP53 R273H", recommendation: "Mitotane + EDP", status: "Approved" },
  { patient: "PT-2187", disease: "CHOL", variant: "FGFR2 Fusion", recommendation: "Pemigatinib", status: "Pending Review" },
  { patient: "PT-3295", disease: "UVM", variant: "GNAQ Q209L", recommendation: "Tebentafusp", status: "Approved" },
];

const TIER_COLORS: Record<string, string> = {
  I: "bg-neutral-900 text-white",
  II: "bg-neutral-700 text-white",
  III: "bg-neutral-400 text-white",
  IV: "bg-neutral-200 text-neutral-700",
};

/* ══════════════════════════════════════════════════════════ */
/*  Dashboard                                                 */
/* ══════════════════════════════════════════════════════════ */

export default function Dashboard() {
  const navigate = useNavigate();
  const user = useAppStore((s) => s.user);
  const { data: casesData, isLoading: casesLoading } = useCases({ page_size: 6 });
  const { data: health } = useSystemHealth();

  const liveCases = casesData?.items ?? [];
  const cases = liveCases.length > 0 ? liveCases : DEMO_CASES;
  const isDemo = liveCases.length === 0;

  const statusCounts: Record<AnalysisStatus, number> = { pending: 0, running: 0, completed: 0, failed: 0, cancelled: 0 };
  cases.forEach((c) => { statusCounts[c.status]++; });

  return (
    <div className="mx-auto max-w-7xl space-y-8">
      {/* ── Welcome + Quick Stats ────────────────────── */}
      <section className="flex flex-col lg:flex-row lg:items-end lg:justify-between gap-6 border-b border-neutral-200 pb-8">
        <div>
          <p className="text-sm text-neutral-500">{new Date().toLocaleDateString("en-US", { weekday: "long", year: "numeric", month: "long", day: "numeric" })}</p>
          <h1 className="text-3xl font-bold text-neutral-900 mt-1">
            Welcome back, {user?.name?.split(" ")[0] ?? "Doctor"}
          </h1>
          <p className="text-neutral-500 mt-2">
            Rare cancer precision oncology platform — graph-based reasoning for transfer learning.
          </p>
        </div>
        <div className="flex gap-3">
          <button onClick={() => navigate("/cases")} className="btn-primary">
            <FlaskConical className="h-4 w-4" />
            New Analysis
          </button>
          <button onClick={() => navigate("/graph")} className="btn-secondary">
            <Network className="h-4 w-4" />
            Explore Graph
          </button>
        </div>
      </section>

      {/* ── KPI Cards ────────────────────────────────── */}
      <section className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {[
          { label: "Active Cases", value: String(cases.length), icon: FlaskConical, sub: `${statusCounts.completed} completed` },
          { label: "Biomarkers Tracked", value: String(cases.reduce((a, c) => a + (c.biomarker_count ?? 0), 0)), icon: Dna, sub: "across all cases" },
          { label: "Driver Genes", value: String(DEMO_DRIVERS.length), icon: Microscope, sub: "tier I–II actionable" },
          { label: "Analog Matches", value: String(DEMO_ANALOGS.length), icon: GitBranch, sub: "cross-cancer links" },
        ].map(({ label, value, icon: Icon, sub }) => (
          <div key={label} className="rounded-xl border border-neutral-200 bg-white p-5">
            <div className="flex items-center justify-between mb-3">
              <Icon className="h-5 w-5 text-neutral-400" />
              <TrendingUp className="h-3.5 w-3.5 text-neutral-300" />
            </div>
            <p className="text-2xl font-bold text-neutral-900">{value}</p>
            <p className="text-sm font-medium text-neutral-700 mt-0.5">{label}</p>
            <p className="text-xs text-neutral-400 mt-1">{sub}</p>
          </div>
        ))}
      </section>

      {/* ── Quick Nav ────────────────────────────────── */}
      <section className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {[
          { label: "Case Analysis", icon: FlaskConical, to: "/cases", desc: "Submit & analyze cases" },
          { label: "Constellation", icon: Globe, to: "/constellation", desc: "3D analog constellation" },
          { label: "Graph Explorer", icon: Network, to: "/graph", desc: "Navigate knowledge graph" },
          { label: "Evidence", icon: FileSearch, to: "/evidence", desc: "Browse evidence by tier" },
        ].map(({ label, icon: Icon, to, desc }) => (
          <div
            key={to}
            onClick={() => navigate(to)}
            className="group rounded-xl border border-neutral-200 bg-white p-4 flex items-center gap-4 cursor-pointer hover:border-neutral-400 transition-colors"
          >
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-neutral-100 flex-shrink-0">
              <Icon className="h-5 w-5 text-neutral-600" />
            </div>
            <div className="min-w-0">
              <p className="text-sm font-semibold text-neutral-900 group-hover:text-neutral-700 transition-colors flex items-center gap-1.5">
                {label}
                <ArrowRight className="h-3.5 w-3.5 opacity-0 -translate-x-1 group-hover:opacity-100 group-hover:translate-x-0 transition-all" />
              </p>
              <p className="text-xs text-neutral-500 truncate">{desc}</p>
            </div>
          </div>
        ))}
      </section>

      {/* ── Cases + Drivers (two-column) ─────────────── */}
      <section className="grid gap-8 lg:grid-cols-5">
        {/* Recent Cases — 3 cols */}
        <div className="lg:col-span-3 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-lg font-bold text-neutral-900 flex items-center gap-2">
              <Clock className="h-5 w-5 text-neutral-400" />
              Recent Cases
              {isDemo && (
                <span className="ml-2 text-xs font-medium text-neutral-500 bg-neutral-100 px-2 py-0.5 rounded-full">
                  Demo
                </span>
              )}
            </h2>
            <button onClick={() => navigate("/cases")} className="text-xs text-neutral-500 hover:text-neutral-900 transition-colors">
              View all <ArrowRight className="h-3 w-3 ml-1 inline" />
            </button>
          </div>

          {casesLoading && liveCases.length === 0 ? (
            <LoadingSpinner message="Loading cases…" />
          ) : (
            <div className="grid gap-3 sm:grid-cols-2">
              {cases.slice(0, 4).map((c) => (
                <CaseCard key={c.id} caseItem={c} />
              ))}
            </div>
          )}
        </div>

        {/* Top Drivers — 2 cols */}
        <div className="lg:col-span-2 space-y-4">
          <h2 className="text-lg font-bold text-neutral-900 flex items-center gap-2">
            <Dna className="h-5 w-5 text-neutral-400" />
            Top Drivers
          </h2>

          <div className="rounded-xl border border-neutral-200 bg-white divide-y divide-neutral-100">
            {DEMO_DRIVERS.map((d, i) => (
              <div
                key={i}
                className="flex items-center gap-3 px-4 py-3 hover:bg-neutral-50 transition-colors cursor-pointer"
                onClick={() => navigate(`/evidence?gene=${d.gene}`)}
              >
                <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-neutral-100 flex-shrink-0">
                  <span className="text-xs font-bold text-neutral-700 font-mono">{d.gene.slice(0, 3)}</span>
                </div>
                <div className="flex-1 min-w-0">
                  <span className="text-sm font-semibold text-neutral-900 font-mono">{d.gene}</span>
                  <span className="text-xs text-neutral-400 ml-1.5">{d.variant}</span>
                  <p className="text-xs text-neutral-500 truncate">{d.disease}</p>
                </div>
                <span className={`text-xs font-semibold px-2 py-0.5 rounded-full flex-shrink-0 ${TIER_COLORS[d.tier]}`}>
                  Tier&nbsp;{d.tier}
                </span>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* ── Molecular Tumor Board ────────────────────── */}
      <section className="space-y-4">
        <div className="flex items-center justify-between">
          <h2 className="text-lg font-bold text-neutral-900 flex items-center gap-2">
            <ClipboardList className="h-5 w-5 text-neutral-400" />
            Molecular Tumor Board
          </h2>
          <span className="text-xs text-neutral-400">
            <Calendar className="h-3 w-3 inline mr-1" />
            Next session: Monday 8:00 AM
          </span>
        </div>

        <div className="rounded-xl border border-neutral-200 bg-white overflow-hidden">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-neutral-200 bg-neutral-50">
                <th className="px-4 py-3 text-left text-xs font-semibold text-neutral-500 uppercase tracking-wider">Patient</th>
                <th className="px-4 py-3 text-left text-xs font-semibold text-neutral-500 uppercase tracking-wider">Disease</th>
                <th className="px-4 py-3 text-left text-xs font-semibold text-neutral-500 uppercase tracking-wider">Key Variant</th>
                <th className="px-4 py-3 text-left text-xs font-semibold text-neutral-500 uppercase tracking-wider">Recommendation</th>
                <th className="px-4 py-3 text-left text-xs font-semibold text-neutral-500 uppercase tracking-wider">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-neutral-100">
              {DEMO_BOARD.map((b, i) => (
                <tr key={i} className="hover:bg-neutral-50 transition-colors">
                  <td className="px-4 py-3 font-mono text-neutral-900 font-medium">{b.patient}</td>
                  <td className="px-4 py-3 text-neutral-700">{b.disease}</td>
                  <td className="px-4 py-3 font-mono text-neutral-600">{b.variant}</td>
                  <td className="px-4 py-3 text-neutral-900 font-medium">{b.recommendation}</td>
                  <td className="px-4 py-3">
                    <span className={`text-xs font-medium px-2 py-0.5 rounded-full ${
                      b.status === "Approved" ? "bg-neutral-900 text-white" : "bg-neutral-200 text-neutral-700"
                    }`}>
                      {b.status}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* ── Analog Discoveries + Clinical Trials ─────── */}
      <section className="grid gap-8 lg:grid-cols-2">
        {/* Analogs */}
        <div className="space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-lg font-bold text-neutral-900 flex items-center gap-2">
              <GitBranch className="h-5 w-5 text-neutral-400" />
              Analog Discoveries
            </h2>
            <button onClick={() => navigate("/constellation")} className="text-xs text-neutral-500 hover:text-neutral-900 transition-colors">
              View all <ArrowRight className="h-3 w-3 ml-1 inline" />
            </button>
          </div>

          <div className="space-y-3">
            {DEMO_ANALOGS.map((a, i) => (
              <div key={i} className="rounded-xl border border-neutral-200 bg-white p-4 hover:border-neutral-400 transition-colors">
                <div className="flex items-center justify-between mb-3">
                  <span className="text-xs font-medium text-neutral-500 bg-neutral-100 px-2 py-0.5 rounded-full">
                    {a.type}
                  </span>
                  <span className="text-lg font-bold text-neutral-900">{(a.similarity * 100).toFixed(0)}%</span>
                </div>

                <p className="text-sm font-semibold text-neutral-900">{a.rare}</p>
                <p className="text-xs text-neutral-500 mt-0.5 mb-3">→ {a.analog}</p>

                <div className="h-1.5 rounded-full bg-neutral-100 overflow-hidden">
                  <div
                    className="h-full rounded-full bg-neutral-900"
                    style={{ width: `${a.similarity * 100}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Clinical Trials */}
        <div className="space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-lg font-bold text-neutral-900 flex items-center gap-2">
              <Pill className="h-5 w-5 text-neutral-400" />
              Active Clinical Trials
            </h2>
            <span className="text-xs text-neutral-400">{DEMO_TRIALS.length} matched</span>
          </div>

          <div className="space-y-3">
            {DEMO_TRIALS.map((t) => (
              <div key={t.id} className="rounded-xl border border-neutral-200 bg-white p-4 hover:border-neutral-400 transition-colors">
                <div className="flex items-center justify-between mb-2">
                  <span className="text-xs font-mono text-neutral-400">{t.id}</span>
                  <span className={`text-xs font-medium px-2 py-0.5 rounded-full ${
                    t.status === "Recruiting" ? "bg-neutral-900 text-white" : "bg-neutral-200 text-neutral-700"
                  }`}>
                    {t.status}
                  </span>
                </div>
                <p className="text-sm font-semibold text-neutral-900">{t.title}</p>
                <div className="flex items-center gap-2 mt-2">
                  <span className="text-xs text-neutral-500">{t.phase}</span>
                  <span className="text-neutral-300">·</span>
                  <span className="text-xs text-neutral-500">{t.disease}</span>
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* ── System Status ────────────────────────────── */}
      <section className="flex items-center gap-4 rounded-xl border border-neutral-200 bg-white px-5 py-3">
        <Activity className="h-4 w-4 text-neutral-400 flex-shrink-0" />
        <span className="text-sm text-neutral-500">System</span>

        {health ? (
          <>
            <CheckCircle className="h-3.5 w-3.5 text-neutral-700" />
            <span className="text-xs text-neutral-700 font-medium">{health.status}</span>
            <span className="text-xs text-neutral-400 ml-auto">v{health.version}</span>
          </>
        ) : (
          <>
            <div className="flex items-center gap-3 flex-1">
              {["Neo4j", "Redis", "API", "Worker"].map((name) => (
                <div key={name} className="flex items-center gap-1.5">
                  <div className="h-1.5 w-1.5 rounded-full bg-neutral-300" />
                  <span className="text-xs text-neutral-500">{name}</span>
                </div>
              ))}
            </div>
            <span className="text-xs text-neutral-400 bg-neutral-100 px-2 py-0.5 rounded-full ml-auto">Offline</span>
          </>
        )}

        <div className="border-l border-neutral-200 pl-4 ml-2 flex items-center gap-1.5">
          <Shield className="h-3.5 w-3.5 text-neutral-400" />
          <span className="text-xs text-neutral-400">HIPAA Compliant</span>
        </div>
      </section>
    </div>
  );
}
