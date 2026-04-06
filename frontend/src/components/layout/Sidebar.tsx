import React from "react";
import { NavLink, useLocation } from "react-router-dom";
import {
  LayoutDashboard,
  FlaskConical,
  Globe,
  Network,
  FileSearch,
  Package,
  BookOpen,
  BarChart3,
  ChevronLeft,
  ChevronRight,
  Dna,
  LogOut,
  PersonStanding,
  Pill,
  Zap,
  GitBranch,
  ArrowRightLeft,
  ShieldCheck,
  Layers,
  Route,
  Microscope,
  Grid3X3,
  Clock,
  MessageSquare,
  Stethoscope,
  Heart,
  Baby,
  Database,
  Activity,
  Server,
  Brain,
  Boxes,
  Settings,
  ClipboardList,
  Shield,
  TreePine,
} from "lucide-react";
import { useAppStore } from "@/store/appStore";

interface NavSection {
  title: string;
  items: { to: string; icon: React.ElementType; label: string }[];
}

const navSections: NavSection[] = [
  {
    title: "Core",
    items: [
      { to: "/", icon: LayoutDashboard, label: "Dashboard" },
      { to: "/cases", icon: FlaskConical, label: "Case Analysis" },
      { to: "/constellation", icon: Globe, label: "Constellation" },
      { to: "/graph", icon: Network, label: "Graph Explorer" },
      { to: "/evidence", icon: FileSearch, label: "Evidence" },
      { to: "/disease-packs", icon: Package, label: "Disease Packs" },
      { to: "/literature", icon: BookOpen, label: "Literature" },
      { to: "/benchmarks", icon: BarChart3, label: "Benchmarks" },
    ],
  },
  {
    title: "Analysis",
    items: [
      { to: "/digital-twin", icon: PersonStanding, label: "Digital Twin" },
      { to: "/drug-synergy", icon: Pill, label: "Drug Synergy" },
      { to: "/variant-effect", icon: Zap, label: "Variant Effect" },
      { to: "/causal-inference", icon: GitBranch, label: "Causal Inference" },
      { to: "/transfer-analysis", icon: ArrowRightLeft, label: "Transfer Analysis" },
      { to: "/immune-profile", icon: ShieldCheck, label: "Immune Profile" },
      { to: "/multi-omics", icon: Layers, label: "Multi-Omics" },
      { to: "/pathways", icon: Route, label: "Pathway Explorer" },
    ],
  },
  {
    title: "Omics",
    items: [
      { to: "/temporal-evolution", icon: Clock, label: "Temporal Evolution" },
      { to: "/single-cell", icon: Microscope, label: "Single Cell" },
      { to: "/spatial-transcriptomics", icon: Grid3X3, label: "Spatial Tx" },
    ],
  },
  {
    title: "Clinical",
    items: [
      { to: "/clinical-trials", icon: Stethoscope, label: "Clinical Trials" },
      { to: "/ai-chat", icon: MessageSquare, label: "AI Chat" },
      { to: "/real-world-evidence", icon: Heart, label: "Real-World Evidence" },
      { to: "/pediatric-oncology", icon: Baby, label: "Pediatric Oncology" },
    ],
  },
  {
    title: "Platform",
    items: [
      { to: "/ontology-browser", icon: TreePine, label: "Ontology Browser" },
      { to: "/data-sources", icon: Database, label: "Data Sources" },
      { to: "/pipeline-monitor", icon: Activity, label: "Pipelines" },
      { to: "/federated-learning", icon: Server, label: "Federated Learning" },
      { to: "/model-management", icon: Brain, label: "Model Mgmt" },
    ],
  },
  {
    title: "Admin",
    items: [
      { to: "/settings", icon: Settings, label: "Settings" },
      { to: "/audit-log", icon: ClipboardList, label: "Audit Log" },
      { to: "/admin", icon: Shield, label: "Admin Panel" },
    ],
  },
];

export default function Sidebar() {
  const { sidebarOpen, toggleSidebar, logout, user } = useAppStore();
  const location = useLocation();

  return (
    <aside
      className={`fixed inset-y-0 left-0 z-30 flex flex-col border-r border-neutral-200
        bg-white transition-all duration-300 ${
          sidebarOpen ? "w-60" : "w-16"
        }`}
    >
      {/* ── brand ────────────────────────────────────── */}
      <div className="flex h-16 items-center gap-3 border-b border-neutral-200 px-4">
        <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-neutral-900">
          <Dna className="h-5 w-5 text-white" />
        </div>
        {sidebarOpen && (
          <span className="text-sm font-bold tracking-tight text-neutral-900 whitespace-nowrap">
            Rare<span className="text-neutral-500">Onco</span>Graph
          </span>
        )}
      </div>

      {/* ── navigation links ─────────────────────────── */}
      <nav className="flex-1 overflow-y-auto py-2 no-scrollbar">
        {navSections.map((section) => (
          <div key={section.title} className="mb-1">
            {sidebarOpen && (
              <p className="px-5 pt-3 pb-1 text-[10px] font-semibold uppercase tracking-wider text-neutral-400">
                {section.title}
              </p>
            )}
            <ul className="flex flex-col gap-0.5 px-2">
              {section.items.map(({ to, icon: Icon, label }) => {
                const active =
                  to === "/"
                    ? location.pathname === "/"
                    : location.pathname.startsWith(to);
                return (
                  <li key={to}>
                    <NavLink
                      to={to}
                      className={`group flex items-center gap-3 rounded-lg px-3 py-2 text-[13px] font-medium transition-colors ${
                        active
                          ? "bg-neutral-100 text-neutral-900"
                          : "text-neutral-500 hover:bg-neutral-50 hover:text-neutral-900"
                      }`}
                      title={label}
                    >
                      <Icon
                        className={`h-4.5 w-4.5 flex-shrink-0 ${
                          active
                            ? "text-neutral-900"
                            : "text-neutral-400 group-hover:text-neutral-700"
                        }`}
                      />
                      {sidebarOpen && <span className="truncate">{label}</span>}
                    </NavLink>
                  </li>
                );
              })}
            </ul>
          </div>
        ))}
      </nav>

      {/* ── footer controls ──────────────────────────── */}
      <div className="border-t border-neutral-200 p-2 flex flex-col gap-1">
        {/* user info */}
        {user && sidebarOpen && (
          <div className="px-3 py-2 mb-1">
            <p className="text-xs font-semibold text-neutral-900 truncate">{user.name}</p>
            <p className="text-xs text-neutral-500 truncate">{user.role}</p>
          </div>
        )}

        {/* logout */}
        <button
          onClick={logout}
          className="flex w-full items-center gap-3 rounded-lg px-3 py-2 text-sm text-neutral-500 hover:bg-neutral-50 hover:text-neutral-900 transition-colors"
          title="Sign out"
        >
          <LogOut className="h-5 w-5 text-neutral-400" />
          {sidebarOpen && <span className="text-xs">Sign out</span>}
        </button>

        {/* collapse toggle */}
        <button
          onClick={toggleSidebar}
          className="flex w-full items-center gap-3 rounded-lg px-3 py-2 text-sm text-neutral-500 hover:bg-neutral-50 hover:text-neutral-900 transition-colors"
          title={sidebarOpen ? "Collapse sidebar" : "Expand sidebar"}
        >
          {sidebarOpen ? (
            <ChevronLeft className="h-5 w-5 text-neutral-400" />
          ) : (
            <ChevronRight className="h-5 w-5 text-neutral-400" />
          )}
          {sidebarOpen && <span className="text-xs">Collapse</span>}
        </button>
      </div>
    </aside>
  );
}
