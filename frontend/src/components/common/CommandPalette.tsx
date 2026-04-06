import React, { useState, useEffect, useRef, useMemo } from "react";
import { useNavigate } from "react-router-dom";
import {
  Search,
  LayoutDashboard,
  FlaskConical,
  Globe,
  Network,
  FileSearch,
  Package,
  BookOpen,
  BarChart3,
  Settings,
  Shield,
  ClipboardList,
  ArrowRight,
  Command,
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
  TreePine,
} from "lucide-react";
import { useAppStore } from "@/store/appStore";

interface PaletteItem {
  id: string;
  label: string;
  section: string;
  icon: React.ElementType;
  action: () => void;
  keywords?: string;
  role?: string[];
}

export default function CommandPalette() {
  const { commandPaletteOpen, setCommandPaletteOpen, user } = useAppStore();
  const [query, setQuery] = useState("");
  const [selectedIdx, setSelectedIdx] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);
  const listRef = useRef<HTMLDivElement>(null);
  const navigate = useNavigate();

  const go = (path: string) => {
    navigate(path);
    setCommandPaletteOpen(false);
  };

  const items: PaletteItem[] = useMemo(
    () => [
      /* ── navigation – core ─────────────────────── */
      { id: "dash", label: "Dashboard", section: "Navigation", icon: LayoutDashboard, action: () => go("/"), keywords: "home overview" },
      { id: "cases", label: "Case Analysis", section: "Navigation", icon: FlaskConical, action: () => go("/cases"), keywords: "patient molecular" },
      { id: "constellation", label: "Constellation View", section: "Navigation", icon: Globe, action: () => go("/constellation"), keywords: "3d stars analog" },
      { id: "graph", label: "Graph Explorer", section: "Navigation", icon: Network, action: () => go("/graph"), keywords: "knowledge network cytoscape" },
      { id: "evidence", label: "Evidence Explorer", section: "Navigation", icon: FileSearch, action: () => go("/evidence"), keywords: "tier search" },
      { id: "disease", label: "Disease Packs", section: "Navigation", icon: Package, action: () => go("/disease-packs"), keywords: "rare cancer pack" },
      { id: "lit", label: "Literature Search", section: "Navigation", icon: BookOpen, action: () => go("/literature"), keywords: "pubmed paper publication" },
      { id: "bench", label: "Benchmarks", section: "Navigation", icon: BarChart3, action: () => go("/benchmarks"), keywords: "accuracy metrics performance" },
      /* ── navigation – analysis ──────────────────── */
      { id: "digital-twin", label: "Digital Twin", section: "Analysis", icon: PersonStanding, action: () => go("/digital-twin"), keywords: "simulation virtual patient" },
      { id: "drug-synergy", label: "Drug Synergy", section: "Analysis", icon: Pill, action: () => go("/drug-synergy"), keywords: "combination therapy bliss loewe" },
      { id: "variant-effect", label: "Variant Effect", section: "Analysis", icon: Zap, action: () => go("/variant-effect"), keywords: "mutation vep pathogenicity" },
      { id: "causal-inference", label: "Causal Inference", section: "Analysis", icon: GitBranch, action: () => go("/causal-inference"), keywords: "dag treatment effect" },
      { id: "transfer", label: "Transfer Analysis", section: "Analysis", icon: ArrowRightLeft, action: () => go("/transfer-analysis"), keywords: "disease analog similarity" },
      { id: "immune", label: "Immune Profile", section: "Analysis", icon: ShieldCheck, action: () => go("/immune-profile"), keywords: "tcr neoantigen microenvironment" },
      { id: "omics", label: "Multi-Omics", section: "Analysis", icon: Layers, action: () => go("/multi-omics"), keywords: "mofa integration methylation" },
      { id: "pathways", label: "Pathway Explorer", section: "Analysis", icon: Route, action: () => go("/pathways"), keywords: "wnt signaling" },
      /* ── navigation – omics ─────────────────────── */
      { id: "temporal", label: "Temporal Evolution", section: "Omics", icon: Clock, action: () => go("/temporal-evolution"), keywords: "ctdna clonal serial biopsy" },
      { id: "singlecell", label: "Single Cell", section: "Omics", icon: Microscope, action: () => go("/single-cell"), keywords: "umap scRNA cell type" },
      { id: "spatial", label: "Spatial Transcriptomics", section: "Omics", icon: Grid3X3, action: () => go("/spatial-transcriptomics"), keywords: "visium slide tissue" },
      /* ── navigation – clinical ──────────────────── */
      { id: "trials", label: "Clinical Trials", section: "Clinical", icon: Stethoscope, action: () => go("/clinical-trials"), keywords: "nct match eligibility" },
      { id: "aichat", label: "AI Chat", section: "Clinical", icon: MessageSquare, action: () => go("/ai-chat"), keywords: "copilot llm assistant" },
      { id: "rwe", label: "Real-World Evidence", section: "Clinical", icon: Heart, action: () => go("/real-world-evidence"), keywords: "registry survival synthetic" },
      { id: "peds", label: "Pediatric Oncology", section: "Clinical", icon: Baby, action: () => go("/pediatric-oncology"), keywords: "children pediatric" },
      /* ── navigation – platform ──────────────────── */
      { id: "ontology", label: "Ontology Browser", section: "Platform", icon: TreePine, action: () => go("/ontology-browser"), keywords: "oncotree icd snomed" },
      { id: "datasrc", label: "Data Sources", section: "Platform", icon: Database, action: () => go("/data-sources"), keywords: "civic oncoKB clinvar" },
      { id: "pipelines", label: "Pipelines", section: "Platform", icon: Activity, action: () => go("/pipeline-monitor"), keywords: "workflow jobs status" },
      { id: "fl", label: "Federated Learning", section: "Platform", icon: Server, action: () => go("/federated-learning"), keywords: "privacy institution training" },
      { id: "models", label: "Model Management", section: "Platform", icon: Brain, action: () => go("/model-management"), keywords: "distillation quantization deploy" },
      { id: "settings", label: "Settings", section: "Admin", icon: Settings, action: () => go("/settings"), keywords: "profile preferences" },
      { id: "audit", label: "Audit Log", section: "Admin", icon: ClipboardList, action: () => go("/audit-log"), keywords: "activity history" },
      { id: "admin", label: "Admin Panel", section: "Admin", icon: Shield, action: () => go("/admin"), keywords: "system users manage", role: ["admin"] },
      /* ── actions ─────────────────────────────────── */
      { id: "new-case", label: "New Case", section: "Actions", icon: FlaskConical, action: () => go("/cases?new=1"), keywords: "create patient" },
      { id: "search-evidence", label: "Search Evidence", section: "Actions", icon: FileSearch, action: () => go("/evidence"), keywords: "find query" },
      { id: "search-lit", label: "Search Literature", section: "Actions", icon: BookOpen, action: () => go("/literature"), keywords: "pubmed paper" },
    ],
    // eslint-disable-next-line react-hooks/exhaustive-deps
    []
  );

  /* ── filter by query + role ─────────────────────────── */
  const filtered = useMemo(() => {
    return items.filter((item) => {
      if (item.role && user && !item.role.includes(user.role)) return false;
      if (!query) return true;
      const q = query.toLowerCase();
      return (
        item.label.toLowerCase().includes(q) ||
        item.section.toLowerCase().includes(q) ||
        (item.keywords?.toLowerCase().includes(q) ?? false)
      );
    });
  }, [items, query, user]);

  /* ── keyboard handling ──────────────────────────────── */
  useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key === "k") {
        e.preventDefault();
        setCommandPaletteOpen(!commandPaletteOpen);
      }
      if (e.key === "Escape") setCommandPaletteOpen(false);
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [commandPaletteOpen, setCommandPaletteOpen]);

  useEffect(() => {
    if (commandPaletteOpen) {
      setQuery("");
      setSelectedIdx(0);
      setTimeout(() => inputRef.current?.focus(), 50);
    }
  }, [commandPaletteOpen]);

  useEffect(() => {
    setSelectedIdx(0);
  }, [query]);

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      setSelectedIdx((i) => Math.min(i + 1, filtered.length - 1));
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setSelectedIdx((i) => Math.max(i - 1, 0));
    } else if (e.key === "Enter" && filtered[selectedIdx]) {
      filtered[selectedIdx].action();
    }
  };

  if (!commandPaletteOpen) return null;

  /* ── group by section ───────────────────────────────── */
  const sections: Record<string, PaletteItem[]> = {};
  filtered.forEach((item) => {
    (sections[item.section] ??= []).push(item);
  });
  let flatIdx = 0;

  return (
    <div
      className="fixed inset-0 z-[100] flex items-start justify-center pt-[20vh]"
      onClick={() => setCommandPaletteOpen(false)}
    >
      {/* backdrop */}
      <div className="absolute inset-0 bg-black/30" />

      {/* palette */}
      <div
        className="relative w-full max-w-lg rounded-xl border border-neutral-200 bg-white shadow-2xl overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        {/* search input */}
        <div className="flex items-center gap-3 px-4 py-3 border-b border-neutral-200">
          <Search className="h-5 w-5 text-neutral-400" />
          <input
            ref={inputRef}
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Type a command or search…"
            className="flex-1 bg-transparent text-sm text-neutral-900 placeholder:text-neutral-400 outline-none"
          />
          <kbd className="hidden sm:inline-flex items-center gap-0.5 rounded border border-neutral-200 bg-neutral-50 px-1.5 py-0.5 text-[10px] font-mono text-neutral-400">
            ESC
          </kbd>
        </div>

        {/* results */}
        <div ref={listRef} className="max-h-80 overflow-y-auto">
          {filtered.length === 0 && (
            <div className="py-8 text-center text-sm text-neutral-400">No results found</div>
          )}

          {Object.entries(sections).map(([section, sectionItems]) => (
            <div key={section}>
              <p className="px-4 pt-3 pb-1 text-[10px] font-semibold uppercase tracking-wider text-neutral-400">
                {section}
              </p>
              {sectionItems.map((item) => {
                const idx = flatIdx++;
                const Icon = item.icon;
                return (
                  <button
                    key={item.id}
                    onClick={item.action}
                    className={`flex w-full items-center gap-3 px-4 py-2.5 text-sm transition-colors ${
                      idx === selectedIdx
                        ? "bg-neutral-100 text-neutral-900"
                        : "text-neutral-600 hover:bg-neutral-50"
                    }`}
                  >
                    <Icon className="h-4 w-4 flex-shrink-0 text-neutral-400" />
                    <span className="flex-1 text-left">{item.label}</span>
                    <ArrowRight className="h-3.5 w-3.5 text-neutral-300" />
                  </button>
                );
              })}
            </div>
          ))}
        </div>

        {/* footer */}
        <div className="flex items-center justify-between px-4 py-2 border-t border-neutral-200 bg-neutral-50 text-[10px] text-neutral-400">
          <div className="flex items-center gap-3">
            <span className="flex items-center gap-1"><kbd className="rounded border border-neutral-200 px-1 py-0.5 font-mono">↑↓</kbd> Navigate</span>
            <span className="flex items-center gap-1"><kbd className="rounded border border-neutral-200 px-1 py-0.5 font-mono">↵</kbd> Open</span>
            <span className="flex items-center gap-1"><kbd className="rounded border border-neutral-200 px-1 py-0.5 font-mono">esc</kbd> Close</span>
          </div>
          <span className="flex items-center gap-1"><Command className="h-3 w-3" /> K</span>
        </div>
      </div>
    </div>
  );
}
