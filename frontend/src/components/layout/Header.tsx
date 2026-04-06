import React from "react";
import { useLocation, Link } from "react-router-dom";
import { Bell, ChevronRight, User, LogOut, Settings } from "lucide-react";
import { Menu, MenuButton, MenuItems, MenuItem } from "@headlessui/react";
import SearchBar from "@/components/common/SearchBar";
import { useAppStore } from "@/store/appStore";

/* ── breadcrumb helper ───────────────────────────────────── */

const labelMap: Record<string, string> = {
  "": "Dashboard",
  cases: "Case Analysis",
  constellation: "Constellation",
  graph: "Graph Explorer",
  evidence: "Evidence",
  "disease-packs": "Disease Packs",
  literature: "Literature",
  benchmarks: "Benchmarks",
  "digital-twin": "Digital Twin",
  "drug-synergy": "Drug Synergy",
  "variant-effect": "Variant Effect",
  "causal-inference": "Causal Inference",
  "transfer-analysis": "Transfer Analysis",
  "immune-profile": "Immune Profile",
  "multi-omics": "Multi-Omics",
  pathways: "Pathway Explorer",
  "temporal-evolution": "Temporal Evolution",
  "single-cell": "Single Cell",
  "spatial-transcriptomics": "Spatial Transcriptomics",
  "clinical-trials": "Clinical Trials",
  "ai-chat": "AI Chat",
  "real-world-evidence": "Real-World Evidence",
  "pediatric-oncology": "Pediatric Oncology",
  "ontology-browser": "Ontology Browser",
  "data-sources": "Data Sources",
  "pipeline-monitor": "Pipelines",
  "federated-learning": "Federated Learning",
  "model-management": "Model Management",
  settings: "Settings",
  "audit-log": "Audit Log",
  admin: "Admin Panel",
};

function Breadcrumbs() {
  const { pathname } = useLocation();
  const segments = pathname.split("/").filter(Boolean);

  return (
    <nav className="flex items-center gap-1 text-sm text-neutral-400">
      <Link to="/" className="hover:text-neutral-900 transition-colors">
        Home
      </Link>
      {segments.map((seg, i) => {
        const path = "/" + segments.slice(0, i + 1).join("/");
        const label = labelMap[seg] ?? seg;
        const isLast = i === segments.length - 1;
        return (
          <React.Fragment key={path}>
            <ChevronRight className="h-3.5 w-3.5 text-neutral-300" />
            {isLast ? (
              <span className="text-neutral-900 font-medium">{label}</span>
            ) : (
              <Link to={path} className="hover:text-neutral-900 transition-colors">
                {label}
              </Link>
            )}
          </React.Fragment>
        );
      })}
    </nav>
  );
}

/* ── header ──────────────────────────────────────────────── */

export default function Header() {
  const { notifications, markAllRead, unreadCount, user, logout } = useAppStore();
  const count = unreadCount();

  const initials = user?.name
    ? user.name.split(" ").map((w) => w[0]).join("").slice(0, 2).toUpperCase()
    : "U";

  return (
    <header className="sticky top-0 z-20 flex h-16 items-center justify-between gap-4 border-b border-neutral-200 bg-white/80 backdrop-blur-md px-6">
      {/* left: breadcrumbs */}
      <Breadcrumbs />

      {/* center: search */}
      <SearchBar className="hidden md:block w-80" />

      {/* right: notifications + user */}
      <div className="flex items-center gap-2">
        {/* notification bell */}
        <Menu as="div" className="relative">
          <MenuButton className="relative p-2 rounded-lg hover:bg-neutral-100 transition-colors">
            <Bell className="h-5 w-5 text-neutral-500" />
            {count > 0 && (
              <span className="absolute -right-0.5 -top-0.5 flex h-4 w-4 items-center justify-center rounded-full bg-neutral-900 text-[10px] font-bold text-white">
                {count > 9 ? "9+" : count}
              </span>
            )}
          </MenuButton>
          <MenuItems className="absolute right-0 mt-2 w-80 rounded-lg border border-neutral-200 bg-white shadow-lg focus:outline-none">
            <div className="flex items-center justify-between px-4 py-3 border-b border-neutral-200">
              <span className="text-sm font-semibold text-neutral-900">Notifications</span>
              {count > 0 && (
                <button
                  onClick={markAllRead}
                  className="text-xs text-neutral-500 hover:underline"
                >
                  Mark all read
                </button>
              )}
            </div>
            <div className="max-h-72 overflow-y-auto">
              {notifications.length === 0 ? (
                <div className="py-6 text-center text-sm text-neutral-400">
                  No notifications
                </div>
              ) : (
                notifications.slice(0, 10).map((n) => (
                  <MenuItem key={n.id}>
                    <div
                      className={`px-4 py-3 cursor-pointer hover:bg-neutral-50 transition-colors ${
                        !n.read ? "border-l-2 border-neutral-900" : ""
                      }`}
                    >
                      <p className="text-sm text-neutral-900 font-medium">{n.title}</p>
                      {n.message && (
                        <p className="text-xs text-neutral-500 mt-0.5 line-clamp-2">
                          {n.message}
                        </p>
                      )}
                    </div>
                  </MenuItem>
                ))
              )}
            </div>
          </MenuItems>
        </Menu>

        {/* user menu */}
        <Menu as="div" className="relative">
          <MenuButton className="flex items-center gap-2 rounded-lg px-2 py-1.5 hover:bg-neutral-100 transition-colors">
            <div className="flex h-7 w-7 items-center justify-center rounded-full bg-neutral-900 text-xs font-bold text-white">
              {initials}
            </div>
            {user && (
              <div className="hidden lg:block text-left">
                <p className="text-xs font-medium text-neutral-900 leading-tight">{user.name}</p>
                <p className="text-[10px] text-neutral-500 leading-tight">{user.institution}</p>
              </div>
            )}
          </MenuButton>
          <MenuItems className="absolute right-0 mt-2 w-48 rounded-lg border border-neutral-200 bg-white shadow-lg focus:outline-none">
            <MenuItem>
              <Link
                to="/settings"
                className="flex items-center gap-2 px-4 py-2.5 text-sm text-neutral-600 hover:bg-neutral-50 hover:text-neutral-900"
              >
                <Settings className="h-4 w-4" />
                Settings
              </Link>
            </MenuItem>
            <MenuItem>
              <button className="flex w-full items-center gap-2 px-4 py-2.5 text-sm text-neutral-600 hover:bg-neutral-50 hover:text-neutral-900">
                <User className="h-4 w-4" />
                Profile
              </button>
            </MenuItem>
            <div className="border-t border-neutral-200" />
            <MenuItem>
              <button
                onClick={logout}
                className="flex w-full items-center gap-2 px-4 py-2.5 text-sm text-neutral-600 hover:bg-neutral-50 hover:text-neutral-900"
              >
                <LogOut className="h-4 w-4" />
                Sign out
              </button>
            </MenuItem>
          </MenuItems>
        </Menu>
      </div>
    </header>
  );
}
