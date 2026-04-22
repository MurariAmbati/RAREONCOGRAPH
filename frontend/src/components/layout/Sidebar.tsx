import React from "react";
import { NavLink, useLocation } from "react-router-dom";
import {
  ChevronLeft,
  ChevronRight,
  Dna,
  LogOut,
} from "lucide-react";
import { useAppStore } from "@/store/appStore";
import { NAV_SECTIONS } from "@/config/navigation";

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
        {NAV_SECTIONS.map((section) => (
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
