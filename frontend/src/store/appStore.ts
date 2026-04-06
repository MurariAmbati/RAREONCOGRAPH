import { create } from "zustand";
import { persist, devtools } from "zustand/middleware";
import type { CaseListItem, Notification } from "@/api/types";

/* ── types ───────────────────────────────────────────────── */

export type Theme = "dark" | "light" | "system";

export interface AuthUser {
  id: string;
  name: string;
  email: string;
  role: "physician" | "researcher" | "admin" | "lab_director";
  institution: string;
  npi?: string;
}

export interface FilterState {
  cancerType: string | null;
  evidenceTier: string | null;
  dateRange: [string | null, string | null];
  searchQuery: string;
}

export interface AppState {
  /* ── auth ───────────────────────────────────────────── */
  isAuthenticated: boolean;
  user: AuthUser | null;
  login: (user: AuthUser) => void;
  logout: () => void;

  /* ── selected case ──────────────────────────────────── */
  selectedCase: CaseListItem | null;
  setSelectedCase: (c: CaseListItem | null) => void;

  /* ── theme ──────────────────────────────────────────── */
  theme: Theme;
  setTheme: (t: Theme) => void;
  resolvedTheme: () => "dark" | "light";

  /* ── sidebar ────────────────────────────────────────── */
  sidebarOpen: boolean;
  toggleSidebar: () => void;
  setSidebarOpen: (v: boolean) => void;

  /* ── active panels (for split views) ────────────────── */
  activePanels: string[];
  togglePanel: (id: string) => void;
  setPanels: (ids: string[]) => void;

  /* ── global filters ─────────────────────────────────── */
  filters: FilterState;
  setFilter: <K extends keyof FilterState>(key: K, value: FilterState[K]) => void;
  resetFilters: () => void;

  /* ── notifications ──────────────────────────────────── */
  notifications: Notification[];
  addNotification: (n: Omit<Notification, "id" | "timestamp" | "read">) => void;
  markRead: (id: string) => void;
  markAllRead: () => void;
  removeNotification: (id: string) => void;
  clearNotifications: () => void;
  unreadCount: () => number;

  /* ── misc UI ────────────────────────────────────────── */
  commandPaletteOpen: boolean;
  setCommandPaletteOpen: (v: boolean) => void;
}

/* ── defaults ────────────────────────────────────────────── */

const defaultFilters: FilterState = {
  cancerType: null,
  evidenceTier: null,
  dateRange: [null, null],
  searchQuery: "",
};

/* ── store ───────────────────────────────────────────────── */

export const useAppStore = create<AppState>()(
  devtools(
    persist(
      (set, get) => ({
        /* ── auth ───────────────────────────────────────── */
        isAuthenticated: false,
        user: null,
        login: (user) => set({ isAuthenticated: true, user }),
        logout: () => set({ isAuthenticated: false, user: null }),

        /* ── selected case ──────────────────────────────── */
        selectedCase: null,
        setSelectedCase: (c) => set({ selectedCase: c }),

        /* ── theme ──────────────────────────────────────── */
        theme: "dark",
        setTheme: (t) => {
          set({ theme: t });
          const resolved =
            t === "system"
              ? window.matchMedia("(prefers-color-scheme: dark)").matches
                ? "dark"
                : "light"
              : t;
          document.documentElement.classList.toggle("dark", resolved === "dark");
          document.documentElement.classList.toggle("light", resolved === "light");
        },
        resolvedTheme: () => {
          const t = get().theme;
          if (t === "system") {
            return window.matchMedia("(prefers-color-scheme: dark)").matches
              ? "dark"
              : "light";
          }
          return t;
        },

        /* ── sidebar ────────────────────────────────────── */
        sidebarOpen: true,
        toggleSidebar: () => set((s) => ({ sidebarOpen: !s.sidebarOpen })),
        setSidebarOpen: (v) => set({ sidebarOpen: v }),

        /* ── panels ─────────────────────────────────────── */
        activePanels: ["transfer", "evidence"],
        togglePanel: (id) =>
          set((s) => ({
            activePanels: s.activePanels.includes(id)
              ? s.activePanels.filter((p) => p !== id)
              : [...s.activePanels, id],
          })),
        setPanels: (ids) => set({ activePanels: ids }),

        /* ── filters ────────────────────────────────────── */
        filters: defaultFilters,
        setFilter: (key, value) =>
          set((s) => ({ filters: { ...s.filters, [key]: value } })),
        resetFilters: () => set({ filters: defaultFilters }),

        /* ── notifications ──────────────────────────────── */
        notifications: [],
        addNotification: (n) =>
          set((s) => ({
            notifications: [
              {
                ...n,
                id: crypto.randomUUID(),
                timestamp: new Date().toISOString(),
                read: false,
              },
              ...s.notifications,
            ].slice(0, 100), // cap at 100
          })),
        markRead: (id) =>
          set((s) => ({
            notifications: s.notifications.map((n) =>
              n.id === id ? { ...n, read: true } : n,
            ),
          })),
        markAllRead: () =>
          set((s) => ({
            notifications: s.notifications.map((n) => ({ ...n, read: true })),
          })),
        removeNotification: (id) =>
          set((s) => ({
            notifications: s.notifications.filter((n) => n.id !== id),
          })),
        clearNotifications: () => set({ notifications: [] }),
        unreadCount: () => get().notifications.filter((n) => !n.read).length,

        /* ── misc UI ────────────────────────────────────── */
        commandPaletteOpen: false,
        setCommandPaletteOpen: (v) => set({ commandPaletteOpen: v }),
      }),
      {
        name: "rog-app-store",
        partialize: (state) => ({
          isAuthenticated: state.isAuthenticated,
          user: state.user,
          theme: state.theme,
          sidebarOpen: state.sidebarOpen,
          activePanels: state.activePanels,
          filters: state.filters,
        }),
      },
    ),
    { name: "AppStore" },
  ),
);
