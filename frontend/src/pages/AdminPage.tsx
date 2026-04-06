import React, { useState } from "react";
import {
  Shield,
  Users,
  Server,
  Database,
  Activity,
  RefreshCw,
  CheckCircle,
  AlertCircle,
  Settings,
  Trash2,
  Plus,
  Key,
  Globe,
  HardDrive,
  Cpu,
  Clock,
} from "lucide-react";
import { useAppStore } from "@/store/appStore";

/* ── demo data ───────────────────────────────────────────── */

const DEMO_USERS = [
  { id: "u1", name: "Dr. Sarah Chen", email: "s.chen@mskcc.org", role: "physician", institution: "MSKCC", lastActive: "2024-04-05T14:32:00Z", status: "active" as const },
  { id: "u2", name: "Dr. James Rivera", email: "j.rivera@mdanderson.org", role: "researcher", institution: "MD Anderson", lastActive: "2024-04-05T13:15:00Z", status: "active" as const },
  { id: "u3", name: "Dr. Anna Kowalski", email: "a.kowalski@dfci.org", role: "admin", institution: "Dana-Farber", lastActive: "2024-04-05T11:45:00Z", status: "active" as const },
  { id: "u4", name: "Dr. Michael Torres", email: "m.torres@mayo.edu", role: "lab_director", institution: "Mayo Clinic", lastActive: "2024-04-02T09:00:00Z", status: "active" as const },
  { id: "u5", name: "Dr. Emily Zhang", email: "e.zhang@stanford.edu", role: "researcher", institution: "Stanford", lastActive: "2024-03-28T16:00:00Z", status: "inactive" as const },
];

const SYSTEM_HEALTH = {
  api: { status: "healthy" as const, latency: 42, uptime: "99.97%" },
  database: { status: "healthy" as const, connections: 12, size: "2.4 GB" },
  neo4j: { status: "healthy" as const, nodes: 847293, edges: 3291847 },
  redis: { status: "healthy" as const, memory: "128 MB", hitRate: "94.2%" },
  worker: { status: "warning" as const, queue: 3, processed: 1247 },
  ml: { status: "healthy" as const, models: 4, gpu: "NVIDIA A100" },
};

const DATA_SOURCES = [
  { name: "TCGA/GDC", status: "connected", lastSync: "2024-04-04T02:00:00Z", records: "42,847" },
  { name: "CIViC", status: "connected", lastSync: "2024-04-05T06:00:00Z", records: "12,431" },
  { name: "ClinVar", status: "connected", lastSync: "2024-04-05T06:00:00Z", records: "2,341,876" },
  { name: "PubMed", status: "connected", lastSync: "2024-04-05T08:00:00Z", records: "892,341" },
  { name: "ClinicalTrials.gov", status: "connected", lastSync: "2024-04-05T04:00:00Z", records: "4,892" },
  { name: "Orphanet", status: "connected", lastSync: "2024-04-01T00:00:00Z", records: "6,847" },
  { name: "DepMap/CCLE", status: "syncing", lastSync: "2024-04-05T14:00:00Z", records: "1,847" },
  { name: "OpenPBTA", status: "connected", lastSync: "2024-03-30T00:00:00Z", records: "3,241" },
];

const tabs = [
  { id: "overview", label: "Overview", icon: Activity },
  { id: "users", label: "Users", icon: Users },
  { id: "system", label: "System", icon: Server },
  { id: "data", label: "Data Sources", icon: Database },
  { id: "config", label: "Configuration", icon: Settings },
] as const;

type TabId = (typeof tabs)[number]["id"];

/* ── component ───────────────────────────────────────────── */

export default function AdminPage() {
  const { user } = useAppStore();
  const [activeTab, setActiveTab] = useState<TabId>("overview");

  const statusDot = (s: string) =>
    s === "healthy" || s === "connected" || s === "active"
      ? "bg-neutral-900"
      : s === "warning" || s === "syncing"
      ? "bg-neutral-400"
      : "bg-neutral-200";

  return (
    <div className="max-w-6xl mx-auto space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-neutral-900">Admin Panel</h1>
        <p className="text-sm text-neutral-500 mt-1">System administration, user management, and infrastructure monitoring</p>
      </div>

      {/* tabs */}
      <div className="flex gap-1 border-b border-neutral-200">
        {tabs.map(({ id, label, icon: Icon }) => (
          <button
            key={id}
            onClick={() => setActiveTab(id)}
            className={`flex items-center gap-2 px-4 py-2.5 text-sm font-medium border-b-2 transition-colors ${
              activeTab === id ? "border-neutral-900 text-neutral-900" : "border-transparent text-neutral-500 hover:text-neutral-700"
            }`}
          >
            <Icon className="h-4 w-4" />
            {label}
          </button>
        ))}
      </div>

      <div className="bg-white border border-neutral-200 rounded-lg p-6">
        {/* ── OVERVIEW ─────────────────────────────────── */}
        {activeTab === "overview" && (
          <div className="space-y-6">
            <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
              {[
                { label: "Active Users", value: DEMO_USERS.filter((u) => u.status === "active").length.toString(), icon: Users },
                { label: "Knowledge Graph Nodes", value: "847K", icon: Globe },
                { label: "Knowledge Graph Edges", value: "3.3M", icon: Activity },
                { label: "Disease Packs", value: "47", icon: Database },
                { label: "ML Models Deployed", value: "4", icon: Cpu },
                { label: "Cases Analyzed", value: "1,247", icon: Shield },
                { label: "API Uptime", value: "99.97%", icon: Server },
                { label: "Avg Latency", value: "42ms", icon: Clock },
              ].map((s) => (
                <div key={s.label} className="p-4 rounded-lg border border-neutral-200">
                  <div className="flex items-center gap-2 mb-2">
                    <s.icon className="h-4 w-4 text-neutral-400" />
                    <span className="text-xs text-neutral-500">{s.label}</span>
                  </div>
                  <p className="text-2xl font-bold text-neutral-900">{s.value}</p>
                </div>
              ))}
            </div>

            <div>
              <h3 className="text-sm font-semibold text-neutral-900 mb-3">Service Health</h3>
              <div className="grid grid-cols-2 md:grid-cols-3 gap-3">
                {Object.entries(SYSTEM_HEALTH).map(([name, info]) => (
                  <div key={name} className="flex items-center justify-between p-3 rounded-lg border border-neutral-200">
                    <div className="flex items-center gap-2">
                      <span className={`h-2 w-2 rounded-full ${statusDot(info.status)}`} />
                      <span className="text-sm font-medium text-neutral-900 capitalize">{name}</span>
                    </div>
                    <span className="text-xs text-neutral-500 capitalize">{info.status}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* ── USERS ────────────────────────────────────── */}
        {activeTab === "users" && (
          <div className="space-y-4">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-neutral-900">{DEMO_USERS.length} Registered Users</h3>
              <button className="flex items-center gap-2 rounded-lg bg-neutral-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-neutral-800 transition-colors">
                <Plus className="h-3.5 w-3.5" /> Invite User
              </button>
            </div>
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-neutral-200 text-left text-xs text-neutral-500">
                  <th className="pb-2 font-medium">Name</th>
                  <th className="pb-2 font-medium">Email</th>
                  <th className="pb-2 font-medium">Role</th>
                  <th className="pb-2 font-medium">Institution</th>
                  <th className="pb-2 font-medium">Status</th>
                  <th className="pb-2 font-medium">Last Active</th>
                  <th className="pb-2 font-medium"></th>
                </tr>
              </thead>
              <tbody>
                {DEMO_USERS.map((u) => (
                  <tr key={u.id} className="border-b border-neutral-100">
                    <td className="py-3 font-medium text-neutral-900">{u.name}</td>
                    <td className="py-3 text-neutral-600">{u.email}</td>
                    <td className="py-3"><span className="px-2 py-0.5 rounded-full bg-neutral-100 text-xs text-neutral-700 capitalize">{u.role.replace("_", " ")}</span></td>
                    <td className="py-3 text-neutral-600">{u.institution}</td>
                    <td className="py-3"><span className={`flex items-center gap-1 text-xs ${u.status === "active" ? "text-neutral-900" : "text-neutral-400"}`}><span className={`h-1.5 w-1.5 rounded-full ${statusDot(u.status)}`} />{u.status}</span></td>
                    <td className="py-3 text-xs text-neutral-500">{new Date(u.lastActive).toLocaleDateString()}</td>
                    <td className="py-3"><button className="text-xs text-neutral-400 hover:text-neutral-900">Edit</button></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {/* ── SYSTEM ───────────────────────────────────── */}
        {activeTab === "system" && (
          <div className="space-y-6">
            {Object.entries(SYSTEM_HEALTH).map(([name, info]) => (
              <div key={name} className="p-4 rounded-lg border border-neutral-200">
                <div className="flex items-center justify-between mb-3">
                  <div className="flex items-center gap-2">
                    <span className={`h-2.5 w-2.5 rounded-full ${statusDot(info.status)}`} />
                    <span className="text-sm font-semibold text-neutral-900 capitalize">{name}</span>
                  </div>
                  <button className="text-xs text-neutral-500 hover:text-neutral-900 flex items-center gap-1">
                    <RefreshCw className="h-3 w-3" /> Restart
                  </button>
                </div>
                <div className="grid grid-cols-3 gap-3">
                  {Object.entries(info).filter(([k]) => k !== "status").map(([k, v]) => (
                    <div key={k} className="text-center p-2 rounded bg-neutral-50">
                      <p className="text-sm font-bold text-neutral-900">{String(v)}</p>
                      <p className="text-[10px] text-neutral-500 capitalize">{k.replace(/([A-Z])/g, " $1")}</p>
                    </div>
                  ))}
                </div>
              </div>
            ))}
          </div>
        )}

        {/* ── DATA SOURCES ─────────────────────────────── */}
        {activeTab === "data" && (
          <div className="space-y-4">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-neutral-900">{DATA_SOURCES.length} Connected Sources</h3>
              <button className="flex items-center gap-2 rounded-lg border border-neutral-200 px-3 py-1.5 text-xs text-neutral-700 hover:bg-neutral-50 transition-colors">
                <RefreshCw className="h-3.5 w-3.5" /> Sync All
              </button>
            </div>
            {DATA_SOURCES.map((ds) => (
              <div key={ds.name} className="flex items-center justify-between p-4 rounded-lg border border-neutral-200">
                <div className="flex items-center gap-3">
                  <span className={`h-2 w-2 rounded-full ${statusDot(ds.status)}`} />
                  <div>
                    <p className="text-sm font-medium text-neutral-900">{ds.name}</p>
                    <p className="text-xs text-neutral-500">{ds.records} records &middot; Last sync: {new Date(ds.lastSync).toLocaleString()}</p>
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  <span className={`text-xs px-2 py-0.5 rounded-full capitalize ${ds.status === "connected" ? "bg-neutral-100 text-neutral-700" : "bg-neutral-900 text-white"}`}>{ds.status}</span>
                  <button className="text-xs text-neutral-500 hover:text-neutral-900">Sync</button>
                </div>
              </div>
            ))}
          </div>
        )}

        {/* ── CONFIGURATION ────────────────────────────── */}
        {activeTab === "config" && (
          <div className="space-y-6">
            {[
              { section: "Analysis Settings", items: [
                { label: "Default Evidence Tier Threshold", value: "Tier II", type: "select" },
                { label: "Max Analog Candidates", value: "20", type: "number" },
                { label: "Transfer Confidence Threshold", value: "0.60", type: "number" },
                { label: "Auto-run Transfer Analysis", value: "true", type: "toggle" },
              ]},
              { section: "Knowledge Graph", items: [
                { label: "Graph Database", value: "Neo4j 5.x", type: "text" },
                { label: "Auto-merge Duplicate Nodes", value: "true", type: "toggle" },
                { label: "Index Rebuild Schedule", value: "Weekly (Sunday 02:00)", type: "select" },
              ]},
              { section: "Security & Compliance", items: [
                { label: "Session Timeout (minutes)", value: "480", type: "number" },
                { label: "Require 2FA", value: "false", type: "toggle" },
                { label: "Audit Log Retention (years)", value: "7", type: "number" },
                { label: "PHI Encryption", value: "AES-256-GCM", type: "text" },
              ]},
            ].map(({ section, items }) => (
              <div key={section}>
                <h3 className="text-sm font-semibold text-neutral-900 mb-3">{section}</h3>
                <div className="space-y-2">
                  {items.map((item) => (
                    <div key={item.label} className="flex items-center justify-between p-3 rounded-lg border border-neutral-200">
                      <span className="text-sm text-neutral-700">{item.label}</span>
                      <span className="text-sm font-medium text-neutral-900 bg-neutral-50 px-2 py-0.5 rounded">{item.value}</span>
                    </div>
                  ))}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
