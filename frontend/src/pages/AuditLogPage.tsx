import React, { useState } from "react";
import {
  ClipboardList,
  Search,
  Filter,
  Download,
  Clock,
  User,
  FileText,
  Database,
  Shield,
  Eye,
  Edit3,
  Trash2,
  LogIn,
  LogOut,
  ChevronLeft,
  ChevronRight,
} from "lucide-react";
import { useAppStore } from "@/store/appStore";

/* ── types ───────────────────────────────────────────────── */

interface AuditEntry {
  id: string;
  timestamp: string;
  userId: string;
  userName: string;
  userRole: string;
  action: "view" | "create" | "update" | "delete" | "export" | "login" | "logout" | "import" | "analyze" | "approve";
  resource: string;
  resourceId?: string;
  details?: string;
  ipAddress: string;
  userAgent?: string;
}

/* ── demo data ───────────────────────────────────────────── */

const DEMO_AUDIT: AuditEntry[] = [
  { id: "a1", timestamp: "2024-04-05T14:32:00Z", userId: "u1", userName: "Dr. Sarah Chen", userRole: "physician", action: "view", resource: "Clinical Report", resourceId: "ROG-2024-0847", details: "Viewed clinical report for ACC case", ipAddress: "10.0.1.42" },
  { id: "a2", timestamp: "2024-04-05T14:28:00Z", userId: "u1", userName: "Dr. Sarah Chen", userRole: "physician", action: "analyze", resource: "Transfer Analysis", resourceId: "ROG-2024-0847", details: "Ran transfer learning analysis", ipAddress: "10.0.1.42" },
  { id: "a3", timestamp: "2024-04-05T13:15:00Z", userId: "u2", userName: "Dr. James Rivera", userRole: "researcher", action: "create", resource: "Tumor Board Note", resourceId: "n5", details: "Added CTNNB1 backup option note", ipAddress: "10.0.2.18" },
  { id: "a4", timestamp: "2024-04-05T11:45:00Z", userId: "u3", userName: "Dr. Anna Kowalski", userRole: "admin", action: "update", resource: "Disease Pack", resourceId: "dp-acc", details: "Updated ACC disease pack with new therapeutic data", ipAddress: "10.0.3.5" },
  { id: "a5", timestamp: "2024-04-05T10:30:00Z", userId: "u1", userName: "Dr. Sarah Chen", userRole: "physician", action: "export", resource: "Case Export", resourceId: "ROG-2024-0847", details: "Exported case report as PDF", ipAddress: "10.0.1.42" },
  { id: "a6", timestamp: "2024-04-05T09:00:00Z", userId: "u1", userName: "Dr. Sarah Chen", userRole: "physician", action: "login", resource: "Session", details: "Authenticated via SSO", ipAddress: "10.0.1.42" },
  { id: "a7", timestamp: "2024-04-04T17:30:00Z", userId: "u2", userName: "Dr. James Rivera", userRole: "researcher", action: "import", resource: "Batch Import", details: "Imported 3 VCF files (47 samples, 312 mutations)", ipAddress: "10.0.2.18" },
  { id: "a8", timestamp: "2024-04-04T16:00:00Z", userId: "u3", userName: "Dr. Anna Kowalski", userRole: "admin", action: "approve", resource: "Disease Pack", resourceId: "dp-chol", details: "Approved CHOL disease pack update for production", ipAddress: "10.0.3.5" },
  { id: "a9", timestamp: "2024-04-04T14:20:00Z", userId: "u1", userName: "Dr. Sarah Chen", userRole: "physician", action: "create", resource: "Case", resourceId: "ROG-2024-0848", details: "Created new case for Cholangiocarcinoma patient", ipAddress: "10.0.1.42" },
  { id: "a10", timestamp: "2024-04-04T12:00:00Z", userId: "u2", userName: "Dr. James Rivera", userRole: "researcher", action: "view", resource: "Evidence Explorer", details: "Searched evidence for BRAF V600E in cholangiocarcinoma", ipAddress: "10.0.2.18" },
  { id: "a11", timestamp: "2024-04-04T10:15:00Z", userId: "u3", userName: "Dr. Anna Kowalski", userRole: "admin", action: "delete", resource: "API Key", resourceId: "key-old-1", details: "Revoked expired API key", ipAddress: "10.0.3.5" },
  { id: "a12", timestamp: "2024-04-04T09:00:00Z", userId: "u3", userName: "Dr. Anna Kowalski", userRole: "admin", action: "login", resource: "Session", details: "Authenticated via SSO", ipAddress: "10.0.3.5" },
  { id: "a13", timestamp: "2024-04-03T16:45:00Z", userId: "u1", userName: "Dr. Sarah Chen", userRole: "physician", action: "update", resource: "Case", resourceId: "ROG-2024-0847", details: "Updated molecular profile with new CNV data", ipAddress: "10.0.1.42" },
  { id: "a14", timestamp: "2024-04-03T15:00:00Z", userId: "u2", userName: "Dr. James Rivera", userRole: "researcher", action: "view", resource: "Graph Explorer", details: "Explored TP53 neighborhood graph (depth 3)", ipAddress: "10.0.2.18" },
  { id: "a15", timestamp: "2024-04-03T11:30:00Z", userId: "u1", userName: "Dr. Sarah Chen", userRole: "physician", action: "logout", resource: "Session", details: "Session ended", ipAddress: "10.0.1.42" },
];

const ACTION_LABELS: Record<AuditEntry["action"], { icon: React.ElementType; bg: string }> = {
  view: { icon: Eye, bg: "bg-neutral-200 text-neutral-700" },
  create: { icon: Edit3, bg: "bg-neutral-700 text-white" },
  update: { icon: Edit3, bg: "bg-neutral-500 text-white" },
  delete: { icon: Trash2, bg: "bg-neutral-900 text-white" },
  export: { icon: Download, bg: "bg-neutral-400 text-white" },
  login: { icon: LogIn, bg: "bg-neutral-300 text-neutral-800" },
  logout: { icon: LogOut, bg: "bg-neutral-200 text-neutral-600" },
  import: { icon: Database, bg: "bg-neutral-600 text-white" },
  analyze: { icon: FileText, bg: "bg-neutral-800 text-white" },
  approve: { icon: Shield, bg: "bg-neutral-900 text-white" },
};

/* ── component ───────────────────────────────────────────── */

export default function AuditLogPage() {
  const { user } = useAppStore();
  const [search, setSearch] = useState("");
  const [actionFilter, setActionFilter] = useState<string>("all");
  const [userFilter, setUserFilter] = useState<string>("all");
  const [page, setPage] = useState(1);
  const perPage = 10;

  const uniqueUsers = [...new Set(DEMO_AUDIT.map((a) => a.userName))];

  const filtered = DEMO_AUDIT.filter((a) => {
    if (actionFilter !== "all" && a.action !== actionFilter) return false;
    if (userFilter !== "all" && a.userName !== userFilter) return false;
    if (search) {
      const q = search.toLowerCase();
      return (
        a.userName.toLowerCase().includes(q) ||
        a.resource.toLowerCase().includes(q) ||
        (a.details?.toLowerCase().includes(q) ?? false) ||
        (a.resourceId?.toLowerCase().includes(q) ?? false)
      );
    }
    return true;
  });

  const totalPages = Math.ceil(filtered.length / perPage);
  const paginated = filtered.slice((page - 1) * perPage, page * perPage);

  return (
    <div className="max-w-6xl mx-auto space-y-6">
      {/* ── header ─────────────────────────────────────── */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-neutral-900">Audit Log</h1>
          <p className="text-sm text-neutral-500 mt-1">
            {filtered.length} events &middot; Complete activity trail for compliance and security
          </p>
        </div>
        <button className="flex items-center gap-2 rounded-lg border border-neutral-200 px-3 py-2 text-sm text-neutral-700 hover:bg-neutral-50 transition-colors">
          <Download className="h-4 w-4" />
          Export CSV
        </button>
      </div>

      {/* ── filters ────────────────────────────────────── */}
      <div className="flex items-center gap-3 flex-wrap">
        <div className="relative flex-1 max-w-sm">
          <Search className="absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-neutral-400" />
          <input
            type="text"
            value={search}
            onChange={(e) => { setSearch(e.target.value); setPage(1); }}
            placeholder="Search events…"
            className="w-full rounded-lg border border-neutral-200 bg-white pl-9 pr-3 py-2 text-sm text-neutral-900 placeholder:text-neutral-400 focus:border-neutral-900 focus:ring-1 focus:ring-neutral-900 outline-none"
          />
        </div>
        <select
          value={actionFilter}
          onChange={(e) => { setActionFilter(e.target.value); setPage(1); }}
          className="rounded-lg border border-neutral-200 px-3 py-2 text-sm text-neutral-700 bg-white focus:border-neutral-900 outline-none"
        >
          <option value="all">All Actions</option>
          {Object.keys(ACTION_LABELS).map((a) => (
            <option key={a} value={a} className="capitalize">{a}</option>
          ))}
        </select>
        <select
          value={userFilter}
          onChange={(e) => { setUserFilter(e.target.value); setPage(1); }}
          className="rounded-lg border border-neutral-200 px-3 py-2 text-sm text-neutral-700 bg-white focus:border-neutral-900 outline-none"
        >
          <option value="all">All Users</option>
          {uniqueUsers.map((u) => (
            <option key={u} value={u}>{u}</option>
          ))}
        </select>
      </div>

      {/* ── table ──────────────────────────────────────── */}
      <div className="border border-neutral-200 rounded-lg overflow-hidden">
        <table className="w-full text-sm">
          <thead>
            <tr className="bg-neutral-50 border-b border-neutral-200">
              <th className="text-left px-4 py-3 font-medium text-neutral-500 text-xs">Timestamp</th>
              <th className="text-left px-4 py-3 font-medium text-neutral-500 text-xs">User</th>
              <th className="text-left px-4 py-3 font-medium text-neutral-500 text-xs">Action</th>
              <th className="text-left px-4 py-3 font-medium text-neutral-500 text-xs">Resource</th>
              <th className="text-left px-4 py-3 font-medium text-neutral-500 text-xs">Details</th>
              <th className="text-left px-4 py-3 font-medium text-neutral-500 text-xs">IP</th>
            </tr>
          </thead>
          <tbody>
            {paginated.map((entry) => {
              const config = ACTION_LABELS[entry.action];
              const Icon = config.icon;
              return (
                <tr key={entry.id} className="border-b border-neutral-100 hover:bg-neutral-50 transition-colors">
                  <td className="px-4 py-3 text-xs text-neutral-500 whitespace-nowrap">
                    <div className="flex items-center gap-1.5">
                      <Clock className="h-3 w-3" />
                      {new Date(entry.timestamp).toLocaleString()}
                    </div>
                  </td>
                  <td className="px-4 py-3">
                    <div>
                      <p className="text-xs font-medium text-neutral-900">{entry.userName}</p>
                      <p className="text-[10px] text-neutral-400 capitalize">{entry.userRole}</p>
                    </div>
                  </td>
                  <td className="px-4 py-3">
                    <span className={`inline-flex items-center gap-1 px-2 py-0.5 rounded text-[10px] font-bold uppercase ${config.bg}`}>
                      <Icon className="h-3 w-3" />
                      {entry.action}
                    </span>
                  </td>
                  <td className="px-4 py-3">
                    <div>
                      <p className="text-xs text-neutral-900">{entry.resource}</p>
                      {entry.resourceId && <p className="text-[10px] font-mono text-neutral-400">{entry.resourceId}</p>}
                    </div>
                  </td>
                  <td className="px-4 py-3 text-xs text-neutral-600 max-w-xs truncate">
                    {entry.details}
                  </td>
                  <td className="px-4 py-3 text-[10px] font-mono text-neutral-400">
                    {entry.ipAddress}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {/* ── pagination ─────────────────────────────────── */}
      <div className="flex items-center justify-between">
        <p className="text-xs text-neutral-500">
          Showing {(page - 1) * perPage + 1}–{Math.min(page * perPage, filtered.length)} of {filtered.length}
        </p>
        <div className="flex items-center gap-1">
          <button
            onClick={() => setPage(Math.max(1, page - 1))}
            disabled={page === 1}
            className="p-1.5 rounded-lg hover:bg-neutral-100 disabled:opacity-30 transition-colors"
          >
            <ChevronLeft className="h-4 w-4 text-neutral-500" />
          </button>
          {Array.from({ length: totalPages }, (_, i) => i + 1).map((p) => (
            <button
              key={p}
              onClick={() => setPage(p)}
              className={`h-7 w-7 rounded-lg text-xs font-medium transition-colors ${
                p === page ? "bg-neutral-900 text-white" : "text-neutral-500 hover:bg-neutral-100"
              }`}
            >
              {p}
            </button>
          ))}
          <button
            onClick={() => setPage(Math.min(totalPages, page + 1))}
            disabled={page === totalPages}
            className="p-1.5 rounded-lg hover:bg-neutral-100 disabled:opacity-30 transition-colors"
          >
            <ChevronRight className="h-4 w-4 text-neutral-500" />
          </button>
        </div>
      </div>

      {/* ── compliance badge ───────────────────────────── */}
      <div className="flex items-center gap-2 p-3 rounded-lg border border-neutral-200 bg-neutral-50 text-xs text-neutral-500">
        <Shield className="h-4 w-4 text-neutral-400" />
        <span>HIPAA Audit Trail &middot; 21 CFR Part 11 Compliant &middot; Immutable Log &middot; 7-Year Retention</span>
      </div>
    </div>
  );
}
