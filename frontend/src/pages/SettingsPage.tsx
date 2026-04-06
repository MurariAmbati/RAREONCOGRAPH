import React, { useState } from "react";
import {
  User,
  Bell,
  Shield,
  Key,
  Building2,
  Save,
  Eye,
  EyeOff,
  Copy,
  RefreshCw,
  CheckCircle,
} from "lucide-react";
import { useAppStore } from "@/store/appStore";

/* ── tabs ────────────────────────────────────────────────── */

const tabs = [
  { id: "profile", label: "Profile", icon: User },
  { id: "notifications", label: "Notifications", icon: Bell },
  { id: "security", label: "Security", icon: Shield },
  { id: "api", label: "API Keys", icon: Key },
] as const;

type TabId = (typeof tabs)[number]["id"];

/* ── component ───────────────────────────────────────────── */

export default function SettingsPage() {
  const { user } = useAppStore();
  const [activeTab, setActiveTab] = useState<TabId>("profile");
  const [saved, setSaved] = useState(false);

  /* ── profile form state ─────────────────────────────── */
  const [name, setName] = useState(user?.name ?? "");
  const [email, setEmail] = useState(user?.email ?? "");
  const [institution, setInstitution] = useState(user?.institution ?? "");
  const [npi, setNpi] = useState(user?.npi ?? "");
  const [specialty, setSpecialty] = useState("Rare Oncology");

  /* ── notification prefs ─────────────────────────────── */
  const [notifPrefs, setNotifPrefs] = useState({
    emailCaseUpdates: true,
    emailTumorBoard: true,
    emailEvidenceAlerts: true,
    pushNewAnalogs: true,
    pushTrialMatches: true,
    pushReportReady: true,
    digestFrequency: "daily" as "realtime" | "daily" | "weekly",
  });

  /* ── api key state ──────────────────────────────────── */
  const [apiKey] = useState("rog_live_sk_" + "x".repeat(32));
  const [showKey, setShowKey] = useState(false);
  const [copied, setCopied] = useState(false);

  const handleSave = () => {
    setSaved(true);
    setTimeout(() => setSaved(false), 2000);
  };

  const handleCopyKey = () => {
    navigator.clipboard.writeText(apiKey);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  return (
    <div className="max-w-4xl mx-auto space-y-6">
      {/* ── header ─────────────────────────────────────── */}
      <div>
        <h1 className="text-2xl font-bold text-neutral-900">Settings</h1>
        <p className="text-sm text-neutral-500 mt-1">
          Manage your profile, notification preferences, and API access.
        </p>
      </div>

      {/* ── tab bar ────────────────────────────────────── */}
      <div className="flex gap-1 border-b border-neutral-200">
        {tabs.map(({ id, label, icon: Icon }) => (
          <button
            key={id}
            onClick={() => setActiveTab(id)}
            className={`flex items-center gap-2 px-4 py-2.5 text-sm font-medium border-b-2 transition-colors ${
              activeTab === id
                ? "border-neutral-900 text-neutral-900"
                : "border-transparent text-neutral-500 hover:text-neutral-700"
            }`}
          >
            <Icon className="h-4 w-4" />
            {label}
          </button>
        ))}
      </div>

      {/* ── tab content ────────────────────────────────── */}
      <div className="bg-white border border-neutral-200 rounded-lg p-6">
        {/* ── PROFILE ─────────────────────────────────── */}
        {activeTab === "profile" && (
          <div className="space-y-6">
            <div className="flex items-center gap-4 pb-6 border-b border-neutral-200">
              <div className="flex h-16 w-16 items-center justify-center rounded-full bg-neutral-900 text-xl font-bold text-white">
                {user?.name?.split(" ").map((w) => w[0]).join("").slice(0, 2).toUpperCase() ?? "U"}
              </div>
              <div>
                <p className="font-semibold text-neutral-900">{user?.name}</p>
                <p className="text-sm text-neutral-500 capitalize">{user?.role?.replace("_", " ")} &middot; {user?.institution}</p>
              </div>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <label className="block">
                <span className="text-xs font-medium text-neutral-700">Full Name</span>
                <input
                  type="text"
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  className="mt-1 block w-full rounded-lg border border-neutral-200 bg-white px-3 py-2 text-sm text-neutral-900 focus:border-neutral-900 focus:ring-1 focus:ring-neutral-900 outline-none"
                />
              </label>
              <label className="block">
                <span className="text-xs font-medium text-neutral-700">Email</span>
                <input
                  type="email"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  className="mt-1 block w-full rounded-lg border border-neutral-200 bg-white px-3 py-2 text-sm text-neutral-900 focus:border-neutral-900 focus:ring-1 focus:ring-neutral-900 outline-none"
                />
              </label>
              <label className="block">
                <span className="text-xs font-medium text-neutral-700">Institution</span>
                <div className="mt-1 flex items-center gap-2">
                  <Building2 className="h-4 w-4 text-neutral-400" />
                  <input
                    type="text"
                    value={institution}
                    onChange={(e) => setInstitution(e.target.value)}
                    className="block w-full rounded-lg border border-neutral-200 bg-white px-3 py-2 text-sm text-neutral-900 focus:border-neutral-900 focus:ring-1 focus:ring-neutral-900 outline-none"
                  />
                </div>
              </label>
              <label className="block">
                <span className="text-xs font-medium text-neutral-700">NPI Number</span>
                <input
                  type="text"
                  value={npi}
                  onChange={(e) => setNpi(e.target.value)}
                  placeholder="1234567890"
                  className="mt-1 block w-full rounded-lg border border-neutral-200 bg-white px-3 py-2 text-sm text-neutral-900 placeholder:text-neutral-300 focus:border-neutral-900 focus:ring-1 focus:ring-neutral-900 outline-none"
                />
              </label>
              <label className="block">
                <span className="text-xs font-medium text-neutral-700">Specialty</span>
                <input
                  type="text"
                  value={specialty}
                  onChange={(e) => setSpecialty(e.target.value)}
                  className="mt-1 block w-full rounded-lg border border-neutral-200 bg-white px-3 py-2 text-sm text-neutral-900 focus:border-neutral-900 focus:ring-1 focus:ring-neutral-900 outline-none"
                />
              </label>
              <label className="block">
                <span className="text-xs font-medium text-neutral-700">Role</span>
                <input
                  type="text"
                  value={user?.role?.replace("_", " ") ?? ""}
                  readOnly
                  className="mt-1 block w-full rounded-lg border border-neutral-100 bg-neutral-50 px-3 py-2 text-sm text-neutral-500 cursor-not-allowed capitalize"
                />
              </label>
            </div>

            <div className="flex justify-end pt-4">
              <button onClick={handleSave} className="flex items-center gap-2 rounded-lg bg-neutral-900 px-4 py-2 text-sm font-medium text-white hover:bg-neutral-800 transition-colors">
                {saved ? <CheckCircle className="h-4 w-4" /> : <Save className="h-4 w-4" />}
                {saved ? "Saved" : "Save Changes"}
              </button>
            </div>
          </div>
        )}

        {/* ── NOTIFICATIONS ───────────────────────────── */}
        {activeTab === "notifications" && (
          <div className="space-y-6">
            <div>
              <h3 className="text-sm font-semibold text-neutral-900 mb-4">Email Notifications</h3>
              <div className="space-y-3">
                {[
                  { key: "emailCaseUpdates" as const, label: "Case status updates", desc: "Receive email when case analysis completes or status changes" },
                  { key: "emailTumorBoard" as const, label: "Tumor board reminders", desc: "Weekly tumor board schedule and case review reminders" },
                  { key: "emailEvidenceAlerts" as const, label: "New evidence alerts", desc: "Notify when new Tier I/II evidence matches your active cases" },
                ].map(({ key, label, desc }) => (
                  <label key={key} className="flex items-center justify-between p-3 rounded-lg border border-neutral-200 hover:bg-neutral-50 cursor-pointer transition-colors">
                    <div>
                      <p className="text-sm font-medium text-neutral-900">{label}</p>
                      <p className="text-xs text-neutral-500">{desc}</p>
                    </div>
                    <input
                      type="checkbox"
                      checked={notifPrefs[key]}
                      onChange={() => setNotifPrefs((p) => ({ ...p, [key]: !p[key] }))}
                      className="h-4 w-4 rounded border-neutral-300 text-neutral-900 focus:ring-neutral-900"
                    />
                  </label>
                ))}
              </div>
            </div>

            <div>
              <h3 className="text-sm font-semibold text-neutral-900 mb-4">Push Notifications</h3>
              <div className="space-y-3">
                {[
                  { key: "pushNewAnalogs" as const, label: "New analog discoveries", desc: "Real-time alerts for new disease analog matches" },
                  { key: "pushTrialMatches" as const, label: "Clinical trial matches", desc: "Notify when a patient matches an open clinical trial" },
                  { key: "pushReportReady" as const, label: "Report generation", desc: "Alert when clinical reports are ready for review" },
                ].map(({ key, label, desc }) => (
                  <label key={key} className="flex items-center justify-between p-3 rounded-lg border border-neutral-200 hover:bg-neutral-50 cursor-pointer transition-colors">
                    <div>
                      <p className="text-sm font-medium text-neutral-900">{label}</p>
                      <p className="text-xs text-neutral-500">{desc}</p>
                    </div>
                    <input
                      type="checkbox"
                      checked={notifPrefs[key]}
                      onChange={() => setNotifPrefs((p) => ({ ...p, [key]: !p[key] }))}
                      className="h-4 w-4 rounded border-neutral-300 text-neutral-900 focus:ring-neutral-900"
                    />
                  </label>
                ))}
              </div>
            </div>

            <div>
              <h3 className="text-sm font-semibold text-neutral-900 mb-4">Digest Frequency</h3>
              <div className="flex gap-2">
                {(["realtime", "daily", "weekly"] as const).map((freq) => (
                  <button
                    key={freq}
                    onClick={() => setNotifPrefs((p) => ({ ...p, digestFrequency: freq }))}
                    className={`rounded-lg px-4 py-2 text-sm font-medium capitalize transition-colors ${
                      notifPrefs.digestFrequency === freq
                        ? "bg-neutral-900 text-white"
                        : "bg-neutral-100 text-neutral-600 hover:bg-neutral-200"
                    }`}
                  >
                    {freq === "realtime" ? "Real-time" : freq}
                  </button>
                ))}
              </div>
            </div>

            <div className="flex justify-end pt-4">
              <button onClick={handleSave} className="flex items-center gap-2 rounded-lg bg-neutral-900 px-4 py-2 text-sm font-medium text-white hover:bg-neutral-800 transition-colors">
                {saved ? <CheckCircle className="h-4 w-4" /> : <Save className="h-4 w-4" />}
                {saved ? "Saved" : "Save Preferences"}
              </button>
            </div>
          </div>
        )}

        {/* ── SECURITY ────────────────────────────────── */}
        {activeTab === "security" && (
          <div className="space-y-6">
            <div>
              <h3 className="text-sm font-semibold text-neutral-900 mb-4">Password</h3>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <label className="block">
                  <span className="text-xs font-medium text-neutral-700">Current Password</span>
                  <input
                    type="password"
                    placeholder="••••••••"
                    className="mt-1 block w-full rounded-lg border border-neutral-200 bg-white px-3 py-2 text-sm text-neutral-900 placeholder:text-neutral-300 focus:border-neutral-900 focus:ring-1 focus:ring-neutral-900 outline-none"
                  />
                </label>
                <div />
                <label className="block">
                  <span className="text-xs font-medium text-neutral-700">New Password</span>
                  <input
                    type="password"
                    placeholder="••••••••"
                    className="mt-1 block w-full rounded-lg border border-neutral-200 bg-white px-3 py-2 text-sm text-neutral-900 placeholder:text-neutral-300 focus:border-neutral-900 focus:ring-1 focus:ring-neutral-900 outline-none"
                  />
                </label>
                <label className="block">
                  <span className="text-xs font-medium text-neutral-700">Confirm Password</span>
                  <input
                    type="password"
                    placeholder="••••••••"
                    className="mt-1 block w-full rounded-lg border border-neutral-200 bg-white px-3 py-2 text-sm text-neutral-900 placeholder:text-neutral-300 focus:border-neutral-900 focus:ring-1 focus:ring-neutral-900 outline-none"
                  />
                </label>
              </div>
            </div>

            <div>
              <h3 className="text-sm font-semibold text-neutral-900 mb-4">Two-Factor Authentication</h3>
              <div className="flex items-center justify-between p-4 rounded-lg border border-neutral-200">
                <div>
                  <p className="text-sm font-medium text-neutral-900">Authenticator App</p>
                  <p className="text-xs text-neutral-500">Use TOTP-based authentication for added security</p>
                </div>
                <button className="rounded-lg border border-neutral-200 px-3 py-1.5 text-xs font-medium text-neutral-700 hover:bg-neutral-50 transition-colors">
                  Enable
                </button>
              </div>
            </div>

            <div>
              <h3 className="text-sm font-semibold text-neutral-900 mb-4">Active Sessions</h3>
              <div className="space-y-2">
                {[
                  { device: "Chrome on Windows", location: "New York, US", current: true },
                  { device: "Safari on macOS", location: "Boston, US", current: false },
                ].map((s, i) => (
                  <div key={i} className="flex items-center justify-between p-3 rounded-lg border border-neutral-200">
                    <div>
                      <p className="text-sm text-neutral-900">{s.device}</p>
                      <p className="text-xs text-neutral-500">{s.location}</p>
                    </div>
                    {s.current ? (
                      <span className="text-xs font-medium text-neutral-900 bg-neutral-100 px-2 py-0.5 rounded-full">Current</span>
                    ) : (
                      <button className="text-xs text-neutral-500 hover:text-neutral-900 hover:underline">Revoke</button>
                    )}
                  </div>
                ))}
              </div>
            </div>

            <div className="flex justify-end pt-4">
              <button onClick={handleSave} className="flex items-center gap-2 rounded-lg bg-neutral-900 px-4 py-2 text-sm font-medium text-white hover:bg-neutral-800 transition-colors">
                {saved ? <CheckCircle className="h-4 w-4" /> : <Shield className="h-4 w-4" />}
                {saved ? "Updated" : "Update Security"}
              </button>
            </div>
          </div>
        )}

        {/* ── API KEYS ────────────────────────────────── */}
        {activeTab === "api" && (
          <div className="space-y-6">
            <div>
              <h3 className="text-sm font-semibold text-neutral-900 mb-1">API Access</h3>
              <p className="text-xs text-neutral-500 mb-4">
                Use your API key to integrate RareOncoGraph with your institution's EHR or LIMS system.
              </p>

              <div className="p-4 rounded-lg border border-neutral-200 bg-neutral-50">
                <label className="text-xs font-medium text-neutral-700">Live API Key</label>
                <div className="mt-1 flex items-center gap-2">
                  <code className="flex-1 block rounded-lg border border-neutral-200 bg-white px-3 py-2 text-xs font-mono text-neutral-700">
                    {showKey ? apiKey : "rog_live_sk_" + "•".repeat(32)}
                  </code>
                  <button onClick={() => setShowKey(!showKey)} className="p-2 rounded-lg hover:bg-neutral-200 transition-colors" title={showKey ? "Hide" : "Show"}>
                    {showKey ? <EyeOff className="h-4 w-4 text-neutral-500" /> : <Eye className="h-4 w-4 text-neutral-500" />}
                  </button>
                  <button onClick={handleCopyKey} className="p-2 rounded-lg hover:bg-neutral-200 transition-colors" title="Copy">
                    {copied ? <CheckCircle className="h-4 w-4 text-neutral-900" /> : <Copy className="h-4 w-4 text-neutral-500" />}
                  </button>
                </div>
              </div>
            </div>

            <div>
              <h3 className="text-sm font-semibold text-neutral-900 mb-4">Webhook Endpoints</h3>
              <div className="space-y-2">
                {[
                  { url: "https://ehr.hospital.org/api/rog-webhook", event: "case.completed", active: true },
                  { url: "https://lims.lab.org/intake", event: "report.generated", active: false },
                ].map((wh, i) => (
                  <div key={i} className="flex items-center justify-between p-3 rounded-lg border border-neutral-200">
                    <div>
                      <p className="text-sm font-mono text-neutral-900">{wh.url}</p>
                      <p className="text-xs text-neutral-500">Event: {wh.event}</p>
                    </div>
                    <span className={`text-xs font-medium px-2 py-0.5 rounded-full ${wh.active ? "bg-neutral-900 text-white" : "bg-neutral-100 text-neutral-500"}`}>
                      {wh.active ? "Active" : "Inactive"}
                    </span>
                  </div>
                ))}
              </div>
            </div>

            <div>
              <h3 className="text-sm font-semibold text-neutral-900 mb-4">Rate Limits</h3>
              <div className="grid grid-cols-3 gap-4">
                {[
                  { label: "Requests / min", value: "60" },
                  { label: "Requests / day", value: "10,000" },
                  { label: "Bulk operations", value: "100 / hr" },
                ].map((r) => (
                  <div key={r.label} className="p-3 rounded-lg border border-neutral-200 text-center">
                    <p className="text-lg font-bold text-neutral-900">{r.value}</p>
                    <p className="text-xs text-neutral-500">{r.label}</p>
                  </div>
                ))}
              </div>
            </div>

            <div className="flex items-center justify-between pt-4 border-t border-neutral-200">
              <button className="flex items-center gap-2 text-sm text-neutral-500 hover:text-neutral-900 transition-colors">
                <RefreshCw className="h-4 w-4" />
                Regenerate Key
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
