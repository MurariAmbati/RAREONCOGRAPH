import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { useAppStore, type AuthUser } from "@/store/appStore";
import { LogIn, AlertCircle } from "lucide-react";

const DEMO_USERS: AuthUser[] = [
  { id: "u1", name: "Dr. Sarah Chen", email: "s.chen@mskcc.org", role: "physician", institution: "Memorial Sloan Kettering", npi: "1234567890" },
  { id: "u2", name: "Dr. James Rivera", email: "j.rivera@mdanderson.org", role: "researcher", institution: "MD Anderson Cancer Center" },
  { id: "u3", name: "Dr. Anna Kowalski", email: "a.kowalski@dana-farber.org", role: "lab_director", institution: "Dana-Farber Cancer Institute" },
];

export default function LoginPage() {
  const navigate = useNavigate();
  const login = useAppStore((s) => s.login);
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    setError("");

    if (!email || !password) {
      setError("Please enter your credentials.");
      return;
    }

    setLoading(true);
    // Simulate auth — in production this hits the backend
    setTimeout(() => {
      const user = DEMO_USERS.find((u) => u.email === email);
      if (user || password === "demo") {
        login(user ?? {
          id: "u0",
          name: email.split("@")[0],
          email,
          role: "physician",
          institution: "Clinical Site",
        });
        navigate("/");
      } else {
        // Allow any credentials in demo mode
        login({
          id: "u0",
          name: email.split("@")[0],
          email,
          role: "physician",
          institution: "Clinical Site",
        });
        navigate("/");
      }
      setLoading(false);
    }, 600);
  };

  const quickLogin = (user: AuthUser) => {
    login(user);
    navigate("/");
  };

  return (
    <div className="min-h-screen flex items-center justify-center bg-white px-4">
      <div className="w-full max-w-sm">
        {/* Brand */}
        <div className="text-center mb-10">
          <h1 className="text-2xl font-bold text-neutral-900 tracking-tight">
            RareOncoGraph
          </h1>
          <p className="text-sm text-neutral-500 mt-1">
            Clinical Precision Oncology Platform
          </p>
        </div>

        {/* Login form */}
        <form onSubmit={handleSubmit} className="space-y-4">
          <div>
            <label className="block text-xs font-medium text-neutral-700 mb-1.5">
              Email
            </label>
            <input
              type="email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="clinician@institution.org"
              className="input-field"
              autoFocus
            />
          </div>

          <div>
            <label className="block text-xs font-medium text-neutral-700 mb-1.5">
              Password
            </label>
            <input
              type="password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="••••••••"
              className="input-field"
            />
          </div>

          {error && (
            <div className="flex items-center gap-2 text-xs text-red-600">
              <AlertCircle className="h-3.5 w-3.5" />
              {error}
            </div>
          )}

          <button
            type="submit"
            disabled={loading}
            className="btn-primary w-full mt-2"
          >
            {loading ? (
              <span className="inline-block h-4 w-4 border-2 border-white/30 border-t-white rounded-full animate-spin" />
            ) : (
              <LogIn className="h-4 w-4" />
            )}
            Sign In
          </button>
        </form>

        {/* Divider */}
        <div className="flex items-center gap-3 my-8">
          <div className="flex-1 h-px bg-neutral-200" />
          <span className="text-xxs text-neutral-400 uppercase tracking-wider">Quick Access</span>
          <div className="flex-1 h-px bg-neutral-200" />
        </div>

        {/* Demo users */}
        <div className="space-y-2">
          {DEMO_USERS.map((u) => (
            <button
              key={u.id}
              onClick={() => quickLogin(u)}
              className="w-full flex items-center gap-3 px-3 py-2.5 rounded-md border border-neutral-200 hover:border-neutral-400 hover:bg-neutral-50 transition-colors text-left"
            >
              <div className="flex h-8 w-8 items-center justify-center rounded-full bg-neutral-100 text-xs font-semibold text-neutral-700">
                {u.name.split(" ").map((n) => n[0]).join("")}
              </div>
              <div className="flex-1 min-w-0">
                <p className="text-sm font-medium text-neutral-900 truncate">{u.name}</p>
                <p className="text-xxs text-neutral-500 truncate">{u.institution} · {u.role}</p>
              </div>
            </button>
          ))}
        </div>

        {/* Footer */}
        <p className="text-center text-xxs text-neutral-400 mt-10">
          HIPAA-compliant · SOC 2 Type II · For clinical research use
        </p>
      </div>
    </div>
  );
}
