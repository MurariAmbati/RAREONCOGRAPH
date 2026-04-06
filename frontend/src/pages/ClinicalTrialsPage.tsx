import React, { useState } from "react";
import {
  FlaskConical,
  Search,
  MapPin,
  Clock,
  CheckCircle,
  AlertTriangle,
  Users,
  FileText,
  ExternalLink,
} from "lucide-react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from "recharts";

/* ── demo data ───────────────────────────────────────────── */

const MATCHED_TRIALS = [
  {
    nct: "NCT04979902",
    title: "Phase II Study of Milademetan in Patients with MDM2-Amplified Solid Tumors",
    phase: "Phase II",
    status: "Recruiting",
    sponsor: "Daiichi Sankyo",
    matchScore: 0.94,
    matchReasons: ["MDM2 amplification confirmed", "TP53 wild-type or GOF", "ECOG 0-1", "Prior systemic therapy ≥1 line"],
    location: "MD Anderson Cancer Center, Houston TX",
    distance: "12 mi",
    pi: "Dr. Vivek Subbiah",
    enrollment: { current: 38, target: 60 },
    arms: ["Milademetan 260mg QD", "Milademetan + Pembrolizumab"],
  },
  {
    nct: "NCT05432518",
    title: "A Basket Trial of Wnt Pathway Inhibitor WNT974 in β-catenin Mutant Cancers",
    phase: "Phase I/II",
    status: "Recruiting",
    sponsor: "Novartis",
    matchScore: 0.87,
    matchReasons: ["CTNNB1 activating mutation (S45F)", "Measurable disease per RECIST 1.1", "Adequate organ function"],
    location: "Memorial Sloan Kettering, New York NY",
    distance: "1,420 mi",
    pi: "Dr. Mark Dickson",
    enrollment: { current: 22, target: 45 },
    arms: ["WNT974 10mg BID mono", "WNT974 + LGK974"],
  },
  {
    nct: "NCT04187404",
    title: "Phase III ADIUVO-2: Adjuvant Mitotane vs. Observation in ACC (Weiss ≤5)",
    phase: "Phase III",
    status: "Active, not recruiting",
    sponsor: "EORTC",
    matchScore: 0.72,
    matchReasons: ["Adrenocortical carcinoma confirmed", "Stage II-III (ENSAT)"],
    location: "University of Michigan, Ann Arbor MI",
    distance: "280 mi",
    pi: "Dr. Gary Hammer",
    enrollment: { current: 152, target: 200 },
    arms: ["Mitotane 1-3 yrs", "Observation"],
  },
  {
    nct: "NCT05901051",
    title: "CDK4/6 Inhibitor Abemaciclib + Mitotane in Advanced ACC",
    phase: "Phase II",
    status: "Recruiting",
    sponsor: "NCI-CTEP",
    matchScore: 0.68,
    matchReasons: ["Advanced ACC", "CDK4 pathway activation inferred from CDKN2A methylation"],
    location: "NIH Clinical Center, Bethesda MD",
    distance: "950 mi",
    pi: "Dr. Jaydira del Rivero",
    enrollment: { current: 8, target: 30 },
    arms: ["Abemaciclib 150mg BID + Mitotane"],
  },
  {
    nct: "NCT05678432",
    title: "Pembrolizumab + Lenvatinib in Rare Endocrine Tumors (RARE-IO)",
    phase: "Phase II",
    status: "Recruiting",
    sponsor: "Alliance A022101",
    matchScore: 0.55,
    matchReasons: ["Rare endocrine tumor (ACC eligible)", "Prior systemic therapy"],
    location: "Dana-Farber Cancer Institute, Boston MA",
    distance: "1,200 mi",
    pi: "Dr. Raj Choueiri",
    enrollment: { current: 15, target: 50 },
    arms: ["Pembrolizumab 200mg Q3W + Lenvatinib 20mg QD"],
  },
];

const ELIGIBILITY_CRITERIA = [
  { criterion: "Age ≥ 18", met: true },
  { criterion: "ECOG Performance Status 0-1", met: true },
  { criterion: "Histologically confirmed ACC", met: true },
  { criterion: "MDM2 amplification by FISH or NGS", met: true },
  { criterion: "Measurable disease (RECIST 1.1)", met: true },
  { criterion: "Adequate hepatic function (Bilirubin ≤ 1.5x ULN)", met: true },
  { criterion: "Adequate renal function (CrCl ≥ 60 mL/min)", met: true },
  { criterion: "No prior MDM2 inhibitor therapy", met: true },
  { criterion: "No active CNS metastases", met: true },
  { criterion: "QTcF ≤ 470 ms", met: false },
];

const PHASE_DIST = [
  { phase: "Phase I", count: 3 },
  { phase: "Phase I/II", count: 5 },
  { phase: "Phase II", count: 12 },
  { phase: "Phase III", count: 4 },
  { phase: "Phase IV", count: 1 },
];

export default function ClinicalTrialsPage() {
  const [selectedTrial, setSelectedTrial] = useState(0);
  const [search, setSearch] = useState("");

  const filteredTrials = MATCHED_TRIALS.filter(
    (t) =>
      t.nct.toLowerCase().includes(search.toLowerCase()) ||
      t.title.toLowerCase().includes(search.toLowerCase())
  );

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-neutral-900">Clinical Trial Matching</h1>
          <p className="text-sm text-neutral-500 mt-1">AI-powered trial matching based on molecular profile, clinical features, and eligibility criteria</p>
        </div>
      </div>

      {/* ── KPIs ───────────────────────────────────────── */}
      <div className="grid grid-cols-5 gap-3">
        {[
          { label: "Matched Trials", value: MATCHED_TRIALS.length.toString() },
          { label: "Top Match Score", value: `${(MATCHED_TRIALS[0].matchScore * 100).toFixed(0)}%` },
          { label: "Recruiting", value: MATCHED_TRIALS.filter((t) => t.status === "Recruiting").length.toString() },
          { label: "Avg Distance", value: "773 mi" },
          { label: "Criteria Met", value: `${ELIGIBILITY_CRITERIA.filter((c) => c.met).length}/${ELIGIBILITY_CRITERIA.length}` },
        ].map((k) => (
          <div key={k.label} className="p-3 rounded-lg border border-neutral-200 text-center">
            <p className="text-xl font-bold text-neutral-900">{k.value}</p>
            <p className="text-[10px] text-neutral-500">{k.label}</p>
          </div>
        ))}
      </div>

      <div className="flex gap-2 items-center">
        <div className="relative flex-1">
          <Search className="absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-neutral-400" />
          <input value={search} onChange={(e) => setSearch(e.target.value)} placeholder="Search by NCT ID or title..." className="w-full pl-10 pr-3 py-2 rounded-lg border border-neutral-200 text-sm focus:outline-none focus:border-neutral-900" />
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* ── trial list ───────────────────────────────── */}
        <div className="space-y-2 max-h-[600px] overflow-auto">
          {filteredTrials.map((t, i) => (
            <button key={t.nct} onClick={() => setSelectedTrial(i)} className={`w-full text-left p-3 rounded-lg border transition-colors ${i === selectedTrial ? "border-neutral-900 bg-neutral-50" : "border-neutral-200 hover:bg-neutral-50"}`}>
              <div className="flex items-center justify-between mb-1">
                <span className="text-[10px] font-mono text-neutral-500">{t.nct}</span>
                <span className="text-lg font-bold text-neutral-900">{(t.matchScore * 100).toFixed(0)}%</span>
              </div>
              <p className="text-xs font-medium text-neutral-900 line-clamp-2 mb-1">{t.title}</p>
              <div className="flex items-center gap-2 text-[10px]">
                <span className={`px-1.5 py-0.5 rounded font-bold ${t.status === "Recruiting" ? "bg-neutral-900 text-white" : "bg-neutral-200 text-neutral-700"}`}>{t.status}</span>
                <span className="text-neutral-500">{t.phase}</span>
                <span className="text-neutral-400">{t.distance}</span>
              </div>
            </button>
          ))}
        </div>

        {/* ── detail ───────────────────────────────────── */}
        <div className="lg:col-span-2 space-y-4">
          <div className="p-4 rounded-lg border border-neutral-200">
            <div className="flex items-start justify-between mb-3">
              <div>
                <p className="text-[10px] font-mono text-neutral-500 mb-1">{MATCHED_TRIALS[selectedTrial].nct}</p>
                <h3 className="text-sm font-bold text-neutral-900">{MATCHED_TRIALS[selectedTrial].title}</h3>
              </div>
              <a href={`https://clinicaltrials.gov/study/${MATCHED_TRIALS[selectedTrial].nct}`} target="_blank" rel="noopener noreferrer" className="flex items-center gap-1 text-[10px] text-neutral-500 hover:text-neutral-900">
                <ExternalLink className="h-3 w-3" /> ClinicalTrials.gov
              </a>
            </div>

            <div className="grid grid-cols-2 gap-4 text-xs text-neutral-700 mb-3">
              <div><strong>Sponsor:</strong> {MATCHED_TRIALS[selectedTrial].sponsor}</div>
              <div><strong>PI:</strong> {MATCHED_TRIALS[selectedTrial].pi}</div>
              <div><strong>Location:</strong> {MATCHED_TRIALS[selectedTrial].location}</div>
              <div><strong>Phase:</strong> {MATCHED_TRIALS[selectedTrial].phase}</div>
            </div>

            <div className="mb-3">
              <p className="text-[10px] font-semibold text-neutral-500 mb-1">Enrollment ({MATCHED_TRIALS[selectedTrial].enrollment.current}/{MATCHED_TRIALS[selectedTrial].enrollment.target})</p>
              <div className="w-full h-2 bg-neutral-100 rounded-full overflow-hidden">
                <div className="h-full bg-neutral-900 rounded-full" style={{ width: `${(MATCHED_TRIALS[selectedTrial].enrollment.current / MATCHED_TRIALS[selectedTrial].enrollment.target) * 100}%` }} />
              </div>
            </div>

            <div className="mb-3">
              <p className="text-xs font-semibold text-neutral-900 mb-1">Treatment Arms</p>
              <div className="flex flex-wrap gap-1">
                {MATCHED_TRIALS[selectedTrial].arms.map((a) => (
                  <span key={a} className="px-2 py-1 rounded bg-neutral-100 text-[10px] text-neutral-700">{a}</span>
                ))}
              </div>
            </div>

            <div>
              <p className="text-xs font-semibold text-neutral-900 mb-1">Match Reasons</p>
              <div className="space-y-1">
                {MATCHED_TRIALS[selectedTrial].matchReasons.map((r) => (
                  <div key={r} className="flex items-center gap-1.5 text-[10px] text-neutral-700">
                    <CheckCircle className="h-3 w-3 text-neutral-900 flex-shrink-0" /> {r}
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* ── eligibility ────────────────────────────── */}
          <div className="p-4 rounded-lg border border-neutral-200">
            <h3 className="text-xs font-semibold text-neutral-900 mb-2">Eligibility Check ({MATCHED_TRIALS[selectedTrial].nct})</h3>
            <div className="grid grid-cols-2 gap-1">
              {ELIGIBILITY_CRITERIA.map((c) => (
                <div key={c.criterion} className="flex items-center gap-1.5 text-[10px]">
                  {c.met ? <CheckCircle className="h-3 w-3 text-neutral-900" /> : <AlertTriangle className="h-3 w-3 text-neutral-400" />}
                  <span className={c.met ? "text-neutral-700" : "text-neutral-400 line-through"}>{c.criterion}</span>
                </div>
              ))}
            </div>
          </div>

          {/* ── phase dist ─────────────────────────────── */}
          <div className="p-4 rounded-lg border border-neutral-200">
            <h3 className="text-xs font-semibold text-neutral-900 mb-2">ACC Trials by Phase (ClinicalTrials.gov)</h3>
            <div className="h-28">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={PHASE_DIST}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e5e5e5" />
                  <XAxis dataKey="phase" tick={{ fontSize: 9 }} />
                  <YAxis tick={{ fontSize: 9 }} />
                  <Tooltip contentStyle={{ fontSize: 11, border: "1px solid #e5e5e5" }} />
                  <Bar dataKey="count" fill="#171717" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
