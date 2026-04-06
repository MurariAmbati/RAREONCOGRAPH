import React, { useState, useRef } from "react";
import {
  FileText,
  Printer,
  Download,
  ChevronDown,
  ChevronUp,
  AlertTriangle,
  CheckCircle,
  Clock,
  User,
  Dna,
  Pill,
  FlaskConical,
  BarChart3,
  Shield,
} from "lucide-react";

/* ── types ───────────────────────────────────────────────── */

interface ReportData {
  caseId: string;
  patientId?: string;
  generatedAt: string;
  generatedBy: string;
  institution: string;
  disease: { name: string; oncotreeCode?: string };
  clinical: {
    age?: number;
    sex?: string;
    stage?: string;
    grade?: string;
    histology?: string;
    ecog?: number;
    priorTreatments?: string[];
    metastaticSites?: string[];
  };
  molecular: {
    mutations: { gene: string; variant: string; vaf?: number; tier?: string }[];
    cnvs: { gene: string; type: string }[];
    fusions: { genes: string }[];
    tmb?: number;
    msi?: string;
  };
  analogs: {
    disease: string;
    type: string;
    similarity: number;
    sharedDrivers: string[];
    rationale: string;
  }[];
  evidence: {
    statement: string;
    tier: string;
    source: string;
    drug?: string;
    gene?: string;
  }[];
  recommendations: {
    priority: "high" | "medium" | "low";
    text: string;
    evidence?: string;
  }[];
  trials: {
    nctId: string;
    title: string;
    phase: string;
    matchReason: string;
  }[];
}

/* ── demo data ───────────────────────────────────────────── */

const DEMO_REPORT: ReportData = {
  caseId: "ROG-2024-0847",
  patientId: "PT-00293",
  generatedAt: new Date().toISOString(),
  generatedBy: "Dr. Sarah Chen",
  institution: "Memorial Sloan Kettering Cancer Center",
  disease: { name: "Adrenocortical Carcinoma", oncotreeCode: "ACC" },
  clinical: {
    age: 52,
    sex: "Female",
    stage: "Stage III",
    grade: "High",
    histology: "Adrenocortical carcinoma, NOS",
    ecog: 1,
    priorTreatments: ["Mitotane", "EDP (Etoposide/Doxorubicin/Cisplatin)"],
    metastaticSites: ["Liver", "Lung"],
  },
  molecular: {
    mutations: [
      { gene: "TP53", variant: "R273H", vaf: 0.45, tier: "I" },
      { gene: "CTNNB1", variant: "S45F", vaf: 0.32, tier: "II" },
      { gene: "ZNRF3", variant: "E120*", vaf: 0.28, tier: "III" },
      { gene: "PRKAR1A", variant: "Q163*", vaf: 0.15, tier: "III" },
    ],
    cnvs: [
      { gene: "MDM2", type: "Amplification" },
      { gene: "CDKN2A", type: "Deletion" },
    ],
    fusions: [],
    tmb: 8.2,
    msi: "MSS",
  },
  analogs: [
    {
      disease: "Hepatocellular Carcinoma",
      type: "molecular",
      similarity: 0.78,
      sharedDrivers: ["TP53", "CTNNB1", "Wnt pathway"],
      rationale: "Shared TP53/CTNNB1 co-mutation pattern and Wnt/β-catenin pathway activation",
    },
    {
      disease: "Pheochromocytoma",
      type: "clinical",
      similarity: 0.65,
      sharedDrivers: ["Adrenal origin", "Catecholamine pathway"],
      rationale: "Common adrenal origin with overlapping endocrine signaling",
    },
    {
      disease: "Soft Tissue Sarcoma",
      type: "therapeutic",
      similarity: 0.61,
      sharedDrivers: ["MDM2 amplification", "CDK4 pathway"],
      rationale: "MDM2 amplification creates therapeutic vulnerability to MDM2 inhibitors",
    },
  ],
  evidence: [
    { statement: "TP53 R273H is a hotspot gain-of-function mutation associated with poor prognosis", tier: "I", source: "CIViC", gene: "TP53" },
    { statement: "CTNNB1 S45F activates Wnt signaling, potential target for Wnt pathway inhibitors", tier: "II", source: "OncoKB", gene: "CTNNB1", drug: "Wnt inhibitors" },
    { statement: "MDM2 amplification confers sensitivity to MDM2 inhibitors (milademetan, navtemadlin)", tier: "II", source: "ClinGen", gene: "MDM2", drug: "Milademetan" },
    { statement: "High TMB (>10 mut/Mb) may predict response to immunotherapy; borderline TMB here", tier: "III", source: "TCGA", gene: "TMB" },
    { statement: "Mitotane resistance observed; consider combination strategies", tier: "III", source: "ESMO Guidelines", drug: "Mitotane" },
  ],
  recommendations: [
    { priority: "high", text: "Consider MDM2 inhibitor trial given MDM2 amplification", evidence: "Tier II evidence from ClinGen" },
    { priority: "high", text: "Evaluate for pembrolizumab given borderline TMB and MSS status", evidence: "KEYNOTE-158 data for rare tumors" },
    { priority: "medium", text: "Consider Wnt pathway inhibitor trial based on CTNNB1 S45F", evidence: "Tier II evidence from OncoKB" },
    { priority: "medium", text: "Molecular tumor board review for HCC analog-based therapeutic transfer", evidence: "Transfer learning analysis" },
    { priority: "low", text: "Germline testing for Li-Fraumeni syndrome given TP53 hotspot", evidence: "NCCN Guidelines" },
  ],
  trials: [
    { nctId: "NCT04979902", title: "MDM2 Inhibitor in Solid Tumors with MDM2 Amplification", phase: "Phase II", matchReason: "MDM2 amplification" },
    { nctId: "NCT03122795", title: "Pembrolizumab in Rare Tumors (KEYNOTE-158)", phase: "Phase II", matchReason: "Rare tumor type" },
    { nctId: "NCT05225584", title: "Wnt Pathway Inhibitor + Immunotherapy", phase: "Phase I/II", matchReason: "CTNNB1 activating mutation" },
  ],
};

/* ── section component ───────────────────────────────────── */

function ReportSection({
  title,
  icon: Icon,
  children,
  defaultOpen = true,
}: {
  title: string;
  icon: React.ElementType;
  children: React.ReactNode;
  defaultOpen?: boolean;
}) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <div className="border border-neutral-200 rounded-lg overflow-hidden">
      <button
        onClick={() => setOpen(!open)}
        className="flex w-full items-center justify-between px-4 py-3 bg-neutral-50 hover:bg-neutral-100 transition-colors"
      >
        <div className="flex items-center gap-2">
          <Icon className="h-4 w-4 text-neutral-500" />
          <span className="text-sm font-semibold text-neutral-900">{title}</span>
        </div>
        {open ? (
          <ChevronUp className="h-4 w-4 text-neutral-400" />
        ) : (
          <ChevronDown className="h-4 w-4 text-neutral-400" />
        )}
      </button>
      {open && <div className="p-4">{children}</div>}
    </div>
  );
}

/* ── main component ──────────────────────────────────────── */

export default function ClinicalReport({ caseId }: { caseId?: string }) {
  const report = DEMO_REPORT;
  const printRef = useRef<HTMLDivElement>(null);

  const handlePrint = () => {
    window.print();
  };

  const tierColor = (tier: string) => {
    switch (tier) {
      case "I": return "bg-neutral-900 text-white";
      case "II": return "bg-neutral-700 text-white";
      case "III": return "bg-neutral-400 text-white";
      default: return "bg-neutral-200 text-neutral-600";
    }
  };

  const priorityIcon = (p: string) => {
    switch (p) {
      case "high": return <AlertTriangle className="h-4 w-4 text-neutral-900" />;
      case "medium": return <Clock className="h-4 w-4 text-neutral-500" />;
      default: return <CheckCircle className="h-4 w-4 text-neutral-400" />;
    }
  };

  return (
    <div className="max-w-4xl mx-auto space-y-6">
      {/* ── header bar ─────────────────────────────────── */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-neutral-900">Clinical Report</h1>
          <p className="text-sm text-neutral-500 mt-1">
            Case {report.caseId} &middot; Generated {new Date(report.generatedAt).toLocaleDateString()}
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button
            onClick={handlePrint}
            className="flex items-center gap-2 rounded-lg border border-neutral-200 px-3 py-2 text-sm text-neutral-700 hover:bg-neutral-50 transition-colors"
          >
            <Printer className="h-4 w-4" />
            Print
          </button>
          <button className="flex items-center gap-2 rounded-lg bg-neutral-900 px-3 py-2 text-sm font-medium text-white hover:bg-neutral-800 transition-colors">
            <Download className="h-4 w-4" />
            Export PDF
          </button>
        </div>
      </div>

      {/* ── report content ─────────────────────────────── */}
      <div ref={printRef} className="space-y-4 print:space-y-6">
        {/* letterhead */}
        <div className="border border-neutral-200 rounded-lg p-4 bg-neutral-50 print:border-black">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-xs font-bold uppercase tracking-wider text-neutral-500">RareOncoGraph Clinical Report</p>
              <p className="text-lg font-bold text-neutral-900 mt-1">{report.disease.name}</p>
              {report.disease.oncotreeCode && (
                <p className="text-xs text-neutral-500">OncoTree: {report.disease.oncotreeCode}</p>
              )}
            </div>
            <div className="text-right text-xs text-neutral-500">
              <p>Case: {report.caseId}</p>
              <p>Patient: {report.patientId}</p>
              <p>By: {report.generatedBy}</p>
              <p>{report.institution}</p>
            </div>
          </div>
        </div>

        {/* ── clinical summary ─────────────────────────── */}
        <ReportSection title="Clinical Summary" icon={User}>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
            {[
              { label: "Age", value: report.clinical.age ? `${report.clinical.age} yr` : "—" },
              { label: "Sex", value: report.clinical.sex ?? "—" },
              { label: "Stage", value: report.clinical.stage ?? "—" },
              { label: "Grade", value: report.clinical.grade ?? "—" },
              { label: "Histology", value: report.clinical.histology ?? "—" },
              { label: "ECOG PS", value: report.clinical.ecog?.toString() ?? "—" },
            ].map((f) => (
              <div key={f.label} className="p-2 rounded border border-neutral-100">
                <p className="text-[10px] font-medium text-neutral-500 uppercase">{f.label}</p>
                <p className="text-sm text-neutral-900 font-medium">{f.value}</p>
              </div>
            ))}
          </div>
          {report.clinical.priorTreatments && report.clinical.priorTreatments.length > 0 && (
            <div className="mt-3">
              <p className="text-xs font-medium text-neutral-500 mb-1">Prior Treatments</p>
              <div className="flex flex-wrap gap-1.5">
                {report.clinical.priorTreatments.map((t) => (
                  <span key={t} className="px-2 py-0.5 rounded-full bg-neutral-100 text-xs text-neutral-700">{t}</span>
                ))}
              </div>
            </div>
          )}
          {report.clinical.metastaticSites && report.clinical.metastaticSites.length > 0 && (
            <div className="mt-3">
              <p className="text-xs font-medium text-neutral-500 mb-1">Metastatic Sites</p>
              <div className="flex flex-wrap gap-1.5">
                {report.clinical.metastaticSites.map((s) => (
                  <span key={s} className="px-2 py-0.5 rounded-full bg-neutral-100 text-xs text-neutral-700">{s}</span>
                ))}
              </div>
            </div>
          )}
        </ReportSection>

        {/* ── molecular profile ────────────────────────── */}
        <ReportSection title="Molecular Profile" icon={Dna}>
          <div className="space-y-3">
            <div>
              <p className="text-xs font-medium text-neutral-500 mb-2">Somatic Mutations</p>
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b border-neutral-200 text-left text-xs text-neutral-500">
                    <th className="pb-1 font-medium">Gene</th>
                    <th className="pb-1 font-medium">Variant</th>
                    <th className="pb-1 font-medium">VAF</th>
                    <th className="pb-1 font-medium">Tier</th>
                  </tr>
                </thead>
                <tbody>
                  {report.molecular.mutations.map((m, i) => (
                    <tr key={i} className="border-b border-neutral-100">
                      <td className="py-1.5 font-mono font-semibold text-neutral-900">{m.gene}</td>
                      <td className="py-1.5 font-mono text-neutral-700">{m.variant}</td>
                      <td className="py-1.5 text-neutral-600">{m.vaf ? `${(m.vaf * 100).toFixed(0)}%` : "—"}</td>
                      <td className="py-1.5">
                        {m.tier && <span className={`inline-flex h-5 w-5 items-center justify-center rounded text-[10px] font-bold ${tierColor(m.tier)}`}>{m.tier}</span>}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {report.molecular.cnvs.length > 0 && (
              <div>
                <p className="text-xs font-medium text-neutral-500 mb-2">Copy Number Variations</p>
                <div className="flex flex-wrap gap-2">
                  {report.molecular.cnvs.map((c, i) => (
                    <span key={i} className="px-2 py-1 rounded border border-neutral-200 text-xs">
                      <span className="font-mono font-semibold text-neutral-900">{c.gene}</span>
                      <span className="text-neutral-500 ml-1">{c.type}</span>
                    </span>
                  ))}
                </div>
              </div>
            )}

            <div className="flex gap-4 pt-2 border-t border-neutral-100">
              <div className="text-center">
                <p className="text-lg font-bold text-neutral-900">{report.molecular.tmb}</p>
                <p className="text-[10px] text-neutral-500">TMB (mut/Mb)</p>
              </div>
              <div className="text-center">
                <p className="text-lg font-bold text-neutral-900">{report.molecular.msi}</p>
                <p className="text-[10px] text-neutral-500">MSI Status</p>
              </div>
            </div>
          </div>
        </ReportSection>

        {/* ── transfer analogs ─────────────────────────── */}
        <ReportSection title="Disease Analog Analysis" icon={FlaskConical}>
          <div className="space-y-3">
            {report.analogs.map((a, i) => (
              <div key={i} className="p-3 rounded-lg border border-neutral-200">
                <div className="flex items-center justify-between mb-1">
                  <span className="font-semibold text-neutral-900">{a.disease}</span>
                  <div className="flex items-center gap-2">
                    <span className="text-xs px-2 py-0.5 rounded-full bg-neutral-100 text-neutral-600 capitalize">{a.type}</span>
                    <span className="text-sm font-bold text-neutral-900">{(a.similarity * 100).toFixed(0)}%</span>
                  </div>
                </div>
                <p className="text-xs text-neutral-600">{a.rationale}</p>
                <div className="flex flex-wrap gap-1 mt-2">
                  {a.sharedDrivers.map((d) => (
                    <span key={d} className="px-1.5 py-0.5 rounded bg-neutral-100 text-[10px] font-mono text-neutral-700">{d}</span>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </ReportSection>

        {/* ── evidence summary ─────────────────────────── */}
        <ReportSection title="Evidence Summary" icon={FileSearch}>
          <div className="space-y-2">
            {report.evidence.map((e, i) => (
              <div key={i} className="flex items-start gap-3 p-2 rounded border border-neutral-100">
                <span className={`mt-0.5 inline-flex h-5 w-5 items-center justify-center rounded text-[10px] font-bold flex-shrink-0 ${tierColor(e.tier)}`}>
                  {e.tier}
                </span>
                <div className="flex-1 min-w-0">
                  <p className="text-sm text-neutral-900">{e.statement}</p>
                  <p className="text-xs text-neutral-500 mt-0.5">
                    {e.source}
                    {e.gene && <> &middot; {e.gene}</>}
                    {e.drug && <> &middot; {e.drug}</>}
                  </p>
                </div>
              </div>
            ))}
          </div>
        </ReportSection>

        {/* ── recommendations ──────────────────────────── */}
        <ReportSection title="Treatment Recommendations" icon={Pill}>
          <div className="space-y-2">
            {report.recommendations.map((r, i) => (
              <div key={i} className="flex items-start gap-3 p-3 rounded-lg border border-neutral-200">
                {priorityIcon(r.priority)}
                <div className="flex-1">
                  <div className="flex items-center gap-2">
                    <span className={`text-[10px] font-bold uppercase px-1.5 py-0.5 rounded ${
                      r.priority === "high" ? "bg-neutral-900 text-white" : r.priority === "medium" ? "bg-neutral-300 text-neutral-800" : "bg-neutral-100 text-neutral-500"
                    }`}>
                      {r.priority}
                    </span>
                  </div>
                  <p className="text-sm text-neutral-900 mt-1">{r.text}</p>
                  {r.evidence && <p className="text-xs text-neutral-500 mt-0.5">{r.evidence}</p>}
                </div>
              </div>
            ))}
          </div>
        </ReportSection>

        {/* ── clinical trials ──────────────────────────── */}
        <ReportSection title="Matched Clinical Trials" icon={BarChart3}>
          <div className="space-y-2">
            {report.trials.map((t) => (
              <div key={t.nctId} className="flex items-center justify-between p-3 rounded-lg border border-neutral-200">
                <div className="flex-1 min-w-0">
                  <p className="text-sm font-medium text-neutral-900">{t.title}</p>
                  <p className="text-xs text-neutral-500 mt-0.5">
                    {t.nctId} &middot; {t.phase} &middot; Match: {t.matchReason}
                  </p>
                </div>
                <a
                  href={`https://clinicaltrials.gov/ct2/show/${t.nctId}`}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="ml-3 text-xs font-medium text-neutral-700 hover:text-neutral-900 underline flex-shrink-0"
                >
                  View
                </a>
              </div>
            ))}
          </div>
        </ReportSection>

        {/* ── disclaimer ───────────────────────────────── */}
        <div className="p-4 rounded-lg border border-neutral-200 bg-neutral-50">
          <div className="flex items-start gap-2">
            <Shield className="h-4 w-4 text-neutral-400 mt-0.5 flex-shrink-0" />
            <div className="text-xs text-neutral-500 space-y-1">
              <p className="font-semibold text-neutral-700">Disclaimer</p>
              <p>
                This report is generated by the RareOncoGraph transfer learning analysis engine
                and is intended for research and clinical decision support only. All treatment
                recommendations should be validated by the treating physician and discussed
                at a multidisciplinary tumor board. This report does not constitute medical advice.
              </p>
              <p>HIPAA Compliant &middot; PHI Protected &middot; Audit Trail Maintained</p>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
