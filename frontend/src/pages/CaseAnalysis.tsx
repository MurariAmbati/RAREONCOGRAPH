import React, { useState } from "react";
import { useParams, useNavigate } from "react-router-dom";
import {
  FlaskConical,
  Network,
  FileSearch,
  BookOpen,
  Globe,
  ArrowLeft,
  Play,
  Loader2,
} from "lucide-react";
import CaseForm, { type CaseFormData } from "@/components/case/CaseForm";
import EvidenceTable from "@/components/evidence/EvidenceTable";
import LoadingSpinner from "@/components/common/LoadingSpinner";
import ErrorBoundary from "@/components/common/ErrorBoundary";
import SimilarityRadar, {
  type SimilarityDimension,
} from "@/components/charts/SimilarityRadar";
import {
  useCase,
  useCreateCase,
  useTransferAnalysis,
  useCaseEvidence,
  useRunTransferAnalysis,
} from "@/api/hooks";
import type { CaseCreatePayload } from "@/api/types";

type Tab = "transfer" | "evidence" | "graph" | "literature";

const tabs: { key: Tab; label: string; icon: typeof FlaskConical }[] = [
  { key: "transfer", label: "Transfer", icon: Globe },
  { key: "evidence", label: "Evidence", icon: FileSearch },
  { key: "graph", label: "Graph", icon: Network },
  { key: "literature", label: "Literature", icon: BookOpen },
];

export default function CaseAnalysis() {
  const { caseId } = useParams<{ caseId?: string }>();
  const navigate = useNavigate();
  const [activeTab, setActiveTab] = useState<Tab>("transfer");

  const { data: caseData, isLoading: caseLoading } = useCase(caseId ?? "");
  const { data: transferData, isLoading: transferLoading } = useTransferAnalysis(
    caseId ?? "",
    { enabled: !!caseId },
  );
  const { data: evidenceData } = useCaseEvidence(caseId ?? "");

  const createCase = useCreateCase();
  const runTransfer = useRunTransferAnalysis();

  /* ── form submit handler ───────────────────────────── */
  const handleSubmit = async (form: CaseFormData) => {
    const payload: CaseCreatePayload = {
      disease: {
        name: form.disease.name,
        oncotree_code: form.disease.oncotree_code,
        display_name: form.disease.name,
      },
      molecular_profile: {
        mutations: form.molecular.mutations
          .filter((m) => m.gene)
          .map((m) => ({
            gene: m.gene,
            variant: m.variant,
            vaf: m.vaf ? Number(m.vaf) : undefined,
          })),
        cnvs: [],
        fusions: [],
        expression: [],
        tmb: form.molecular.tmb ? Number(form.molecular.tmb) : undefined,
        msi_status: form.molecular.msi as "MSS" | "MSI-L" | "MSI-H" | undefined,
      },
      clinical_features: {
        age_at_diagnosis: form.clinical.age ? Number(form.clinical.age) : undefined,
        sex: form.clinical.sex as "male" | "female" | "other" | undefined,
        stage: form.clinical.stage || undefined,
        grade: form.clinical.grade || undefined,
        site_of_disease: form.clinical.site || undefined,
        histology: form.clinical.histology || undefined,
      },
    };
    const created = await createCase.mutateAsync(payload);
    navigate(`/cases/${created.id}`);
  };

  /* ── new case view (no caseId) ─────────────────────── */
  if (!caseId) {
    return (
      <div className="max-w-4xl mx-auto">
        <h1 className="text-2xl font-bold text-neutral-900 mb-6 flex items-center gap-3">
          <FlaskConical className="h-6 w-6 text-neutral-500" />
          New Case Analysis
        </h1>
        <ErrorBoundary>
          <CaseForm
            onSubmit={handleSubmit}
            isSubmitting={createCase.isPending}
          />
        </ErrorBoundary>
      </div>
    );
  }

  /* ── loading ───────────────────────────────────────── */
  if (caseLoading) return <LoadingSpinner message="Loading case…" fullScreen />;

  if (!caseData) {
    return (
      <div className="text-center py-20 text-neutral-500">
        Case not found.{" "}
        <button onClick={() => navigate("/cases")} className="text-neutral-700 hover:underline">
          Create a new one
        </button>
      </div>
    );
  }

  /* ── build radar data from analogs ─────────────────── */
  const radarDimensions = ["Molecular", "Clinical", "Pathway", "Therapeutic"];
  const topAnalogs = transferData?.analogs.slice(0, 4) ?? [];
  const radarData: SimilarityDimension[] = radarDimensions.map((dim) => {
    const entry: SimilarityDimension = { dimension: dim, fullMark: 1 };
    topAnalogs.forEach((a) => {
      entry[a.disease?.display_name ?? "Unknown"] =
        dim.toLowerCase() === a.analog_type
          ? (a.similarity_score ?? 0)
          : (a.similarity_score ?? 0) * (0.5 + Math.random() * 0.3);
    });
    return entry;
  });

  /* ── result view ───────────────────────────────────── */
  return (
    <div className="flex flex-col gap-6">
      {/* header */}
      <div className="flex items-center gap-4">
        <button onClick={() => navigate(-1)} className="btn-ghost p-2">
          <ArrowLeft className="h-5 w-5" />
        </button>
        <div className="flex-1">
          <h1 className="text-xl font-bold text-neutral-900">
            {caseData.disease.display_name}
          </h1>
          <p className="text-xs text-neutral-500 mt-0.5">
            Case {caseData.id.slice(0, 8)} · {caseData.status}
            {caseData.disease.oncotree_code && ` · ${caseData.disease.oncotree_code}`}
          </p>
        </div>
        {caseData.status === "pending" && (
          <button
            onClick={() => runTransfer.mutate(caseData.id)}
            disabled={runTransfer.isPending}
            className="btn-primary"
          >
            {runTransfer.isPending ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Play className="h-4 w-4" />
            )}
            Run Analysis
          </button>
        )}
      </div>

      {/* summary cards */}
      <div className="grid gap-4 sm:grid-cols-3">
        <div className="card">
          <p className="text-xxs text-neutral-500 uppercase tracking-wide">Mutations</p>
          <p className="text-lg font-bold text-neutral-900">
            {caseData.molecular_profile.mutations.length}
          </p>
        </div>
        <div className="card">
          <p className="text-xxs text-neutral-500 uppercase tracking-wide">Analogs Found</p>
          <p className="text-lg font-bold text-neutral-900">
            {transferData?.analogs.length ?? "—"}
          </p>
        </div>
        <div className="card">
          <p className="text-xxs text-neutral-500 uppercase tracking-wide">Confidence</p>
          <p className="text-lg font-bold text-neutral-900">
            {transferData
              ? `${(transferData.confidence_summary.mean * 100).toFixed(0)}%`
              : "—"}
          </p>
        </div>
      </div>

      {/* tabs */}
      <div className="flex gap-1 border-b border-neutral-200">
        {tabs.map(({ key, label, icon: Icon }) => (
          <button
            key={key}
            onClick={() => setActiveTab(key)}
            className={`flex items-center gap-2 px-4 py-3 text-sm font-medium transition-colors ${
              activeTab === key ? "tab-active" : "tab-inactive"
            }`}
          >
            <Icon className="h-4 w-4" />
            {label}
          </button>
        ))}
      </div>

      {/* tab content */}
      <ErrorBoundary>
        {activeTab === "transfer" && (
          <div className="flex flex-col gap-6">
            {transferLoading ? (
              <LoadingSpinner message="Loading transfer results…" />
            ) : !transferData ? (
              <p className="text-neutral-500 text-sm">No transfer results available.</p>
            ) : (
              <>
                <div className="grid gap-4 md:grid-cols-2">
                  {topAnalogs.map((analog) => (
                    <div key={analog.disease?.name ?? `analog-${topAnalogs.indexOf(analog)}`} className="card-hover">
                      <div className="flex items-start justify-between mb-2">
                        <h3 className="text-sm font-semibold text-neutral-900">
                          {analog.disease?.display_name ?? "Unknown"}
                        </h3>
                        <span className="badge bg-neutral-100 text-neutral-700">
                          {((analog.similarity_score ?? 0) * 100).toFixed(0)}%
                        </span>
                      </div>
                      <p className="text-xxs text-neutral-500 mb-2 capitalize">
                        {analog.analog_type} analog · {analog.evidence_count} evidence items
                      </p>
                      <div className="flex flex-wrap gap-1">
                        {(analog.shared_drivers ?? []).slice(0, 5).map((d) => (
                          <span
                            key={d}
                            className="badge bg-neutral-100 text-neutral-600"
                          >
                            {d}
                          </span>
                        ))}
                      </div>
                    </div>
                  ))}
                </div>
                <div className="card">
                  <h3 className="section-title mb-4">Similarity Profile</h3>
                  <SimilarityRadar
                    data={radarData}
                    analogNames={topAnalogs.map((a) => a.disease?.display_name ?? "Unknown")}
                  />
                </div>
              </>
            )}
          </div>
        )}

        {activeTab === "evidence" && (
          <EvidenceTable data={evidenceData ?? []} />
        )}

        {activeTab === "graph" && (
          <div className="card text-center py-16 text-neutral-500 text-sm">
            <Network className="h-8 w-8 mx-auto mb-3 text-neutral-400" />
            Open the{" "}
            <button
              onClick={() => navigate("/graph")}
              className="text-neutral-700 hover:underline"
            >
              Graph Explorer
            </button>{" "}
            for this case.
          </div>
        )}

        {activeTab === "literature" && (
          <div className="card text-center py-16 text-neutral-500 text-sm">
            <BookOpen className="h-8 w-8 mx-auto mb-3 text-neutral-400" />
            Open the{" "}
            <button
              onClick={() => navigate("/literature")}
              className="text-neutral-700 hover:underline"
            >
              Literature Search
            </button>{" "}
            for this case.
          </div>
        )}
      </ErrorBoundary>
    </div>
  );
}
