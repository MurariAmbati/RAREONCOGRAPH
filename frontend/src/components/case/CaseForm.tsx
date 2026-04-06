import React, { useState } from "react";
import {
  Dna,
  FlaskConical,
  Microscope,
  User,
  ChevronRight,
  ChevronLeft,
  Plus,
  Trash2,
} from "lucide-react";

interface CaseFormProps {
  onSubmit: (data: CaseFormData) => void;
  isSubmitting?: boolean;
}

export interface CaseFormData {
  disease: { name: string; oncotree_code: string };
  clinical: {
    age: string;
    sex: string;
    stage: string;
    grade: string;
    site: string;
    histology: string;
    prior_treatments: string[];
  };
  molecular: {
    mutations: { gene: string; variant: string; vaf: string }[];
    cnvs: { gene: string; type: string }[];
    fusions: { gene5: string; gene3: string }[];
    expression: { gene: string; zscore: string }[];
    tmb: string;
    msi: string;
  };
}

const steps = [
  { key: "patient" as const, label: "Diagnosis", icon: User },
  { key: "clinical" as const, label: "Clinical", icon: Microscope },
  { key: "molecular" as const, label: "Molecular", icon: Dna },
  { key: "review" as const, label: "Review", icon: FlaskConical },
];

const defaultForm: CaseFormData = {
  disease: { name: "", oncotree_code: "" },
  clinical: {
    age: "",
    sex: "",
    stage: "",
    grade: "",
    site: "",
    histology: "",
    prior_treatments: [],
  },
  molecular: {
    mutations: [{ gene: "", variant: "", vaf: "" }],
    cnvs: [],
    fusions: [],
    expression: [],
    tmb: "",
    msi: "",
  },
};

export default function CaseForm({ onSubmit, isSubmitting }: CaseFormProps) {
  const [step, setStep] = useState(0);
  const [form, setForm] = useState<CaseFormData>(defaultForm);

  const updateDisease = (field: keyof CaseFormData["disease"], value: string) =>
    setForm((f) => ({ ...f, disease: { ...f.disease, [field]: value } }));

  const updateClinical = (field: keyof CaseFormData["clinical"], value: string) =>
    setForm((f) => ({ ...f, clinical: { ...f.clinical, [field]: value } }));

  const canNext = () => {
    if (step === 0) return form.disease.name.length > 0;
    return true;
  };

  const handleSubmit = () => {
    onSubmit(form);
  };

  /* ── Step renderers ────────────────────────────────── */
  const renderDiagnosis = () => (
    <div className="grid gap-4 md:grid-cols-2">
      <div>
        <label className="block text-xs font-medium text-neutral-500 mb-1">
          Disease / Cancer Type *
        </label>
        <input
          value={form.disease.name}
          onChange={(e) => updateDisease("name", e.target.value)}
          className="input-field"
          placeholder="e.g. Alveolar Soft Part Sarcoma"
        />
      </div>
      <div>
        <label className="block text-xs font-medium text-neutral-500 mb-1">
          OncoTree Code
        </label>
        <input
          value={form.disease.oncotree_code}
          onChange={(e) => updateDisease("oncotree_code", e.target.value)}
          className="input-field"
          placeholder="e.g. ASPS"
        />
      </div>
    </div>
  );

  const renderClinical = () => (
    <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
      <div>
        <label className="block text-xs font-medium text-neutral-500 mb-1">
          Age at Diagnosis
        </label>
        <input
          value={form.clinical.age}
          onChange={(e) => updateClinical("age", e.target.value)}
          className="input-field"
          type="number"
          placeholder="e.g. 34"
        />
      </div>
      <div>
        <label className="block text-xs font-medium text-neutral-500 mb-1">Sex</label>
        <select
          value={form.clinical.sex}
          onChange={(e) => updateClinical("sex", e.target.value)}
          className="input-field"
        >
          <option value="">Select…</option>
          <option value="male">Male</option>
          <option value="female">Female</option>
          <option value="other">Other</option>
        </select>
      </div>
      <div>
        <label className="block text-xs font-medium text-neutral-500 mb-1">Stage</label>
        <input
          value={form.clinical.stage}
          onChange={(e) => updateClinical("stage", e.target.value)}
          className="input-field"
          placeholder="e.g. IIIA"
        />
      </div>
      <div>
        <label className="block text-xs font-medium text-neutral-500 mb-1">Grade</label>
        <input
          value={form.clinical.grade}
          onChange={(e) => updateClinical("grade", e.target.value)}
          className="input-field"
          placeholder="e.g. High"
        />
      </div>
      <div>
        <label className="block text-xs font-medium text-neutral-500 mb-1">
          Site of Disease
        </label>
        <input
          value={form.clinical.site}
          onChange={(e) => updateClinical("site", e.target.value)}
          className="input-field"
          placeholder="e.g. Thigh"
        />
      </div>
      <div>
        <label className="block text-xs font-medium text-neutral-500 mb-1">
          Histology
        </label>
        <input
          value={form.clinical.histology}
          onChange={(e) => updateClinical("histology", e.target.value)}
          className="input-field"
          placeholder="e.g. Epithelioid"
        />
      </div>
    </div>
  );

  const renderMolecular = () => (
    <div className="flex flex-col gap-6">
      {/* Mutations */}
      <div>
        <div className="flex items-center justify-between mb-2">
          <h4 className="text-sm font-semibold text-neutral-700">Mutations</h4>
          <button
            onClick={() =>
              setForm((f) => ({
                ...f,
                molecular: {
                  ...f.molecular,
                  mutations: [
                    ...f.molecular.mutations,
                    { gene: "", variant: "", vaf: "" },
                  ],
                },
              }))
            }
            className="btn-ghost text-xs"
          >
            <Plus className="h-3 w-3" /> Add
          </button>
        </div>
        {form.molecular.mutations.map((m, i) => (
          <div key={i} className="flex gap-2 mb-2">
            <input
              value={m.gene}
              onChange={(e) => {
                const muts = [...form.molecular.mutations];
                muts[i] = { ...muts[i], gene: e.target.value };
                setForm((f) => ({ ...f, molecular: { ...f.molecular, mutations: muts } }));
              }}
              className="input-field flex-1"
              placeholder="Gene (e.g. BRAF)"
            />
            <input
              value={m.variant}
              onChange={(e) => {
                const muts = [...form.molecular.mutations];
                muts[i] = { ...muts[i], variant: e.target.value };
                setForm((f) => ({ ...f, molecular: { ...f.molecular, mutations: muts } }));
              }}
              className="input-field flex-1"
              placeholder="Variant (e.g. V600E)"
            />
            <input
              value={m.vaf}
              onChange={(e) => {
                const muts = [...form.molecular.mutations];
                muts[i] = { ...muts[i], vaf: e.target.value };
                setForm((f) => ({ ...f, molecular: { ...f.molecular, mutations: muts } }));
              }}
              className="input-field w-24"
              placeholder="VAF"
              type="number"
              step="0.01"
            />
            <button
              onClick={() => {
                const muts = form.molecular.mutations.filter((_, j) => j !== i);
                setForm((f) => ({ ...f, molecular: { ...f.molecular, mutations: muts } }));
              }}
              className="btn-ghost text-neutral-400 p-1"
            >
              <Trash2 className="h-4 w-4" />
            </button>
          </div>
        ))}
      </div>

      {/* TMB + MSI */}
      <div className="grid gap-4 md:grid-cols-2">
        <div>
          <label className="block text-xs font-medium text-neutral-500 mb-1">
            Tumor Mutational Burden
          </label>
          <input
            value={form.molecular.tmb}
            onChange={(e) =>
              setForm((f) => ({
                ...f,
                molecular: { ...f.molecular, tmb: e.target.value },
              }))
            }
            className="input-field"
            placeholder="e.g. 12.5"
            type="number"
          />
        </div>
        <div>
          <label className="block text-xs font-medium text-neutral-500 mb-1">
            MSI Status
          </label>
          <select
            value={form.molecular.msi}
            onChange={(e) =>
              setForm((f) => ({
                ...f,
                molecular: { ...f.molecular, msi: e.target.value },
              }))
            }
            className="input-field"
          >
            <option value="">Unknown</option>
            <option value="MSS">MSS</option>
            <option value="MSI-L">MSI-L</option>
            <option value="MSI-H">MSI-H</option>
          </select>
        </div>
      </div>
    </div>
  );

  const renderReview = () => (
    <div className="grid gap-6 md:grid-cols-2">
      <div className="card">
        <h4 className="text-sm font-semibold text-neutral-700 mb-2">Diagnosis</h4>
        <p className="text-sm text-neutral-700">{form.disease.name || "—"}</p>
        <p className="text-xs text-neutral-500 mt-1">
          Code: {form.disease.oncotree_code || "—"}
        </p>
      </div>
      <div className="card">
        <h4 className="text-sm font-semibold text-neutral-700 mb-2">Clinical</h4>
        <p className="text-xs text-neutral-500">
          Age: {form.clinical.age || "—"} · Sex: {form.clinical.sex || "—"} · Stage:{" "}
          {form.clinical.stage || "—"}
        </p>
      </div>
      <div className="card md:col-span-2">
        <h4 className="text-sm font-semibold text-neutral-700 mb-2">Molecular</h4>
        <p className="text-xs text-neutral-500">
          {form.molecular.mutations.filter((m) => m.gene).length} mutation(s),{" "}
          {form.molecular.cnvs.length} CNV(s), {form.molecular.fusions.length} fusion(s)
        </p>
        {form.molecular.tmb && (
          <p className="text-xs text-neutral-500 mt-1">TMB: {form.molecular.tmb}</p>
        )}
      </div>
    </div>
  );

  const renderStep = () => {
    switch (step) {
      case 0: return renderDiagnosis();
      case 1: return renderClinical();
      case 2: return renderMolecular();
      case 3: return renderReview();
      default: return null;
    }
  };

  return (
    <div className="flex flex-col gap-6">
      {/* stepper */}
      <div className="flex items-center gap-2">
        {steps.map((s, i) => (
          <React.Fragment key={s.key}>
            <button
              onClick={() => i <= step && setStep(i)}
              className={`flex items-center gap-2 rounded-lg px-3 py-2 text-xs font-medium transition-colors ${
                i === step
                  ? "bg-neutral-100 text-neutral-900"
                  : i < step
                    ? "text-neutral-600 hover:bg-neutral-50"
                    : "text-neutral-400"
              }`}
            >
              <s.icon className="h-4 w-4" />
              {s.label}
            </button>
            {i < steps.length - 1 && (
              <ChevronRight className="h-4 w-4 text-neutral-400" />
            )}
          </React.Fragment>
        ))}
      </div>

      {/* step content */}
      <div className="card animate-in">{renderStep()}</div>

      {/* nav buttons */}
      <div className="flex items-center justify-between">
        <button
          onClick={() => setStep((s) => s - 1)}
          disabled={step === 0}
          className="btn-secondary disabled:opacity-30"
        >
          <ChevronLeft className="h-4 w-4" /> Back
        </button>
        {step < steps.length - 1 ? (
          <button
            onClick={() => setStep((s) => s + 1)}
            disabled={!canNext()}
            className="btn-primary"
          >
            Next <ChevronRight className="h-4 w-4" />
          </button>
        ) : (
          <button
            onClick={handleSubmit}
            disabled={isSubmitting}
            className="btn-primary"
          >
            {isSubmitting ? "Submitting…" : "Submit Case"}
          </button>
        )}
      </div>
    </div>
  );
}
