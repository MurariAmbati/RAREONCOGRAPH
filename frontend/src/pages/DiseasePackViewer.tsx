import React, { useState } from "react";
import {
  Package,
  ChevronRight,
  Dna,
  Pill,
  Network,
  FlaskConical,
  Layers,
} from "lucide-react";
import LoadingSpinner from "@/components/common/LoadingSpinner";
import ErrorBoundary from "@/components/common/ErrorBoundary";
import DataTable from "@/components/common/DataTable";
import TierBadge from "@/components/evidence/TierBadge";
import { useDiseasePackages, useDiseasePack } from "@/api/hooks";
import type { DiseasePack, DriverGene, Therapeutic, MolecularSubtype } from "@/api/types";
import type { Column } from "@/components/common/DataTable";

/* ── Demo disease packs ──────────────────────────────────── */
const DEMO_PACKS: DiseasePack[] = [
  { id: "acc", name: "Adrenocortical Carcinoma", oncotree_code: "ACC", description: "Rare endocrine malignancy arising from the adrenal cortex. Bimodal age distribution with peaks in children <5 and adults 40-50. Annual incidence ~0.7-2/million.", synonyms: ["ACC", "Adrenal cortical carcinoma"],
    driver_genes: [
      { gene: "TP53", role: "Tumor Suppressor", frequency: 0.25, tier: "II" as any },
      { gene: "CTNNB1", role: "Oncogene", frequency: 0.16, tier: "III" as any },
      { gene: "ZNRF3", role: "Tumor Suppressor", frequency: 0.21, tier: "III" as any },
      { gene: "IGF2", role: "Overexpressed", frequency: 0.85, tier: "III" as any },
    ],
    therapeutics: [
      { drug: "Mitotane", target: "Adrenal steroidogenesis", mechanism: "Adrenolytic", approval_status: "approved", tier: "I" as any },
      { drug: "EDP (Etoposide/Doxorubicin/Cisplatin)", target: "DNA", mechanism: "Combination chemotherapy", approval_status: "approved", tier: "I" as any },
      { drug: "Pembrolizumab", target: "PD-1", mechanism: "Checkpoint inhibitor", approval_status: "trial", tier: "III" as any },
    ],
    molecular_subtypes: [
      { name: "C1A - COC I (aggressive)", description: "High proliferation, TP53/RB pathway alterations, poor prognosis", defining_features: ["High Ki-67", "TP53 mutation", "Chromosomal instability"], prevalence: 0.35 },
      { name: "C1B - COC II (intermediate)", description: "Moderate steroidogenesis, mixed features", defining_features: ["CTNNB1 mutation", "Moderate CNA"], prevalence: 0.30 },
      { name: "C2 - COC III (indolent)", description: "Low proliferation, better prognosis, steroid-rich", defining_features: ["Low Ki-67", "IGF2 overexpression", "CIMP-high"], prevalence: 0.35 },
    ],
    analogs: [
      { disease_name: "Hepatocellular Carcinoma", oncotree_code: "HCC", similarity: 0.72, tier: "II" as any, rationale: "Shared CTNNB1/Wnt pathway activation and IGF signaling" },
      { disease_name: "Endometrial Carcinoma", oncotree_code: "UCEC", similarity: 0.65, tier: "III" as any, rationale: "Shared TP53 pathway and hormonal microenvironment" },
    ],
  },
  { id: "chol", name: "Cholangiocarcinoma", oncotree_code: "CHOL", description: "Malignancy of bile duct epithelium. Intrahepatic, perihilar, or distal subtypes. Rising global incidence, especially in Southeast Asia.", synonyms: ["CHOL", "Bile duct cancer"],
    driver_genes: [
      { gene: "FGFR2", role: "Oncogene", frequency: 0.15, tier: "I" as any },
      { gene: "IDH1", role: "Oncogene", frequency: 0.13, tier: "I" as any },
      { gene: "KRAS", role: "Oncogene", frequency: 0.22, tier: "II" as any },
      { gene: "BRAF", role: "Oncogene", frequency: 0.05, tier: "I" as any },
    ],
    therapeutics: [
      { drug: "Pemigatinib", target: "FGFR2", mechanism: "Kinase inhibitor", approval_status: "approved", tier: "I" as any },
      { drug: "Ivosidenib", target: "IDH1", mechanism: "Metabolic inhibitor", approval_status: "approved", tier: "I" as any },
      { drug: "Gemcitabine/Cisplatin", target: "DNA", mechanism: "Combination chemotherapy", approval_status: "approved", tier: "I" as any },
      { drug: "Durvalumab", target: "PD-L1", mechanism: "Checkpoint inhibitor", approval_status: "approved", tier: "I" as any },
    ],
    molecular_subtypes: [
      { name: "IDH-mutant", description: "Better prognosis, CIMP-high, targetable with ivosidenib", defining_features: ["IDH1/2 mutation", "CIMP-high", "Hypermethylation"], prevalence: 0.13 },
      { name: "FGFR2-rearranged", description: "Targetable with FGFR inhibitors, mostly intrahepatic", defining_features: ["FGFR2 fusion/rearrangement"], prevalence: 0.15 },
      { name: "KRAS-mutant", description: "Aggressive, limited targeted options", defining_features: ["KRAS G12/G13 mutations", "High CIN"], prevalence: 0.22 },
    ],
    analogs: [
      { disease_name: "Pancreatic Adenocarcinoma", oncotree_code: "PAAD", similarity: 0.81, tier: "II" as any, rationale: "Shared biliary/pancreatic embryological origin, KRAS pathway" },
      { disease_name: "Hepatocellular Carcinoma", oncotree_code: "HCC", similarity: 0.68, tier: "III" as any, rationale: "Shared liver microenvironment and IDH pathway" },
    ],
  },
  { id: "uvm", name: "Uveal Melanoma", oncotree_code: "UVM", description: "Most common primary intraocular malignancy in adults. Distinct from cutaneous melanoma with GNAQ/GNA11 driver mutations.", synonyms: ["UVM", "Ocular melanoma"],
    driver_genes: [
      { gene: "GNAQ", role: "Oncogene", frequency: 0.49, tier: "I" as any },
      { gene: "GNA11", role: "Oncogene", frequency: 0.45, tier: "I" as any },
      { gene: "BAP1", role: "Tumor Suppressor", frequency: 0.40, tier: "I" as any },
      { gene: "SF3B1", role: "Spliceosome", frequency: 0.18, tier: "II" as any },
    ],
    therapeutics: [
      { drug: "Tebentafusp", target: "gp100/CD3", mechanism: "Bispecific T-cell engager", approval_status: "approved", tier: "I" as any },
    ],
    molecular_subtypes: [
      { name: "Class 1 (SF3B1/EIF1AX)", description: "Low metastatic risk, better prognosis", defining_features: ["SF3B1 or EIF1AX mutation", "BAP1 wildtype", "Chromosome 3 disomy"], prevalence: 0.50 },
      { name: "Class 2 (BAP1-loss)", description: "High metastatic risk, liver tropism", defining_features: ["BAP1 loss", "Monosomy 3", "8q gain"], prevalence: 0.50 },
    ],
    analogs: [
      { disease_name: "Cutaneous Melanoma", oncotree_code: "SKCM", similarity: 0.45, tier: "III" as any, rationale: "Melanocyte origin but distinct driver landscape (GNAQ vs BRAF)" },
    ],
  },
  { id: "meso", name: "Mesothelioma", oncotree_code: "MESO", description: "Aggressive cancer of mesothelial surfaces, strongly associated with asbestos exposure. Pleural (85%) or peritoneal (15%).", synonyms: ["MESO", "Malignant mesothelioma"],
    driver_genes: [
      { gene: "BAP1", role: "Tumor Suppressor", frequency: 0.60, tier: "II" as any },
      { gene: "NF2", role: "Tumor Suppressor", frequency: 0.50, tier: "II" as any },
      { gene: "CDKN2A", role: "Tumor Suppressor", frequency: 0.70, tier: "II" as any },
    ],
    therapeutics: [
      { drug: "Nivolumab + Ipilimumab", target: "PD-1 + CTLA-4", mechanism: "Dual checkpoint blockade", approval_status: "approved", tier: "I" as any },
      { drug: "Pemetrexed/Cisplatin", target: "DNA", mechanism: "Antifolate + platinum", approval_status: "approved", tier: "I" as any },
    ],
    molecular_subtypes: [
      { name: "Epithelioid", description: "Best prognosis, responds to chemo + IO", defining_features: ["Epithelioid morphology"], prevalence: 0.60 },
      { name: "Sarcomatoid", description: "Worst prognosis, checkpoint inhibitor benefit", defining_features: ["Sarcomatoid morphology", "High TMB"], prevalence: 0.15 },
      { name: "Biphasic", description: "Mixed features, intermediate prognosis", defining_features: ["Mixed morphology"], prevalence: 0.25 },
    ],
    analogs: [
      { disease_name: "Ovarian Serous Carcinoma", oncotree_code: "HGSC", similarity: 0.77, tier: "II" as any, rationale: "Shared BAP1 pathway and mesothelial lineage" },
    ],
  },
  { id: "pcpg", name: "Pheochromocytoma & Paraganglioma", oncotree_code: "PCPG", description: "Neuroendocrine tumors of chromaffin cells. 40% hereditary (SDHx, RET, VHL, NF1).", synonyms: ["PCPG", "Pheo/Para"],
    driver_genes: [
      { gene: "SDHB", role: "Tumor Suppressor", frequency: 0.12, tier: "II" as any },
      { gene: "RET", role: "Oncogene", frequency: 0.10, tier: "I" as any },
      { gene: "VHL", role: "Tumor Suppressor", frequency: 0.15, tier: "II" as any },
    ],
    therapeutics: [
      { drug: "131I-MIBG", target: "Norepinephrine transporter", mechanism: "Radiopharmaceutical", approval_status: "approved", tier: "I" as any },
      { drug: "Temozolomide/Capecitabine", target: "DNA", mechanism: "Alkylating + antimetabolite", approval_status: "trial", tier: "II" as any },
    ],
    molecular_subtypes: [],
    analogs: [
      { disease_name: "Renal Clear Cell Carcinoma", oncotree_code: "KIRC", similarity: 0.69, tier: "II" as any, rationale: "Shared VHL/HIF pathway and pseudohypoxia" },
    ],
  },
  { id: "thym", name: "Thymoma & Thymic Carcinoma", oncotree_code: "THYM", description: "Rare thymic epithelial neoplasms. Thymomas are indolent; thymic carcinomas are aggressive.", synonyms: ["THYM", "Thymic epithelial tumor"],
    driver_genes: [
      { gene: "GTF2I", role: "Oncogene", frequency: 0.39, tier: "III" as any },
      { gene: "TP53", role: "Tumor Suppressor", frequency: 0.12, tier: "II" as any },
    ],
    therapeutics: [
      { drug: "CAP (Cisplatin/Doxo/Cyclo)", target: "DNA", mechanism: "Combination chemotherapy", approval_status: "approved", tier: "I" as any },
    ],
    molecular_subtypes: [],
    analogs: [
      { disease_name: "Lung Squamous Cell", oncotree_code: "LUSC", similarity: 0.58, tier: "III" as any, rationale: "Thymic carcinoma shares squamous features" },
    ],
  },
  { id: "ucs", name: "Uterine Carcinosarcoma", oncotree_code: "UCS", description: "Aggressive uterine malignancy with biphasic epithelial + mesenchymal components. High-grade, poor prognosis.", synonyms: ["UCS", "Malignant mixed Müllerian tumor"],
    driver_genes: [
      { gene: "TP53", role: "Tumor Suppressor", frequency: 0.91, tier: "II" as any },
      { gene: "PTEN", role: "Tumor Suppressor", frequency: 0.18, tier: "III" as any },
      { gene: "PIK3CA", role: "Oncogene", frequency: 0.15, tier: "III" as any },
    ],
    therapeutics: [
      { drug: "Carboplatin/Paclitaxel", target: "DNA/tubulin", mechanism: "Platinum + taxane", approval_status: "approved", tier: "I" as any },
    ],
    molecular_subtypes: [],
    analogs: [
      { disease_name: "High-Grade Serous Ovarian", oncotree_code: "HGSC", similarity: 0.74, tier: "II" as any, rationale: "TP53-driven, Müllerian origin, platinum sensitivity" },
    ],
  },
];

/* tag cloud helper */
const Tag: React.FC<{ label: string; color?: string }> = ({ label, color = "bg-neutral-100 text-neutral-600" }) => (
  <span className={`inline-block rounded px-2 py-0.5 text-xxs font-medium ${color}`}>{label}</span>
);

export default function DiseasePackViewer() {
  const { data: livePacks, isLoading: loadingPacks } = useDiseasePackages();
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const { data: livePack, isLoading: loadingPack } = useDiseasePack(selectedId ?? "");

  const packs = (livePacks ?? []).length > 0 ? livePacks : DEMO_PACKS;
  const pack = livePack ?? (selectedId ? DEMO_PACKS.find((p) => p.id === selectedId) ?? null : null);
  const isDemo = (livePacks ?? []).length === 0;

  /* tabs within the pack */
  type Tab = "overview" | "drivers" | "therapeutics" | "subtypes" | "analogs";
  const [activeTab, setActiveTab] = useState<Tab>("overview");

  /* ── columns for drivers table ───────────────── */
  const driverCols: Column<DriverGene>[] = [
    {
      key: "gene",
      header: "Gene",
      sortable: true,
      render: (r) => <span className="font-mono text-neutral-700">{r.gene}</span>,
    },
    { key: "role", header: "Role", sortable: true },
    { key: "frequency", header: "Freq %", sortable: true, render: (r) => `${(r.frequency * 100).toFixed(1)}%` },
    { key: "tier", header: "Tier", render: (r) => <TierBadge tier={r.tier} /> },
  ];

  /* ── columns for therapeutics table ────────────── */
  const theraCols: Column<Therapeutic>[] = [
    { key: "drug", header: "Drug", sortable: true },
    { key: "target", header: "Target", sortable: true },
    { key: "mechanism", header: "Mechanism" },
    { key: "approval_status", header: "Status", render: (r) => {
      const text = r.approval_status;
      const c = text === "approved" ? "text-neutral-900 font-semibold" : text === "trial" ? "text-neutral-500" : "text-neutral-400";
      return <span className={`capitalize ${c}`}>{text}</span>;
    }},
    { key: "tier", header: "Tier", render: (r) => <TierBadge tier={r.tier} /> },
  ];

  /* ── left list ────────────────────────────────── */
  const PackList = () => (
    <div className="flex flex-col gap-1 overflow-y-auto max-h-[calc(100vh-220px)]">
      {(packs ?? []).map((p: DiseasePack) => (
        <button
          key={p.id}
          onClick={() => { setSelectedId(p.id); setActiveTab("overview"); }}
          className={`flex items-center gap-3 rounded-lg px-3 py-2.5 text-left transition-colors ${
            selectedId === p.id
              ? "bg-neutral-100 border border-neutral-400"
              : "hover:bg-neutral-50 border border-transparent"
          }`}
        >
          <Package className={`h-4 w-4 flex-shrink-0 ${selectedId === p.id ? "text-neutral-900" : "text-neutral-400"}`} />
          <div className="min-w-0">
            <p className="text-sm font-medium text-neutral-900 truncate">{p.name}</p>
            <p className="text-xxs text-neutral-500 truncate">{p.oncotree_code}</p>
          </div>
          <ChevronRight className="ml-auto h-3.5 w-3.5 text-neutral-400 flex-shrink-0" />
        </button>
      ))}
    </div>
  );

  /* ── overview tab ──────────────────────────────── */
  const Overview = ({ p }: { p: DiseasePack }) => (
    <div className="grid gap-4 md:grid-cols-2">
      <div className="card flex flex-col gap-2">
        <h4 className="text-sm font-semibold text-neutral-700">Pack Info</h4>
        <p className="text-xs text-neutral-500 leading-relaxed">{p.description ?? "No description."}</p>
        <div className="flex flex-wrap gap-2 mt-2">
          <Tag label={p.oncotree_code ?? ""} color="bg-neutral-900 text-white" />
          {p.synonyms?.map((s, i) => <Tag key={i} label={s} />)}
        </div>
      </div>

      {/* stat cards */}
      {[
        { icon: Dna, label: "Driver Genes", count: p.driver_genes?.length ?? 0 },
        { icon: Pill, label: "Therapeutics", count: p.therapeutics?.length ?? 0 },
        { icon: FlaskConical, label: "Analogs", count: p.analogs?.length ?? 0 },
        { icon: Layers, label: "Subtypes", count: p.molecular_subtypes?.length ?? 0 },
      ].map(({ icon: Icon, label, count }) => (
        <div key={label} className="card flex items-center gap-3">
          <Icon className="h-5 w-5 text-neutral-500" />
          <div>
            <p className="text-lg font-bold text-neutral-900">{count}</p>
            <p className="text-xxs text-neutral-500">{label}</p>
          </div>
        </div>
      ))}
    </div>
  );

  /* ── subtypes list ─────────────────────────────── */
  const SubtypesList = ({ subtypes }: { subtypes: MolecularSubtype[] }) => (
    <div className="grid gap-4 md:grid-cols-2">
      {subtypes.map((s, i) => (
        <div key={i} className="card flex flex-col gap-2">
          <p className="text-sm font-semibold text-neutral-900">{s.name}</p>
          <p className="text-xs text-neutral-500">{s.description}</p>
          <div className="flex flex-wrap gap-1.5 mt-1">
            {s.defining_features?.map((f, j) => (
              <Tag key={j} label={f} color="bg-neutral-100 text-neutral-600" />
            ))}
          </div>
          <p className="text-xxs text-neutral-500 mt-1">
            Prevalence: {((s.prevalence ?? 0) * 100).toFixed(1)}%
          </p>
        </div>
      ))}
    </div>
  );

  /* ── analogs grid ──────────────────────────────── */
  const AnalogsList = ({ p }: { p: DiseasePack }) => (
    <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
      {(p.analogs ?? []).map((a, i) => (
        <div key={i} className="card flex flex-col gap-2">
          <div className="flex items-center justify-between">
            <p className="text-sm font-semibold text-neutral-900">{a.disease_name ?? a.oncotree_code}</p>
            <TierBadge tier={a.tier} size="sm" />
          </div>
          <Network className="h-4 w-4 text-neutral-400" />
          <p className="text-xs text-neutral-500">{a.rationale}</p>
          <div className="h-1.5 rounded-full bg-neutral-100 overflow-hidden mt-1">
            <div
              className="h-full rounded-full bg-neutral-900"
              style={{ width: `${(a.similarity ?? 0) * 100}%` }}
            />
          </div>
          <p className="text-xxs text-neutral-500">Similarity: {((a.similarity ?? 0) * 100).toFixed(0)}%</p>
        </div>
      ))}
    </div>
  );

  /* ── main ──────────────────────────────────────── */
  return (
    <div className="flex flex-col gap-6">
      <h1 className="text-xl font-bold text-neutral-900 flex items-center gap-3">
        <Package className="h-6 w-6 text-neutral-500" />
        Disease Packs
        {isDemo && <span className="ml-2 rounded-full bg-neutral-100 px-2 py-0.5 text-[10px] font-semibold text-neutral-500 ring-1 ring-neutral-300">Demo Data</span>}
      </h1>

      <ErrorBoundary>
        {loadingPacks ? (
          <LoadingSpinner message="Loading disease packs…" />
        ) : (
          <div className="flex gap-6">
            {/* sidebar list */}
            <div className="w-72 flex-shrink-0 card max-h-[calc(100vh-200px)] overflow-hidden">
              <p className="text-xs text-neutral-500 mb-3 px-1">{(packs ?? []).length} packs</p>
              <PackList />
            </div>

            {/* detail pane */}
            <div className="flex-1 min-w-0">
              {!selectedId ? (
                <div className="card flex flex-col items-center justify-center py-16 text-neutral-500">
                  <Package className="h-10 w-10 mb-3 opacity-30" />
                  <p className="text-sm">Select a disease pack to view details</p>
                </div>
              ) : (loadingPack && !isDemo) ? (
                <LoadingSpinner message="Loading pack…" />
              ) : pack ? (
                <>
                  <h2 className="text-lg font-bold text-neutral-900 mb-4">{pack.name}</h2>

                  {/* tabs */}
                  <div className="flex gap-1 mb-5 border-b border-neutral-200 pb-px">
                    {(["overview", "drivers", "therapeutics", "subtypes", "analogs"] as Tab[]).map((t) => (
                      <button
                        key={t}
                        onClick={() => setActiveTab(t)}
                        className={`px-3 py-2 text-xs font-medium capitalize rounded-t-md transition-colors ${
                          activeTab === t
                            ? "text-neutral-900 border-b-2 border-neutral-900"
                            : "text-neutral-500 hover:text-neutral-700"
                        }`}
                      >
                        {t}
                      </button>
                    ))}
                  </div>

                  {activeTab === "overview" && <Overview p={pack} />}
                  {activeTab === "drivers" && (
                    <DataTable<DriverGene>
                      columns={driverCols}
                      data={pack.driver_genes ?? []}
                      pageSize={15}
                      searchable
                    />
                  )}
                  {activeTab === "therapeutics" && (
                    <DataTable<Therapeutic>
                      columns={theraCols}
                      data={pack.therapeutics ?? []}
                      pageSize={15}
                      searchable
                    />
                  )}
                  {activeTab === "subtypes" && (
                    <SubtypesList subtypes={pack.molecular_subtypes ?? []} />
                  )}
                  {activeTab === "analogs" && <AnalogsList p={pack} />}
                </>
              ) : null}
            </div>
          </div>
        )}
      </ErrorBoundary>
    </div>
  );
}
