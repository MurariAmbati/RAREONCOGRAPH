import React, { useState, useMemo } from "react";
import { useSearchParams } from "react-router-dom";
import { FileSearch, BarChart3 } from "lucide-react";
import EvidenceTable from "@/components/evidence/EvidenceTable";
import EvidenceHeatmap from "@/components/charts/EvidenceHeatmap";
import EvidenceCard from "@/components/evidence/EvidenceCard";
import LoadingSpinner from "@/components/common/LoadingSpinner";
import ErrorBoundary from "@/components/common/ErrorBoundary";
import { useEvidence } from "@/api/hooks";
import type { Evidence, EvidenceTier, EvidenceSearchParams } from "@/api/types";

type ViewMode = "table" | "cards" | "heatmap";

/* ── Demo evidence entries ───────────────────────────────── */
const DEMO_EVIDENCE: Evidence[] = [
  { id: "ev-1", gene: "BRAF", variant: "V600E", drug: "Vemurafenib", disease: "Cholangiocarcinoma", tier: "I" as EvidenceTier, direction: "supports", significance: "Sensitizing", source: "CIViC", source_id: "EID1234", description: "BRAF V600E predicts sensitivity to vemurafenib in cholangiocarcinoma, supported by basket trial NCT01524978." },
  { id: "ev-2", gene: "FGFR2", variant: "Fusion", drug: "Pemigatinib", disease: "Cholangiocarcinoma", tier: "I" as EvidenceTier, direction: "supports", significance: "Sensitizing", source: "CIViC", source_id: "EID2345", description: "FGFR2 fusions are targetable with pemigatinib (Pemazyre), FDA-approved for cholangiocarcinoma." },
  { id: "ev-3", gene: "IDH1", variant: "R132C", drug: "Ivosidenib", disease: "Cholangiocarcinoma", tier: "I" as EvidenceTier, direction: "supports", significance: "Sensitizing", source: "CIViC", source_id: "EID3456", description: "IDH1 R132 mutations predict response to ivosidenib in advanced cholangiocarcinoma (ClarIDHy trial)." },
  { id: "ev-4", gene: "GNAQ", variant: "Q209L", drug: "Tebentafusp", disease: "Uveal Melanoma", tier: "I" as EvidenceTier, direction: "supports", significance: "Sensitizing", source: "CIViC", source_id: "EID4567", description: "Tebentafusp (Kimmtrak) in HLA-A*02:01+ uveal melanoma with GNAQ/GNA11 mutations." },
  { id: "ev-5", gene: "BAP1", variant: "Loss", drug: "EZH2 inhibitors", disease: "Mesothelioma", tier: "II" as EvidenceTier, direction: "supports", significance: "Sensitizing", source: "ClinVar", source_id: "CV789", description: "BAP1 loss creates EZH2 dependency in mesothelioma preclinical models." },
  { id: "ev-6", gene: "TP53", variant: "R273H", drug: "Mitotane + EDP", disease: "Adrenocortical Carcinoma", tier: "II" as EvidenceTier, direction: "supports", significance: "Resistance", source: "CIViC", source_id: "EID5678", description: "TP53 mutations associated with poor prognosis in ACC, standard of care remains mitotane." },
  { id: "ev-7", gene: "NF2", variant: "Truncating", drug: "FAK inhibitors", disease: "Mesothelioma", tier: "III" as EvidenceTier, direction: "supports", significance: "Sensitizing", source: "MetaKB", source_id: "MK901", description: "NF2 loss-of-function may confer sensitivity to FAK inhibitors in mesothelioma." },
  { id: "ev-8", gene: "SDHx", variant: "Germline", drug: "Temozolomide", disease: "Pheochromocytoma", tier: "II" as EvidenceTier, direction: "supports", significance: "Sensitizing", source: "CIViC", source_id: "EID6789", description: "SDH-deficient pheochromocytomas may respond to temozolomide + capecitabine." },
  { id: "ev-9", gene: "CTNNB1", variant: "S45F", drug: "Wnt inhibitors", disease: "Adrenocortical Carcinoma", tier: "III" as EvidenceTier, direction: "supports", significance: "Sensitizing", source: "MetaKB", source_id: "MK234", description: "CTNNB1 activating mutations suggest Wnt pathway dependence in ACC." },
  { id: "ev-10", gene: "SF3B1", variant: "R625H", drug: "Spliceosome inhibitors", disease: "Uveal Melanoma", tier: "III" as EvidenceTier, direction: "supports", significance: "Sensitizing", source: "ClinVar", source_id: "CV456", description: "SF3B1 mutations define a distinct UVM subtype with potential sensitivity to spliceosome inhibition." },
  { id: "ev-11", gene: "KRAS", variant: "G12D", drug: "Sotorasib", disease: "Cholangiocarcinoma", tier: "IV" as EvidenceTier, direction: "does_not_support", significance: "Resistance", source: "MetaKB", source_id: "MK567", description: "KRAS G12D is not targetable by sotorasib (G12C-specific); no approved therapy for G12D in CHOL." },
  { id: "ev-12", gene: "GTF2I", variant: "L424H", drug: "Checkpoint inhibitors", disease: "Thymoma", tier: "II" as EvidenceTier, direction: "supports", significance: "Sensitizing", source: "CIViC", source_id: "EID7890", description: "Thymomas with GTF2I mutations may respond to anti-PD1 therapy, but autoimmune risk is elevated." },
];

export default function EvidenceExplorer() {
  const [searchParams, setSearchParams] = useSearchParams();
  const [viewMode, setViewMode] = useState<ViewMode>("table");

  /* ── search filters from URL ───────────────────────── */
  const [geneInput, setGeneInput] = useState(searchParams.get("gene") ?? "");
  const [drugInput, setDrugInput] = useState(searchParams.get("drug") ?? "");
  const [diseaseInput, setDiseaseInput] = useState(searchParams.get("disease") ?? "");
  const [variantInput, setVariantInput] = useState(searchParams.get("variant") ?? "");
  const [tierInput, setTierInput] = useState<EvidenceTier | "">("");

  const params: EvidenceSearchParams = {
    gene: geneInput || undefined,
    drug: drugInput || undefined,
    disease: diseaseInput || undefined,
    variant: variantInput || undefined,
    tier: tierInput || undefined,
    page: 1,
    page_size: 200,
  };

  const { data, isLoading } = useEvidence(params);
  const liveItems = data?.items ?? [];
  const items = liveItems.length > 0 ? liveItems : DEMO_EVIDENCE;
  const isDemo = liveItems.length === 0;

  /* filter demo items client-side when in demo mode */
  const filteredItems = useMemo(() => {
    if (!isDemo) return items;
    return items.filter((e) => {
      if (geneInput && !e.gene?.toLowerCase().includes(geneInput.toLowerCase())) return false;
      if (drugInput && !e.drug?.toLowerCase().includes(drugInput.toLowerCase())) return false;
      if (diseaseInput && !e.disease?.toLowerCase().includes(diseaseInput.toLowerCase())) return false;
      if (variantInput && !e.variant?.toLowerCase().includes(variantInput.toLowerCase())) return false;
      if (tierInput && e.tier !== tierInput) return false;
      return true;
    });
  }, [items, isDemo, geneInput, drugInput, diseaseInput, variantInput, tierInput]);

  /* build heatmap cells */
  const heatmapCells = filteredItems
    .filter((e) => e.gene && e.drug)
    .map((e) => ({
      gene: e.gene!,
      drug: e.drug!,
      tier: e.tier,
      count: 1,
    }));

  /* aggregate heatmap counts */
  const cellMap = new Map<string, { gene: string; drug: string; tier: EvidenceTier; count: number }>();
  heatmapCells.forEach((c) => {
    const key = `${c.gene}::${c.drug}`;
    const existing = cellMap.get(key);
    if (existing) {
      existing.count++;
    } else {
      cellMap.set(key, { ...c });
    }
  });

  const handleApply = () => {
    const p = new URLSearchParams();
    if (geneInput) p.set("gene", geneInput);
    if (drugInput) p.set("drug", drugInput);
    if (diseaseInput) p.set("disease", diseaseInput);
    if (variantInput) p.set("variant", variantInput);
    setSearchParams(p);
  };

  return (
    <div className="flex flex-col gap-6">
      {/* header */}
      <div className="flex items-center justify-between flex-wrap gap-3">
        <h1 className="text-xl font-bold text-neutral-900 flex items-center gap-3">
          <FileSearch className="h-6 w-6 text-neutral-500" />
          Evidence Explorer
        </h1>
        <div className="flex gap-1 rounded-lg border border-neutral-200 bg-white p-0.5">
          {(["table", "cards", "heatmap"] as ViewMode[]).map((m) => (
            <button
              key={m}
              onClick={() => setViewMode(m)}
              className={`px-3 py-1.5 text-xs rounded-md font-medium capitalize transition-colors ${
                viewMode === m
                  ? "bg-neutral-900 text-white"
                  : "text-neutral-500 hover:text-neutral-900"
              }`}
            >
              {m === "heatmap" ? (
                <span className="flex items-center gap-1">
                  <BarChart3 className="h-3.5 w-3.5" /> Heatmap
                </span>
              ) : (
                m
              )}
            </button>
          ))}
        </div>
      </div>

      {/* filter bar */}
      <div className="card flex flex-wrap gap-3 items-end">
        <div>
          <label className="block text-xxs text-neutral-500 mb-1">Gene</label>
          <input
            value={geneInput}
            onChange={(e) => setGeneInput(e.target.value)}
            className="input-field w-32 text-xs"
            placeholder="e.g. BRAF"
          />
        </div>
        <div>
          <label className="block text-xxs text-neutral-500 mb-1">Variant</label>
          <input
            value={variantInput}
            onChange={(e) => setVariantInput(e.target.value)}
            className="input-field w-32 text-xs"
            placeholder="e.g. V600E"
          />
        </div>
        <div>
          <label className="block text-xxs text-neutral-500 mb-1">Drug</label>
          <input
            value={drugInput}
            onChange={(e) => setDrugInput(e.target.value)}
            className="input-field w-32 text-xs"
            placeholder="e.g. Vemurafenib"
          />
        </div>
        <div>
          <label className="block text-xxs text-neutral-500 mb-1">Disease</label>
          <input
            value={diseaseInput}
            onChange={(e) => setDiseaseInput(e.target.value)}
            className="input-field w-40 text-xs"
            placeholder="e.g. Melanoma"
          />
        </div>
        <div>
          <label className="block text-xxs text-neutral-500 mb-1">Tier</label>
          <select
            value={tierInput}
            onChange={(e) => setTierInput(e.target.value as EvidenceTier | "")}
            className="input-field w-24 text-xs"
          >
            <option value="">All</option>
            <option value="I">Tier I</option>
            <option value="II">Tier II</option>
            <option value="III">Tier III</option>
            <option value="IV">Tier IV</option>
          </select>
        </div>
        <button onClick={handleApply} className="btn-primary text-xs">
          Apply
        </button>
      </div>

      {/* results */}
      <ErrorBoundary>
        {isLoading && !isDemo ? (
          <LoadingSpinner message="Searching evidence…" />
        ) : (
          <>
            <div className="flex items-center gap-2">
              <p className="text-xs text-neutral-500">
                {data?.total ?? filteredItems.length} results
              </p>
              {isDemo && (
                <span className="text-xs font-medium text-neutral-500 bg-neutral-100 px-2 py-0.5 rounded-full">
                  Demo Data
                </span>
              )}
            </div>

            {viewMode === "table" && <EvidenceTable data={filteredItems} />}

            {viewMode === "cards" && (
              <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
                {filteredItems.slice(0, 60).map((ev) => (
                  <EvidenceCard key={ev.id} evidence={ev} />
                ))}
              </div>
            )}

            {viewMode === "heatmap" && (
              <div className="card overflow-auto">
                <h3 className="section-title mb-4">
                  Gene × Drug Evidence Landscape
                </h3>
                <EvidenceHeatmap data={[...cellMap.values()]} />
              </div>
            )}
          </>
        )}
      </ErrorBoundary>
    </div>
  );
}
