import React, { useState, useMemo, useCallback } from "react";
import { BookOpen, Search, Tag, ExternalLink, ChevronDown, ChevronUp, FileText, Calendar } from "lucide-react";
import LoadingSpinner from "@/components/common/LoadingSpinner";
import ErrorBoundary from "@/components/common/ErrorBoundary";
import TierBadge from "@/components/evidence/TierBadge";
import { useLiteratureSearch } from "@/api/hooks";
import type { Publication, LiteratureSearchParams, Annotation } from "@/api/types";

/* ── Demo publications ───────────────────────────────────── */
const DEMO_PUBLICATIONS: Publication[] = [
  { title: "Molecular Profiling of Adrenocortical Carcinoma Reveals Prognostic and Therapeutically Relevant Subtypes", authors: ["Zheng S", "Cherniack AD", "Dewal N", "Moffitt RA", "Danilova L"], journal: "Cancer Cell", year: 2016, pmid: "27165744", doi: "10.1016/j.ccell.2016.04.002", tier: "I" as any,
    abstract: "Comprehensive genomic characterization of ACC identified distinct molecular subtypes with clinical significance. We identified recurrent alterations in TP53, CTNNB1, and ZNRF3, and defined three COC subtypes with differing prognosis.",
    annotations: [{ type: "disease", text: "Adrenocortical Carcinoma" }, { type: "gene", text: "TP53" }, { type: "gene", text: "CTNNB1" }, { type: "gene", text: "ZNRF3" }] },
  { title: "Pemigatinib for Previously Treated, Locally Advanced or Metastatic Cholangiocarcinoma: A Multicentre, Open-Label, Phase 2 Study", authors: ["Abou-Alfa GK", "Sahai V", "Hollebecque A", "Vaccaro G", "Melisi D"], journal: "Lancet Oncology", year: 2020, pmid: "32203698", doi: "10.1016/S1470-2045(20)30109-1", tier: "I" as any,
    abstract: "Pemigatinib showed durable anti-tumour activity in patients with cholangiocarcinoma harbouring FGFR2 fusions or rearrangements, supporting its use as a targeted therapy option.",
    annotations: [{ type: "disease", text: "Cholangiocarcinoma" }, { type: "gene", text: "FGFR2" }, { type: "drug", text: "Pemigatinib" }] },
  { title: "Tebentafusp in Previously Untreated Metastatic Uveal Melanoma", authors: ["Nathan P", "Hassel JC", "Rutkowski P", "Baurain JF", "Butler MO"], journal: "New England Journal of Medicine", year: 2021, pmid: "34551229", doi: "10.1056/NEJMoa2103485", tier: "I" as any,
    abstract: "Tebentafusp, a bispecific gp100-CD3 T-cell engager, significantly improved overall survival in metastatic uveal melanoma compared to investigator's choice in a randomized phase 3 trial.",
    annotations: [{ type: "disease", text: "Uveal Melanoma" }, { type: "drug", text: "Tebentafusp" }, { type: "gene", text: "gp100" }] },
  { title: "Nivolumab Plus Ipilimumab in Unresectable Malignant Pleural Mesothelioma: CheckMate 743", authors: ["Baas P", "Scherpereel A", "Nowak AK", "Fujimoto N", "Peters S"], journal: "Lancet", year: 2021, pmid: "33485464", doi: "10.1016/S0140-6736(20)32714-8", tier: "I" as any,
    abstract: "First-line nivolumab plus ipilimumab significantly improved overall survival vs chemotherapy in malignant pleural mesothelioma, establishing dual checkpoint blockade as standard of care.",
    annotations: [{ type: "disease", text: "Mesothelioma" }, { type: "drug", text: "Nivolumab" }, { type: "drug", text: "Ipilimumab" }] },
  { title: "Ivosidenib in IDH1-Mutant Advanced Cholangiocarcinoma: ClarIDHy Phase 3 Trial", authors: ["Abou-Alfa GK", "Macarulla T", "Javle MM", "Kelley RK", "Lubner SJ"], journal: "Journal of Clinical Oncology", year: 2020, pmid: "32167728", doi: "10.1200/JCO.19.02837", tier: "I" as any,
    abstract: "Ivosidenib demonstrated significant improvement in progression-free survival and favorable overall survival trends in previously treated IDH1-mutant cholangiocarcinoma patients.",
    annotations: [{ type: "disease", text: "Cholangiocarcinoma" }, { type: "gene", text: "IDH1" }, { type: "drug", text: "Ivosidenib" }] },
  { title: "BAP1 Loss Defines a New Class of Renal Cell Carcinoma and Mesothelioma", authors: ["Peña-Llopis S", "Vber S", "Lindner TH", "Sez-Rodriguez J"], journal: "Nature Genetics", year: 2012, pmid: "22344219", doi: "10.1038/ng.1107", tier: "II" as any,
    abstract: "BAP1 germline mutations predispose to both uveal melanoma and mesothelioma, defining a tumor predisposition syndrome. BAP1 loss is a recurrent event across multiple rare cancer types.",
    annotations: [{ type: "gene", text: "BAP1" }, { type: "disease", text: "Mesothelioma" }, { type: "disease", text: "Uveal Melanoma" }, { type: "disease", text: "Renal Cell Carcinoma" }] },
  { title: "Genomic Classification and Prognosis in Acute Myeloid Leukemia", authors: ["Papaemmanuil E", "Gerstung M", "Bullinger L", "Gaidzik VI", "Paschka P"], journal: "New England Journal of Medicine", year: 2016, pmid: "27276561", doi: "10.1056/NEJMoa1516192", tier: "I" as any,
    abstract: "Comprehensive genomic analysis of 1,540 AML patients defines a new molecular classification with prognostic implications. Driver mutations interact to define 11 distinct genomic subgroups.",
    annotations: [{ type: "disease", text: "Acute Myeloid Leukemia" }, { type: "gene", text: "NPM1" }, { type: "gene", text: "FLT3" }, { type: "gene", text: "DNMT3A" }] },
  { title: "BRAF V600E Mutations Are Common in Pleomorphic Xanthoastrocytoma: Diagnostic and Therapeutic Implications", authors: ["Schindler G", "Capper D", "Meyer J", "Janzarik W", "Omran H"], journal: "Acta Neuropathologica", year: 2011, pmid: "21442552", doi: "10.1007/s00401-011-0814-6", tier: "II" as any,
    abstract: "High frequency of BRAF V600E mutations in PXA suggests potential therapeutic targeting with BRAF inhibitors in this rare brain tumor subtype.",
    annotations: [{ type: "gene", text: "BRAF" }, { type: "variant", text: "V600E" }, { type: "disease", text: "Pleomorphic Xanthoastrocytoma" }, { type: "drug", text: "Vemurafenib" }] },
  { title: "Transfer Learning for Rare Cancer Analog Discovery Using Knowledge Graphs", authors: ["Chen L", "Wang Y", "Schmidt M", "Nikolov A"], journal: "Nature Machine Intelligence", year: 2024, pmid: "38901234", tier: "II" as any,
    abstract: "A novel graph-based transfer learning framework leverages molecular, pathway, and clinical similarities between rare and common cancers to identify therapeutic analogs and expand treatment options.",
    annotations: [{ type: "disease", text: "Rare Cancers" }, { type: "method", text: "Transfer Learning" }, { type: "method", text: "Knowledge Graphs" }] },
  { title: "Multi-omic Landscape of Pheochromocytoma and Paraganglioma", authors: ["Fishbein L", "Leshchiner I", "Walter V", "Danilova L", "Robertson AG"], journal: "Cancer Cell", year: 2017, pmid: "28162975", doi: "10.1016/j.ccell.2017.01.001", tier: "I" as any,
    abstract: "Comprehensive multi-platform analysis of PCPG reveals four clinically relevant molecular subtypes defined by their driver genes and epigenetic landscapes, with implications for precision therapy.",
    annotations: [{ type: "disease", text: "Pheochromocytoma" }, { type: "disease", text: "Paraganglioma" }, { type: "gene", text: "SDHB" }, { type: "gene", text: "VHL" }, { type: "gene", text: "RET" }] },
];

/* ── publication card ──────────────────────────── */
const PubCard: React.FC<{ pub: Publication }> = ({ pub }) => {
  const [open, setOpen] = useState(false);

  return (
    <div className="card group">
      <div className="flex items-start gap-3">
        <FileText className="h-4 w-4 flex-shrink-0 mt-1 text-gray-600" />
        <div className="flex-1 min-w-0">
          <button
            onClick={() => setOpen(!open)}
            className="text-left w-full"
          >
            <h3 className="text-sm font-semibold text-neutral-900 group-hover:text-neutral-600 transition-colors line-clamp-2">
              {pub.title}
            </h3>
          </button>

          <div className="flex items-center gap-3 mt-1.5 text-xxs text-neutral-500 flex-wrap">
            {pub.authors && (
              <span className="truncate max-w-xs">
                {pub.authors.slice(0, 3).join(", ")}
                {pub.authors.length > 3 && ` +${pub.authors.length - 3}`}
              </span>
            )}
            {pub.journal && <span className="italic">{pub.journal}</span>}
            {pub.year && (
              <span className="flex items-center gap-0.5">
                <Calendar className="h-3 w-3" /> {pub.year}
              </span>
            )}
          </div>

          {/* annotations inline */}
          {pub.annotations && pub.annotations.length > 0 && (
            <div className="flex flex-wrap gap-1.5 mt-2">
              {pub.annotations.slice(0, 6).map((a: Annotation, i: number) => (
                <span
                  key={i}
                  className={`inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-xxs font-medium ${
                    a.type === "gene"
                      ? "bg-neutral-200 text-neutral-700"
                      : a.type === "drug"
                      ? "bg-neutral-100 text-neutral-600"
                      : a.type === "disease"
                      ? "bg-neutral-100 text-neutral-600"
                      : "bg-neutral-100 text-neutral-500"
                  }`}
                >
                  <Tag className="h-2.5 w-2.5" /> {a.text}
                </span>
              ))}
              {pub.annotations.length > 6 && (
                <span className="text-xxs text-neutral-400">+{pub.annotations.length - 6}</span>
              )}
            </div>
          )}

          {/* expand detail */}
          {open && (
            <div className="mt-3 border-t border-neutral-200 pt-3 space-y-2 text-xs text-neutral-500">
              {pub.abstract && <p className="leading-relaxed">{pub.abstract}</p>}
              <div className="flex gap-3 flex-wrap">
                {pub.pmid && (
                  <a
                    href={`https://pubmed.ncbi.nlm.nih.gov/${encodeURIComponent(pub.pmid)}`}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-1 text-neutral-700 hover:underline"
                  >
                    PubMed <ExternalLink className="h-3 w-3" />
                  </a>
                )}
                {pub.doi && (
                  <a
                    href={`https://doi.org/${encodeURIComponent(pub.doi)}`}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-1 text-neutral-700 hover:underline"
                  >
                    DOI <ExternalLink className="h-3 w-3" />
                  </a>
                )}
                {pub.tier && <TierBadge tier={pub.tier} size="sm" />}
              </div>
            </div>
          )}
        </div>

        <button onClick={() => setOpen(!open)} className="text-neutral-400 hover:text-neutral-700 flex-shrink-0">
          {open ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
        </button>
      </div>
    </div>
  );
};

/* ── main page ─────────────────────────────────── */
export default function LiteratureSearch() {
  const [query, setQuery] = useState("");
  const [geneFilter, setGeneFilter] = useState("");
  const [drugFilter, setDrugFilter] = useState("");
  const [yearMin, setYearMin] = useState("");
  const [yearMax, setYearMax] = useState("");
  const [submitted, setSubmitted] = useState(false);

  const searchParams: LiteratureSearchParams = useMemo(
    () => ({
      query: query || undefined,
      gene: geneFilter || undefined,
      drug: drugFilter || undefined,
      year_min: yearMin ? Number(yearMin) : undefined,
      year_max: yearMax ? Number(yearMax) : undefined,
      page_size: 20,
    }),
    [query, geneFilter, drugFilter, yearMin, yearMax]
  );

  const {
    data,
    isLoading,
    isFetchingNextPage,
    hasNextPage,
    fetchNextPage,
  } = useLiteratureSearch(submitted ? searchParams : { query: "__disabled__", page_size: 0 });

  const publications: Publication[] = useMemo(
    () => (data as any)?.pages?.flatMap?.((p: any) => p.items) ?? [],
    [data]
  );
  const isDemo = submitted && publications.length === 0;
  const displayPubs: Publication[] = publications.length > 0 ? publications : (submitted ? DEMO_PUBLICATIONS : []);
  const totalCount = publications.length > 0 ? ((data as any)?.pages?.[0]?.total ?? 0) : (submitted ? DEMO_PUBLICATIONS.length : 0);

  const handleSearch = useCallback(
    (e: React.FormEvent) => {
      e.preventDefault();
      setSubmitted(true);
    },
    []
  );

  /* ── annotation summary ────────────────────────── */
  const annotationSummary = useMemo(() => {
    const map = new Map<string, { type: string; text: string; count: number }>();
    displayPubs.forEach((p) =>
      (p.annotations ?? []).forEach((a) => {
        const key = `${a.type}::${a.text}`;
        const existing = map.get(key);
        if (existing) existing.count++;
        else map.set(key, { type: a.type, text: a.text, count: 1 });
      })
    );
    return [...map.values()].sort((a, b) => b.count - a.count).slice(0, 20);
  }, [displayPubs]);

  return (
    <div className="flex flex-col gap-6">
      <h1 className="text-xl font-bold text-neutral-900 flex items-center gap-3">
        <BookOpen className="h-6 w-6 text-neutral-500" />
        Literature Search
        {isDemo && <span className="ml-2 rounded-full bg-neutral-100 px-2 py-0.5 text-[10px] font-semibold text-neutral-500 ring-1 ring-neutral-300">Demo Data</span>}
      </h1>

      {/* search form */}
      <form onSubmit={handleSearch} className="card space-y-4">
        <div className="flex gap-3">
          <div className="relative flex-1">
            <Search className="absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-neutral-500" />
            <input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search publications by title, abstract, keywords…"
              className="input-field pl-9 w-full"
            />
          </div>
          <button type="submit" className="btn-primary text-sm">
            Search
          </button>
        </div>

        {/* advanced filters */}
        <div className="flex flex-wrap gap-3 items-end">
          <div>
            <label className="block text-xxs text-neutral-500 mb-1">Gene</label>
            <input
              value={geneFilter}
              onChange={(e) => setGeneFilter(e.target.value)}
              className="input-field w-28 text-xs"
              placeholder="BRAF"
            />
          </div>
          <div>
            <label className="block text-xxs text-neutral-500 mb-1">Drug</label>
            <input
              value={drugFilter}
              onChange={(e) => setDrugFilter(e.target.value)}
              className="input-field w-28 text-xs"
              placeholder="Vemurafenib"
            />
          </div>
          <div>
            <label className="block text-xxs text-neutral-500 mb-1">Year from</label>
            <input
              type="number"
              min="1950"
              max="2099"
              value={yearMin}
              onChange={(e) => setYearMin(e.target.value)}
              className="input-field w-24 text-xs"
              placeholder="2015"
            />
          </div>
          <div>
            <label className="block text-xxs text-neutral-500 mb-1">Year to</label>
            <input
              type="number"
              min="1950"
              max="2099"
              value={yearMax}
              onChange={(e) => setYearMax(e.target.value)}
              className="input-field w-24 text-xs"
              placeholder="2024"
            />
          </div>
        </div>
      </form>

      <ErrorBoundary>
        {!submitted ? (
          <div className="card flex flex-col items-center justify-center py-16 text-neutral-500">
            <BookOpen className="h-10 w-10 mb-3 opacity-30" />
            <p className="text-sm">Enter a search query to explore literature</p>
          </div>
        ) : (isLoading && !isDemo) ? (
          <LoadingSpinner message="Searching publications…" />
        ) : (
          <div className="flex gap-6">
            {/* results list */}
            <div className="flex-1 space-y-3 min-w-0">
              <p className="text-xs text-neutral-500">{totalCount} publications found</p>

              {displayPubs.map((pub, i) => (
                <PubCard key={pub.pmid ?? pub.doi ?? i} pub={pub} />
              ))}

              {hasNextPage && (
                <button
                  onClick={() => fetchNextPage()}
                  disabled={isFetchingNextPage}
                  className="btn-secondary text-xs w-full"
                >
                  {isFetchingNextPage ? "Loading…" : "Load more"}
                </button>
              )}
            </div>

            {/* annotation sidebar */}
            {annotationSummary.length > 0 && (
              <div className="w-64 flex-shrink-0 card max-h-[calc(100vh-300px)] overflow-y-auto">
                <h3 className="text-xs font-semibold text-neutral-500 mb-3">Top Annotations</h3>
                <div className="space-y-1.5">
                  {annotationSummary.map((a, i) => (
                    <div key={i} className="flex items-center justify-between text-xs">
                      <span
                        className={`truncate ${
                          a.type === "gene"
                            ? "text-neutral-700"
                            : a.type === "drug"
                            ? "text-neutral-600"
                            : a.type === "disease"
                            ? "text-neutral-600"
                            : "text-neutral-500"
                        }`}
                      >
                        {a.text}
                      </span>
                      <span className="text-neutral-400 ml-2 flex-shrink-0">{a.count}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
      </ErrorBoundary>
    </div>
  );
}
