import React, { useState, useCallback } from "react";
import { ChevronDown, ChevronUp, ExternalLink, Dna, Pill } from "lucide-react";
import TierBadge from "./TierBadge";
import type { Evidence, EvidenceTier } from "@/api/types";

interface EvidenceTableProps {
  data: Evidence[];
  className?: string;
}

type SortKey = "tier" | "score" | "gene" | "drug" | "source" | "direction";
type SortDir = "asc" | "desc";

const tierOrder: Record<EvidenceTier, number> = { I: 1, II: 2, III: 3, IV: 4 };

export default function EvidenceTable({ data, className = "" }: EvidenceTableProps) {
  const [sortKey, setSortKey] = useState<SortKey>("tier");
  const [sortDir, setSortDir] = useState<SortDir>("asc");
  const [expandedId, setExpandedId] = useState<string | null>(null);
  const [tierFilter, setTierFilter] = useState<EvidenceTier | "all">("all");
  const [search, setSearch] = useState("");
  const [page, setPage] = useState(0);
  const pageSize = 15;

  const toggleSort = useCallback(
    (key: SortKey) => {
      if (sortKey === key) {
        setSortDir((d) => (d === "asc" ? "desc" : "asc"));
      } else {
        setSortKey(key);
        setSortDir("asc");
      }
    },
    [sortKey],
  );

  /* filter */
  const filtered = data.filter((e) => {
    if (tierFilter !== "all" && e.tier !== tierFilter) return false;
    if (search) {
      const q = search.toLowerCase();
      const hay = [e.statement, e.gene, e.variant, e.drug, e.disease, e.source]
        .filter(Boolean)
        .join(" ")
        .toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  /* sort */
  const sorted = [...filtered].sort((a, b) => {
    const m = sortDir === "asc" ? 1 : -1;
    switch (sortKey) {
      case "tier":
        return (tierOrder[a.tier] - tierOrder[b.tier]) * m;
      case "score":
        return ((a.score ?? 0) - (b.score ?? 0)) * m;
      case "gene":
        return (a.gene ?? "").localeCompare(b.gene ?? "") * m;
      case "drug":
        return (a.drug ?? "").localeCompare(b.drug ?? "") * m;
      case "source":
        return a.source.localeCompare(b.source) * m;
      case "direction":
        return a.direction.localeCompare(b.direction) * m;
      default:
        return 0;
    }
  });

  const totalPages = Math.max(1, Math.ceil(sorted.length / pageSize));
  const paged = sorted.slice(page * pageSize, (page + 1) * pageSize);

  const SortIcon = ({ k }: { k: SortKey }) =>
    sortKey === k ? (
      sortDir === "asc" ? (
        <ChevronUp className="inline h-3 w-3 text-neutral-700" />
      ) : (
        <ChevronDown className="inline h-3 w-3 text-neutral-700" />
      )
    ) : (
      <ChevronDown className="inline h-3 w-3 opacity-20" />
    );

  return (
    <div className={`flex flex-col gap-3 ${className}`}>
      {/* controls */}
      <div className="flex flex-wrap items-center gap-3">
        <input
          value={search}
          onChange={(e) => {
            setSearch(e.target.value);
            setPage(0);
          }}
          placeholder="Search evidence…"
          className="input-field max-w-xs text-xs"
        />
        <div className="flex items-center gap-1">
          {(["all", "I", "II", "III", "IV"] as const).map((t) => (
            <button
              key={t}
              onClick={() => {
                setTierFilter(t);
                setPage(0);
              }}
              className={`px-2 py-1 text-xxs rounded-md font-medium transition-colors ${
                tierFilter === t
                  ? "bg-neutral-900 text-white"
                  : "bg-neutral-100 text-neutral-500 hover:text-neutral-900"
              }`}
            >
              {t === "all" ? "All" : `Tier ${t}`}
            </button>
          ))}
        </div>
        <span className="ml-auto text-xs text-neutral-500">
          {filtered.length} result{filtered.length !== 1 ? "s" : ""}
        </span>
      </div>

      {/* table */}
      <div className="overflow-x-auto rounded-lg border border-neutral-200">
        <table className="data-table">
          <thead className="sticky top-0 z-10">
            <tr>
              <th className="w-20 cursor-pointer" onClick={() => toggleSort("tier")}>
                Tier <SortIcon k="tier" />
              </th>
              <th className="min-w-[200px]">Statement</th>
              <th className="w-24 cursor-pointer" onClick={() => toggleSort("gene")}>
                Gene <SortIcon k="gene" />
              </th>
              <th className="w-24 cursor-pointer" onClick={() => toggleSort("drug")}>
                Drug <SortIcon k="drug" />
              </th>
              <th className="w-20 cursor-pointer" onClick={() => toggleSort("direction")}>
                Dir <SortIcon k="direction" />
              </th>
              <th className="w-20 cursor-pointer" onClick={() => toggleSort("score")}>
                Score <SortIcon k="score" />
              </th>
              <th className="w-28 cursor-pointer" onClick={() => toggleSort("source")}>
                Source <SortIcon k="source" />
              </th>
              <th className="w-10" />
            </tr>
          </thead>
          <tbody>
            {paged.length === 0 && (
              <tr>
                <td colSpan={8} className="text-center py-8 text-neutral-500">
                  No evidence found.
                </td>
              </tr>
            )}
            {paged.map((ev) => (
              <React.Fragment key={ev.id}>
                <tr
                  className="cursor-pointer"
                  onClick={() => setExpandedId(expandedId === ev.id ? null : ev.id)}
                >
                  <td>
                    <TierBadge tier={ev.tier} />
                  </td>
                  <td className="text-neutral-700 line-clamp-1">{ev.statement}</td>
                  <td>
                    {ev.gene && (
                      <span className="flex items-center gap-1 text-neutral-700">
                        <Dna className="h-3 w-3" /> {ev.gene}
                      </span>
                    )}
                  </td>
                  <td>
                    {ev.drug && (
                      <span className="flex items-center gap-1 text-neutral-700">
                        <Pill className="h-3 w-3" /> {ev.drug}
                      </span>
                    )}
                  </td>
                  <td>
                    <span
                      className={
                        ev.direction === "supports"
                          ? "text-neutral-900"
                          : ev.direction === "refutes"
                            ? "text-neutral-400"
                            : "text-neutral-500"
                      }
                    >
                      {ev.direction}
                    </span>
                  </td>
                  <td className="tabular-nums text-neutral-700">{(ev.score ?? 0).toFixed(2)}</td>
                  <td className="text-neutral-500">{ev.source}</td>
                  <td>
                    {expandedId === ev.id ? (
                      <ChevronUp className="h-4 w-4 text-neutral-500" />
                    ) : (
                      <ChevronDown className="h-4 w-4 text-neutral-500" />
                    )}
                  </td>
                </tr>
                {/* expanded detail row */}
                {expandedId === ev.id && (
                  <tr>
                    <td colSpan={8} className="bg-neutral-50 px-6 py-4">
                      <div className="grid grid-cols-2 gap-4 text-xs">
                        <div>
                          <h4 className="font-semibold text-neutral-700 mb-1">
                            Full Statement
                          </h4>
                          <p className="text-neutral-500">{ev.statement}</p>
                        </div>
                        <div className="flex flex-col gap-2">
                          {ev.variant && (
                            <p className="text-neutral-500">
                              <span className="text-neutral-400">Variant:</span>{" "}
                              {ev.variant}
                            </p>
                          )}
                          {ev.disease && (
                            <p className="text-neutral-500">
                              <span className="text-neutral-400">Disease:</span>{" "}
                              {ev.disease}
                            </p>
                          )}
                          {ev.publication_title && (
                            <p className="text-neutral-500 italic">
                              {ev.publication_title} ({ev.publication_year})
                            </p>
                          )}
                          {ev.source_url && (
                            <a
                              href={ev.source_url}
                              target="_blank"
                              rel="noopener noreferrer"
                              className="inline-flex items-center gap-1 text-neutral-700 hover:underline"
                            >
                              <ExternalLink className="h-3 w-3" /> View source
                            </a>
                          )}
                        </div>
                      </div>
                    </td>
                  </tr>
                )}
              </React.Fragment>
            ))}
          </tbody>
        </table>
      </div>

      {/* pagination */}
      {totalPages > 1 && (
        <div className="flex items-center justify-between text-xs text-neutral-500">
          <span>
            {page * pageSize + 1}–{Math.min((page + 1) * pageSize, sorted.length)} of{" "}
            {sorted.length}
          </span>
          <div className="flex gap-1">
            <button
              disabled={page === 0}
              onClick={() => setPage((p) => p - 1)}
              className="btn-ghost px-2 py-1 disabled:opacity-30"
            >
              Prev
            </button>
            <button
              disabled={page >= totalPages - 1}
              onClick={() => setPage((p) => p + 1)}
              className="btn-ghost px-2 py-1 disabled:opacity-30"
            >
              Next
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
