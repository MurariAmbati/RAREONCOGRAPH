import React from "react";
import { RotateCcw, Search } from "lucide-react";
import { useGraphStore } from "@/store/graphStore";
import type { NodeType, EdgeType, EvidenceTier } from "@/api/types";

const nodeTypeLabels: Record<NodeType, string> = {
  gene: "Gene",
  variant: "Variant",
  disease: "Disease",
  drug: "Drug",
  pathway: "Pathway",
  clinical_trial: "Clinical Trial",
  publication: "Publication",
  phenotype: "Phenotype",
  biomarker: "Biomarker",
};

const edgeTypeLabels: Record<EdgeType, string> = {
  mutation_in: "Mutation In",
  targets: "Targets",
  treats: "Treats",
  associated_with: "Associated With",
  analog_of: "Analog Of",
  participates_in: "Participates In",
  published_in: "Published In",
  has_phenotype: "Has Phenotype",
  biomarker_for: "Biomarker For",
  similar_to: "Similar To",
};

const tiers: (EvidenceTier | "all")[] = ["all", "I", "II", "III", "IV"];

interface GraphFiltersProps {
  className?: string;
}

export default function GraphFilters({ className = "" }: GraphFiltersProps) {
  const {
    filters,
    toggleNodeType,
    toggleEdgeType,
    setMinEvidenceTier,
    setDepth,
    setMinDegree,
    setGraphSearch,
    resetFilters,
    nodeCount,
    edgeCount,
  } = useGraphStore();

  return (
    <div className={`flex flex-col gap-5 p-4 ${className}`}>
      {/* search */}
      <div className="relative">
        <Search className="absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-neutral-500" />
        <input
          value={filters.searchQuery}
          onChange={(e) => setGraphSearch(e.target.value)}
          placeholder="Search nodes…"
          className="input-field pl-8 text-xs"
        />
      </div>

      {/* stats */}
      <div className="flex gap-4">
        <div className="text-center">
          <p className="text-lg font-bold text-neutral-900">{nodeCount()}</p>
          <p className="text-xxs text-neutral-500">Nodes</p>
        </div>
        <div className="text-center">
          <p className="text-lg font-bold text-neutral-900">{edgeCount()}</p>
          <p className="text-xxs text-neutral-500">Edges</p>
        </div>
      </div>

      {/* node types */}
      <div>
        <h4 className="text-xxs font-semibold uppercase tracking-wider text-neutral-500 mb-2">
          Node Types
        </h4>
        <div className="flex flex-col gap-1">
          {(Object.entries(nodeTypeLabels) as [NodeType, string][]).map(
            ([type, label]) => (
              <label
                key={type}
                className="flex items-center gap-2 text-xs text-neutral-600 cursor-pointer hover:text-neutral-900"
              >
                <input
                  type="checkbox"
                  checked={filters.nodeTypes.has(type)}
                  onChange={() => toggleNodeType(type)}
                  className="rounded border-neutral-300 bg-white text-neutral-900 focus:ring-neutral-500 h-3.5 w-3.5"
                />
                {label}
              </label>
            ),
          )}
        </div>
      </div>

      {/* edge types */}
      <div>
        <h4 className="text-xxs font-semibold uppercase tracking-wider text-neutral-500 mb-2">
          Edge Types
        </h4>
        <div className="flex flex-col gap-1">
          {(Object.entries(edgeTypeLabels) as [EdgeType, string][]).map(
            ([type, label]) => (
              <label
                key={type}
                className="flex items-center gap-2 text-xs text-neutral-600 cursor-pointer hover:text-neutral-900"
              >
                <input
                  type="checkbox"
                  checked={filters.edgeTypes.has(type)}
                  onChange={() => toggleEdgeType(type)}
                  className="rounded border-neutral-300 bg-white text-neutral-900 focus:ring-neutral-500 h-3.5 w-3.5"
                />
                {label}
              </label>
            ),
          )}
        </div>
      </div>

      {/* evidence tier */}
      <div>
        <h4 className="text-xxs font-semibold uppercase tracking-wider text-neutral-500 mb-2">
          Min Evidence Tier
        </h4>
        <div className="flex gap-1">
          {tiers.map((t) => (
            <button
              key={t}
              onClick={() =>
                setMinEvidenceTier(t === "all" ? null : (t as EvidenceTier))
              }
              className={`px-2.5 py-1 text-xxs rounded-md font-medium transition-colors ${
                (t === "all" && !filters.minEvidenceTier) ||
                filters.minEvidenceTier === t
                  ? "bg-neutral-900 text-white"
                  : "bg-neutral-100 text-neutral-500 hover:text-neutral-900"
              }`}
            >
              {t === "all" ? "All" : `≤${t}`}
            </button>
          ))}
        </div>
      </div>

      {/* depth slider */}
      <div>
        <div className="flex items-center justify-between mb-1">
          <h4 className="text-xxs font-semibold uppercase tracking-wider text-neutral-500">
            Expansion Depth
          </h4>
          <span className="text-xs font-mono text-neutral-700">{filters.depth}</span>
        </div>
        <input
          type="range"
          min={1}
          max={5}
          value={filters.depth}
          onChange={(e) => setDepth(Number(e.target.value))}
          className="w-full accent-neutral-900"
        />
      </div>

      {/* min degree */}
      <div>
        <div className="flex items-center justify-between mb-1">
          <h4 className="text-xxs font-semibold uppercase tracking-wider text-neutral-500">
            Min Degree
          </h4>
          <span className="text-xs font-mono text-neutral-700">{filters.minDegree}</span>
        </div>
        <input
          type="range"
          min={0}
          max={20}
          value={filters.minDegree}
          onChange={(e) => setMinDegree(Number(e.target.value))}
          className="w-full accent-neutral-900"
        />
      </div>

      {/* reset */}
      <button onClick={resetFilters} className="btn-secondary text-xs mt-2">
        <RotateCcw className="h-3.5 w-3.5" /> Reset Filters
      </button>
    </div>
  );
}
