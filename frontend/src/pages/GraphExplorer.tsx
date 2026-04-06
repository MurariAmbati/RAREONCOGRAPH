import React, { useEffect, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { Network, ZoomIn, ZoomOut, Maximize, LayoutGrid } from "lucide-react";
import GraphCanvas from "@/components/graph/GraphCanvas";
import NodeDetail from "@/components/graph/NodeDetail";
import GraphFilters from "@/components/graph/GraphFilters";
import LoadingSpinner from "@/components/common/LoadingSpinner";
import ErrorBoundary from "@/components/common/ErrorBoundary";
import { useGraphData } from "@/api/hooks";
import { useGraphStore } from "@/store/graphStore";
import type { GraphQuery, NodeType, GraphNode, GraphEdge } from "@/api/types";

/* ── Demo graph data ─────────────────────────────────────── */
const DEMO_NODES: GraphNode[] = [
  { id: "d-acc", label: "Adrenocortical Carcinoma", type: "disease", properties: {}, degree: 6 },
  { id: "d-chol", label: "Cholangiocarcinoma", type: "disease", properties: {}, degree: 5 },
  { id: "d-uvm", label: "Uveal Melanoma", type: "disease", properties: {}, degree: 5 },
  { id: "d-meso", label: "Mesothelioma", type: "disease", properties: {}, degree: 4 },
  { id: "g-tp53", label: "TP53", type: "gene", properties: {}, degree: 4 },
  { id: "g-braf", label: "BRAF", type: "gene", properties: {}, degree: 3 },
  { id: "g-fgfr2", label: "FGFR2", type: "gene", properties: {}, degree: 3 },
  { id: "g-idh1", label: "IDH1", type: "gene", properties: {}, degree: 3 },
  { id: "g-gnaq", label: "GNAQ", type: "gene", properties: {}, degree: 2 },
  { id: "g-bap1", label: "BAP1", type: "gene", properties: {}, degree: 4 },
  { id: "g-nf2", label: "NF2", type: "gene", properties: {}, degree: 2 },
  { id: "g-ctnnb1", label: "CTNNB1", type: "gene", properties: {}, degree: 2 },
  { id: "dr-vem", label: "Vemurafenib", type: "drug", properties: {}, degree: 2 },
  { id: "dr-pem", label: "Pemigatinib", type: "drug", properties: {}, degree: 2 },
  { id: "dr-ivo", label: "Ivosidenib", type: "drug", properties: {}, degree: 2 },
  { id: "dr-teb", label: "Tebentafusp", type: "drug", properties: {}, degree: 1 },
  { id: "dr-nivo", label: "Nivolumab", type: "drug", properties: {}, degree: 2 },
  { id: "dr-mito", label: "Mitotane", type: "drug", properties: {}, degree: 1 },
  { id: "p-wnt", label: "Wnt/β-catenin", type: "pathway", properties: {}, degree: 3 },
  { id: "p-mapk", label: "MAPK/ERK", type: "pathway", properties: {}, degree: 3 },
  { id: "p-ddr", label: "DNA Damage Response", type: "pathway", properties: {}, degree: 2 },
  { id: "v-brafv600e", label: "BRAF V600E", type: "variant", properties: {}, degree: 2 },
  { id: "v-fgfr2fus", label: "FGFR2 Fusion", type: "variant", properties: {}, degree: 2 },
  { id: "v-idh1r132c", label: "IDH1 R132C", type: "variant", properties: {}, degree: 2 },
];

const DEMO_EDGES: GraphEdge[] = [
  { id: "e1", source: "g-tp53", target: "d-acc", type: "mutation_in", evidence_tier: "II" as any },
  { id: "e2", source: "g-tp53", target: "d-meso", type: "mutation_in", evidence_tier: "II" as any },
  { id: "e3", source: "g-ctnnb1", target: "d-acc", type: "mutation_in", evidence_tier: "III" as any },
  { id: "e4", source: "g-fgfr2", target: "d-chol", type: "mutation_in", evidence_tier: "I" as any },
  { id: "e5", source: "g-idh1", target: "d-chol", type: "mutation_in", evidence_tier: "I" as any },
  { id: "e6", source: "g-braf", target: "d-chol", type: "mutation_in", evidence_tier: "II" as any },
  { id: "e7", source: "g-gnaq", target: "d-uvm", type: "mutation_in", evidence_tier: "I" as any },
  { id: "e8", source: "g-bap1", target: "d-uvm", type: "mutation_in", evidence_tier: "I" as any },
  { id: "e9", source: "g-bap1", target: "d-meso", type: "mutation_in", evidence_tier: "II" as any },
  { id: "e10", source: "g-nf2", target: "d-meso", type: "mutation_in", evidence_tier: "II" as any },
  { id: "e11", source: "dr-vem", target: "g-braf", type: "targets" },
  { id: "e12", source: "dr-pem", target: "g-fgfr2", type: "targets" },
  { id: "e13", source: "dr-ivo", target: "g-idh1", type: "targets" },
  { id: "e14", source: "dr-teb", target: "d-uvm", type: "treats", evidence_tier: "I" as any },
  { id: "e15", source: "dr-nivo", target: "d-meso", type: "treats", evidence_tier: "I" as any },
  { id: "e16", source: "dr-mito", target: "d-acc", type: "treats", evidence_tier: "I" as any },
  { id: "e17", source: "g-ctnnb1", target: "p-wnt", type: "participates_in" },
  { id: "e18", source: "g-braf", target: "p-mapk", type: "participates_in" },
  { id: "e19", source: "g-gnaq", target: "p-mapk", type: "participates_in" },
  { id: "e20", source: "g-tp53", target: "p-ddr", type: "participates_in" },
  { id: "e21", source: "g-bap1", target: "p-ddr", type: "participates_in" },
  { id: "e22", source: "d-acc", target: "d-chol", type: "analog_of", weight: 0.68 },
  { id: "e23", source: "d-uvm", target: "d-meso", type: "analog_of", weight: 0.72 },
  { id: "e24", source: "v-brafv600e", target: "g-braf", type: "mutation_in" },
  { id: "e25", source: "v-fgfr2fus", target: "g-fgfr2", type: "mutation_in" },
  { id: "e26", source: "v-idh1r132c", target: "g-idh1", type: "mutation_in" },
  { id: "e27", source: "dr-nivo", target: "d-chol", type: "treats", evidence_tier: "II" as any },
  { id: "e28", source: "p-wnt", target: "d-acc", type: "associated_with" },
  { id: "e29", source: "p-mapk", target: "d-chol", type: "associated_with" },
];

const layoutOptions = [
  { name: "fcose" as const, label: "Force-directed" },
  { name: "cose" as const, label: "CoSE" },
  { name: "circle" as const, label: "Circle" },
  { name: "grid" as const, label: "Grid" },
  { name: "concentric" as const, label: "Concentric" },
  { name: "breadthfirst" as const, label: "Tree" },
] as const;

export default function GraphExplorer() {
  const [searchParams] = useSearchParams();
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [searchInput, setSearchInput] = useState(
    searchParams.get("search") ?? "",
  );

  const {
    setGraphData,
    selectedNodeId,
    layout,
    setLayout,
    triggerFitView,
    filters,
  } = useGraphStore();

  /* ── build query from URL + filters ────────────────── */
  const query: GraphQuery = {
    center_id: searchParams.get("center") ?? undefined,
    center_type: (searchParams.get("type") as NodeType) ?? undefined,
    depth: filters.depth,
    node_types: [...filters.nodeTypes],
    edge_types: [...filters.edgeTypes],
    min_evidence_tier: filters.minEvidenceTier ?? undefined,
    limit: 500,
  };

  const { data, isLoading } = useGraphData(query);

  const isDemo = !data?.nodes?.length;

  useEffect(() => {
    if (data?.nodes?.length) {
      setGraphData(data.nodes, data.edges);
    } else {
      setGraphData(DEMO_NODES, DEMO_EDGES);
    }
  }, [data, setGraphData]);

  const displayMeta = data?.metadata ?? { node_count: DEMO_NODES.length, edge_count: DEMO_EDGES.length, density: 0.0914 };

  return (
    <div className="flex flex-col gap-4">
      {/* header */}
      <div className="flex items-center justify-between flex-wrap gap-3">
        <h1 className="text-xl font-bold text-neutral-900 flex items-center gap-3">
          <Network className="h-6 w-6 text-neutral-500" />
          Knowledge Graph Explorer
          {isDemo && <span className="ml-2 rounded-full bg-neutral-100 px-2 py-0.5 text-[10px] font-semibold text-neutral-500 ring-1 ring-neutral-300">Demo Data</span>}
        </h1>
        <div className="flex items-center gap-2">
          {/* layout selector */}
          <div className="flex items-center gap-1 rounded-lg border border-neutral-200 bg-white p-0.5">
            {layoutOptions.map((lo) => (
              <button
                key={lo.name}
                onClick={() => setLayout({ name: lo.name })}
                className={`px-2 py-1 text-xxs rounded-md font-medium transition-colors ${
                  layout.name === lo.name
                    ? "bg-neutral-900 text-white"
                    : "text-neutral-500 hover:text-neutral-900"
                }`}
                title={lo.label}
              >
                {lo.label}
              </button>
            ))}
          </div>
          <button onClick={triggerFitView} className="btn-ghost p-2" title="Fit view">
            <Maximize className="h-4 w-4" />
          </button>
          <button
            onClick={() => setSidebarOpen(!sidebarOpen)}
            className="btn-ghost p-2"
            title="Toggle filters"
          >
            <LayoutGrid className="h-4 w-4" />
          </button>
        </div>
      </div>

      {/* main area */}
      <div className="flex gap-4" style={{ height: "calc(100vh - 12rem)" }}>
        {/* filter sidebar */}
        {sidebarOpen && (
          <div className="w-64 flex-shrink-0 rounded-xl border border-neutral-200 bg-white overflow-y-auto no-scrollbar">
            <GraphFilters />
          </div>
        )}

        {/* graph canvas */}
        <div className="relative flex-1 rounded-xl border border-neutral-200 overflow-hidden bg-white">
          <ErrorBoundary>
            {isLoading ? (
              <div className="flex items-center justify-center h-full">
                <LoadingSpinner message="Loading graph…" />
              </div>
            ) : (
              <GraphCanvas />
            )}
          </ErrorBoundary>

          {/* node detail panel */}
          {selectedNodeId && <NodeDetail />}

          {/* metadata */}
          <div className="absolute bottom-3 left-3 z-10 flex gap-3 text-xxs text-neutral-500">
            <span>{displayMeta.node_count} nodes</span>
            <span>{displayMeta.edge_count} edges</span>
            <span>Density {displayMeta.density.toFixed(4)}</span>
          </div>
        </div>
      </div>
    </div>
  );
}
