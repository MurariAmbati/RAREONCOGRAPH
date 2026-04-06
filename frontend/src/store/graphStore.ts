import { create } from "zustand";
import { devtools } from "zustand/middleware";
import type { GraphNode, GraphEdge, NodeType, EdgeType, EvidenceTier } from "@/api/types";

/* ── types ───────────────────────────────────────────────── */

export interface LayoutConfig {
  name: "fcose" | "cose" | "grid" | "circle" | "concentric" | "breadthfirst";
  animate: boolean;
  nodeSeparation: number;
  idealEdgeLength: number;
}

export interface ViewportState {
  zoom: number;
  pan: { x: number; y: number };
}

export interface GraphFilterState {
  nodeTypes: Set<NodeType>;
  edgeTypes: Set<EdgeType>;
  minEvidenceTier: EvidenceTier | null;
  minDegree: number;
  searchQuery: string;
  depth: number;
}

export interface GraphState {
  /* ── data ────────────────────────────────────────────── */
  nodes: GraphNode[];
  edges: GraphEdge[];
  setGraphData: (nodes: GraphNode[], edges: GraphEdge[]) => void;
  addNodes: (nodes: GraphNode[]) => void;
  addEdges: (edges: GraphEdge[]) => void;
  removeNodes: (ids: string[]) => void;
  removeEdges: (ids: string[]) => void;
  clearGraph: () => void;

  /* ── filtered views ─────────────────────────────────── */
  filteredNodes: () => GraphNode[];
  filteredEdges: () => GraphEdge[];

  /* ── selection ──────────────────────────────────────── */
  selectedNodeId: string | null;
  selectedEdgeId: string | null;
  hoveredNodeId: string | null;
  selectNode: (id: string | null) => void;
  selectEdge: (id: string | null) => void;
  setHoveredNode: (id: string | null) => void;
  selectedNode: () => GraphNode | undefined;

  /* ── layout ─────────────────────────────────────────── */
  layout: LayoutConfig;
  setLayout: (cfg: Partial<LayoutConfig>) => void;

  /* ── viewport ───────────────────────────────────────── */
  viewport: ViewportState;
  setViewport: (v: Partial<ViewportState>) => void;
  fitView: boolean;
  triggerFitView: () => void;

  /* ── filters ────────────────────────────────────────── */
  filters: GraphFilterState;
  toggleNodeType: (t: NodeType) => void;
  toggleEdgeType: (t: EdgeType) => void;
  setMinEvidenceTier: (tier: EvidenceTier | null) => void;
  setDepth: (d: number) => void;
  setMinDegree: (d: number) => void;
  setGraphSearch: (q: string) => void;
  resetFilters: () => void;

  /* ── expansion history ──────────────────────────────── */
  expandedNodeIds: Set<string>;
  markExpanded: (id: string) => void;
  isExpanded: (id: string) => boolean;

  /* ── stats ──────────────────────────────────────────── */
  nodeCount: () => number;
  edgeCount: () => number;
}

/* ── tier ordering helper ────────────────────────────────── */

const tierOrder: Record<EvidenceTier, number> = { I: 1, II: 2, III: 3, IV: 4 };

function tierPassesFilter(
  edgeTier: EvidenceTier | undefined,
  minTier: EvidenceTier | null,
): boolean {
  if (!minTier) return true;
  if (!edgeTier) return true;
  return tierOrder[edgeTier] <= tierOrder[minTier];
}

/* ── default filter state ────────────────────────────────── */

const allNodeTypes = new Set<NodeType>([
  "gene",
  "variant",
  "disease",
  "drug",
  "pathway",
  "clinical_trial",
  "publication",
  "phenotype",
  "biomarker",
]);

const allEdgeTypes = new Set<EdgeType>([
  "mutation_in",
  "targets",
  "treats",
  "associated_with",
  "analog_of",
  "participates_in",
  "published_in",
  "has_phenotype",
  "biomarker_for",
  "similar_to",
]);

const defaultFilters: GraphFilterState = {
  nodeTypes: new Set(allNodeTypes),
  edgeTypes: new Set(allEdgeTypes),
  minEvidenceTier: null,
  minDegree: 0,
  searchQuery: "",
  depth: 2,
};

const defaultLayout: LayoutConfig = {
  name: "fcose",
  animate: true,
  nodeSeparation: 75,
  idealEdgeLength: 120,
};

/* ── store ───────────────────────────────────────────────── */

export const useGraphStore = create<GraphState>()(
  devtools(
    (set, get) => ({
      /* ── data ──────────────────────────────────────── */
      nodes: [],
      edges: [],
      setGraphData: (nodes, edges) => set({ nodes, edges }),
      addNodes: (newNodes) =>
        set((s) => {
          const existingIds = new Set(s.nodes.map((n) => n.id));
          const unique = newNodes.filter((n) => !existingIds.has(n.id));
          return { nodes: [...s.nodes, ...unique] };
        }),
      addEdges: (newEdges) =>
        set((s) => {
          const existingIds = new Set(s.edges.map((e) => e.id));
          const unique = newEdges.filter((e) => !existingIds.has(e.id));
          return { edges: [...s.edges, ...unique] };
        }),
      removeNodes: (ids) => {
        const idSet = new Set(ids);
        set((s) => ({
          nodes: s.nodes.filter((n) => !idSet.has(n.id)),
          edges: s.edges.filter((e) => !idSet.has(e.source) && !idSet.has(e.target)),
          selectedNodeId:
            s.selectedNodeId && idSet.has(s.selectedNodeId) ? null : s.selectedNodeId,
        }));
      },
      removeEdges: (ids) => {
        const idSet = new Set(ids);
        set((s) => ({ edges: s.edges.filter((e) => !idSet.has(e.id)) }));
      },
      clearGraph: () =>
        set({
          nodes: [],
          edges: [],
          selectedNodeId: null,
          selectedEdgeId: null,
          expandedNodeIds: new Set(),
        }),

      /* ── filtered views ────────────────────────────── */
      filteredNodes: () => {
        const { nodes, filters } = get();
        return nodes.filter((n) => {
          if (!filters.nodeTypes.has(n.type)) return false;
          if (filters.minDegree > 0 && (n.degree ?? 0) < filters.minDegree)
            return false;
          if (
            filters.searchQuery &&
            !n.label.toLowerCase().includes(filters.searchQuery.toLowerCase())
          )
            return false;
          return true;
        });
      },
      filteredEdges: () => {
        const { edges, filters } = get();
        const visibleNodeIds = new Set(get().filteredNodes().map((n) => n.id));
        return edges.filter((e) => {
          if (!filters.edgeTypes.has(e.type)) return false;
          if (!tierPassesFilter(e.evidence_tier, filters.minEvidenceTier)) return false;
          if (!visibleNodeIds.has(e.source) || !visibleNodeIds.has(e.target)) return false;
          return true;
        });
      },

      /* ── selection ─────────────────────────────────── */
      selectedNodeId: null,
      selectedEdgeId: null,
      hoveredNodeId: null,
      selectNode: (id) => set({ selectedNodeId: id, selectedEdgeId: null }),
      selectEdge: (id) => set({ selectedEdgeId: id, selectedNodeId: null }),
      setHoveredNode: (id) => set({ hoveredNodeId: id }),
      selectedNode: () => get().nodes.find((n) => n.id === get().selectedNodeId),

      /* ── layout ────────────────────────────────────── */
      layout: defaultLayout,
      setLayout: (cfg) =>
        set((s) => ({ layout: { ...s.layout, ...cfg } })),

      /* ── viewport ──────────────────────────────────── */
      viewport: { zoom: 1, pan: { x: 0, y: 0 } },
      setViewport: (v) =>
        set((s) => ({ viewport: { ...s.viewport, ...v } })),
      fitView: false,
      triggerFitView: () => {
        set({ fitView: true });
        requestAnimationFrame(() => set({ fitView: false }));
      },

      /* ── filters ───────────────────────────────────── */
      filters: defaultFilters,
      toggleNodeType: (t) =>
        set((s) => {
          const next = new Set(s.filters.nodeTypes);
          next.has(t) ? next.delete(t) : next.add(t);
          return { filters: { ...s.filters, nodeTypes: next } };
        }),
      toggleEdgeType: (t) =>
        set((s) => {
          const next = new Set(s.filters.edgeTypes);
          next.has(t) ? next.delete(t) : next.add(t);
          return { filters: { ...s.filters, edgeTypes: next } };
        }),
      setMinEvidenceTier: (tier) =>
        set((s) => ({ filters: { ...s.filters, minEvidenceTier: tier } })),
      setDepth: (d) =>
        set((s) => ({ filters: { ...s.filters, depth: d } })),
      setMinDegree: (d) =>
        set((s) => ({ filters: { ...s.filters, minDegree: d } })),
      setGraphSearch: (q) =>
        set((s) => ({ filters: { ...s.filters, searchQuery: q } })),
      resetFilters: () => set({ filters: defaultFilters }),

      /* ── expansion ─────────────────────────────────── */
      expandedNodeIds: new Set(),
      markExpanded: (id) =>
        set((s) => {
          const next = new Set(s.expandedNodeIds);
          next.add(id);
          return { expandedNodeIds: next };
        }),
      isExpanded: (id) => get().expandedNodeIds.has(id),

      /* ── stats ─────────────────────────────────────── */
      nodeCount: () => get().filteredNodes().length,
      edgeCount: () => get().filteredEdges().length,
    }),
    { name: "GraphStore" },
  ),
);
