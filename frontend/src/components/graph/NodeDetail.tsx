import React from "react";
import {
  X,
  Dna,
  Pill,
  Network,
  Microscope,
  ExternalLink,
  ChevronRight,
  Expand,
} from "lucide-react";
import { useGraphStore } from "@/store/graphStore";
import { useGraphNeighborhood } from "@/api/hooks";
import type { GraphNode, NodeType } from "@/api/types";

const typeIcons: Record<NodeType, React.ReactNode> = {
  gene: <Dna className="h-5 w-5 text-neutral-900" />,
  variant: <Dna className="h-5 w-5 text-neutral-700" />,
  disease: <Microscope className="h-5 w-5 text-neutral-700" />,
  drug: <Pill className="h-5 w-5 text-neutral-600" />,
  pathway: <Network className="h-5 w-5 text-neutral-600" />,
  clinical_trial: <ExternalLink className="h-5 w-5 text-neutral-500" />,
  publication: <ExternalLink className="h-5 w-5 text-neutral-500" />,
  phenotype: <Microscope className="h-5 w-5 text-neutral-600" />,
  biomarker: <Dna className="h-5 w-5 text-neutral-700" />,
};

const typeColors: Record<NodeType, string> = {
  gene: "border-neutral-300 bg-neutral-50",
  variant: "border-neutral-300 bg-neutral-50",
  disease: "border-neutral-300 bg-neutral-50",
  drug: "border-neutral-300 bg-neutral-50",
  pathway: "border-neutral-300 bg-neutral-50",
  clinical_trial: "border-neutral-300 bg-neutral-50",
  publication: "border-neutral-300 bg-neutral-50",
  phenotype: "border-neutral-300 bg-neutral-50",
  biomarker: "border-neutral-300 bg-neutral-50",
};

export default function NodeDetail() {
  const { selectedNodeId, selectNode, nodes, edges, addNodes, addEdges, markExpanded, isExpanded } =
    useGraphStore();

  const node = nodes.find((n) => n.id === selectedNodeId);

  const { data: neighborhood, refetch } = useGraphNeighborhood(
    selectedNodeId ?? "",
    1,
    { enabled: false },
  );

  if (!node) return null;

  /* connections from current graph */
  const connectedEdges = edges.filter(
    (e) => e.source === node.id || e.target === node.id,
  );
  const neighborIds = new Set(
    connectedEdges.flatMap((e) => [e.source, e.target]).filter((id) => id !== node.id),
  );
  const neighbors = nodes.filter((n) => neighborIds.has(n.id));

  const handleExpand = async () => {
    const res = await refetch();
    if (res.data) {
      addNodes(res.data.nodes);
      addEdges(res.data.edges);
      markExpanded(node.id);
    }
  };

  /* property display helper */
  const renderProperties = (props: Record<string, unknown>) => {
    const entries = Object.entries(props).filter(
      ([k]) => !["id", "label", "type"].includes(k),
    );
    if (entries.length === 0) return null;
    return (
      <div className="grid grid-cols-2 gap-x-4 gap-y-1 text-xs">
        {entries.map(([k, v]) => (
          <React.Fragment key={k}>
            <span className="text-neutral-500 capitalize">{k.replace(/_/g, " ")}</span>
            <span className="text-neutral-700 truncate">{String(v ?? "—")}</span>
          </React.Fragment>
        ))}
      </div>
    );
  };

  return (
    <div className="absolute right-4 top-4 z-20 w-80 max-h-[calc(100%-2rem)] overflow-y-auto rounded-xl border border-neutral-200 bg-white shadow-2xl animate-slide-in-right">
      {/* header */}
      <div className={`flex items-start gap-3 p-4 border-b ${typeColors[node.type]}`}>
        <div className="mt-0.5">{typeIcons[node.type]}</div>
        <div className="flex-1 min-w-0">
          <h3 className="text-sm font-bold text-neutral-900 truncate">{node.label}</h3>
          <p className="text-xxs uppercase tracking-wide text-neutral-500 mt-0.5">
            {node.type.replace(/_/g, " ")}
          </p>
        </div>
        <button onClick={() => selectNode(null)} className="btn-ghost p-1">
          <X className="h-4 w-4" />
        </button>
      </div>

      {/* properties */}
      <div className="p-4 border-b border-neutral-200 flex flex-col gap-3">
        <h4 className="text-xxs font-semibold uppercase tracking-wider text-neutral-500">
          Properties
        </h4>
        {renderProperties(node.properties)}
        {node.degree !== undefined && (
          <p className="text-xs text-neutral-500">
            Degree: <span className="text-neutral-900 font-medium">{node.degree}</span>
          </p>
        )}
      </div>

      {/* connections */}
      <div className="p-4 border-b border-neutral-200 flex flex-col gap-2">
        <div className="flex items-center justify-between">
          <h4 className="text-xxs font-semibold uppercase tracking-wider text-neutral-500">
            Connections ({connectedEdges.length})
          </h4>
          {!isExpanded(node.id) && (
            <button onClick={handleExpand} className="btn-ghost text-xxs text-neutral-700">
              <Expand className="h-3 w-3" /> Expand
            </button>
          )}
        </div>
        <ul className="flex flex-col gap-1 max-h-48 overflow-y-auto">
          {neighbors.slice(0, 20).map((nb) => (
            <li
              key={nb.id}
              onClick={() => selectNode(nb.id)}
              className="flex items-center gap-2 px-2 py-1.5 rounded-md hover:bg-neutral-100 cursor-pointer text-xs"
            >
              <span className="h-2 w-2 rounded-full" style={{ background: typeIcons[nb.type] ? undefined : "#475569" }} />
              <span className="flex-1 truncate text-neutral-700">{nb.label}</span>
              <span className="text-xxs text-neutral-500">{nb.type}</span>
              <ChevronRight className="h-3 w-3 text-neutral-400" />
            </li>
          ))}
          {neighbors.length > 20 && (
            <li className="text-xxs text-neutral-500 text-center py-1">
              +{neighbors.length - 20} more
            </li>
          )}
        </ul>
      </div>

      {/* actions */}
      <div className="p-4 flex flex-wrap gap-2">
        <button onClick={handleExpand} className="btn-secondary text-xs flex-1">
          <Expand className="h-3.5 w-3.5" /> Expand Neighbourhood
        </button>
      </div>
    </div>
  );
}
