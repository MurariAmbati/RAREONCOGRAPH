import React from "react";
import { useNavigate } from "react-router-dom";
import { Dna, Activity, Clock, ChevronRight, Play, Eye } from "lucide-react";
import type { CaseListItem, AnalysisStatus } from "@/api/types";

interface CaseCardProps {
  caseItem: CaseListItem;
  onSelect?: (c: CaseListItem) => void;
}

const statusConfig: Record<AnalysisStatus, { color: string; label: string }> = {
  pending: { color: "bg-neutral-400", label: "Pending" },
  running: { color: "bg-neutral-600 animate-pulse", label: "Running" },
  completed: { color: "bg-neutral-900", label: "Completed" },
  failed: { color: "bg-neutral-300", label: "Failed" },
  cancelled: { color: "bg-neutral-400", label: "Cancelled" },
};

export default function CaseCard({ caseItem, onSelect }: CaseCardProps) {
  const navigate = useNavigate();
  const status = statusConfig[caseItem.status];

  return (
    <div
      onClick={() => onSelect?.(caseItem)}
      className="card-hover flex flex-col gap-3"
    >
      {/* top row */}
      <div className="flex items-start justify-between">
        <div className="flex items-center gap-2">
          <div className={`h-2 w-2 rounded-full ${status.color}`} />
          <span className="text-xxs text-neutral-500 font-medium uppercase tracking-wide">
            {status.label}
          </span>
        </div>
        <span className="text-xxs text-neutral-500 tabular-nums">
          {caseItem.id.slice(0, 8)}
        </span>
      </div>

      {/* disease name */}
      <h3 className="text-sm font-semibold text-neutral-900 leading-snug">
        {caseItem.disease_name}
      </h3>

      {/* meta chips */}
      <div className="flex flex-wrap gap-2">
        {caseItem.oncotree_code && (
          <span className="badge bg-neutral-100 text-neutral-700">
            {caseItem.oncotree_code}
          </span>
        )}
        <span className="badge bg-neutral-100 text-neutral-600 flex items-center gap-1">
          <Dna className="h-3 w-3" />
          {caseItem.biomarker_count} biomarker{caseItem.biomarker_count !== 1 ? "s" : ""}
        </span>
      </div>

      {/* footer */}
      <div className="flex items-center justify-between pt-2 border-t border-neutral-200">
        <span className="flex items-center gap-1 text-xxs text-neutral-500">
          <Clock className="h-3 w-3" />
          {new Date(caseItem.created_at).toLocaleDateString()}
        </span>
        <div className="flex gap-1">
          {caseItem.status === "completed" && (
            <button
              onClick={(e) => {
                e.stopPropagation();
                navigate(`/case/${caseItem.id}`);
              }}
              className="btn-ghost text-xxs text-neutral-700"
              title="View results"
            >
              <Eye className="h-3.5 w-3.5" />
            </button>
          )}
          {caseItem.status === "pending" && (
            <button
              onClick={(e) => {
                e.stopPropagation();
                navigate(`/case/${caseItem.id}/run`);
              }}
              className="btn-ghost text-xxs text-neutral-700"
              title="Run analysis"
            >
              <Play className="h-3.5 w-3.5" />
            </button>
          )}
          <button
            onClick={(e) => {
              e.stopPropagation();
              navigate(`/case/${caseItem.id}`);
            }}
            className="btn-ghost text-xxs"
          >
            <ChevronRight className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>
    </div>
  );
}
