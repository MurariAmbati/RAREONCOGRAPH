import React from "react";
import {
  ExternalLink,
  Dna,
  Pill,
  Microscope,
  ThumbsUp,
  ThumbsDown,
  Minus,
} from "lucide-react";
import TierBadge from "./TierBadge";
import type { Evidence } from "@/api/types";

interface EvidenceCardProps {
  evidence: Evidence;
  compact?: boolean;
  onClick?: () => void;
}

const directionIcons: Record<string, React.ReactNode> = {
  supports: <ThumbsUp className="h-4 w-4 text-neutral-700" />,
  refutes: <ThumbsDown className="h-4 w-4 text-neutral-400" />,
  neutral: <Minus className="h-4 w-4 text-neutral-500" />,
  does_not_support: <ThumbsDown className="h-4 w-4 text-neutral-400" />,
};

export default function EvidenceCard({
  evidence,
  compact = false,
  onClick,
}: EvidenceCardProps) {
  return (
    <div
      onClick={onClick}
      className={`card-hover flex flex-col gap-3 ${compact ? "p-3" : "p-5"} ${
        onClick ? "cursor-pointer" : ""
      }`}
    >
      {/* header row */}
      <div className="flex items-start justify-between gap-2">
        <div className="flex items-center gap-2">
          <TierBadge tier={evidence.tier} />
          {directionIcons[evidence.direction]}
        </div>
        <span className="text-xxs text-neutral-500 tabular-nums">
          Score: {(evidence.score ?? 0).toFixed(2)}
        </span>
      </div>

      {/* statement */}
      <p className={`text-neutral-700 ${compact ? "text-xs line-clamp-2" : "text-sm"}`}>
        {evidence.statement}
      </p>

      {/* entity pills */}
      <div className="flex flex-wrap gap-2">
        {evidence.gene && (
          <span className="inline-flex items-center gap-1 rounded-md bg-neutral-100 px-2 py-0.5 text-xxs text-neutral-700">
            <Dna className="h-3 w-3" />
            {evidence.gene}
          </span>
        )}
        {evidence.variant && (
          <span className="inline-flex items-center gap-1 rounded-md bg-neutral-100 px-2 py-0.5 text-xxs text-neutral-600">
            {evidence.variant}
          </span>
        )}
        {evidence.drug && (
          <span className="inline-flex items-center gap-1 rounded-md bg-neutral-100 px-2 py-0.5 text-xxs text-neutral-700">
            <Pill className="h-3 w-3" />
            {evidence.drug}
          </span>
        )}
        {evidence.disease && (
          <span className="inline-flex items-center gap-1 rounded-md bg-neutral-100 px-2 py-0.5 text-xxs text-neutral-600">
            <Microscope className="h-3 w-3" />
            {evidence.disease}
          </span>
        )}
      </div>

      {/* footer: source + publication */}
      <div className="flex items-center justify-between text-xxs text-neutral-500">
        <span>Source: {evidence.source}</span>
        {evidence.source_url && (
          <a
            href={evidence.source_url}
            target="_blank"
            rel="noopener noreferrer"
            onClick={(e) => e.stopPropagation()}
            className="inline-flex items-center gap-1 text-neutral-700 hover:underline"
          >
            <ExternalLink className="h-3 w-3" />
            View source
          </a>
        )}
      </div>

      {/* publication info */}
      {evidence.publication_title && (
        <div className="border-t border-neutral-200 pt-2 text-xxs text-neutral-500">
          <p className="line-clamp-1 italic">{evidence.publication_title}</p>
          {evidence.publication_year && (
            <span className="text-neutral-400">({evidence.publication_year})</span>
          )}
        </div>
      )}
    </div>
  );
}
