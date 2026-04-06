import React, { useMemo } from "react";
import type { EvidenceTier } from "@/api/types";

/* ── types ───────────────────────────────────────────────── */

interface HeatmapCell {
  gene: string;
  drug: string;
  tier: EvidenceTier;
  count: number;
}

interface EvidenceHeatmapProps {
  data: HeatmapCell[];
  className?: string;
}

const tierFills: Record<EvidenceTier, string> = {
  I: "#0a0a0a",
  II: "#404040",
  III: "#737373",
  IV: "#a3a3a3",
};

function tierToOpacity(tier: EvidenceTier, count: number): number {
  const base = { I: 0.9, II: 0.7, III: 0.5, IV: 0.35 }[tier];
  return Math.min(1, base + count * 0.04);
}

export default function EvidenceHeatmap({ data, className = "" }: EvidenceHeatmapProps) {
  const { genes, drugs, matrix } = useMemo(() => {
    const geneSet = new Set<string>();
    const drugSet = new Set<string>();
    const map = new Map<string, HeatmapCell>();

    for (const cell of data) {
      geneSet.add(cell.gene);
      drugSet.add(cell.drug);
      const key = `${cell.gene}::${cell.drug}`;
      const existing = map.get(key);
      if (!existing || tierToOpacity(cell.tier, cell.count) > tierToOpacity(existing.tier, existing.count)) {
        map.set(key, cell);
      }
    }

    return {
      genes: [...geneSet].sort(),
      drugs: [...drugSet].sort(),
      matrix: map,
    };
  }, [data]);

  if (genes.length === 0 || drugs.length === 0) {
    return (
      <div className={`text-center text-sm text-neutral-500 py-10 ${className}`}>
        No heatmap data available.
      </div>
    );
  }

  const cellSize = 36;
  const labelWidth = 90;
  const labelHeight = 80;
  const svgWidth = labelWidth + drugs.length * cellSize + 80;
  const svgHeight = labelHeight + genes.length * cellSize + 20;

  return (
    <div className={`overflow-auto ${className}`}>
      <svg
        width={svgWidth}
        height={svgHeight}
        className="font-sans"
        viewBox={`0 0 ${svgWidth} ${svgHeight}`}
      >
        {/* drug labels (top) */}
        {drugs.map((drug, di) => (
          <text
            key={drug}
            x={labelWidth + di * cellSize + cellSize / 2}
            y={labelHeight - 8}
            textAnchor="end"
            transform={`rotate(-45, ${labelWidth + di * cellSize + cellSize / 2}, ${labelHeight - 8})`}
            className="fill-neutral-500 text-[9px]"
          >
            {drug.length > 12 ? drug.slice(0, 12) + "…" : drug}
          </text>
        ))}

        {/* gene labels (left) */}
        {genes.map((gene, gi) => (
          <text
            key={gene}
            x={labelWidth - 6}
            y={labelHeight + gi * cellSize + cellSize / 2 + 4}
            textAnchor="end"
            className="fill-neutral-500 text-[10px] font-medium"
          >
            {gene}
          </text>
        ))}

        {/* cells */}
        {genes.map((gene, gi) =>
          drugs.map((drug, di) => {
            const key = `${gene}::${drug}`;
            const cell = matrix.get(key);
            return (
              <g key={key}>
                <rect
                  x={labelWidth + di * cellSize}
                  y={labelHeight + gi * cellSize}
                  width={cellSize - 2}
                  height={cellSize - 2}
                  rx={4}
                  fill={cell ? tierFills[cell.tier] : "#f5f5f5"}
                  opacity={cell ? tierToOpacity(cell.tier, cell.count) : 0.15}
                >
                  <title>
                    {cell
                      ? `${gene} + ${drug}: Tier ${cell.tier} (${cell.count})`
                      : `${gene} + ${drug}: No evidence`}
                  </title>
                </rect>
                {cell && (
                  <text
                    x={labelWidth + di * cellSize + cellSize / 2 - 1}
                    y={labelHeight + gi * cellSize + cellSize / 2 + 3}
                    textAnchor="middle"
                    className="fill-white text-[8px] font-bold pointer-events-none"
                    opacity={0.85}
                  >
                    {cell.count}
                  </text>
                )}
              </g>
            );
          }),
        )}

        {/* legend */}
        {(["I", "II", "III", "IV"] as EvidenceTier[]).map((tier, i) => (
          <g
            key={tier}
            transform={`translate(${labelWidth + drugs.length * cellSize + 16}, ${labelHeight + i * 22})`}
          >
            <rect width={14} height={14} rx={3} fill={tierFills[tier]} opacity={0.8} />
            <text x={20} y={11} className="fill-neutral-500 text-[9px]">
              Tier {tier}
            </text>
          </g>
        ))}
      </svg>
    </div>
  );
}
