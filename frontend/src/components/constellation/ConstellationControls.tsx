import React from "react";
import { SlidersHorizontal, RotateCcw, ZoomIn, ZoomOut } from "lucide-react";
import type { AnalogType } from "@/api/types";

const analogTypes: { type: AnalogType; label: string; color: string }[] = [
  { type: "molecular", label: "Molecular", color: "bg-neutral-900" },
  { type: "clinical", label: "Clinical", color: "bg-neutral-700" },
  { type: "pathway", label: "Pathway", color: "bg-neutral-500" },
  { type: "therapeutic", label: "Therapeutic", color: "bg-neutral-600" },
  { type: "epidemiologic", label: "Epidemiologic", color: "bg-neutral-400" },
  { type: "histologic", label: "Histologic", color: "bg-neutral-300" },
];

interface ConstellationControlsProps {
  similarityThreshold: number;
  onSimilarityChange: (v: number) => void;
  activeTypes: Set<AnalogType>;
  onToggleType: (t: AnalogType) => void;
  onResetCamera: () => void;
  onZoomIn: () => void;
  onZoomOut: () => void;
  autoRotate: boolean;
  onToggleAutoRotate: () => void;
  analogCount: number;
}

export default function ConstellationControls({
  similarityThreshold,
  onSimilarityChange,
  activeTypes,
  onToggleType,
  onResetCamera,
  onZoomIn,
  onZoomOut,
  autoRotate,
  onToggleAutoRotate,
  analogCount,
}: ConstellationControlsProps) {
  return (
    <div className="absolute left-4 top-4 z-20 w-64 rounded-xl border border-neutral-200 bg-white/90 backdrop-blur-md shadow-2xl">
      {/* header */}
      <div className="flex items-center gap-2 px-4 py-3 border-b border-neutral-200">
        <SlidersHorizontal className="h-4 w-4 text-neutral-700" />
        <h3 className="text-xs font-semibold text-neutral-900">Controls</h3>
        <span className="ml-auto badge bg-neutral-100 text-neutral-700">
          {analogCount} analogs
        </span>
      </div>

      <div className="p-4 flex flex-col gap-5">
        {/* similarity threshold */}
        <div>
          <div className="flex items-center justify-between mb-1.5">
            <label className="text-xxs font-semibold uppercase tracking-wider text-neutral-500">
              Min Similarity
            </label>
            <span className="text-xs font-mono text-neutral-700">
              {(similarityThreshold * 100).toFixed(0)}%
            </span>
          </div>
          <input
            type="range"
            min={0}
            max={100}
            value={similarityThreshold * 100}
            onChange={(e) => onSimilarityChange(Number(e.target.value) / 100)}
            className="w-full accent-neutral-900"
          />
        </div>

        {/* analog type filters */}
        <div>
          <h4 className="text-xxs font-semibold uppercase tracking-wider text-neutral-500 mb-2">
            Analog Types
          </h4>
          <div className="flex flex-col gap-1.5">
            {analogTypes.map(({ type, label, color }) => (
              <label
                key={type}
                className="flex items-center gap-2 text-xs cursor-pointer text-neutral-600 hover:text-neutral-900"
              >
                <input
                  type="checkbox"
                  checked={activeTypes.has(type)}
                  onChange={() => onToggleType(type)}
                  className="rounded border-neutral-300 bg-white text-neutral-900 focus:ring-neutral-500 h-3.5 w-3.5"
                />
                <span className={`h-2 w-2 rounded-full ${color}`} />
                {label}
              </label>
            ))}
          </div>
        </div>

        {/* camera controls */}
        <div>
          <h4 className="text-xxs font-semibold uppercase tracking-wider text-neutral-500 mb-2">
            Camera
          </h4>
          <div className="flex gap-2">
            <button onClick={onZoomIn} className="btn-secondary flex-1 text-xs py-1.5">
              <ZoomIn className="h-3.5 w-3.5" />
            </button>
            <button onClick={onZoomOut} className="btn-secondary flex-1 text-xs py-1.5">
              <ZoomOut className="h-3.5 w-3.5" />
            </button>
            <button onClick={onResetCamera} className="btn-secondary flex-1 text-xs py-1.5">
              <RotateCcw className="h-3.5 w-3.5" />
            </button>
          </div>
          <label className="flex items-center gap-2 mt-2 text-xs text-neutral-600 cursor-pointer">
            <input
              type="checkbox"
              checked={autoRotate}
              onChange={onToggleAutoRotate}
              className="rounded border-neutral-300 bg-white text-neutral-900 focus:ring-neutral-500 h-3.5 w-3.5"
            />
            Auto-rotate
          </label>
        </div>
      </div>
    </div>
  );
}
