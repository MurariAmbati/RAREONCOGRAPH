import React from "react";
import {
  Radar,
  RadarChart,
  PolarGrid,
  PolarAngleAxis,
  PolarRadiusAxis,
  ResponsiveContainer,
  Legend,
  Tooltip,
} from "recharts";

/* ── types ───────────────────────────────────────────────── */

export interface SimilarityDimension {
  dimension: string;
  fullMark: number;
  [analogName: string]: string | number;
}

interface SimilarityRadarProps {
  /** One entry per dimension; each analog's score is a dynamic key. */
  data: SimilarityDimension[];
  /** Names of analogs to display. Colors are cycled from palette. */
  analogNames: string[];
  className?: string;
}

const palette = [
  "#0a0a0a",
  "#404040",
  "#737373",
  "#a3a3a3",
  "#262626",
  "#525252",
  "#d4d4d4",
  "#171717",
];

export default function SimilarityRadar({
  data,
  analogNames,
  className = "",
}: SimilarityRadarProps) {
  if (data.length === 0) {
    return (
      <div className={`text-center text-sm text-neutral-500 py-10 ${className}`}>
        No similarity data available.
      </div>
    );
  }

  return (
    <div className={`w-full ${className}`} style={{ height: 360 }}>
      <ResponsiveContainer width="100%" height="100%">
        <RadarChart cx="50%" cy="50%" outerRadius="75%" data={data}>
          <PolarGrid stroke="#e5e5e5" />
          <PolarAngleAxis
            dataKey="dimension"
            tick={{ fill: "#525252", fontSize: 11 }}
          />
          <PolarRadiusAxis
            angle={90}
            domain={[0, 1]}
            tick={{ fill: "#737373", fontSize: 9 }}
            tickCount={5}
          />

          {analogNames.map((name, i) => (
            <Radar
              key={name}
              name={name}
              dataKey={name}
              stroke={palette[i % palette.length]}
              fill={palette[i % palette.length]}
              fillOpacity={0.15}
              strokeWidth={2}
              dot={{ r: 3, fill: palette[i % palette.length] }}
            />
          ))}

          <Tooltip
            contentStyle={{
              backgroundColor: "#ffffff",
              border: "1px solid #e5e5e5",
              borderRadius: 8,
              fontSize: 12,
            }}
            itemStyle={{ color: "#171717" }}
            labelStyle={{ color: "#525252", fontWeight: 600 }}
          />
          <Legend
            wrapperStyle={{ fontSize: 11, color: "#525252" }}
            iconType="circle"
          />
        </RadarChart>
      </ResponsiveContainer>
    </div>
  );
}
