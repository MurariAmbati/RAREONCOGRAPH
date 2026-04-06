import React, { useRef, useEffect, useMemo } from "react";
import * as d3 from "d3";

/* ── types ───────────────────────────────────────────────── */

export interface SurvivalDataPoint {
  time: number;      // months
  survival: number;  // 0-1
  ci_lower?: number;
  ci_upper?: number;
}

export interface SurvivalCurveGroup {
  name: string;
  color: string;
  data: SurvivalDataPoint[];
  median_survival?: number;
}

interface SurvivalCurveProps {
  groups: SurvivalCurveGroup[];
  title?: string;
  xLabel?: string;
  yLabel?: string;
  width?: number;
  height?: number;
  className?: string;
}

export default function SurvivalCurve({
  groups,
  title = "Kaplan-Meier Survival",
  xLabel = "Time (months)",
  yLabel = "Survival Probability",
  width = 640,
  height = 400,
  className = "",
}: SurvivalCurveProps) {
  const svgRef = useRef<SVGSVGElement>(null);

  const margin = useMemo(() => ({ top: 30, right: 130, bottom: 50, left: 60 }), []);

  useEffect(() => {
    if (!svgRef.current || groups.length === 0) return;

    const svg = d3.select(svgRef.current);
    svg.selectAll("*").remove();

    const innerW = width - margin.left - margin.right;
    const innerH = height - margin.top - margin.bottom;

    const g = svg
      .append("g")
      .attr("transform", `translate(${margin.left},${margin.top})`);

    /* ── scales ──────────────────────────────────────── */
    const maxTime = d3.max(groups.flatMap((gr) => gr.data.map((d) => d.time))) ?? 60;
    const xScale = d3.scaleLinear().domain([0, maxTime]).range([0, innerW]);
    const yScale = d3.scaleLinear().domain([0, 1]).range([innerH, 0]);

    /* ── axes ────────────────────────────────────────── */
    g.append("g")
      .attr("transform", `translate(0,${innerH})`)
      .call(d3.axisBottom(xScale).ticks(8))
      .call((axis) => axis.selectAll("text").attr("fill", "#525252").attr("font-size", 10))
      .call((axis) => axis.selectAll("line").attr("stroke", "#e5e5e5"))
      .call((axis) => axis.select(".domain").attr("stroke", "#e5e5e5"));

    g.append("g")
      .call(d3.axisLeft(yScale).ticks(5).tickFormat(d3.format(".0%")))
      .call((axis) => axis.selectAll("text").attr("fill", "#525252").attr("font-size", 10))
      .call((axis) => axis.selectAll("line").attr("stroke", "#e5e5e5"))
      .call((axis) => axis.select(".domain").attr("stroke", "#e5e5e5"));

    /* grid lines */
    g.append("g")
      .attr("class", "grid")
      .selectAll("line")
      .data(yScale.ticks(5))
      .join("line")
      .attr("x1", 0)
      .attr("x2", innerW)
      .attr("y1", (d) => yScale(d))
      .attr("y2", (d) => yScale(d))
      .attr("stroke", "#f5f5f5")
      .attr("stroke-dasharray", "2,3");

    /* ── axis labels ─────────────────────────────────── */
    g.append("text")
      .attr("x", innerW / 2)
      .attr("y", innerH + 40)
      .attr("text-anchor", "middle")
      .attr("fill", "#737373")
      .attr("font-size", 11)
      .text(xLabel);

    g.append("text")
      .attr("transform", "rotate(-90)")
      .attr("x", -innerH / 2)
      .attr("y", -45)
      .attr("text-anchor", "middle")
      .attr("fill", "#737373")
      .attr("font-size", 11)
      .text(yLabel);

    /* title */
    svg
      .append("text")
      .attr("x", width / 2)
      .attr("y", 18)
      .attr("text-anchor", "middle")
      .attr("fill", "#171717")
      .attr("font-size", 13)
      .attr("font-weight", 600)
      .text(title);

    /* ── step-line generator ─────────────────────────── */
    const stepLine = d3
      .line<SurvivalDataPoint>()
      .x((d) => xScale(d.time))
      .y((d) => yScale(d.survival))
      .curve(d3.curveStepAfter);

    /* ── draw groups ─────────────────────────────────── */
    groups.forEach((grp, gi) => {
      /* confidence interval area */
      if (grp.data.some((d) => d.ci_lower !== undefined)) {
        const areaGen = d3
          .area<SurvivalDataPoint>()
          .x((d) => xScale(d.time))
          .y0((d) => yScale(d.ci_lower ?? d.survival))
          .y1((d) => yScale(d.ci_upper ?? d.survival))
          .curve(d3.curveStepAfter);

        g.append("path")
          .datum(grp.data)
          .attr("d", areaGen)
          .attr("fill", grp.color)
          .attr("opacity", 0.1);
      }

      /* survival line */
      g.append("path")
        .datum(grp.data)
        .attr("d", stepLine)
        .attr("fill", "none")
        .attr("stroke", grp.color)
        .attr("stroke-width", 2)
        .attr("opacity", 0.9);

      /* median dashed line */
      if (grp.median_survival !== undefined) {
        const my = yScale(0.5);
        const mx = xScale(grp.median_survival);

        g.append("line")
          .attr("x1", 0)
          .attr("x2", mx)
          .attr("y1", my)
          .attr("y2", my)
          .attr("stroke", grp.color)
          .attr("stroke-dasharray", "4,3")
          .attr("opacity", 0.5);

        g.append("line")
          .attr("x1", mx)
          .attr("x2", mx)
          .attr("y1", my)
          .attr("y2", innerH)
          .attr("stroke", grp.color)
          .attr("stroke-dasharray", "4,3")
          .attr("opacity", 0.5);
      }

      /* legend entry */
      const legendY = 10 + gi * 20;
      const legendX = innerW + 14;

      g.append("line")
        .attr("x1", legendX)
        .attr("x2", legendX + 18)
        .attr("y1", legendY)
        .attr("y2", legendY)
        .attr("stroke", grp.color)
        .attr("stroke-width", 2);

      g.append("text")
        .attr("x", legendX + 24)
        .attr("y", legendY + 4)
        .attr("fill", "#525252")
        .attr("font-size", 10)
        .text(grp.name);
    });
  }, [groups, width, height, margin, title, xLabel, yLabel]);

  if (groups.length === 0) {
    return (
      <div className={`text-center text-sm text-neutral-500 py-10 ${className}`}>
        No survival data available.
      </div>
    );
  }

  return (
    <div className={className}>
      <svg
        ref={svgRef}
        width={width}
        height={height}
        viewBox={`0 0 ${width} ${height}`}
        className="overflow-visible"
      />
    </div>
  );
}
