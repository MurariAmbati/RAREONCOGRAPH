"""
PathwayMap — overlay patient molecular data on pathway diagrams.

Produces JSON / SVG-fragment output that highlights:
- Mutated genes (filled red, with variant label)
- Altered expression (gradient fill: blue = under, red = over)
- Therapeutic targets (gold border, drug name annotation)
on KEGG-like pathway layouts.
"""

from __future__ import annotations

import logging
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Sequence

from rareoncograph.visualization.color_schemes import ColorSchemeManager

logger = logging.getLogger(__name__)


# ── data models ───────────────────────────────────────────────────────────

@dataclass
class PathwayNode:
    """A gene / protein box in the pathway diagram."""
    gene: str
    x: float
    y: float
    width: float = 46.0
    height: float = 17.0
    pathway_id: str = ""
    kegg_id: str = ""
    group: str = ""


@dataclass
class PathwayEdge:
    """An interaction / reaction arrow."""
    source_gene: str
    target_gene: str
    interaction_type: Literal["activation", "inhibition", "phosphorylation",
                               "binding", "expression", "indirect", "other"] = "other"


@dataclass
class MolecularOverlay:
    """Patient-specific alterations to overlay on the pathway."""
    mutated_genes: dict[str, str] = field(default_factory=dict)        # gene -> variant label
    expression_changes: dict[str, float] = field(default_factory=dict) # gene -> log2FC
    copy_number: dict[str, str] = field(default_factory=dict)          # gene -> "amp" | "del"
    therapeutic_targets: dict[str, list[str]] = field(default_factory=dict)  # gene -> [drug names]
    fusions: dict[str, str] = field(default_factory=dict)              # gene -> fusion partner


@dataclass
class PathwayMapConfig:
    canvas_width: float = 900.0
    canvas_height: float = 600.0
    mutation_color: str = "#DC2626"
    amplification_color: str = "#7C3AED"
    deletion_color: str = "#2563EB"
    target_border_color: str = "#D97706"
    fusion_color: str = "#0891B2"
    expression_up_color: str = "#DC2626"
    expression_down_color: str = "#2563EB"
    default_fill: str = "#E5E7EB"
    default_stroke: str = "#6B7280"
    font_size: float = 9.0
    target_border_width: float = 3.0


# ── main class ────────────────────────────────────────────────────────────

class PathwayMap:
    """Build patient-specific pathway overlay visualizations."""

    def __init__(self, config: PathwayMapConfig | None = None) -> None:
        self._cfg = config or PathwayMapConfig()
        self._colors = ColorSchemeManager()

    # ------------------------------------------------------------------
    # JSON output (for D3 / Cytoscape frontend)
    # ------------------------------------------------------------------

    def to_json(
        self,
        pathway_name: str,
        nodes: Sequence[PathwayNode],
        edges: Sequence[PathwayEdge],
        overlay: MolecularOverlay,
    ) -> dict[str, Any]:
        gene_idx = {n.gene: n for n in nodes}
        annotated_nodes = self._annotate_nodes(list(nodes), overlay)
        annotated_edges = self._annotate_edges(list(edges), overlay, gene_idx)

        return {
            "type": "pathway_map",
            "pathway": pathway_name,
            "canvas": {"width": self._cfg.canvas_width, "height": self._cfg.canvas_height},
            "nodes": annotated_nodes,
            "edges": annotated_edges,
            "legend": self._build_legend(overlay),
            "summary": self._build_summary(nodes, overlay),
        }

    # ------------------------------------------------------------------
    # SVG output
    # ------------------------------------------------------------------

    def to_svg(
        self,
        pathway_name: str,
        nodes: Sequence[PathwayNode],
        edges: Sequence[PathwayEdge],
        overlay: MolecularOverlay,
    ) -> str:
        """Render an SVG string of the pathway overlay."""
        w, h = self._cfg.canvas_width, self._cfg.canvas_height
        svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg",
                         width=str(w), height=str(h), viewBox=f"0 0 {w} {h}")

        # background
        ET.SubElement(svg, "rect", width=str(w), height=str(h),
                      fill=self._colors.theme_colors.background)

        # title
        title = ET.SubElement(svg, "text", x="10", y="20",
                              fill=self._colors.theme_colors.foreground)
        title.set("font-size", "14")
        title.set("font-weight", "bold")
        title.text = pathway_name

        gene_idx = {n.gene: n for n in nodes}

        # draw edges first (behind nodes)
        for edge in edges:
            src = gene_idx.get(edge.source_gene)
            tgt = gene_idx.get(edge.target_gene)
            if not src or not tgt:
                continue
            self._svg_edge(svg, src, tgt, edge, overlay)

        # draw nodes
        for node in nodes:
            self._svg_node(svg, node, overlay)

        return ET.tostring(svg, encoding="unicode")

    # ------------------------------------------------------------------
    # node annotation
    # ------------------------------------------------------------------

    def _annotate_nodes(
        self,
        nodes: list[PathwayNode],
        overlay: MolecularOverlay,
    ) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for n in nodes:
            entry: dict[str, Any] = {
                "gene": n.gene,
                "x": n.x, "y": n.y,
                "width": n.width, "height": n.height,
                "fill": self._cfg.default_fill,
                "stroke": self._cfg.default_stroke,
                "stroke_width": 1,
                "labels": [n.gene],
                "alterations": [],
            }

            if n.gene in overlay.mutated_genes:
                entry["fill"] = self._cfg.mutation_color
                entry["alterations"].append({"type": "mutation", "label": overlay.mutated_genes[n.gene]})
                entry["labels"].append(overlay.mutated_genes[n.gene])

            if n.gene in overlay.copy_number:
                cn = overlay.copy_number[n.gene]
                entry["fill"] = self._cfg.amplification_color if cn == "amp" else self._cfg.deletion_color
                entry["alterations"].append({"type": "cnv", "label": cn.upper()})

            if n.gene in overlay.expression_changes:
                fc = overlay.expression_changes[n.gene]
                entry["fill"] = self._expression_color(fc)
                entry["alterations"].append({"type": "expression", "log2fc": round(fc, 3)})

            if n.gene in overlay.fusions:
                entry["stroke"] = self._cfg.fusion_color
                entry["stroke_width"] = 2
                entry["alterations"].append({"type": "fusion", "partner": overlay.fusions[n.gene]})

            if n.gene in overlay.therapeutic_targets:
                entry["stroke"] = self._cfg.target_border_color
                entry["stroke_width"] = self._cfg.target_border_width
                entry["alterations"].append({
                    "type": "therapeutic_target",
                    "drugs": overlay.therapeutic_targets[n.gene],
                })

            result.append(entry)
        return result

    def _annotate_edges(
        self,
        edges: list[PathwayEdge],
        overlay: MolecularOverlay,
        gene_idx: dict[str, PathwayNode],
    ) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for e in edges:
            src = gene_idx.get(e.source_gene)
            tgt = gene_idx.get(e.target_gene)
            if not src or not tgt:
                continue
            is_altered = (
                e.source_gene in overlay.mutated_genes
                or e.target_gene in overlay.mutated_genes
            )
            marker = "tee" if e.interaction_type == "inhibition" else "arrow"
            result.append({
                "source": e.source_gene,
                "target": e.target_gene,
                "type": e.interaction_type,
                "x1": src.x + src.width / 2,
                "y1": src.y + src.height / 2,
                "x2": tgt.x + tgt.width / 2,
                "y2": tgt.y + tgt.height / 2,
                "color": self._cfg.mutation_color if is_altered else self._cfg.default_stroke,
                "width": 2 if is_altered else 1,
                "marker": marker,
                "dash": "5,3" if e.interaction_type == "indirect" else "none",
            })
        return result

    # ------------------------------------------------------------------
    # SVG helpers
    # ------------------------------------------------------------------

    def _svg_node(self, parent: ET.Element, node: PathwayNode, overlay: MolecularOverlay) -> None:
        fill = self._cfg.default_fill
        stroke = self._cfg.default_stroke
        sw = "1"

        if node.gene in overlay.mutated_genes:
            fill = self._cfg.mutation_color
        if node.gene in overlay.copy_number:
            fill = self._cfg.amplification_color if overlay.copy_number[node.gene] == "amp" else self._cfg.deletion_color
        if node.gene in overlay.expression_changes:
            fill = self._expression_color(overlay.expression_changes[node.gene])
        if node.gene in overlay.therapeutic_targets:
            stroke = self._cfg.target_border_color
            sw = str(self._cfg.target_border_width)
        if node.gene in overlay.fusions:
            stroke = self._cfg.fusion_color
            sw = "2"

        ET.SubElement(parent, "rect",
                      x=str(node.x), y=str(node.y),
                      width=str(node.width), height=str(node.height),
                      fill=fill, stroke=stroke, rx="3").\
            set("stroke-width", sw)

        txt = ET.SubElement(parent, "text",
                            x=str(node.x + node.width / 2),
                            y=str(node.y + node.height / 2 + 3),
                            fill="#FFFFFF" if fill != self._cfg.default_fill else "#1A1A2E")
        txt.set("font-size", str(self._cfg.font_size))
        txt.set("text-anchor", "middle")
        txt.text = node.gene

    def _svg_edge(
        self, parent: ET.Element, src: PathwayNode, tgt: PathwayNode,
        edge: PathwayEdge, overlay: MolecularOverlay,
    ) -> None:
        is_altered = edge.source_gene in overlay.mutated_genes or edge.target_gene in overlay.mutated_genes
        color = self._cfg.mutation_color if is_altered else self._cfg.default_stroke
        attrs = {
            "x1": str(src.x + src.width / 2),
            "y1": str(src.y + src.height / 2),
            "x2": str(tgt.x + tgt.width / 2),
            "y2": str(tgt.y + tgt.height / 2),
            "stroke": color,
        }
        line = ET.SubElement(parent, "line", **attrs)
        line.set("stroke-width", "2" if is_altered else "1")
        if edge.interaction_type == "indirect":
            line.set("stroke-dasharray", "5,3")

    # ------------------------------------------------------------------
    # colour interpolation
    # ------------------------------------------------------------------

    def _expression_color(self, log2fc: float) -> str:
        """Interpolate from blue (down) through white to red (up)."""
        clamped = max(-4.0, min(4.0, log2fc))
        t = (clamped + 4.0) / 8.0  # 0..1
        if t < 0.5:
            frac = t / 0.5
            r, g, b = int(37 + frac * 218), int(99 + frac * 156), int(235 - frac * 0)
        else:
            frac = (t - 0.5) / 0.5
            r, g, b = int(255), int(255 - frac * 217), int(235 - frac * 197)
        return f"#{r:02X}{g:02X}{b:02X}"

    # ------------------------------------------------------------------
    # legend / summary
    # ------------------------------------------------------------------

    def _build_legend(self, overlay: MolecularOverlay) -> list[dict[str, str]]:
        legend: list[dict[str, str]] = []
        if overlay.mutated_genes:
            legend.append({"label": "Mutation", "color": self._cfg.mutation_color})
        if any(v == "amp" for v in overlay.copy_number.values()):
            legend.append({"label": "Amplification", "color": self._cfg.amplification_color})
        if any(v == "del" for v in overlay.copy_number.values()):
            legend.append({"label": "Deletion", "color": self._cfg.deletion_color})
        if overlay.expression_changes:
            legend.append({"label": "Expression ↑", "color": self._cfg.expression_up_color})
            legend.append({"label": "Expression ↓", "color": self._cfg.expression_down_color})
        if overlay.therapeutic_targets:
            legend.append({"label": "Therapeutic Target", "color": self._cfg.target_border_color})
        if overlay.fusions:
            legend.append({"label": "Fusion", "color": self._cfg.fusion_color})
        return legend

    @staticmethod
    def _build_summary(
        nodes: Sequence[PathwayNode],
        overlay: MolecularOverlay,
    ) -> dict[str, Any]:
        all_genes = {n.gene for n in nodes}
        altered = (
            set(overlay.mutated_genes)
            | set(overlay.copy_number)
            | set(overlay.expression_changes)
            | set(overlay.fusions)
        )
        targeted = set(overlay.therapeutic_targets)
        return {
            "total_pathway_genes": len(all_genes),
            "altered_genes": len(altered & all_genes),
            "targeted_genes": len(targeted & all_genes),
            "alteration_fraction": round(len(altered & all_genes) / max(len(all_genes), 1), 4),
        }
