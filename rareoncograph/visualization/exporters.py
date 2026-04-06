"""
VisualizationExporter — export visualizations in multiple formats.

Supported formats:
- **JSON** — raw payload for frontend consumption
- **HTML** — self-contained interactive page (Jinja2 rendered)
- **SVG** — vector graphics string
- **PNG** — rasterised via cairosvg (optional dependency)
- **PDF** — via cairosvg (optional dependency)
"""

from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path
from typing import Any, Literal

logger = logging.getLogger(__name__)

ExportFormat = Literal["json", "html", "svg", "png", "pdf"]


# ── Jinja2 HTML templates (inline) ───────────────────────────────────────

_CONSTELLATION_TEMPLATE = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{{ title }}</title>
<style>
  body { margin: 0; font-family: system-ui, sans-serif; background: {{ bg }}; color: {{ fg }}; }
  #canvas { width: 100vw; height: 100vh; }
  .tooltip { position: absolute; padding: 6px 10px; background: rgba(0,0,0,.8); color: #fff;
             border-radius: 4px; font-size: 12px; pointer-events: none; display: none; }
</style>
<script src="https://d3js.org/d3.v7.min.js"></script>
</head>
<body>
<div id="canvas"></div>
<div class="tooltip" id="tip"></div>
<script>
const data = {{ data_json }};
// D3 rendering code
const svg = d3.select("#canvas").append("svg")
  .attr("width", window.innerWidth).attr("height", window.innerHeight);
const g = svg.append("g");

if (data.links) {
  g.selectAll("line").data(data.links).enter().append("line")
    .attr("x1", d => (data.query.x + window.innerWidth/2))
    .attr("y1", d => (data.query.y + window.innerHeight/2))
    .attr("x2", d => { const s = data.stars.find(s => s.id === d.target); return s ? s.x*50+window.innerWidth/2 : 0; })
    .attr("y2", d => { const s = data.stars.find(s => s.id === d.target); return s ? s.y*50+window.innerHeight/2 : 0; })
    .attr("stroke", d => d.analog_type === "direct" ? "#16A34A" : "#ccc")
    .attr("stroke-opacity", d => d.stroke_opacity);
}
if (data.stars) {
  g.selectAll("circle.star").data(data.stars).enter().append("circle")
    .attr("cx", d => d.x*50+window.innerWidth/2).attr("cy", d => d.y*50+window.innerHeight/2)
    .attr("r", d => d.size).attr("fill", d => d.color).attr("opacity", d => d.brightness)
    .on("mouseover", (e, d) => { d3.select("#tip").style("display","block").html(d.name + "<br>Similarity: "+d.similarity); })
    .on("mousemove", e => { d3.select("#tip").style("left", e.pageX+10+"px").style("top", e.pageY+10+"px"); })
    .on("mouseout", () => d3.select("#tip").style("display","none"));
}
</script>
</body>
</html>
"""

_GRAPH_TEMPLATE = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{{ title }}</title>
<style>
  body { margin: 0; font-family: system-ui, sans-serif; background: {{ bg }}; color: {{ fg }}; }
  #graph { width: 100vw; height: 100vh; }
</style>
<script src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
</head>
<body>
<div id="graph"></div>
<script>
const payload = {{ data_json }};
if (payload.format === "visjs") {
  const container = document.getElementById("graph");
  new vis.Network(container, { nodes: new vis.DataSet(payload.nodes), edges: new vis.DataSet(payload.edges) },
                  { physics: { enabled: false } });
}
</script>
</body>
</html>
"""

_LANDSCAPE_TEMPLATE = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{{ title }}</title>
<style>
  body { margin: 20px; font-family: system-ui, sans-serif; background: {{ bg }}; color: {{ fg }}; }
  .section { margin-bottom: 32px; }
  h2 { border-bottom: 1px solid #ccc; padding-bottom: 4px; }
  table { border-collapse: collapse; } td, th { padding: 4px 8px; border: 1px solid #ddd; }
</style>
<script src="https://d3js.org/d3.v7.min.js"></script>
</head>
<body>
<h1>{{ title }}</h1>
<div class="section" id="heatmap"></div>
<div class="section" id="bubbles"></div>
<div class="section" id="timeline"></div>
<script>const data = {{ data_json }};</script>
</body>
</html>
"""


class VisualizationExporter:
    """Export visualization payloads to various formats."""

    def __init__(self, output_dir: str | Path | None = None) -> None:
        self._output_dir = Path(output_dir) if output_dir else Path(tempfile.gettempdir()) / "rareoncograph_viz"
        self._output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------

    def export(
        self,
        payload: dict[str, Any],
        filename: str,
        fmt: ExportFormat = "json",
        title: str = "RareOncoGraph Visualization",
    ) -> Path:
        """Export *payload* to the requested format, returning the output path."""
        if fmt == "json":
            return self._export_json(payload, filename)
        if fmt == "html":
            return self._export_html(payload, filename, title)
        if fmt == "svg":
            return self._export_svg(payload, filename)
        if fmt == "png":
            return self._export_png(payload, filename)
        if fmt == "pdf":
            return self._export_pdf(payload, filename)
        raise ValueError(f"Unsupported export format: {fmt}")

    def export_multi(
        self,
        payload: dict[str, Any],
        filename_stem: str,
        formats: list[ExportFormat],
        title: str = "RareOncoGraph Visualization",
    ) -> dict[ExportFormat, Path]:
        """Export to multiple formats in one call."""
        return {
            fmt: self.export(payload, f"{filename_stem}.{fmt}", fmt, title)
            for fmt in formats
        }

    # ------------------------------------------------------------------
    # JSON
    # ------------------------------------------------------------------

    def _export_json(self, payload: dict[str, Any], filename: str) -> Path:
        path = self._output_dir / self._safe_filename(filename, ".json")
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        logger.info("Exported JSON → %s", path)
        return path

    # ------------------------------------------------------------------
    # HTML
    # ------------------------------------------------------------------

    def _export_html(self, payload: dict[str, Any], filename: str, title: str) -> Path:
        template = self._pick_template(payload)
        html = self._render_template(template, payload, title)
        path = self._output_dir / self._safe_filename(filename, ".html")
        path.write_text(html, encoding="utf-8")
        logger.info("Exported HTML → %s", path)
        return path

    # ------------------------------------------------------------------
    # SVG
    # ------------------------------------------------------------------

    def _export_svg(self, payload: dict[str, Any], filename: str) -> Path:
        svg_str = payload.get("svg", "")
        if not svg_str and "type" in payload:
            svg_str = self._payload_to_svg(payload)
        path = self._output_dir / self._safe_filename(filename, ".svg")
        path.write_text(svg_str, encoding="utf-8")
        logger.info("Exported SVG → %s", path)
        return path

    # ------------------------------------------------------------------
    # PNG (cairosvg)
    # ------------------------------------------------------------------

    def _export_png(self, payload: dict[str, Any], filename: str) -> Path:
        svg_str = payload.get("svg", "") or self._payload_to_svg(payload)
        path = self._output_dir / self._safe_filename(filename, ".png")
        try:
            import cairosvg  # type: ignore[import-untyped]
            cairosvg.svg2png(bytestring=svg_str.encode("utf-8"), write_to=str(path))
        except ImportError:
            logger.warning("cairosvg not installed — writing SVG fallback")
            path = path.with_suffix(".svg")
            path.write_text(svg_str, encoding="utf-8")
        logger.info("Exported PNG → %s", path)
        return path

    # ------------------------------------------------------------------
    # PDF (cairosvg)
    # ------------------------------------------------------------------

    def _export_pdf(self, payload: dict[str, Any], filename: str) -> Path:
        svg_str = payload.get("svg", "") or self._payload_to_svg(payload)
        path = self._output_dir / self._safe_filename(filename, ".pdf")
        try:
            import cairosvg  # type: ignore[import-untyped]
            cairosvg.svg2pdf(bytestring=svg_str.encode("utf-8"), write_to=str(path))
        except ImportError:
            logger.warning("cairosvg not installed — writing SVG fallback")
            path = path.with_suffix(".svg")
            path.write_text(svg_str, encoding="utf-8")
        logger.info("Exported PDF → %s", path)
        return path

    # ------------------------------------------------------------------
    # template helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _pick_template(payload: dict[str, Any]) -> str:
        ptype = payload.get("type") or payload.get("format", "")
        if ptype == "constellation":
            return _CONSTELLATION_TEMPLATE
        if ptype in ("visjs", "cytoscape", "raw"):
            return _GRAPH_TEMPLATE
        return _LANDSCAPE_TEMPLATE

    @staticmethod
    def _render_template(template: str, payload: dict[str, Any], title: str) -> str:
        data_json = json.dumps(payload, default=str)
        return (
            template
            .replace("{{ title }}", title)
            .replace("{{ bg }}", "#FFFFFF")
            .replace("{{ fg }}", "#1A1A2E")
            .replace("{{ data_json }}", data_json)
        )

    @staticmethod
    def _payload_to_svg(payload: dict[str, Any]) -> str:
        """Minimal SVG fallback when no pre-rendered SVG is present."""
        width, height = 800, 600
        lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
            f'<rect width="{width}" height="{height}" fill="#FAFAFA"/>',
            '<text x="20" y="30" font-size="16" fill="#333">RareOncoGraph Visualization</text>',
        ]
        nodes = payload.get("nodes") or payload.get("stars") or []
        for n in nodes[:200]:
            cx = n.get("x", 0)
            cy = n.get("y", 0)
            r = n.get("size", 6)
            fill = n.get("color", "#2563EB")
            label = n.get("name") or n.get("label") or n.get("id", "")
            lines.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}" opacity="0.8"/>')
            lines.append(f'<text x="{cx}" y="{cy - r - 2}" font-size="8" text-anchor="middle" fill="#333">{label}</text>')
        lines.append("</svg>")
        return "\n".join(lines)

    @staticmethod
    def _safe_filename(name: str, default_ext: str) -> str:
        """Ensure the filename has an extension."""
        if "." not in name.rsplit("/", 1)[-1]:
            name += default_ext
        return name
