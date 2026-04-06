"""
Color scheme management for RareOncoGraph visualizations.

Provides:
- TCGA-convention cancer type colours
- Evidence tier palettes
- Node-type / edge-type colours
- Accessibility-compliant (WCAG 2.1 AA) colourblind-safe palettes
- Dark / light theme support
"""

from __future__ import annotations

import colorsys
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal, Sequence

from rareoncograph.constants import AnalogType, EdgeType, EvidenceTier, NodeType

logger = logging.getLogger(__name__)

Theme = Literal["light", "dark"]


# ── TCGA-inspired cancer colours ─────────────────────────────────────────

TCGA_CANCER_COLORS: dict[str, str] = {
    "ACC": "#7E3794", "BLCA": "#CFCF3C", "BRCA": "#ED2891",
    "CESC": "#FFD068", "CHOL": "#1F78B4", "COAD": "#00B0F0",
    "DLBC": "#9933CC", "ESCA": "#FDB462", "GBM": "#6A3D9A",
    "HNSC": "#97D54C", "KICH": "#E31A1C", "KIRC": "#FF7F00",
    "KIRP": "#FA9FB5", "LAML": "#756BB1", "LGG": "#CAB2D6",
    "LIHC": "#02818A", "LUAD": "#B2DF8A", "LUSC": "#33A02C",
    "MESO": "#D9D9D9", "OV": "#FDBF6F", "PAAD": "#80B1D3",
    "PCPG": "#737373", "PRAD": "#7FC97F", "READ": "#FB9A99",
    "SARC": "#3182BD", "SKCM": "#252525", "STAD": "#FDE0EF",
    "TGCT": "#E6AB02", "THCA": "#DE77AE", "THYM": "#C7E9C0",
    "UCEC": "#CCEBC5", "UCS": "#A65628", "UVM": "#BEAED4",
}

# ── Colour-blind-safe categorical palette (Okabe–Ito) ────────────────────

COLORBLIND_SAFE: list[str] = [
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#009E73",  # bluish green
    "#F0E442",  # yellow
    "#0072B2",  # blue
    "#D55E00",  # vermilion
    "#CC79A7",  # reddish purple
    "#000000",  # black
]


@dataclass
class ThemeColors:
    """Base colours that change with the theme."""
    background: str
    foreground: str
    surface: str
    border: str
    muted: str
    primary: str
    secondary: str
    accent: str


LIGHT_THEME = ThemeColors(
    background="#FFFFFF", foreground="#1A1A2E", surface="#F5F5F5",
    border="#D0D0D0", muted="#999999", primary="#2563EB",
    secondary="#7C3AED", accent="#059669",
)

DARK_THEME = ThemeColors(
    background="#0F172A", foreground="#E2E8F0", surface="#1E293B",
    border="#334155", muted="#64748B", primary="#3B82F6",
    secondary="#8B5CF6", accent="#10B981",
)


class ColorSchemeManager:
    """Central colour-scheme registry.

    All palette methods return plain ``dict[Enum, str]`` (or ``dict[str, str]``)
    so they are JSON-serialisable and safe to send to the frontend.
    """

    def __init__(self, theme: Theme = "light", colorblind_safe: bool = False) -> None:
        self._theme = theme
        self._cb_safe = colorblind_safe
        self._theme_colors = LIGHT_THEME if theme == "light" else DARK_THEME
        self._custom_overrides: dict[str, str] = {}

    # ------------------------------------------------------------------
    # theme management
    # ------------------------------------------------------------------

    @property
    def theme(self) -> Theme:
        return self._theme

    def set_theme(self, theme: Theme) -> None:
        self._theme = theme
        self._theme_colors = LIGHT_THEME if theme == "light" else DARK_THEME

    @property
    def theme_colors(self) -> ThemeColors:
        return self._theme_colors

    def override_color(self, key: str, color: str) -> None:
        self._custom_overrides[key] = color

    # ------------------------------------------------------------------
    # node-type palette
    # ------------------------------------------------------------------

    def node_type_palette(self) -> dict[NodeType, str]:
        """Return a colour for every :class:`NodeType`."""
        base = {
            NodeType.DISEASE: "#E63946",
            NodeType.GENE: "#457B9D",
            NodeType.VARIANT: "#1D3557",
            NodeType.PATHWAY: "#2A9D8F",
            NodeType.DRUG: "#E9C46A",
            NodeType.CLINICAL_TRIAL: "#F4A261",
            NodeType.PAPER: "#264653",
            NodeType.CELL_LINE: "#606C38",
            NodeType.COHORT: "#283618",
            NodeType.CASE: "#BC6C25",
            NodeType.EVIDENCE_STATEMENT: "#9B2226",
            NodeType.ONTOLOGY_TERM: "#AE2012",
            NodeType.HISTOLOGY: "#BB3E03",
            NodeType.ANATOMICAL_SITE: "#CA6702",
            NodeType.FUSION: "#005F73",
            NodeType.COPY_NUMBER_EVENT: "#0A9396",
            NodeType.EXPRESSION_PROGRAM: "#94D2BD",
            NodeType.PROTEIN: "#EE9B00",
            NodeType.AGE_GROUP: "#9B2226",
            NodeType.SAMPLE: "#8B8C89",
            NodeType.DEPENDENCY: "#7209B7",
            NodeType.ALIAS: "#B5838D",
            NodeType.CELL_STATE_PROGRAM: "#6D6875",
            NodeType.TREATMENT_CONTEXT: "#F72585",
        }
        if self._cb_safe:
            base = self._remap_to_colorblind(base)
        return base

    # ------------------------------------------------------------------
    # edge-type palette
    # ------------------------------------------------------------------

    def edge_type_palette(self) -> dict[str, dict[str, Any]]:
        """Colour + dash pattern per EdgeType category."""
        return {
            "ontology": {"color": "#6B7280", "dash": "5,5"},
            "molecular": {"color": "#2563EB", "dash": "none"},
            "evidence": {"color": "#059669", "dash": "none"},
            "clinical": {"color": "#DC2626", "dash": "none"},
            "preclinical": {"color": "#7C3AED", "dash": "8,4"},
            "similarity": {"color": "#F59E0B", "dash": "3,3"},
            "case": {"color": "#0891B2", "dash": "none"},
            "transfer": {"color": "#DB2777", "dash": "10,5"},
        }

    def edge_color(self, edge_type: EdgeType) -> str:
        """Pick the right category colour for a concrete EdgeType."""
        category_map: dict[str, list[EdgeType]] = {
            "ontology": [EdgeType.IS_A, EdgeType.PART_OF, EdgeType.SAME_FAMILY_AS,
                         EdgeType.SUBTYPE_OF, EdgeType.MAPS_TO, EdgeType.HAS_ALIAS],
            "molecular": [EdgeType.HARBORS, EdgeType.ACTIVATES, EdgeType.SUPPRESSES,
                          EdgeType.AMPLIFIES, EdgeType.DELETES, EdgeType.FUSES_WITH,
                          EdgeType.CO_OCCURS_WITH, EdgeType.MUTUALLY_EXCLUSIVE_WITH,
                          EdgeType.MEMBER_OF, EdgeType.INTERACTS_WITH, EdgeType.REGULATES,
                          EdgeType.EXPRESSED_IN],
            "evidence": [EdgeType.SUPPORTS, EdgeType.CONTRADICTS, EdgeType.REPORTED_IN,
                         EdgeType.STUDIED_IN, EdgeType.CURATED_BY],
            "clinical": [EdgeType.SENSITIVE_TO, EdgeType.RESISTANT_TO, EdgeType.PROGNOSTIC_IN,
                         EdgeType.DIAGNOSTIC_FOR, EdgeType.TREATED_WITH, EdgeType.ENROLLED_IN],
            "preclinical": [EdgeType.MODELED_BY, EdgeType.DEPENDENT_ON, EdgeType.VULNERABLE_TO],
            "similarity": [EdgeType.SIMILAR_TO, EdgeType.HISTOLOGY_SIMILAR,
                           EdgeType.PATHWAY_SIMILAR, EdgeType.LINEAGE_SIMILAR,
                           EdgeType.BIOMARKER_SIMILAR, EdgeType.CELL_STATE_SIMILAR,
                           EdgeType.EVIDENCE_TOPOLOGY_SIMILAR],
            "transfer": [EdgeType.DONOR_FOR, EdgeType.TRANSFERS_TO],
        }
        palette = self.edge_type_palette()
        for cat, members in category_map.items():
            if edge_type in members:
                return palette[cat]["color"]
        return self._theme_colors.muted

    # ------------------------------------------------------------------
    # evidence-tier palette
    # ------------------------------------------------------------------

    def evidence_tier_palette(self) -> dict[EvidenceTier, str]:
        return {
            EvidenceTier.CURATED_DIRECT: "#16A34A",
            EvidenceTier.CURATED_TRANSFERRED: "#65A30D",
            EvidenceTier.LITERATURE_DIRECT: "#2563EB",
            EvidenceTier.LITERATURE_DONOR: "#7C3AED",
        }

    # ------------------------------------------------------------------
    # analog-type palette
    # ------------------------------------------------------------------

    def analog_type_palette(self) -> dict[AnalogType, str]:
        return {
            AnalogType.DIRECT: "#16A34A",
            AnalogType.LINEAGE: "#2563EB",
            AnalogType.PATHWAY: "#7C3AED",
            AnalogType.SITE: "#D97706",
            AnalogType.WEAK: "#9CA3AF",
            AnalogType.PRECLINICAL: "#0891B2",
            AnalogType.NONE: "#D1D5DB",
        }

    # ------------------------------------------------------------------
    # TCGA cancer-type colours
    # ------------------------------------------------------------------

    def tcga_palette(self) -> dict[str, str]:
        return dict(TCGA_CANCER_COLORS)

    def cancer_color(self, code: str) -> str:
        return TCGA_CANCER_COLORS.get(code.upper(), self._theme_colors.muted)

    # ------------------------------------------------------------------
    # accessible sequential palette
    # ------------------------------------------------------------------

    def sequential_palette(self, n: int, hue: float = 210.0) -> list[str]:
        """Generate *n* luminance-stepped colours at fixed hue (good for heatmaps)."""
        colours: list[str] = []
        for i in range(n):
            lightness = 0.25 + 0.55 * (i / max(n - 1, 1))
            r, g, b = colorsys.hls_to_rgb(hue / 360.0, lightness, 0.65)
            colours.append(f"#{int(r*255):02X}{int(g*255):02X}{int(b*255):02X}")
        return colours

    def diverging_palette(self, n: int) -> list[str]:
        """Blue → white → red diverging palette."""
        colours: list[str] = []
        for i in range(n):
            t = i / max(n - 1, 1)
            if t < 0.5:
                frac = t / 0.5
                r, g, b = int(59 + frac * 196), int(130 + frac * 125), int(246 - frac * 1)
            else:
                frac = (t - 0.5) / 0.5
                r, g, b = int(255), int(255 - frac * 195), int(245 - frac * 185)
            colours.append(f"#{r:02X}{g:02X}{b:02X}")
        return colours

    # ------------------------------------------------------------------
    # internal utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _remap_to_colorblind(palette: dict[Any, str]) -> dict[Any, str]:
        """Reassign palette values using the Okabe–Ito cycle."""
        keys = list(palette.keys())
        n = len(COLORBLIND_SAFE)
        return {k: COLORBLIND_SAFE[i % n] for i, k in enumerate(keys)}

    def to_json(self) -> dict[str, Any]:
        """Export all palettes as a single JSON-serialisable dict."""
        return {
            "theme": self._theme,
            "theme_colors": {
                "background": self._theme_colors.background,
                "foreground": self._theme_colors.foreground,
                "surface": self._theme_colors.surface,
                "border": self._theme_colors.border,
                "muted": self._theme_colors.muted,
            },
            "node_types": {k.value: v for k, v in self.node_type_palette().items()},
            "evidence_tiers": {k.value: v for k, v in self.evidence_tier_palette().items()},
            "analog_types": {k.value: v for k, v in self.analog_type_palette().items()},
            "tcga": self.tcga_palette(),
            "custom_overrides": self._custom_overrides,
        }
