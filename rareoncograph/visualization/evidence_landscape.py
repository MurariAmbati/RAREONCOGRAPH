"""
EvidenceLandscape — visualize the evidence landscape for a patient case.

Produces JSON payloads for:
- Heatmap of evidence tiers by gene × drug
- Bubble chart of therapy options (x = evidence level, y = relevance, size = count)
- Timeline of evidence publication dates
"""

from __future__ import annotations

import datetime
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Sequence

from rareoncograph.constants import AnalogType, EvidenceTier
from rareoncograph.visualization.color_schemes import ColorSchemeManager

logger = logging.getLogger(__name__)


# ── data models ───────────────────────────────────────────────────────────

@dataclass
class EvidenceItem:
    gene: str
    drug: str | None = None
    evidence_tier: EvidenceTier = EvidenceTier.LITERATURE_DONOR
    analog_type: AnalogType = AnalogType.NONE
    relevance: float = 0.0
    confidence: float = 0.0
    source: str = ""
    pmid: str | None = None
    publication_date: datetime.date | None = None
    direction: str = "supports"
    summary: str = ""


@dataclass
class TherapyBubble:
    drug: str
    gene: str
    evidence_tier: EvidenceTier
    relevance: float
    confidence: float
    count: int = 1
    analog_types: list[str] = field(default_factory=list)


# ── main class ────────────────────────────────────────────────────────────

TIER_ORDER: dict[EvidenceTier, int] = {
    EvidenceTier.CURATED_DIRECT: 0,
    EvidenceTier.CURATED_TRANSFERRED: 1,
    EvidenceTier.LITERATURE_DIRECT: 2,
    EvidenceTier.LITERATURE_DONOR: 3,
}


class EvidenceLandscape:
    """Build JSON evidence-landscape visualizations."""

    def __init__(self, colors: ColorSchemeManager | None = None) -> None:
        self._colors = colors or ColorSchemeManager()

    # ------------------------------------------------------------------
    # heatmap
    # ------------------------------------------------------------------

    def heatmap(
        self,
        items: Sequence[EvidenceItem],
        value_key: Literal["count", "confidence", "relevance"] = "count",
    ) -> dict[str, Any]:
        """Gene × drug heatmap coloured by evidence tier.

        Returns a JSON structure with rows (genes), columns (drugs), and cells
        containing the value, tier, and colour.
        """
        genes: set[str] = set()
        drugs: set[str] = set()
        cell_data: dict[tuple[str, str], list[EvidenceItem]] = defaultdict(list)

        for item in items:
            drug = item.drug or "(none)"
            genes.add(item.gene)
            drugs.add(drug)
            cell_data[(item.gene, drug)].append(item)

        gene_list = sorted(genes)
        drug_list = sorted(drugs)
        tier_pal = self._colors.evidence_tier_palette()

        cells: list[dict[str, Any]] = []
        for gi, gene in enumerate(gene_list):
            for di, drug in enumerate(drug_list):
                bucket = cell_data.get((gene, drug), [])
                if not bucket:
                    continue
                best_tier = min(bucket, key=lambda it: TIER_ORDER.get(it.evidence_tier, 99)).evidence_tier
                if value_key == "count":
                    value = len(bucket)
                elif value_key == "confidence":
                    value = max(it.confidence for it in bucket)
                else:
                    value = max(it.relevance for it in bucket)
                cells.append({
                    "row": gi, "col": di,
                    "gene": gene, "drug": drug,
                    "value": round(value, 4),
                    "tier": best_tier.value,
                    "color": tier_pal.get(best_tier, "#888888"),
                    "evidence_count": len(bucket),
                })

        return {
            "type": "heatmap",
            "rows": gene_list,
            "columns": drug_list,
            "cells": cells,
            "value_key": value_key,
            "legend": {t.value: c for t, c in tier_pal.items()},
        }

    # ------------------------------------------------------------------
    # bubble chart
    # ------------------------------------------------------------------

    def bubble_chart(self, items: Sequence[EvidenceItem]) -> dict[str, Any]:
        """Therapy-option bubble chart.

        Each bubble = unique (gene, drug) pair.
        x = evidence level (ordinal), y = relevance, size = count.
        """
        groups: dict[tuple[str, str], list[EvidenceItem]] = defaultdict(list)
        for it in items:
            if it.drug:
                groups[(it.gene, it.drug)].append(it)

        tier_pal = self._colors.evidence_tier_palette()
        bubbles: list[dict[str, Any]] = []

        for (gene, drug), bucket in groups.items():
            best_tier = min(bucket, key=lambda it: TIER_ORDER.get(it.evidence_tier, 99)).evidence_tier
            avg_relevance = sum(it.relevance for it in bucket) / len(bucket)
            avg_confidence = sum(it.confidence for it in bucket) / len(bucket)
            analog_types = list({it.analog_type.value for it in bucket})
            bubbles.append({
                "gene": gene,
                "drug": drug,
                "x": TIER_ORDER.get(best_tier, 4),
                "y": round(avg_relevance, 4),
                "size": len(bucket),
                "confidence": round(avg_confidence, 4),
                "tier": best_tier.value,
                "color": tier_pal.get(best_tier, "#888888"),
                "analog_types": analog_types,
            })

        bubbles.sort(key=lambda b: (b["x"], -b["y"]))
        return {
            "type": "bubble_chart",
            "x_label": "Evidence Tier",
            "y_label": "Relevance Score",
            "size_label": "Evidence Count",
            "bubbles": bubbles,
            "tier_labels": {v: k.value for k, v in TIER_ORDER.items()},
        }

    # ------------------------------------------------------------------
    # timeline
    # ------------------------------------------------------------------

    def timeline(self, items: Sequence[EvidenceItem]) -> dict[str, Any]:
        """Evidence publication timeline, grouped by year + tier."""
        dated = [it for it in items if it.publication_date]
        if not dated:
            return {"type": "timeline", "events": [], "year_summary": []}

        dated_sorted = sorted(dated, key=lambda it: it.publication_date)  # type: ignore[arg-type]
        tier_pal = self._colors.evidence_tier_palette()

        events: list[dict[str, Any]] = []
        for it in dated_sorted:
            events.append({
                "date": it.publication_date.isoformat(),  # type: ignore[union-attr]
                "gene": it.gene,
                "drug": it.drug,
                "tier": it.evidence_tier.value,
                "color": tier_pal.get(it.evidence_tier, "#888888"),
                "source": it.source,
                "pmid": it.pmid,
                "summary": it.summary[:200],
            })

        # yearly summary
        year_counts: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for it in dated_sorted:
            yr = it.publication_date.year  # type: ignore[union-attr]
            year_counts[yr][it.evidence_tier.value] += 1

        year_summary: list[dict[str, Any]] = []
        for yr in sorted(year_counts):
            entry: dict[str, Any] = {"year": yr, "total": sum(year_counts[yr].values())}
            entry.update(year_counts[yr])
            year_summary.append(entry)

        return {
            "type": "timeline",
            "events": events,
            "year_summary": year_summary,
            "total_events": len(events),
            "date_range": [
                dated_sorted[0].publication_date.isoformat(),  # type: ignore[union-attr]
                dated_sorted[-1].publication_date.isoformat(),  # type: ignore[union-attr]
            ],
        }

    # ------------------------------------------------------------------
    # combined landscape
    # ------------------------------------------------------------------

    def full_landscape(self, items: Sequence[EvidenceItem]) -> dict[str, Any]:
        """Return all three visualization payloads combined."""
        return {
            "heatmap": self.heatmap(items),
            "bubble_chart": self.bubble_chart(items),
            "timeline": self.timeline(items),
            "summary": {
                "total_items": len(items),
                "unique_genes": len({it.gene for it in items}),
                "unique_drugs": len({it.drug for it in items if it.drug}),
                "tier_distribution": self._tier_distribution(items),
            },
        }

    @staticmethod
    def _tier_distribution(items: Sequence[EvidenceItem]) -> dict[str, int]:
        dist: dict[str, int] = defaultdict(int)
        for it in items:
            dist[it.evidence_tier.value] += 1
        return dict(dist)
