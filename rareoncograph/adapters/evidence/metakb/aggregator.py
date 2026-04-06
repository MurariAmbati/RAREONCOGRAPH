"""
Cross-source evidence aggregation for MetaKB.

Deduplicates, reconciles conflicts, and scores consensus across
multiple knowledgebases (CIViC, OncoKB, MOAlmanac, CGI) as surfaced
by the MetaKB harmonised data.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional, Sequence

from rareoncograph.adapters.evidence.metakb.models import (
    MetaKBEvidenceLevel,
    MetaKBSourceName,
    MetaKBStatement,
    MetaKBStatementDirection,
)
from rareoncograph.constants import EvidenceTier

logger = logging.getLogger(__name__)


# ── Data structures ──────────────────────────────────────────────────────────

@dataclass
class AggregatedEvidence:
    """Aggregated evidence from multiple knowledgebases for a single claim."""
    gene: str
    variant: str
    disease: str
    evidence_type: str
    clinical_significance: str
    direction: str
    sources: list[MetaKBSourceName] = field(default_factory=list)
    source_ids: list[str] = field(default_factory=list)
    therapies: list[str] = field(default_factory=list)
    best_evidence_level: str = "D"
    consensus_score: float = 0.0
    conflict: bool = False
    conflict_details: str = ""
    pubmed_ids: list[str] = field(default_factory=list)
    statement_count: int = 0
    evidence_tier: EvidenceTier = EvidenceTier.INSUFFICIENT


# ── Level ordering ───────────────────────────────────────────────────────────

_LEVEL_ORDER = {"A": 0, "B": 1, "C": 2, "D": 3}
_LEVEL_TO_TIER: dict[str, EvidenceTier] = {
    "A": EvidenceTier.CURATED_DIRECT,
    "B": EvidenceTier.CURATED_DIRECT,
    "C": EvidenceTier.LITERATURE_DIRECT,
    "D": EvidenceTier.LITERATURE_DONOR,
}


def _level_value(level: str) -> int:
    return _LEVEL_ORDER.get(level.upper()[:1], 3)


def _best_level(levels: Sequence[str]) -> str:
    if not levels:
        return "D"
    return min(levels, key=_level_value)


# ── Grouping key ─────────────────────────────────────────────────────────────

def _statement_key(stmt: MetaKBStatement) -> str:
    """Generate a grouping key for deduplication.

    Two statements are considered "about the same claim" when they share
    the same gene, variant label, disease, and evidence type.
    """
    gene = stmt.variation.gene_symbol.upper() if stmt.variation else ""
    variant = (stmt.variation.label if stmt.variation else "").upper()
    disease = (stmt.disease.label if stmt.disease else "").upper()
    return f"{gene}|{variant}|{disease}|{stmt.evidence_type.lower()}"


# ── Aggregator ───────────────────────────────────────────────────────────────

class MetaKBEvidenceAggregator:
    """Aggregate, deduplicate, and score cross-source evidence from MetaKB."""

    def aggregate(
        self,
        statements: Sequence[MetaKBStatement],
    ) -> list[AggregatedEvidence]:
        """Group statements by claim and produce aggregated evidence records.

        Deduplication is based on gene + variant + disease + evidence_type.
        Conflicts are detected when different sources disagree on direction.
        Consensus scoring rewards agreement across independent databases.
        """
        groups: dict[str, list[MetaKBStatement]] = defaultdict(list)
        for stmt in statements:
            key = _statement_key(stmt)
            groups[key].append(stmt)

        results: list[AggregatedEvidence] = []
        for key, group in groups.items():
            results.append(self._aggregate_group(group))
        return results

    def _aggregate_group(self, group: list[MetaKBStatement]) -> AggregatedEvidence:
        """Aggregate a group of statements about the same claim."""
        first = group[0]
        gene = first.variation.gene_symbol if first.variation else ""
        variant = first.variation.label if first.variation else ""
        disease = first.disease.label if first.disease else ""

        sources: list[MetaKBSourceName] = []
        source_ids: list[str] = []
        levels: list[str] = []
        directions: set[str] = set()
        all_therapies: set[str] = set()
        all_pubmeds: set[str] = set()

        for stmt in group:
            if stmt.source_knowledgebase not in sources:
                sources.append(stmt.source_knowledgebase)
            if stmt.source_id:
                source_ids.append(stmt.source_id)
            levels.append(stmt.evidence_level.value)
            directions.add(stmt.direction.value)
            for t in stmt.therapies:
                all_therapies.add(t.label)
            for pmid in stmt.supported_by:
                if pmid.strip():
                    all_pubmeds.add(pmid.strip())

        best = _best_level(levels)
        conflict = len(directions) > 1
        conflict_details = ""
        if conflict:
            conflict_details = (
                f"Direction conflict: {', '.join(f'{s.value}={d}' for s, d in zip(sources, [st.direction.value for st in group]))}"
            )

        consensus = self._compute_consensus(sources, levels, conflict)
        majority_direction = self._majority_direction(group)
        tier = _LEVEL_TO_TIER.get(best, EvidenceTier.INSUFFICIENT)

        return AggregatedEvidence(
            gene=gene,
            variant=variant,
            disease=disease,
            evidence_type=first.evidence_type,
            clinical_significance=first.clinical_significance,
            direction=majority_direction,
            sources=sources,
            source_ids=source_ids,
            therapies=sorted(all_therapies),
            best_evidence_level=best,
            consensus_score=consensus,
            conflict=conflict,
            conflict_details=conflict_details,
            pubmed_ids=sorted(all_pubmeds),
            statement_count=len(group),
            evidence_tier=tier,
        )

    def _compute_consensus(
        self,
        sources: list[MetaKBSourceName],
        levels: list[str],
        conflict: bool,
    ) -> float:
        """Compute a consensus score (0–1) based on source count and agreement."""
        source_count = len(set(sources))
        max_sources = len(MetaKBSourceName)
        breadth = source_count / max_sources

        avg_level = sum(_level_value(l) for l in levels) / len(levels) if levels else 3.0
        quality = 1.0 - (avg_level / 3.0)  # 0 (worst) to 1 (best)

        penalty = 0.3 if conflict else 0.0
        raw = 0.5 * breadth + 0.5 * quality - penalty
        return round(max(0.0, min(1.0, raw)), 4)

    def _majority_direction(self, group: list[MetaKBStatement]) -> str:
        """Return the direction supported by the most statements."""
        counts: dict[str, int] = defaultdict(int)
        for stmt in group:
            counts[stmt.direction.value] += 1
        return max(counts, key=counts.get) if counts else "supports"  # type: ignore[arg-type]

    def deduplicate(
        self,
        statements: Sequence[MetaKBStatement],
    ) -> list[MetaKBStatement]:
        """Remove duplicate statements from the same source for the same claim."""
        seen: set[str] = set()
        unique: list[MetaKBStatement] = []
        for stmt in statements:
            dedup_key = f"{_statement_key(stmt)}|{stmt.source_knowledgebase.value}|{stmt.source_id}"
            if dedup_key not in seen:
                seen.add(dedup_key)
                unique.append(stmt)
        return unique

    def filter_by_consensus(
        self,
        records: Sequence[AggregatedEvidence],
        min_score: float = 0.3,
    ) -> list[AggregatedEvidence]:
        """Filter aggregated evidence by minimum consensus score."""
        return [r for r in records if r.consensus_score >= min_score]

    def filter_no_conflict(
        self,
        records: Sequence[AggregatedEvidence],
    ) -> list[AggregatedEvidence]:
        """Return only records with no inter-source conflict."""
        return [r for r in records if not r.conflict]

    def rank_by_consensus(
        self,
        records: Sequence[AggregatedEvidence],
    ) -> list[AggregatedEvidence]:
        """Rank aggregated evidence by consensus score descending."""
        return sorted(records, key=lambda r: r.consensus_score, reverse=True)
