"""
High-level MetaKB adapter for RareOncoGraph.

Wraps :class:`MetaKBClient` with convenience methods for querying
multi-source harmonised evidence. Integrates the
:class:`MetaKBEvidenceAggregator` for deduplication and consensus
scoring. Returns canonical :class:`EvidenceStatement` objects.
"""

from __future__ import annotations

import logging
from typing import Optional, Sequence

from rareoncograph.adapters.evidence.metakb.aggregator import (
    AggregatedEvidence,
    MetaKBEvidenceAggregator,
)
from rareoncograph.adapters.evidence.metakb.client import MetaKBClient
from rareoncograph.adapters.evidence.metakb.models import (
    MetaKBEvidenceLevel,
    MetaKBSourceName,
    MetaKBStatement,
    MetaKBStatementDirection,
)
from rareoncograph.constants import (
    AMPTier,
    DataSource,
    EvidenceDirection,
    EvidenceTier,
)
from rareoncograph.exceptions import AdapterError
from rareoncograph.types import EvidenceStatement, GeneSymbol

logger = logging.getLogger(__name__)


# ── Level → tier ─────────────────────────────────────────────────────────────

_LEVEL_TIER_MAP: dict[str, EvidenceTier] = {
    "A": EvidenceTier.CURATED_DIRECT,
    "B": EvidenceTier.CURATED_DIRECT,
    "C": EvidenceTier.LITERATURE_DIRECT,
    "D": EvidenceTier.LITERATURE_DONOR,
}

_LEVEL_AMP_MAP: dict[str, AMPTier] = {
    "A": AMPTier.TIER_IA,
    "B": AMPTier.TIER_IB,
    "C": AMPTier.TIER_IIC,
    "D": AMPTier.TIER_IID,
}


class MetaKBAdapter:
    """High-level adapter for the VICC Meta-Knowledgebase.

    Aggregates cross-source evidence and returns deduplicated,
    consensus-scored :class:`EvidenceStatement` records.

    Parameters
    ----------
    client:
        Low-level :class:`MetaKBClient`.  Created with defaults if ``None``.
    min_consensus:
        Minimum consensus score for aggregated evidence to be included.
    """

    def __init__(
        self,
        client: Optional[MetaKBClient] = None,
        min_consensus: float = 0.0,
    ) -> None:
        self._client = client or MetaKBClient()
        self._aggregator = MetaKBEvidenceAggregator()
        self._min_consensus = min_consensus

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def connect(self) -> None:
        await self._client.connect()

    async def disconnect(self) -> None:
        await self._client.disconnect()

    async def health_check(self) -> bool:
        return await self._client.health_check()

    # ------------------------------------------------------------------
    # High-level queries
    # ------------------------------------------------------------------

    async def fetch_evidence_for_gene(
        self,
        gene_symbol: GeneSymbol,
        *,
        min_consensus: Optional[float] = None,
    ) -> list[EvidenceStatement]:
        """Fetch cross-source evidence for a gene from MetaKB.

        Evidence from CIViC, OncoKB, MOAlmanac, and CGI is aggregated,
        deduplicated, and consensus-scored.
        """
        statements = await self._client.fetch_statements_for_gene(gene_symbol)
        return self._process_statements(statements, min_consensus=min_consensus)

    async def fetch_evidence_for_variant(
        self,
        gene_symbol: GeneSymbol,
        variant_name: str,
        *,
        min_consensus: Optional[float] = None,
    ) -> list[EvidenceStatement]:
        """Fetch cross-source evidence for a specific variant."""
        statements = await self._client.fetch_statements_for_variant(gene_symbol, variant_name)
        return self._process_statements(statements, min_consensus=min_consensus)

    async def fetch_evidence_for_disease(
        self,
        disease_name: str,
        *,
        min_consensus: Optional[float] = None,
    ) -> list[EvidenceStatement]:
        """Fetch cross-source evidence for a disease."""
        statements = await self._client.fetch_statements_for_disease(disease_name)
        return self._process_statements(statements, min_consensus=min_consensus)

    async def fetch_evidence_by_source(
        self,
        source: MetaKBSourceName,
        gene_symbol: Optional[GeneSymbol] = None,
    ) -> list[EvidenceStatement]:
        """Fetch evidence from a specific knowledgebase."""
        statements = await self._client.fetch_statements_by_source(
            source, gene_symbol=gene_symbol,
        )
        return [_transform_statement(s) for s in statements]

    async def fetch_aggregated_evidence(
        self,
        gene_symbol: GeneSymbol,
    ) -> list[AggregatedEvidence]:
        """Return raw aggregated evidence records (useful for inspection)."""
        statements = await self._client.fetch_statements_for_gene(gene_symbol)
        deduped = self._aggregator.deduplicate(statements)
        return self._aggregator.aggregate(deduped)

    # ------------------------------------------------------------------
    # Internal processing
    # ------------------------------------------------------------------

    def _process_statements(
        self,
        statements: Sequence[MetaKBStatement],
        *,
        min_consensus: Optional[float] = None,
    ) -> list[EvidenceStatement]:
        """Deduplicate, aggregate, filter, and transform MetaKB statements."""
        if not statements:
            return []

        deduped = self._aggregator.deduplicate(statements)
        aggregated = self._aggregator.aggregate(deduped)

        threshold = min_consensus if min_consensus is not None else self._min_consensus
        if threshold > 0:
            aggregated = self._aggregator.filter_by_consensus(aggregated, min_score=threshold)

        aggregated = self._aggregator.rank_by_consensus(aggregated)
        return [_transform_aggregated(a) for a in aggregated]


# ── Transformers ─────────────────────────────────────────────────────────────

def _direction_from_string(direction: str) -> EvidenceDirection:
    mapping: dict[str, EvidenceDirection] = {
        "supports": EvidenceDirection.SUPPORTS_SENSITIVITY,
        "does_not_support": EvidenceDirection.SUPPORTS_RESISTANCE,
    }
    return mapping.get(direction.lower(), EvidenceDirection.UNCERTAIN)


def _transform_statement(stmt: MetaKBStatement) -> EvidenceStatement:
    """Transform a single MetaKB statement → EvidenceStatement."""
    level_str = stmt.evidence_level.value
    tier = _LEVEL_TIER_MAP.get(level_str, EvidenceTier.INSUFFICIENT)
    amp = _LEVEL_AMP_MAP.get(level_str)
    direction = _direction_from_string(stmt.direction.value)
    drugs = [t.label for t in stmt.therapies]
    gene = stmt.variation.gene_symbol if stmt.variation else ""
    variant = stmt.variation.label if stmt.variation else ""
    disease = stmt.disease.label if stmt.disease else ""
    disease_code = stmt.disease.mondo_id or stmt.disease.doid if stmt.disease else None

    return EvidenceStatement(
        source=DataSource.METAKB,
        source_id=stmt.source_id or stmt.id,
        disease=disease,
        disease_code=disease_code,
        gene=gene,
        variant=variant,
        evidence_type=stmt.evidence_type,
        evidence_direction=direction,
        evidence_level=level_str,
        amp_tier=amp,
        tier=tier,
        drugs=drugs,
        clinical_significance=stmt.clinical_significance,
        description=stmt.description,
        pubmed_ids=stmt.supported_by,
        status="accepted",
    )


def _transform_aggregated(agg: AggregatedEvidence) -> EvidenceStatement:
    """Transform an aggregated MetaKB evidence record → EvidenceStatement."""
    level_str = agg.best_evidence_level
    tier = agg.evidence_tier
    amp = _LEVEL_AMP_MAP.get(level_str)
    direction = _direction_from_string(agg.direction)

    source_desc = ", ".join(s.value for s in agg.sources)
    description = (
        f"MetaKB aggregated ({source_desc}): {agg.clinical_significance}. "
        f"Consensus: {agg.consensus_score:.2f}, {agg.statement_count} statements."
    )
    if agg.conflict:
        description += f" CONFLICT: {agg.conflict_details}"

    return EvidenceStatement(
        source=DataSource.METAKB,
        source_id="|".join(agg.source_ids[:5]),
        disease=agg.disease,
        gene=agg.gene,
        variant=agg.variant,
        evidence_type=agg.evidence_type,
        evidence_direction=direction,
        evidence_level=level_str,
        amp_tier=amp,
        tier=tier,
        drugs=agg.therapies,
        clinical_significance=agg.clinical_significance,
        description=description,
        pubmed_ids=agg.pubmed_ids,
        rating=int(agg.consensus_score * 5) if agg.consensus_score > 0 else None,
        status="accepted",
    )
