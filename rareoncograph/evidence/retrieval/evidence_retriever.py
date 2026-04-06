"""
Multi-source evidence retrieval orchestrator.

Coordinates parallel queries to CIViC, ClinVar, MetaKB, PubMed, and
Europe PMC. Handles result merging, deduplication, and caching so that
downstream consumers see a unified evidence stream.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol, Sequence

from rareoncograph.constants import DataSource, EvidenceTier
from rareoncograph.types import (
    ConfidenceScore,
    EvidenceStatement,
    GeneSymbol,
    PaperReference,
    VariantInfo,
    VariantName,
)

logger = logging.getLogger(__name__)


# ── Source adapter protocol ──────────────────────────────────────────────────

class EvidenceSourceAdapter(Protocol):
    """Protocol that each evidence-source adapter must satisfy."""

    @property
    def source(self) -> DataSource: ...

    async def query_variant(
        self,
        gene: str,
        variant: str,
        disease: str = "",
    ) -> list[EvidenceStatement]: ...

    async def query_gene(
        self,
        gene: str,
        disease: str = "",
    ) -> list[EvidenceStatement]: ...


class LiteratureSourceAdapter(Protocol):
    """Protocol for literature-source adapters (PubMed, Europe PMC)."""

    @property
    def source(self) -> DataSource: ...

    async def search(
        self,
        query: str,
        max_results: int = 50,
    ) -> list[PaperReference]: ...


# ── Cache layer ──────────────────────────────────────────────────────────────

class _RetrievalCache:
    """Simple in-memory TTL cache for evidence retrieval results."""

    def __init__(self, ttl: float = 600.0, max_size: int = 1024) -> None:
        self._ttl = ttl
        self._max_size = max_size
        self._store: dict[str, tuple[float, Any]] = {}

    def get(self, key: str) -> Optional[Any]:
        entry = self._store.get(key)
        if entry is None:
            return None
        ts, value = entry
        if time.monotonic() - ts > self._ttl:
            del self._store[key]
            return None
        return value

    def put(self, key: str, value: Any) -> None:
        if len(self._store) >= self._max_size:
            # Evict oldest
            oldest_key = min(self._store, key=lambda k: self._store[k][0])
            del self._store[oldest_key]
        self._store[key] = (time.monotonic(), value)

    def clear(self) -> None:
        self._store.clear()

    @staticmethod
    def make_key(*parts: str) -> str:
        raw = "|".join(p.strip().upper() for p in parts)
        return hashlib.sha256(raw.encode()).hexdigest()[:24]


# ── Data structures ──────────────────────────────────────────────────────────

@dataclass
class RetrievalQuery:
    """Parameters for an evidence retrieval request."""
    genes: list[GeneSymbol] = field(default_factory=list)
    variants: list[VariantInfo] = field(default_factory=list)
    disease: str = ""
    disease_code: str = ""
    drugs: list[str] = field(default_factory=list)
    free_text: str = ""
    max_results_per_source: int = 50


@dataclass
class SourceResult:
    """Evidence from a single source."""
    source: DataSource
    statements: list[EvidenceStatement] = field(default_factory=list)
    papers: list[PaperReference] = field(default_factory=list)
    query_time_ms: float = 0.0
    error: str = ""


@dataclass
class MergedEvidence:
    """Merged and deduplicated evidence from all sources."""
    statements: list[EvidenceStatement] = field(default_factory=list)
    papers: list[PaperReference] = field(default_factory=list)
    source_results: list[SourceResult] = field(default_factory=list)
    total_raw: int = 0
    total_after_dedup: int = 0
    sources_queried: list[DataSource] = field(default_factory=list)
    sources_succeeded: list[DataSource] = field(default_factory=list)
    sources_failed: list[DataSource] = field(default_factory=list)
    total_time_ms: float = 0.0


# ── Deduplication ────────────────────────────────────────────────────────────

def _statement_fingerprint(stmt: EvidenceStatement) -> str:
    """Create a fingerprint for dedup, ignoring source-specific IDs."""
    return "|".join([
        stmt.gene.upper(),
        stmt.variant.upper(),
        stmt.disease.upper(),
        stmt.evidence_type.upper(),
        stmt.evidence_direction.value if stmt.evidence_direction else "",
        "|".join(sorted(d.lower() for d in stmt.drugs)),
    ])


def _paper_fingerprint(paper: PaperReference) -> str:
    if paper.pubmed_id:
        return f"pmid:{paper.pubmed_id}"
    if paper.doi:
        return f"doi:{paper.doi}"
    if paper.pmc_id:
        return f"pmc:{paper.pmc_id}"
    return f"title:{paper.title[:80].lower()}"


def _deduplicate_statements(
    statements: list[EvidenceStatement],
) -> list[EvidenceStatement]:
    """Remove duplicate evidence statements, keeping the highest-tier copy."""
    seen: dict[str, EvidenceStatement] = {}
    tier_rank = {
        EvidenceTier.CURATED_DIRECT: 0,
        EvidenceTier.CURATED_TRANSFERRED: 1,
        EvidenceTier.LITERATURE_DIRECT: 2,
        EvidenceTier.LITERATURE_DONOR: 3,
        EvidenceTier.MECHANISTIC: 4,
        EvidenceTier.PRECLINICAL_DIRECT: 5,
        EvidenceTier.PRECLINICAL_ANALOG: 6,
        EvidenceTier.COMPUTATIONAL: 7,
        EvidenceTier.INSUFFICIENT: 8,
    }

    for stmt in statements:
        fp = _statement_fingerprint(stmt)
        existing = seen.get(fp)
        if existing is None:
            seen[fp] = stmt
        else:
            # Keep the one with stronger tier
            if tier_rank.get(stmt.tier, 99) < tier_rank.get(existing.tier, 99):
                seen[fp] = stmt
    return list(seen.values())


def _deduplicate_papers(papers: list[PaperReference]) -> list[PaperReference]:
    seen: dict[str, PaperReference] = {}
    for p in papers:
        fp = _paper_fingerprint(p)
        if fp not in seen:
            seen[fp] = p
    return list(seen.values())


# ── Main class ───────────────────────────────────────────────────────────────

class EvidenceRetriever:
    """Multi-source evidence retrieval with parallel queries and caching.

    Usage::

        retriever = EvidenceRetriever()
        retriever.register_source(civic_adapter)
        retriever.register_source(clinvar_adapter)
        retriever.register_literature_source(pubmed_adapter)

        result = await retriever.retrieve(query)
    """

    def __init__(
        self,
        *,
        cache_ttl: float = 600.0,
        max_concurrent: int = 5,
    ) -> None:
        self._sources: list[EvidenceSourceAdapter] = []
        self._lit_sources: list[LiteratureSourceAdapter] = []
        self._cache = _RetrievalCache(ttl=cache_ttl)
        self._semaphore = asyncio.Semaphore(max_concurrent)

    def register_source(self, adapter: EvidenceSourceAdapter) -> None:
        self._sources.append(adapter)

    def register_literature_source(self, adapter: LiteratureSourceAdapter) -> None:
        self._lit_sources.append(adapter)

    async def retrieve(self, query: RetrievalQuery) -> MergedEvidence:
        """Execute parallel retrieval across all registered sources."""
        start = time.monotonic()
        source_results: list[SourceResult] = []

        # Build async tasks
        tasks: list[asyncio.Task[SourceResult]] = []
        for src in self._sources:
            tasks.append(asyncio.create_task(
                self._query_evidence_source(src, query)
            ))
        for lit in self._lit_sources:
            tasks.append(asyncio.create_task(
                self._query_literature_source(lit, query)
            ))

        completed = await asyncio.gather(*tasks, return_exceptions=True)

        for result in completed:
            if isinstance(result, BaseException):
                logger.error("Source query failed: %s", result)
                continue
            source_results.append(result)

        # Merge
        all_statements: list[EvidenceStatement] = []
        all_papers: list[PaperReference] = []
        succeeded: list[DataSource] = []
        failed: list[DataSource] = []

        for sr in source_results:
            all_statements.extend(sr.statements)
            all_papers.extend(sr.papers)
            if sr.error:
                failed.append(sr.source)
            else:
                succeeded.append(sr.source)

        total_raw = len(all_statements)
        deduped_stmts = _deduplicate_statements(all_statements)
        deduped_papers = _deduplicate_papers(all_papers)

        elapsed_ms = (time.monotonic() - start) * 1000.0

        return MergedEvidence(
            statements=deduped_stmts,
            papers=deduped_papers,
            source_results=source_results,
            total_raw=total_raw,
            total_after_dedup=len(deduped_stmts),
            sources_queried=[sr.source for sr in source_results],
            sources_succeeded=succeeded,
            sources_failed=failed,
            total_time_ms=elapsed_ms,
        )

    async def retrieve_for_variant(
        self,
        gene: str,
        variant: str,
        disease: str = "",
    ) -> MergedEvidence:
        """Convenience: retrieve evidence for a single variant."""
        query = RetrievalQuery(
            genes=[gene],
            variants=[VariantInfo(name=variant, gene=gene)],
            disease=disease,
        )
        return await self.retrieve(query)

    async def retrieve_for_gene(
        self,
        gene: str,
        disease: str = "",
    ) -> MergedEvidence:
        """Convenience: retrieve all evidence for a gene."""
        query = RetrievalQuery(genes=[gene], disease=disease)
        return await self.retrieve(query)

    # -- Internal query methods -----------------------------------------------

    async def _query_evidence_source(
        self,
        adapter: EvidenceSourceAdapter,
        query: RetrievalQuery,
    ) -> SourceResult:
        """Query one evidence source, with caching and concurrency limit."""
        async with self._semaphore:
            start = time.monotonic()
            statements: list[EvidenceStatement] = []

            try:
                # Query each variant
                for var in query.variants:
                    cache_key = self._cache.make_key(
                        adapter.source.value, var.gene, var.name, query.disease
                    )
                    cached = self._cache.get(cache_key)
                    if cached is not None:
                        statements.extend(cached)
                        continue

                    result = await adapter.query_variant(
                        var.gene, var.name, query.disease
                    )
                    self._cache.put(cache_key, result)
                    statements.extend(result)

                # Gene-level queries for genes not already covered
                covered_genes = {v.gene.upper() for v in query.variants}
                for gene in query.genes:
                    if gene.upper() in covered_genes:
                        continue
                    cache_key = self._cache.make_key(
                        adapter.source.value, gene, "", query.disease
                    )
                    cached = self._cache.get(cache_key)
                    if cached is not None:
                        statements.extend(cached)
                        continue

                    result = await adapter.query_gene(gene, query.disease)
                    self._cache.put(cache_key, result)
                    statements.extend(result)

                elapsed = (time.monotonic() - start) * 1000.0
                return SourceResult(
                    source=adapter.source,
                    statements=statements,
                    query_time_ms=elapsed,
                )
            except Exception as exc:
                elapsed = (time.monotonic() - start) * 1000.0
                logger.error("Error querying %s: %s", adapter.source.value, exc)
                return SourceResult(
                    source=adapter.source,
                    statements=statements,
                    query_time_ms=elapsed,
                    error=str(exc),
                )

    async def _query_literature_source(
        self,
        adapter: LiteratureSourceAdapter,
        query: RetrievalQuery,
    ) -> SourceResult:
        """Query one literature source."""
        async with self._semaphore:
            start = time.monotonic()

            try:
                search_terms: list[str] = []
                search_terms.extend(query.genes)
                for v in query.variants:
                    if v.name:
                        search_terms.append(v.name)
                if query.disease:
                    search_terms.append(query.disease)
                if query.free_text:
                    search_terms.append(query.free_text)

                search_query = " AND ".join(search_terms[:5])
                if not search_query:
                    return SourceResult(source=adapter.source, query_time_ms=0.0)

                cache_key = self._cache.make_key(adapter.source.value, search_query)
                cached = self._cache.get(cache_key)
                if cached is not None:
                    elapsed = (time.monotonic() - start) * 1000.0
                    return SourceResult(
                        source=adapter.source,
                        papers=cached,
                        query_time_ms=elapsed,
                    )

                papers = await adapter.search(
                    search_query,
                    max_results=query.max_results_per_source,
                )
                self._cache.put(cache_key, papers)

                elapsed = (time.monotonic() - start) * 1000.0
                return SourceResult(
                    source=adapter.source,
                    papers=papers,
                    query_time_ms=elapsed,
                )
            except Exception as exc:
                elapsed = (time.monotonic() - start) * 1000.0
                logger.error("Error querying %s: %s", adapter.source.value, exc)
                return SourceResult(
                    source=adapter.source,
                    query_time_ms=elapsed,
                    error=str(exc),
                )

    # -- Management -----------------------------------------------------------

    def clear_cache(self) -> None:
        self._cache.clear()

    @property
    def source_count(self) -> int:
        return len(self._sources) + len(self._lit_sources)
