"""
High-level Europe PMC adapter for RareOncoGraph.

Wraps :class:`EuropePMCClient` with convenience methods for full-text
search, text-mined annotation extraction, and citation network traversal.
Converts results to RareOncoGraph types.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Sequence

from rareoncograph.adapters.base import BaseAdapter
from rareoncograph.adapters.literature.europepmc.annotations import (
    AnnotationAggregator,
)
from rareoncograph.adapters.literature.europepmc.client import EuropePMCClient
from rareoncograph.adapters.literature.europepmc.models import (
    EPMCAnnotation,
    EPMCArticle,
    EPMCCitation,
    EPMCFullText,
    EPMCSearchResult,
)
from rareoncograph.adapters.literature.utils import (
    normalize_pmcid,
    normalize_pmid,
    score_relevance,
)
from rareoncograph.constants import DataSource
from rareoncograph.exceptions import AdapterError
from rareoncograph.types import LiteratureQuery, PaperReference

logger = logging.getLogger(__name__)


class EuropePMCAdapter(BaseAdapter):
    """High-level Europe PMC adapter for literature search and text mining.

    Provides full-text search, annotation extraction from SciLite,
    citation/reference network traversal, and conversion to
    RareOncoGraph ``PaperReference`` types.

    Parameters
    ----------
    client:
        Pre-configured :class:`EuropePMCClient`. Created with defaults if None.
    """

    def __init__(self, *, client: Optional[EuropePMCClient] = None, **kwargs: Any) -> None:
        super().__init__(rate_limit=10.0, rate_capacity=10.0, **kwargs)
        self._client = client or EuropePMCClient()
        self._annotator = AnnotationAggregator()

    # ------------------------------------------------------------------
    # BaseAdapter interface
    # ------------------------------------------------------------------

    @property
    def source(self) -> DataSource:
        return DataSource.EUROPEPMC

    @property
    def base_url(self) -> str:
        return "https://www.ebi.ac.uk/europepmc/webservices/rest"

    async def connect(self) -> None:
        await self._client.connect()
        logger.info("EuropePMCAdapter connected")

    async def disconnect(self) -> None:
        await self._client.disconnect()
        logger.info("EuropePMCAdapter disconnected")

    async def health_check(self) -> bool:
        return await self._client.health_check()

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    async def search(
        self,
        query: str,
        *,
        max_results: int = 25,
        sort: str = "RELEVANCE",
    ) -> EPMCSearchResult:
        """Search Europe PMC with a query string."""
        return await self._client.search(query, page_size=max_results, sort=sort)

    async def search_all(
        self,
        query: str,
        *,
        max_results: int = 1000,
    ) -> list[EPMCArticle]:
        """Retrieve up to *max_results* articles with auto-pagination."""
        return await self._client.search_all(query, max_results=max_results)

    async def search_open_access(
        self,
        query: str,
        *,
        max_results: int = 50,
    ) -> EPMCSearchResult:
        """Search only open-access articles with full text in Europe PMC."""
        oa_query = f"({query}) AND (OPEN_ACCESS:y)"
        return await self._client.search(oa_query, page_size=max_results)

    async def execute_literature_query(self, query: LiteratureQuery) -> EPMCSearchResult:
        """Execute a structured :class:`LiteratureQuery` against Europe PMC."""
        parts: list[str] = []

        if query.disease_terms:
            disease_clause = " OR ".join(f'"{d}"' for d in query.disease_terms)
            parts.append(f"({disease_clause})")

        if query.gene_symbols:
            gene_clause = " OR ".join(query.gene_symbols)
            parts.append(f"({gene_clause})")

        for v in query.variant_names:
            parts.append(f'"{v}"')

        if query.free_text:
            parts.append(query.free_text)

        combined = " AND ".join(parts)

        if query.date_from:
            combined += f" AND FIRST_PDATE:[{query.date_from} TO *]"
        if query.date_to:
            combined += f" AND FIRST_PDATE:[* TO {query.date_to}]"

        return await self.search(combined, max_results=query.max_results)

    # ------------------------------------------------------------------
    # Full-text
    # ------------------------------------------------------------------

    async def get_full_text(self, pmcid: str) -> Optional[EPMCFullText]:
        """Retrieve full-text content for a PMC article."""
        normalised = normalize_pmcid(pmcid)
        if not normalised:
            return None
        return await self._client.get_full_text(normalised)

    # ------------------------------------------------------------------
    # Annotations (text mining / SciLite)
    # ------------------------------------------------------------------

    async def get_annotations(
        self,
        identifier: str,
        *,
        source: str = "MED",
        annotation_type: Optional[str] = None,
    ) -> list[EPMCAnnotation]:
        """Get text-mined annotations for an article.

        Parameters
        ----------
        identifier:
            PMID (for MED source) or PMCID (for PMC source).
        source:
            Article source type.
        annotation_type:
            Optional filter for annotation type.
        """
        raw = await self._client.get_annotations(source, identifier, annotation_type=annotation_type)
        return self._annotator.parse_annotations(raw)

    async def get_gene_annotations(self, identifier: str, *, source: str = "MED") -> list[EPMCAnnotation]:
        """Get gene/protein annotations for an article."""
        return await self.get_annotations(identifier, source=source, annotation_type="Gene_Proteins")

    async def get_disease_annotations(self, identifier: str, *, source: str = "MED") -> list[EPMCAnnotation]:
        """Get disease annotations for an article."""
        return await self.get_annotations(identifier, source=source, annotation_type="Diseases")

    async def get_chemical_annotations(self, identifier: str, *, source: str = "MED") -> list[EPMCAnnotation]:
        """Get chemical/drug annotations for an article."""
        return await self.get_annotations(identifier, source=source, annotation_type="Chemicals")

    async def mine_article_entities(
        self,
        identifier: str,
        *,
        source: str = "MED",
    ) -> dict[str, list[EPMCAnnotation]]:
        """Extract all annotation types, grouped by type."""
        all_annots = await self.get_annotations(identifier, source=source)
        return self._annotator.group_by_type(all_annots)

    # ------------------------------------------------------------------
    # Citation network
    # ------------------------------------------------------------------

    async def get_citations(
        self,
        identifier: str,
        *,
        source: str = "MED",
        max_results: int = 100,
    ) -> list[EPMCCitation]:
        """Get articles that cite the given article."""
        all_citations: list[EPMCCitation] = []
        page = 1
        while len(all_citations) < max_results:
            batch, total = await self._client.get_citations(source, identifier, page=page)
            all_citations.extend(batch)
            if len(all_citations) >= total or not batch:
                break
            page += 1
        return all_citations[:max_results]

    async def get_references(
        self,
        identifier: str,
        *,
        source: str = "MED",
        max_results: int = 100,
    ) -> list[EPMCCitation]:
        """Get articles referenced by the given article."""
        all_refs: list[EPMCCitation] = []
        page = 1
        while len(all_refs) < max_results:
            batch, total = await self._client.get_references(source, identifier, page=page)
            all_refs.extend(batch)
            if len(all_refs) >= total or not batch:
                break
            page += 1
        return all_refs[:max_results]

    async def citation_network(
        self,
        identifier: str,
        *,
        source: str = "MED",
        depth: int = 1,
        max_per_level: int = 20,
    ) -> dict[str, list[EPMCCitation]]:
        """Traverse citation network to a given depth.

        Returns a dict mapping article IDs to their citation lists.
        """
        network: dict[str, list[EPMCCitation]] = {}
        current_ids = [(source, identifier)]

        for _level in range(depth):
            next_ids: list[tuple[str, str]] = []
            for src, ext_id in current_ids:
                if ext_id in network:
                    continue
                citations = await self.get_citations(ext_id, source=src, max_results=max_per_level)
                network[ext_id] = citations
                for c in citations:
                    if c.citation_id and c.citation_id not in network:
                        next_ids.append((c.citation_source or "MED", c.citation_id))
            current_ids = next_ids[:max_per_level]

        return network

    # ------------------------------------------------------------------
    # Conversion to RareOncoGraph types
    # ------------------------------------------------------------------

    def to_paper_reference(
        self,
        article: EPMCArticle,
        *,
        query_terms: Optional[Sequence[str]] = None,
    ) -> PaperReference:
        """Convert an EPMCArticle to a RareOncoGraph PaperReference."""
        relevance = score_relevance(
            title=article.title,
            abstract=article.abstract,
            mesh_terms=article.mesh_terms,
            keywords=article.keywords,
            query_terms=query_terms or [],
            pub_year=article.pub_year,
            citation_count=article.cited_by_count,
            is_review=article.is_review,
            is_case_report=article.is_case_report,
        )
        return PaperReference(
            pubmed_id=article.pmid,
            pmc_id=article.pmcid,
            doi=article.doi,
            title=article.title,
            authors=[a.full_name for a in article.authors],
            journal=article.journal.title if article.journal else "",
            year=article.pub_year,
            abstract=article.abstract,
            mesh_terms=article.mesh_terms,
            is_review=article.is_review,
            is_case_report=article.is_case_report,
            citation_count=article.cited_by_count,
            relevance_score=relevance,
        )

    def to_paper_references(
        self,
        articles: Sequence[EPMCArticle],
        *,
        query_terms: Optional[Sequence[str]] = None,
    ) -> list[PaperReference]:
        """Batch-convert EPMCArticles to PaperReferences."""
        return [self.to_paper_reference(a, query_terms=query_terms) for a in articles]
