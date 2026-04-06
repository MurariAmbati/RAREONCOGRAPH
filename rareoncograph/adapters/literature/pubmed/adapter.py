"""
High-level PubMed adapter for RareOncoGraph.

Wraps :class:`EUtilsClient` with convenience methods for searching and
retrieving biomedical literature. Supports MeSH term queries, author
queries, date filtering, related article discovery via elink, and
automatic result enrichment through efetch + XML parsing.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Sequence

from rareoncograph.adapters.base import BaseAdapter
from rareoncograph.adapters.literature.pubmed.eutils_client import EUtilsClient
from rareoncograph.adapters.literature.pubmed.models import (
    PubMedArticle,
    PubMedSearchResult,
)
from rareoncograph.adapters.literature.pubmed.parser import PubMedXMLParser
from rareoncograph.adapters.literature.pubmed.query_builder import (
    FIELD_TIAB,
    PubMedQueryBuilder,
)
from rareoncograph.adapters.literature.utils import normalize_pmid, score_relevance
from rareoncograph.constants import DataSource
from rareoncograph.exceptions import AdapterError, DataTransformError
from rareoncograph.types import LiteratureQuery, PaperReference

logger = logging.getLogger(__name__)


class PubMedAdapter(BaseAdapter):
    """High-level PubMed adapter for searching and retrieving literature.

    Provides structured search, article fetch, related-article discovery,
    and conversion to RareOncoGraph ``PaperReference`` types.

    Parameters
    ----------
    api_key:
        NCBI API key for higher rate limits.
    email:
        Contact email (required by NCBI policy).
    """

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        email: str = "rareoncograph@example.com",
        rate_limit: float = 3.0,
        **kwargs: Any,
    ) -> None:
        rate = 10.0 if api_key else 3.0
        super().__init__(rate_limit=rate, rate_capacity=rate, **kwargs)
        self._eutils = EUtilsClient(api_key=api_key, email=email)
        self._parser = PubMedXMLParser()

    # ------------------------------------------------------------------
    # BaseAdapter interface
    # ------------------------------------------------------------------

    @property
    def source(self) -> DataSource:
        return DataSource.PUBMED

    @property
    def base_url(self) -> str:
        return "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

    async def connect(self) -> None:
        await self._eutils.connect()
        logger.info("PubMedAdapter connected")

    async def disconnect(self) -> None:
        await self._eutils.disconnect()
        logger.info("PubMedAdapter disconnected")

    async def health_check(self) -> bool:
        return await self._eutils.health_check()

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    async def search(
        self,
        query: str,
        *,
        max_results: int = 50,
        sort: str = "relevance",
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        fetch_details: bool = True,
    ) -> PubMedSearchResult:
        """Search PubMed with an arbitrary query string.

        Parameters
        ----------
        query:
            Raw PubMed query string.
        max_results:
            Maximum number of results to return.
        sort:
            Sort order: ``relevance``, ``pub_date``, ``Author``, ``JournalName``.
        date_from / date_to:
            Optional date range filters (``YYYY/MM/DD`` or ``YYYY``).
        fetch_details:
            If True, automatically fetch full article details via efetch.
        """
        esearch = await self._eutils.esearch(
            query,
            retmax=max_results,
            sort=sort,
            mindate=date_from,
            maxdate=date_to,
            use_history=True,
        )

        result = PubMedSearchResult(
            query=query,
            total_count=esearch["count"],
            ret_start=esearch["retstart"],
            ret_max=esearch["retmax"],
            pmids=esearch["idlist"],
            query_translation=esearch.get("querytranslation", ""),
            web_env=esearch.get("webenv"),
            query_key=esearch.get("querykey"),
        )

        if fetch_details and result.pmids:
            result.articles = await self.fetch_articles(result.pmids)

        return result

    async def search_disease_gene(
        self,
        disease: str,
        gene: str,
        *,
        variant: Optional[str] = None,
        max_results: int = 50,
        date_from: Optional[str] = None,
    ) -> PubMedSearchResult:
        """Search PubMed for a disease + gene (+ optional variant) combination."""
        builder = PubMedQueryBuilder.for_disease_gene(
            disease, gene, variant=variant, date_from=date_from,
        )
        return await self.search(builder.build(), max_results=max_results)

    async def search_mesh(
        self,
        mesh_terms: Sequence[str],
        *,
        additional_terms: Optional[Sequence[str]] = None,
        max_results: int = 50,
    ) -> PubMedSearchResult:
        """Search PubMed using MeSH headings."""
        builder = PubMedQueryBuilder.for_mesh_terms(mesh_terms)
        if additional_terms:
            for term in additional_terms:
                builder.and_term(term, field=FIELD_TIAB)
        return await self.search(builder.build(), max_results=max_results)

    async def search_rare_cancer(
        self,
        cancer_name: str,
        *,
        genes: Optional[Sequence[str]] = None,
        mesh_heading: Optional[str] = None,
        recent_years: int = 10,
        max_results: int = 100,
    ) -> PubMedSearchResult:
        """Specialised search for rare cancer literature."""
        builder = PubMedQueryBuilder.for_rare_cancer(
            cancer_name,
            genes=genes,
            mesh_heading=mesh_heading,
            recent_years=recent_years,
        )
        return await self.search(builder.build(), max_results=max_results)

    async def search_by_author(
        self,
        author: str,
        *,
        max_results: int = 50,
        first_author: bool = False,
    ) -> PubMedSearchResult:
        """Search PubMed by author name."""
        builder = PubMedQueryBuilder()
        builder.add_author(author, first_author=first_author)
        return await self.search(builder.build(), max_results=max_results)

    async def execute_literature_query(self, query: LiteratureQuery) -> PubMedSearchResult:
        """Execute a structured :class:`LiteratureQuery` against PubMed."""
        builder = PubMedQueryBuilder()

        # Disease terms
        if query.disease_terms:
            disease_sub = PubMedQueryBuilder()
            for i, dt in enumerate(query.disease_terms):
                if i == 0:
                    disease_sub.add_term(dt, field=FIELD_TIAB, quoted=True)
                else:
                    disease_sub.or_term(dt, field=FIELD_TIAB, quoted=True)
            builder.group(disease_sub)

        # Gene symbols
        if query.gene_symbols:
            gene_sub = PubMedQueryBuilder()
            for i, g in enumerate(query.gene_symbols):
                if i == 0:
                    gene_sub.add_term(g, field=FIELD_TIAB)
                else:
                    gene_sub.or_term(g, field=FIELD_TIAB)
            builder.group(gene_sub)

        # Variant names
        for v in query.variant_names:
            builder.and_term(v, field=FIELD_TIAB)

        # Free text
        if query.free_text:
            builder.and_term(query.free_text)

        # Date filter
        if query.date_from or query.date_to:
            builder.date_range(mindate=query.date_from, maxdate=query.date_to)

        return await self.search(builder.build(), max_results=query.max_results)

    # ------------------------------------------------------------------
    # Fetch
    # ------------------------------------------------------------------

    async def fetch_articles(self, pmids: list[str]) -> list[PubMedArticle]:
        """Fetch full article details for a list of PMIDs."""
        if not pmids:
            return []

        xml = await self._eutils.efetch(pmids)
        articles = self._parser.parse_articles(xml)
        logger.debug("Fetched %d articles for %d PMIDs", len(articles), len(pmids))
        return articles

    async def fetch_article(self, pmid: str) -> Optional[PubMedArticle]:
        """Fetch a single article by PMID."""
        normalised = normalize_pmid(pmid)
        if not normalised:
            return None
        articles = await self.fetch_articles([normalised])
        return articles[0] if articles else None

    # ------------------------------------------------------------------
    # Related articles (elink)
    # ------------------------------------------------------------------

    async def find_related(
        self,
        pmids: list[str],
        *,
        max_related: int = 20,
        fetch_details: bool = False,
    ) -> dict[str, list[PubMedArticle] | list[str]]:
        """Find related articles for each given PMID via elink.

        Returns a dict mapping each source PMID to a list of related
        PMIDs (or full articles if ``fetch_details=True``).
        """
        link_map = await self._eutils.elink(pmids)

        result: dict[str, Any] = {}
        for source_pmid, linked_ids in link_map.items():
            trimmed = linked_ids[:max_related]
            if fetch_details and trimmed:
                result[source_pmid] = await self.fetch_articles(trimmed)
            else:
                result[source_pmid] = trimmed
        return result

    # ------------------------------------------------------------------
    # Conversion to RareOncoGraph types
    # ------------------------------------------------------------------

    def to_paper_reference(
        self,
        article: PubMedArticle,
        *,
        query_terms: Optional[Sequence[str]] = None,
    ) -> PaperReference:
        """Convert a PubMedArticle to a RareOncoGraph PaperReference."""
        mesh_names = [m.descriptor_name for m in article.mesh_terms]
        relevance = score_relevance(
            title=article.title,
            abstract=article.abstract,
            mesh_terms=mesh_names,
            keywords=article.keywords,
            query_terms=query_terms or [],
            pub_year=article.pub_year,
            is_review=article.is_review,
            is_case_report=article.is_case_report,
        )
        return PaperReference(
            pubmed_id=article.pmid,
            pmc_id=article.pmc_id,
            doi=article.doi,
            title=article.title,
            authors=[a.full_name for a in article.authors],
            journal=article.journal.title if article.journal else "",
            year=article.pub_year,
            abstract=article.abstract,
            mesh_terms=mesh_names,
            is_review=article.is_review,
            is_case_report=article.is_case_report,
            relevance_score=relevance,
        )

    def to_paper_references(
        self,
        articles: Sequence[PubMedArticle],
        *,
        query_terms: Optional[Sequence[str]] = None,
    ) -> list[PaperReference]:
        """Batch-convert PubMedArticles to PaperReferences."""
        return [
            self.to_paper_reference(a, query_terms=query_terms)
            for a in articles
        ]
