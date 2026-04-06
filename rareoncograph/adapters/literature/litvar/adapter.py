"""
High-level LitVar adapter for RareOncoGraph.

Wraps :class:`LitVarClient` with convenience methods for variant-centric
literature discovery, including variant search, publication retrieval,
co-occurrence network construction, and conversion to RareOncoGraph types.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Sequence

from rareoncograph.adapters.base import BaseAdapter
from rareoncograph.adapters.literature.litvar.client import LitVarClient
from rareoncograph.adapters.literature.litvar.models import (
    LitVarCooccurrence,
    LitVarPublication,
    LitVarResult,
    LitVarVariant,
)
from rareoncograph.adapters.literature.utils import (
    normalize_pmid,
    score_relevance,
)
from rareoncograph.constants import DataSource
from rareoncograph.exceptions import AdapterError
from rareoncograph.types import PaperReference, VariantInfo

logger = logging.getLogger(__name__)


class LitVarAdapter(BaseAdapter):
    """High-level adapter for variant-centric literature search via LitVar 2.0.

    Provides variant lookup, publication retrieval, co-occurrence network
    analysis, and conversion to RareOncoGraph types.

    Parameters
    ----------
    client:
        Pre-configured :class:`LitVarClient`. Created with defaults if None.
    """

    def __init__(self, *, client: Optional[LitVarClient] = None, **kwargs: Any) -> None:
        super().__init__(rate_limit=3.0, rate_capacity=3.0, **kwargs)
        self._client = client or LitVarClient()

    # ------------------------------------------------------------------
    # BaseAdapter interface
    # ------------------------------------------------------------------

    @property
    def source(self) -> DataSource:
        return DataSource.LITVAR

    @property
    def base_url(self) -> str:
        return "https://www.ncbi.nlm.nih.gov/research/litvar2-api"

    async def connect(self) -> None:
        await self._client.connect()
        logger.info("LitVarAdapter connected")

    async def disconnect(self) -> None:
        await self._client.disconnect()
        logger.info("LitVarAdapter disconnected")

    async def health_check(self) -> bool:
        return await self._client.health_check()

    # ------------------------------------------------------------------
    # Variant search
    # ------------------------------------------------------------------

    async def search_by_rsid(self, rsid: str) -> LitVarResult:
        """Search LitVar by dbSNP rsID (e.g. ``rs113488022``)."""
        if not rsid.startswith("rs"):
            rsid = f"rs{rsid}"
        variants = await self._client.search_variant(rsid)
        return await self._build_result(rsid, variants)

    async def search_by_hgvs(self, hgvs: str) -> LitVarResult:
        """Search LitVar by HGVS notation (e.g. ``NM_004333.6:c.1799T>A``)."""
        variants = await self._client.search_variant(hgvs)
        return await self._build_result(hgvs, variants)

    async def search_by_gene_variant(self, gene: str, variant: str) -> LitVarResult:
        """Search LitVar by gene symbol and variant name."""
        query = f"{gene} {variant}"
        variants = await self._client.search_gene_variant(gene, variant)
        return await self._build_result(query, variants)

    async def search_variant(self, query: str) -> LitVarResult:
        """General variant search by any query string."""
        variants = await self._client.search_variant(query)
        return await self._build_result(query, variants)

    async def search_from_variant_info(self, variant: VariantInfo) -> LitVarResult:
        """Search LitVar from a RareOncoGraph VariantInfo object.

        Tries rsID first, then HGVS, then gene+variant name.
        """
        if variant.dbsnp_id:
            return await self.search_by_rsid(variant.dbsnp_id)
        if variant.hgvs_coding:
            return await self.search_by_hgvs(variant.hgvs_coding)
        if variant.hgvs_protein:
            return await self.search_by_hgvs(variant.hgvs_protein)
        return await self.search_by_gene_variant(variant.gene, variant.name)

    # ------------------------------------------------------------------
    # Publications
    # ------------------------------------------------------------------

    async def get_publications(
        self,
        litvar_id: str,
        *,
        max_results: int = 100,
    ) -> list[LitVarPublication]:
        """Get all publications for a variant by its LitVar ID."""
        return await self._client.get_all_publications(litvar_id, max_results=max_results)

    async def get_publications_for_rsid(
        self,
        rsid: str,
        *,
        max_results: int = 100,
    ) -> list[LitVarPublication]:
        """Get publications for a variant by its rsID."""
        result = await self.search_by_rsid(rsid)
        if result.variant and result.variant.litvar_id:
            return await self.get_publications(result.variant.litvar_id, max_results=max_results)
        return result.publications

    # ------------------------------------------------------------------
    # Co-occurrence network
    # ------------------------------------------------------------------

    async def get_cooccurrences(
        self,
        litvar_id: str,
        *,
        entity_type: Optional[str] = None,
    ) -> list[LitVarCooccurrence]:
        """Get co-occurrence relationships for a variant."""
        return await self._client.get_cooccurrences(litvar_id, entity_type=entity_type)

    async def get_gene_cooccurrences(self, litvar_id: str) -> list[LitVarCooccurrence]:
        """Get gene co-occurrence relationships for a variant."""
        return await self.get_cooccurrences(litvar_id, entity_type="gene")

    async def get_disease_cooccurrences(self, litvar_id: str) -> list[LitVarCooccurrence]:
        """Get disease co-occurrence relationships for a variant."""
        return await self.get_cooccurrences(litvar_id, entity_type="disease")

    async def get_drug_cooccurrences(self, litvar_id: str) -> list[LitVarCooccurrence]:
        """Get drug/chemical co-occurrence relationships for a variant."""
        return await self.get_cooccurrences(litvar_id, entity_type="chemical")

    async def build_cooccurrence_network(
        self,
        litvar_id: str,
    ) -> dict[str, list[LitVarCooccurrence]]:
        """Build a full co-occurrence network for a variant.

        Returns grouped co-occurrences by entity type.
        """
        all_cooc = await self.get_cooccurrences(litvar_id)

        network: dict[str, list[LitVarCooccurrence]] = {}
        for cooc in all_cooc:
            etype = cooc.entity_b_type or "unknown"
            if etype not in network:
                network[etype] = []
            network[etype].append(cooc)

        # Sort each group by publication count descending
        for etype in network:
            network[etype].sort(key=lambda c: c.publication_count, reverse=True)

        return network

    # ------------------------------------------------------------------
    # Batch variant lookup
    # ------------------------------------------------------------------

    async def batch_search(
        self,
        queries: Sequence[str],
    ) -> list[LitVarResult]:
        """Search LitVar for multiple variants sequentially.

        Note: LitVar API does not support batch endpoints, so queries
        are executed one at a time respecting rate limits.
        """
        results: list[LitVarResult] = []
        for query in queries:
            result = await self.search_variant(query)
            results.append(result)
        return results

    # ------------------------------------------------------------------
    # Conversion to RareOncoGraph types
    # ------------------------------------------------------------------

    def publication_to_paper_reference(
        self,
        pub: LitVarPublication,
        *,
        query_terms: Optional[Sequence[str]] = None,
    ) -> PaperReference:
        """Convert a LitVarPublication to a PaperReference."""
        relevance = score_relevance(
            title=pub.title,
            abstract=pub.abstract,
            query_terms=query_terms or [],
            pub_year=pub.pub_year,
            is_review=pub.is_review,
        )
        return PaperReference(
            pubmed_id=pub.pmid,
            pmc_id=pub.pmc_id,
            doi=pub.doi,
            title=pub.title,
            authors=pub.authors,
            journal=pub.journal,
            year=pub.pub_year,
            abstract=pub.abstract,
            is_review=pub.is_review,
            relevance_score=relevance,
        )

    def publications_to_paper_references(
        self,
        pubs: Sequence[LitVarPublication],
        *,
        query_terms: Optional[Sequence[str]] = None,
    ) -> list[PaperReference]:
        """Batch-convert LitVarPublications to PaperReferences."""
        return [
            self.publication_to_paper_reference(p, query_terms=query_terms)
            for p in pubs
        ]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _build_result(
        self,
        query: str,
        variants: list[LitVarVariant],
    ) -> LitVarResult:
        """Build a LitVarResult from search variants.

        Fetches publications and co-occurrences for the top variant.
        """
        result = LitVarResult(
            query=query,
            variants=variants,
            total_variants=len(variants),
        )

        if variants:
            top = variants[0]
            result.variant = top

            if top.litvar_id:
                pubs, total = await self._client.get_variant_publications(top.litvar_id)
                result.publications = pubs
                result.total_publications = total

                try:
                    result.cooccurrences = await self._client.get_cooccurrences(top.litvar_id)
                except Exception as exc:
                    logger.warning("Failed to fetch co-occurrences for %s: %s", top.litvar_id, exc)

        return result
