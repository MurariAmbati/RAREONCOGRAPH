"""
Low-level GDC REST API client.

Handles pagination, HTTP transport, response unwrapping, and facet
extraction.  Higher-level adapters (TCGA, TARGET) delegate to this
client for raw API communication.
"""

from __future__ import annotations

import logging
from typing import Any, AsyncIterator, Optional

import httpx

from rareoncograph.adapters.base import BaseAdapter
from rareoncograph.adapters.cache_manager import CacheManager
from rareoncograph.adapters.genomic.gdc.models import (
    GDCAggregation,
    GDCPagination,
    GDCResponse,
)
from rareoncograph.adapters.genomic.gdc.query_builder import GDCQueryBuilder
from rareoncograph.constants import DataSource
from rareoncograph.exceptions import APIResponseError

logger = logging.getLogger(__name__)

_DEFAULT_GDC_URL = "https://api.gdc.cancer.gov"


class GDCClient(BaseAdapter):
    """Low-level async client for the GDC REST API.

    Provides paginated fetching, facet retrieval, and endpoint helpers for
    ``/cases``, ``/ssms``, ``/ssm_occurrences``, ``/projects``, and
    ``/cnv_occurrences``.

    Parameters
    ----------
    api_url:
        GDC API root URL.
    page_size:
        Default page size for paginated requests.
    rate_limit:
        Max requests per second.
    timeout:
        HTTP timeout in seconds.
    max_retries:
        Number of retry attempts on transient errors.
    cache_dir:
        Directory for disk cache; set to ``""`` to disable disk cache.
    """

    def __init__(
        self,
        api_url: str = _DEFAULT_GDC_URL,
        page_size: int = 500,
        rate_limit: float = 10.0,
        timeout: float = 60.0,
        max_retries: int = 3,
        cache_dir: str = "cache/adapters",
        cache_enabled: bool = True,
    ) -> None:
        self._api_url = api_url.rstrip("/")
        self._page_size = page_size
        super().__init__(
            rate_limit=rate_limit,
            timeout=timeout,
            max_retries=max_retries,
            cache_dir=cache_dir,
            cache_enabled=cache_enabled,
        )

    # ------------------------------------------------------------------
    # BaseAdapter interface
    # ------------------------------------------------------------------

    @property
    def source(self) -> DataSource:
        return DataSource.GDC

    @property
    def base_url(self) -> str:
        return self._api_url

    async def connect(self) -> None:
        """Open the underlying httpx client."""
        await self._ensure_client()
        logger.info("GDCClient connected to %s", self._api_url)

    async def disconnect(self) -> None:
        await self._close_client()
        logger.info("GDCClient disconnected")

    async def health_check(self) -> bool:
        """Probe the GDC /status endpoint."""
        try:
            data = await self._request("GET", "/status")
            return data.get("status") == "OK"
        except Exception:
            logger.warning("GDC health check failed", exc_info=True)
            return False

    # ------------------------------------------------------------------
    # Core fetch
    # ------------------------------------------------------------------

    async def fetch(self, builder: GDCQueryBuilder) -> GDCResponse:
        """Execute a single-page query described by *builder*.

        Returns a validated :class:`GDCResponse`.
        """
        params = builder.build()
        cache_key = CacheManager.make_key("gdc", builder.endpoint, **params)

        raw = await self._request(
            "GET",
            f"/{builder.endpoint}",
            params=params,
            cache_key=cache_key,
        )

        # GDC wraps things in data.hits / data.pagination
        data_section = raw.get("data", raw)
        return GDCResponse(
            hits=data_section.get("hits", []),
            pagination=data_section.get("pagination"),
            aggregations=self._parse_aggregations(data_section.get("aggregations", {})),
        )

    async def fetch_all(self, builder: GDCQueryBuilder) -> list[dict[str, Any]]:
        """Auto-paginate through all results and return the concatenated hits.

        The builder's page size is respected; ``from`` is incremented
        automatically until all pages are consumed.
        """
        all_hits: list[dict[str, Any]] = []
        current = builder.copy().from_offset(0)

        while True:
            response = await self.fetch(current)
            all_hits.extend(response.hits)

            pag = response.pagination
            if pag is None or len(all_hits) >= pag.total:
                break

            current = current.copy().from_offset(len(all_hits))

        logger.info(
            "GDC fetch_all %s: fetched %d total hits",
            builder.endpoint,
            len(all_hits),
        )
        return all_hits

    async def fetch_pages(self, builder: GDCQueryBuilder) -> AsyncIterator[GDCResponse]:
        """Yield one :class:`GDCResponse` per page."""
        current = builder.copy().from_offset(0)
        fetched = 0

        while True:
            response = await self.fetch(current)
            yield response
            fetched += len(response.hits)

            pag = response.pagination
            if pag is None or fetched >= pag.total:
                break

            current = current.copy().from_offset(fetched)

    # ------------------------------------------------------------------
    # Endpoint shortcuts
    # ------------------------------------------------------------------

    async def get_projects(
        self,
        program: Optional[str] = None,
        page_size: int = 100,
    ) -> list[dict[str, Any]]:
        """Fetch project summaries, optionally filtered by program name."""
        qb = GDCQueryBuilder("projects").size(page_size)
        if program:
            qb.filter_eq("program.name", program)
        qb.fields(
            "project_id", "name", "disease_type", "primary_site",
            "summary.case_count", "summary.file_count",
        )
        return await self.fetch_all(qb)

    async def get_cases(
        self,
        project_id: str,
        page_size: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        """Fetch all cases for *project_id* with clinical expansions."""
        qb = GDCQueryBuilder.cases_for_project(
            project_id, page_size=page_size or self._page_size
        )
        return await self.fetch_all(qb)

    async def get_mutations(
        self,
        project_id: str,
        page_size: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        """Fetch SSM occurrences for all cases in *project_id*."""
        qb = GDCQueryBuilder.mutations_for_project(
            project_id, page_size=page_size or self._page_size
        )
        return await self.fetch_all(qb)

    async def get_cnvs(
        self,
        project_id: str,
        page_size: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        """Fetch CNV occurrences for a project."""
        qb = GDCQueryBuilder.cnv_for_project(
            project_id, page_size=page_size or self._page_size
        )
        return await self.fetch_all(qb)

    async def get_facets(
        self,
        endpoint: str,
        facet_fields: list[str],
        filters: Optional[GDCQueryBuilder] = None,
    ) -> dict[str, GDCAggregation]:
        """Retrieve facet aggregations from *endpoint*.

        Returns a mapping of facet field name → :class:`GDCAggregation`.
        """
        qb = filters.copy() if filters else GDCQueryBuilder(endpoint)
        qb.facets(*facet_fields).size(0)
        response = await self.fetch(qb)
        return response.aggregations

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_aggregations(raw: dict[str, Any]) -> dict[str, GDCAggregation]:
        result: dict[str, GDCAggregation] = {}
        for key, agg_data in raw.items():
            if isinstance(agg_data, dict) and "buckets" in agg_data:
                result[key] = GDCAggregation(**agg_data)
        return result
