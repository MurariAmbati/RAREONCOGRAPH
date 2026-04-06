"""
ClinVar E-utilities API client.

Communicates with NCBI's E-utilities (eutils.ncbi.nlm.nih.gov) and
the ClinVar variation services endpoint for variant clinical
significance lookup.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Sequence
from xml.etree import ElementTree

from rareoncograph.adapters.base import BaseAdapter
from rareoncograph.adapters.cache_manager import CacheManager
from rareoncograph.adapters.evidence.clinvar.models import (
    ClinVarVariant,
)
from rareoncograph.constants import DataSource
from rareoncograph.exceptions import APIResponseError, DataTransformError

logger = logging.getLogger(__name__)

_EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
_CLINVAR_VARIATION_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


class ClinVarClient(BaseAdapter):
    """Async client for ClinVar via NCBI E-utilities.

    Parameters
    ----------
    api_url:
        Base URL for E-utilities.
    api_key:
        Optional NCBI API key (increases rate limit to 10 req/s).
    rate_limit:
        Requests per second (3 without key, 10 with key).
    timeout:
        HTTP timeout in seconds.
    max_retries:
        Number of retry attempts.
    """

    def __init__(
        self,
        api_url: str = _EUTILS_BASE,
        api_key: Optional[str] = None,
        rate_limit: float = 3.0,
        timeout: float = 30.0,
        max_retries: int = 3,
        cache_dir: str = "cache/adapters",
        cache_enabled: bool = True,
    ) -> None:
        self._api_url = api_url.rstrip("/")
        self._api_key = api_key
        if api_key:
            rate_limit = min(rate_limit, 10.0)
        super().__init__(
            rate_limit=rate_limit,
            timeout=timeout,
            max_retries=max_retries,
            cache_dir=cache_dir,
            cache_enabled=cache_enabled,
        )

    @property
    def source(self) -> DataSource:
        return DataSource.CLINVAR

    @property
    def base_url(self) -> str:
        return self._api_url

    def _default_params(self) -> dict[str, str]:
        """Return default query parameters including API key if set."""
        params: dict[str, str] = {"db": "clinvar", "retmode": "json"}
        if self._api_key:
            params["api_key"] = self._api_key
        return params

    async def connect(self) -> None:
        await self._ensure_client()
        logger.info("ClinVarClient connected to %s", self._api_url)

    async def disconnect(self) -> None:
        await self._close_client()
        logger.info("ClinVarClient disconnected")

    async def health_check(self) -> bool:
        try:
            params = self._default_params()
            params["term"] = "BRAF[gene]"
            params["retmax"] = "1"
            data = await self._request("GET", "/esearch.fcgi", params=params)
            return "esearchresult" in data
        except Exception:
            logger.warning("ClinVar health check failed", exc_info=True)
            return False

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    async def search_variants(
        self,
        *,
        gene: Optional[str] = None,
        variant: Optional[str] = None,
        disease: Optional[str] = None,
        significance: Optional[str] = None,
        max_results: int = 100,
    ) -> list[int]:
        """Search ClinVar and return a list of variation IDs.

        Parameters
        ----------
        gene:
            Gene symbol to search.
        variant:
            Variant name or HGVS expression.
        disease:
            Disease name.
        significance:
            Clinical significance filter (e.g. "pathogenic").
        max_results:
            Maximum number of IDs to return.
        """
        term_parts: list[str] = []
        if gene:
            term_parts.append(f"{gene}[gene]")
        if variant:
            term_parts.append(f"{variant}[variant]")
        if disease:
            term_parts.append(f"{disease}[disease]")
        if significance:
            term_parts.append(f"{significance}[clinical_significance]")

        if not term_parts:
            return []

        term = " AND ".join(term_parts)
        params = self._default_params()
        params["term"] = term
        params["retmax"] = str(max_results)

        cache_key = CacheManager.make_key("clinvar", "search", term=term, max=max_results)
        data = await self._request("GET", "/esearch.fcgi", params=params, cache_key=cache_key)

        result = data.get("esearchresult", {})
        id_list = result.get("idlist", [])
        return [int(uid) for uid in id_list if uid]

    # ------------------------------------------------------------------
    # Fetch variant summaries
    # ------------------------------------------------------------------

    async def fetch_variant_summaries(
        self,
        variation_ids: Sequence[int],
    ) -> list[dict[str, Any]]:
        """Fetch summary data for a list of ClinVar variation IDs.

        Uses ESummary to retrieve structured variant summary records.
        """
        if not variation_ids:
            return []

        # Process in batches of 200 (NCBI limit)
        all_summaries: list[dict[str, Any]] = []

        for start in range(0, len(variation_ids), 200):
            batch = variation_ids[start: start + 200]
            id_str = ",".join(str(v) for v in batch)

            params = self._default_params()
            params["id"] = id_str

            cache_key = CacheManager.make_key("clinvar", "summary", ids=id_str[:100])
            data = await self._request("GET", "/esummary.fcgi", params=params, cache_key=cache_key)

            result = data.get("result", {})
            uids = result.get("uids", [])
            for uid in uids:
                record = result.get(uid)
                if record and isinstance(record, dict):
                    all_summaries.append(record)

        logger.info("Fetched %d ClinVar variant summaries", len(all_summaries))
        return all_summaries

    # ------------------------------------------------------------------
    # Fetch full variation records (XML)
    # ------------------------------------------------------------------

    async def fetch_variant_xml(
        self,
        variation_ids: Sequence[int],
    ) -> str:
        """Fetch full ClinVar XML records via EFetch.

        Returns raw XML string for downstream parsing.
        """
        if not variation_ids:
            return ""

        id_str = ",".join(str(v) for v in variation_ids[:100])
        params: dict[str, str] = {
            "db": "clinvar",
            "id": id_str,
            "rettype": "variation",
            "retmode": "xml",
        }
        if self._api_key:
            params["api_key"] = self._api_key

        await self._rate_limiter.acquire(self.source.value)
        client = await self._ensure_client()
        response = await client.get("/efetch.fcgi", params=params)

        if response.status_code >= 400:
            raise APIResponseError(
                source="clinvar",
                status_code=response.status_code,
                body=response.text[:500],
            )
        return response.text

    # ------------------------------------------------------------------
    # Convenience: search → fetch
    # ------------------------------------------------------------------

    async def search_and_fetch(
        self,
        *,
        gene: Optional[str] = None,
        variant: Optional[str] = None,
        disease: Optional[str] = None,
        significance: Optional[str] = None,
        max_results: int = 50,
    ) -> list[dict[str, Any]]:
        """Search ClinVar and return full summary records."""
        ids = await self.search_variants(
            gene=gene,
            variant=variant,
            disease=disease,
            significance=significance,
            max_results=max_results,
        )
        if not ids:
            return []
        return await self.fetch_variant_summaries(ids)
