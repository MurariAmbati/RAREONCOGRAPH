"""
LitVar 2.0 API client.

Async client for the LitVar 2.0 REST API, providing variant-centric
literature search. Supports queries by rsID, HGVS notation, and
gene+variant co-occurrence, returning associated publications and
co-occurrence relationships.

Reference: https://www.ncbi.nlm.nih.gov/research/litvar2-api/
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Optional
from urllib.parse import quote

import httpx

from rareoncograph.adapters.literature.litvar.models import (
    LitVarCooccurrence,
    LitVarPublication,
    LitVarResult,
    LitVarVariant,
)
from rareoncograph.exceptions import (
    APIConnectionError,
    APIRateLimitError,
    APIResponseError,
)

logger = logging.getLogger(__name__)

_BASE_URL = "https://www.ncbi.nlm.nih.gov/research/litvar2-api"
_RATE_LIMIT = 3.0  # conservative rate limit for NCBI
_DEFAULT_PAGE_SIZE = 50


class LitVarClient:
    """Async client for the LitVar 2.0 API.

    Parameters
    ----------
    timeout:
        HTTP request timeout in seconds.
    max_retries:
        Number of retries on transient failures.
    """

    def __init__(
        self,
        *,
        timeout: float = 30.0,
        max_retries: int = 3,
    ) -> None:
        self._timeout = timeout
        self._max_retries = max_retries
        self._client: Optional[httpx.AsyncClient] = None
        self._min_interval = 1.0 / _RATE_LIMIT
        self._last_request_time: float = 0.0
        self._rate_lock = asyncio.Lock()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def connect(self) -> None:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self._timeout, connect=10.0),
                headers={
                    "User-Agent": "RareOncoGraph/0.1",
                    "Accept": "application/json",
                },
                follow_redirects=True,
            )
            logger.info("LitVarClient connected")

    async def disconnect(self) -> None:
        if self._client and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    async def health_check(self) -> bool:
        try:
            data = await self._get_json(f"{_BASE_URL}/variant/autocomplete", params={"query": "BRAF"})
            return isinstance(data, (list, dict))
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Variant search
    # ------------------------------------------------------------------

    async def search_variant(self, query: str) -> list[LitVarVariant]:
        """Search for variants by rsID, HGVS, or gene symbol.

        Parameters
        ----------
        query:
            Search string (e.g. ``rs113488022``, ``BRAF V600E``,
            ``NM_004333.6:c.1799T>A``).
        """
        data = await self._get_json(
            f"{_BASE_URL}/variant/autocomplete",
            params={"query": query},
        )

        variants: list[LitVarVariant] = []
        results = data if isinstance(data, list) else data.get("results", [])

        for item in results:
            variant = self._parse_variant(item)
            if variant:
                variants.append(variant)

        return variants

    async def get_variant_publications(
        self,
        litvar_id: str,
        *,
        page: int = 1,
        page_size: int = _DEFAULT_PAGE_SIZE,
    ) -> tuple[list[LitVarPublication], int]:
        """Get publications associated with a specific variant.

        Parameters
        ----------
        litvar_id:
            LitVar variant identifier (e.g. ``litvar@rs113488022##``).

        Returns
        -------
        (publications, total_count)
        """
        encoded_id = quote(litvar_id, safe="")
        data = await self._get_json(
            f"{_BASE_URL}/variant/{encoded_id}/publications",
            params={"page": str(page), "pageSize": str(page_size)},
        )

        total = data.get("total", 0) if isinstance(data, dict) else 0
        raw_pubs = data.get("results", []) if isinstance(data, dict) else data if isinstance(data, list) else []

        publications = [self._parse_publication(p) for p in raw_pubs]
        return [p for p in publications if p is not None], total

    async def get_all_publications(
        self,
        litvar_id: str,
        *,
        max_results: int = 500,
        page_size: int = _DEFAULT_PAGE_SIZE,
    ) -> list[LitVarPublication]:
        """Paginate to collect all publications for a variant."""
        all_pubs: list[LitVarPublication] = []
        page = 1

        while len(all_pubs) < max_results:
            pubs, total = await self.get_variant_publications(
                litvar_id, page=page, page_size=page_size,
            )
            all_pubs.extend(pubs)
            if len(all_pubs) >= total or not pubs:
                break
            page += 1

        return all_pubs[:max_results]

    # ------------------------------------------------------------------
    # Co-occurrence
    # ------------------------------------------------------------------

    async def get_cooccurrences(
        self,
        litvar_id: str,
        *,
        entity_type: Optional[str] = None,
    ) -> list[LitVarCooccurrence]:
        """Get co-occurrence relationships for a variant.

        Parameters
        ----------
        litvar_id:
            LitVar variant identifier.
        entity_type:
            Filter by entity type: ``gene``, ``disease``, ``chemical``,
            ``variant``. None returns all.
        """
        encoded_id = quote(litvar_id, safe="")
        params: dict[str, str] = {}
        if entity_type:
            params["type"] = entity_type

        data = await self._get_json(
            f"{_BASE_URL}/variant/{encoded_id}/cooccurrence",
            params=params,
        )

        raw_list = data if isinstance(data, list) else data.get("results", [])
        cooccurrences: list[LitVarCooccurrence] = []

        for item in raw_list:
            cooc = self._parse_cooccurrence(item, litvar_id)
            if cooc:
                cooccurrences.append(cooc)

        return cooccurrences

    # ------------------------------------------------------------------
    # Gene+variant co-occurrence search
    # ------------------------------------------------------------------

    async def search_gene_variant(
        self,
        gene: str,
        variant: str,
    ) -> list[LitVarVariant]:
        """Search for a specific gene+variant combination."""
        query = f"{gene} {variant}"
        return await self.search_variant(query)

    # ------------------------------------------------------------------
    # Internal HTTP + rate-limiting
    # ------------------------------------------------------------------

    async def _get_json(self, url: str, *, params: Optional[dict[str, str]] = None) -> Any:
        text = await self._get_text(url, params=params)
        import json
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            logger.error("Invalid JSON from LitVar: %s", exc)
            raise APIResponseError("LitVar", 200, f"Invalid JSON: {text[:200]}")

    async def _get_text(self, url: str, *, params: Optional[dict[str, str]] = None) -> str:
        await self.connect()

        last_exc: Optional[Exception] = None
        for attempt in range(self._max_retries + 1):
            await self._enforce_rate_limit()
            try:
                assert self._client is not None
                resp = await self._client.get(url, params=params)

                if resp.status_code == 429:
                    retry_after = float(resp.headers.get("Retry-After", "2"))
                    logger.warning("LitVar rate-limited, sleeping %.1fs", retry_after)
                    await asyncio.sleep(retry_after)
                    continue

                if resp.status_code >= 500:
                    if attempt < self._max_retries:
                        await asyncio.sleep(2 ** attempt)
                        continue
                    raise APIResponseError("LitVar", resp.status_code, resp.text[:500])

                if resp.status_code == 404:
                    return "[]"  # Variant not found → empty results

                if resp.status_code >= 400:
                    raise APIResponseError("LitVar", resp.status_code, resp.text[:500])

                return resp.text

            except httpx.TimeoutException as exc:
                last_exc = exc
                if attempt < self._max_retries:
                    await asyncio.sleep(2 ** attempt)
                    continue
            except httpx.ConnectError as exc:
                last_exc = exc
                if attempt < self._max_retries:
                    await asyncio.sleep(2 ** attempt)
                    continue

        raise APIConnectionError(
            f"Failed to reach LitVar after {self._max_retries + 1} attempts: {last_exc}"
        )

    async def _enforce_rate_limit(self) -> None:
        async with self._rate_lock:
            now = time.monotonic()
            elapsed = now - self._last_request_time
            if elapsed < self._min_interval:
                await asyncio.sleep(self._min_interval - elapsed)
            self._last_request_time = time.monotonic()

    # ------------------------------------------------------------------
    # Response parsers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_variant(raw: dict[str, Any]) -> Optional[LitVarVariant]:
        """Parse a variant result dict."""
        litvar_id = raw.get("id", raw.get("litvar_id", ""))
        name = raw.get("name", raw.get("display_name", ""))

        if not litvar_id and not name:
            return None

        rsid = None
        hgvs = None
        identifier = raw.get("identifier", litvar_id)
        if isinstance(identifier, str):
            if identifier.startswith("rs"):
                rsid = identifier
            elif ":" in identifier:
                hgvs = identifier

        return LitVarVariant(
            litvar_id=litvar_id,
            rsid=rsid or raw.get("rsid"),
            hgvs=hgvs or raw.get("hgvs"),
            gene_symbol=raw.get("gene_symbol", raw.get("gene", {}).get("symbol") if isinstance(raw.get("gene"), dict) else None),
            gene_id=_safe_int(raw.get("gene_id", raw.get("gene", {}).get("id") if isinstance(raw.get("gene"), dict) else None)),
            variant_type=raw.get("variant_type", raw.get("type", "")),
            name=name,
            publication_count=raw.get("publication_count", raw.get("pmid_count", 0)),
            clinical_significance=raw.get("clinical_significance"),
        )

    @staticmethod
    def _parse_publication(raw: dict[str, Any]) -> Optional[LitVarPublication]:
        """Parse a publication result dict."""
        pmid = str(raw.get("pmid", ""))
        if not pmid:
            return None

        authors = raw.get("authors", [])
        if isinstance(authors, str):
            authors = [a.strip() for a in authors.split(",") if a.strip()]

        contexts = raw.get("mention_contexts", raw.get("contexts", []))
        if isinstance(contexts, str):
            contexts = [contexts]

        return LitVarPublication(
            pmid=pmid,
            title=raw.get("title", ""),
            journal=raw.get("journal", ""),
            pub_year=_safe_int(raw.get("year", raw.get("pub_year"))),
            authors=authors,
            abstract=raw.get("abstract", ""),
            doi=raw.get("doi"),
            pmc_id=raw.get("pmc_id", raw.get("pmcid")),
            mention_count=raw.get("mention_count", 1),
            mention_contexts=contexts,
            is_review=raw.get("is_review", False),
        )

    @staticmethod
    def _parse_cooccurrence(raw: dict[str, Any], source_id: str) -> Optional[LitVarCooccurrence]:
        """Parse a co-occurrence result dict."""
        entity_id = raw.get("id", raw.get("entity_id", ""))
        entity_name = raw.get("name", raw.get("entity_name", ""))
        entity_type = raw.get("type", raw.get("entity_type", ""))

        if not entity_name:
            return None

        pmids = raw.get("pmids", [])
        if isinstance(pmids, str):
            pmids = [p.strip() for p in pmids.split(",") if p.strip()]

        return LitVarCooccurrence(
            entity_a_id=source_id,
            entity_a_name="",
            entity_a_type="variant",
            entity_b_id=entity_id,
            entity_b_name=entity_name,
            entity_b_type=entity_type,
            publication_count=raw.get("publication_count", raw.get("pmid_count", len(pmids))),
            pmids=pmids,
            score=float(raw.get("score", 0.0)),
        )


def _safe_int(val: Any) -> Optional[int]:
    if val is None:
        return None
    try:
        return int(val)
    except (ValueError, TypeError):
        return None
