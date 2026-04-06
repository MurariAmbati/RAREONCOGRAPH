"""
NCBI E-utilities HTTP client for PubMed access.

Wraps the four core E-utilities endpoints (esearch, efetch, elink, einfo)
with automatic API-key handling, NCBI rate-limit compliance (3 req/s
without key, 10 req/s with key), pagination over large result sets, and
raw XML response parsing.

Reference: https://www.ncbi.nlm.nih.gov/books/NBK25497/
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Optional
from xml.etree import ElementTree as ET

import httpx

from rareoncograph.exceptions import (
    APIConnectionError,
    APIRateLimitError,
    APIResponseError,
)

logger = logging.getLogger(__name__)

_BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

# NCBI enforces 3 requests/second without an API key, 10 with a key.
_RATE_NO_KEY = 3.0
_RATE_WITH_KEY = 10.0
_MAX_IDS_PER_FETCH = 200  # efetch cap per request
_DEFAULT_RETMAX = 500


class EUtilsClient:
    """Async client for NCBI E-utilities.

    Parameters
    ----------
    api_key:
        NCBI API key. Raises rate limit from 3 to 10 req/sec.
    tool:
        Value for the ``tool`` parameter sent with every request.
    email:
        Value for the ``email`` parameter (required by NCBI policy).
    timeout:
        HTTP request timeout in seconds.
    max_retries:
        Number of retries on transient failures.
    """

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        tool: str = "RareOncoGraph",
        email: str = "rareoncograph@example.com",
        timeout: float = 30.0,
        max_retries: int = 3,
    ) -> None:
        self._api_key = api_key
        self._tool = tool
        self._email = email
        self._timeout = timeout
        self._max_retries = max_retries
        self._client: Optional[httpx.AsyncClient] = None

        # Simple rate-limiter state
        rate = _RATE_WITH_KEY if api_key else _RATE_NO_KEY
        self._min_interval = 1.0 / rate
        self._last_request_time: float = 0.0
        self._rate_lock = asyncio.Lock()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def connect(self) -> None:
        """Open the underlying HTTP client."""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self._timeout, connect=10.0),
                headers={"User-Agent": f"{self._tool}/0.1"},
                follow_redirects=True,
            )
            logger.info("EUtilsClient connected (api_key=%s)", "set" if self._api_key else "unset")

    async def disconnect(self) -> None:
        """Close the HTTP client."""
        if self._client and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    async def health_check(self) -> bool:
        """Verify connectivity with einfo."""
        try:
            xml = await self._get("einfo.fcgi")
            root = ET.fromstring(xml)
            return root.tag == "eInfoResult"
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Public E-utility methods
    # ------------------------------------------------------------------

    async def esearch(
        self,
        query: str,
        *,
        db: str = "pubmed",
        retstart: int = 0,
        retmax: int = _DEFAULT_RETMAX,
        sort: str = "relevance",
        use_history: bool = False,
        date_type: str = "pdat",
        mindate: Optional[str] = None,
        maxdate: Optional[str] = None,
    ) -> dict[str, Any]:
        """Execute an ESearch query and return parsed result metadata.

        Returns a dict with keys: count, retstart, retmax, idlist,
        querytranslation, webenv, querykey.
        """
        params: dict[str, Any] = {
            "db": db,
            "term": query,
            "retstart": retstart,
            "retmax": retmax,
            "sort": sort,
            "retmode": "xml",
        }
        if use_history:
            params["usehistory"] = "y"
        if mindate:
            params["datetype"] = date_type
            params["mindate"] = mindate
        if maxdate:
            params["datetype"] = date_type
            params["maxdate"] = maxdate

        xml = await self._get("esearch.fcgi", params=params)
        return self._parse_esearch_xml(xml)

    async def esearch_all(
        self,
        query: str,
        *,
        db: str = "pubmed",
        max_results: int = 10000,
        batch_size: int = _DEFAULT_RETMAX,
        **kwargs: Any,
    ) -> list[str]:
        """Paginate through esearch to collect all matching IDs up to *max_results*."""
        first = await self.esearch(query, db=db, retstart=0, retmax=batch_size, use_history=True, **kwargs)
        total = min(first["count"], max_results)
        ids: list[str] = list(first["idlist"])

        if total <= batch_size or not first.get("webenv"):
            return ids[:max_results]

        webenv = first["webenv"]
        query_key = first["querykey"]

        for start in range(batch_size, total, batch_size):
            page_params: dict[str, Any] = {
                "db": db,
                "query_key": query_key,
                "WebEnv": webenv,
                "retstart": start,
                "retmax": min(batch_size, total - start),
                "retmode": "xml",
            }
            xml = await self._get("esearch.fcgi", params=page_params)
            page = self._parse_esearch_xml(xml)
            ids.extend(page["idlist"])

        return ids[:max_results]

    async def efetch(
        self,
        ids: list[str],
        *,
        db: str = "pubmed",
        rettype: str = "xml",
        retmode: str = "xml",
    ) -> str:
        """Fetch full records for a list of IDs. Returns raw XML."""
        if not ids:
            return "<PubmedArticleSet/>"

        all_xml_parts: list[str] = []
        for batch_start in range(0, len(ids), _MAX_IDS_PER_FETCH):
            batch = ids[batch_start : batch_start + _MAX_IDS_PER_FETCH]
            params: dict[str, Any] = {
                "db": db,
                "id": ",".join(batch),
                "rettype": rettype,
                "retmode": retmode,
            }
            xml = await self._get("efetch.fcgi", params=params)
            all_xml_parts.append(xml)

        if len(all_xml_parts) == 1:
            return all_xml_parts[0]
        return self._merge_xml_sets(all_xml_parts)

    async def elink(
        self,
        ids: list[str],
        *,
        dbfrom: str = "pubmed",
        db: str = "pubmed",
        linkname: str = "pubmed_pubmed",
        cmd: str = "neighbor",
    ) -> dict[str, list[str]]:
        """Find related articles via ELink.

        Returns a mapping of source ID to list of linked IDs.
        """
        if not ids:
            return {}

        params: dict[str, Any] = {
            "dbfrom": dbfrom,
            "db": db,
            "linkname": linkname,
            "cmd": cmd,
            "id": ",".join(ids),
            "retmode": "xml",
        }
        xml = await self._get("elink.fcgi", params=params)
        return self._parse_elink_xml(xml)

    async def einfo(self, db: str = "pubmed") -> dict[str, Any]:
        """Get database statistics and field information."""
        params = {"db": db, "retmode": "xml"}
        xml = await self._get("einfo.fcgi", params=params)
        return self._parse_einfo_xml(xml)

    # ------------------------------------------------------------------
    # Internal HTTP + rate-limiting
    # ------------------------------------------------------------------

    async def _get(self, endpoint: str, *, params: Optional[dict[str, Any]] = None) -> str:
        """Execute a GET request with rate-limiting and retries."""
        await self.connect()

        if params is None:
            params = {}
        params["tool"] = self._tool
        params["email"] = self._email
        if self._api_key:
            params["api_key"] = self._api_key

        last_exc: Optional[Exception] = None
        for attempt in range(self._max_retries + 1):
            await self._enforce_rate_limit()
            try:
                assert self._client is not None
                resp = await self._client.get(f"{_BASE_URL}/{endpoint}", params=params)

                if resp.status_code == 429:
                    retry_after = float(resp.headers.get("Retry-After", "1"))
                    logger.warning("NCBI rate-limited, sleeping %.1fs", retry_after)
                    await asyncio.sleep(retry_after)
                    continue

                if resp.status_code >= 500:
                    logger.warning("NCBI server error %d (attempt %d)", resp.status_code, attempt + 1)
                    if attempt < self._max_retries:
                        await asyncio.sleep(2 ** attempt)
                        continue
                    raise APIResponseError("NCBI", resp.status_code, resp.text[:500])

                if resp.status_code >= 400:
                    raise APIResponseError("NCBI", resp.status_code, resp.text[:500])

                return resp.text

            except httpx.TimeoutException as exc:
                last_exc = exc
                logger.warning("NCBI timeout (attempt %d): %s", attempt + 1, exc)
                if attempt < self._max_retries:
                    await asyncio.sleep(2 ** attempt)
                    continue
            except httpx.ConnectError as exc:
                last_exc = exc
                logger.error("NCBI connection error: %s", exc)
                if attempt < self._max_retries:
                    await asyncio.sleep(2 ** attempt)
                    continue

        raise APIConnectionError(f"Failed to reach NCBI after {self._max_retries + 1} attempts: {last_exc}")

    async def _enforce_rate_limit(self) -> None:
        """Sleep if necessary to respect NCBI rate limits."""
        async with self._rate_lock:
            now = time.monotonic()
            elapsed = now - self._last_request_time
            if elapsed < self._min_interval:
                await asyncio.sleep(self._min_interval - elapsed)
            self._last_request_time = time.monotonic()

    # ------------------------------------------------------------------
    # XML response parsers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_esearch_xml(xml: str) -> dict[str, Any]:
        """Parse esearch XML into a structured dict."""
        root = ET.fromstring(xml)
        count_el = root.find("Count")
        result: dict[str, Any] = {
            "count": int(count_el.text) if count_el is not None and count_el.text else 0,
            "retstart": 0,
            "retmax": 0,
            "idlist": [],
            "querytranslation": "",
            "webenv": None,
            "querykey": None,
        }

        retstart = root.find("RetStart")
        if retstart is not None and retstart.text:
            result["retstart"] = int(retstart.text)

        retmax = root.find("RetMax")
        if retmax is not None and retmax.text:
            result["retmax"] = int(retmax.text)

        id_list = root.find("IdList")
        if id_list is not None:
            result["idlist"] = [el.text for el in id_list.findall("Id") if el.text]

        qt = root.find("QueryTranslation")
        if qt is not None and qt.text:
            result["querytranslation"] = qt.text

        webenv = root.find("WebEnv")
        if webenv is not None and webenv.text:
            result["webenv"] = webenv.text

        querykey = root.find("QueryKey")
        if querykey is not None and querykey.text:
            result["querykey"] = querykey.text

        return result

    @staticmethod
    def _parse_elink_xml(xml: str) -> dict[str, list[str]]:
        """Parse elink XML into source-ID → linked-IDs mapping."""
        root = ET.fromstring(xml)
        result: dict[str, list[str]] = {}

        for linkset in root.findall(".//LinkSet"):
            id_el = linkset.find("IdList/Id")
            source_id = id_el.text if id_el is not None and id_el.text else ""
            if not source_id:
                continue

            linked: list[str] = []
            for link_db in linkset.findall("LinkSetDb"):
                for link_el in link_db.findall("Link/Id"):
                    if link_el.text:
                        linked.append(link_el.text)

            result[source_id] = linked

        return result

    @staticmethod
    def _parse_einfo_xml(xml: str) -> dict[str, Any]:
        """Parse einfo XML for database metadata."""
        root = ET.fromstring(xml)
        db_info = root.find(".//DbInfo")
        if db_info is None:
            return {}

        info: dict[str, Any] = {}
        for child in db_info:
            if child.tag == "FieldList":
                info["fields"] = [
                    {
                        "name": f.findtext("Name", ""),
                        "full_name": f.findtext("FullName", ""),
                        "description": f.findtext("Description", ""),
                    }
                    for f in child.findall("Field")
                ]
            elif child.tag == "LinkList":
                info["links"] = [
                    {
                        "name": lk.findtext("Name", ""),
                        "description": lk.findtext("Description", ""),
                        "db_to": lk.findtext("DbTo", ""),
                    }
                    for lk in child.findall("Link")
                ]
            elif child.text:
                info[child.tag.lower()] = child.text

        return info

    @staticmethod
    def _merge_xml_sets(parts: list[str]) -> str:
        """Merge multiple efetch XML responses into one PubmedArticleSet."""
        articles: list[str] = []
        for part in parts:
            root = ET.fromstring(part)
            for article in root:
                articles.append(ET.tostring(article, encoding="unicode"))

        return "<PubmedArticleSet>" + "".join(articles) + "</PubmedArticleSet>"
