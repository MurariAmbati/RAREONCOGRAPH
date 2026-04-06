"""
Europe PMC REST API client.

Async client for the Europe PMC RESTful web service, supporting article
search, full-text XML retrieval, text-mined annotations, citation and
reference lookups, and supplementary file metadata.

Reference: https://europepmc.org/RestfulWebService
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Optional

import httpx

from rareoncograph.adapters.literature.europepmc.models import (
    EPMCArticle,
    EPMCAuthor,
    EPMCCitation,
    EPMCFullText,
    EPMCJournal,
    EPMCSearchResult,
)
from rareoncograph.exceptions import (
    APIConnectionError,
    APIRateLimitError,
    APIResponseError,
)

logger = logging.getLogger(__name__)

_BASE_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest"
_RATE_LIMIT = 10.0  # requests per second
_DEFAULT_PAGE_SIZE = 25
_MAX_PAGE_SIZE = 1000


class EuropePMCClient:
    """Async client for the Europe PMC REST API.

    Parameters
    ----------
    timeout:
        HTTP request timeout in seconds.
    max_retries:
        Number of retries on transient failures.
    email:
        Contact email for polite crawling.
    """

    def __init__(
        self,
        *,
        timeout: float = 30.0,
        max_retries: int = 3,
        email: str = "rareoncograph@example.com",
    ) -> None:
        self._timeout = timeout
        self._max_retries = max_retries
        self._email = email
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
            logger.info("EuropePMCClient connected")

    async def disconnect(self) -> None:
        if self._client and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    async def health_check(self) -> bool:
        try:
            data = await self._get_json(f"{_BASE_URL}/search", params={
                "query": "test", "format": "json", "pageSize": "1",
            })
            return "resultList" in data
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    async def search(
        self,
        query: str,
        *,
        page_size: int = _DEFAULT_PAGE_SIZE,
        cursor_mark: str = "*",
        sort: str = "RELEVANCE",
        result_type: str = "core",
    ) -> EPMCSearchResult:
        """Search Europe PMC articles.

        Parameters
        ----------
        query:
            Europe PMC query string.
        page_size:
            Number of results per page (max 1000).
        cursor_mark:
            Cursor for pagination; ``*`` for first page.
        sort:
            Sort order: ``RELEVANCE``, ``CITED``, ``P_PDATE_D``.
        result_type:
            ``core`` (full metadata) or ``lite`` (minimal).
        """
        page_size = min(page_size, _MAX_PAGE_SIZE)
        params = {
            "query": query,
            "format": "json",
            "pageSize": str(page_size),
            "cursorMark": cursor_mark,
            "sort": sort,
            "resultType": result_type,
        }
        data = await self._get_json(f"{_BASE_URL}/search", params=params)

        hit_count = data.get("hitCount", 0)
        result_list = data.get("resultList", {}).get("result", [])
        next_cursor = data.get("nextCursorMark")

        articles = [self._parse_article(r) for r in result_list]

        return EPMCSearchResult(
            query=query,
            total_count=hit_count,
            cursor_mark=cursor_mark,
            next_cursor_mark=next_cursor,
            articles=articles,
            has_more=next_cursor is not None and next_cursor != cursor_mark,
        )

    async def search_all(
        self,
        query: str,
        *,
        max_results: int = 1000,
        page_size: int = _DEFAULT_PAGE_SIZE,
    ) -> list[EPMCArticle]:
        """Paginate through search results up to *max_results*."""
        all_articles: list[EPMCArticle] = []
        cursor = "*"

        while len(all_articles) < max_results:
            batch_size = min(page_size, max_results - len(all_articles))
            result = await self.search(query, page_size=batch_size, cursor_mark=cursor)
            all_articles.extend(result.articles)

            if not result.has_more or not result.next_cursor_mark:
                break
            cursor = result.next_cursor_mark

        return all_articles[:max_results]

    # ------------------------------------------------------------------
    # Full-text retrieval
    # ------------------------------------------------------------------

    async def get_full_text_xml(self, pmcid: str) -> Optional[str]:
        """Retrieve full-text XML for an article by PMC ID."""
        url = f"{_BASE_URL}/{pmcid}/fullTextXML"
        try:
            text = await self._get_text(url)
            return text if text and "<" in text else None
        except APIResponseError as exc:
            if exc.status_code == 404:
                return None
            raise

    async def get_full_text(self, pmcid: str) -> Optional[EPMCFullText]:
        """Retrieve and parse full-text for an article."""
        xml = await self.get_full_text_xml(pmcid)
        if not xml:
            return None
        return self._parse_full_text_xml(pmcid, xml)

    # ------------------------------------------------------------------
    # Annotations (text-mined)
    # ------------------------------------------------------------------

    async def get_annotations(
        self,
        source: str,
        ext_id: str,
        *,
        annotation_type: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Retrieve text-mined annotations for an article.

        Parameters
        ----------
        source:
            Article source (``MED``, ``PMC``, ``PAT``, etc.).
        ext_id:
            Identifier (e.g. PMID or PMCID).
        annotation_type:
            Optional filter: ``Gene_Proteins``, ``Diseases``,
            ``Chemicals``, ``Organisms``, ``GO_Terms``.
        """
        url = f"{_BASE_URL}/{source}/{ext_id}/annotations"
        params: dict[str, str] = {"format": "JSON"}
        if annotation_type:
            params["type"] = annotation_type
        try:
            data = await self._get_json(url, params=params)
            return data if isinstance(data, list) else data.get("annotations", [])
        except APIResponseError as exc:
            if exc.status_code == 404:
                return []
            raise

    # ------------------------------------------------------------------
    # Citations & References
    # ------------------------------------------------------------------

    async def get_citations(
        self,
        source: str,
        ext_id: str,
        *,
        page: int = 1,
        page_size: int = _DEFAULT_PAGE_SIZE,
    ) -> tuple[list[EPMCCitation], int]:
        """Get articles that cite the given article.

        Returns (citations, total_count).
        """
        url = f"{_BASE_URL}/{source}/{ext_id}/citations"
        params = {"format": "json", "page": str(page), "pageSize": str(page_size)}
        data = await self._get_json(url, params=params)

        hit_count = data.get("hitCount", 0)
        raw_list = data.get("citationList", {}).get("citation", [])

        citations = [
            EPMCCitation(
                source_id=ext_id,
                source_type=source,
                cited_by_count=hit_count,
                citation_id=c.get("id", ""),
                citation_source=c.get("source", ""),
                title=c.get("title", ""),
                authors=c.get("authorString", ""),
                journal=c.get("journalAbbreviation", ""),
                pub_year=_safe_int(c.get("pubYear")),
            )
            for c in raw_list
        ]
        return citations, hit_count

    async def get_references(
        self,
        source: str,
        ext_id: str,
        *,
        page: int = 1,
        page_size: int = _DEFAULT_PAGE_SIZE,
    ) -> tuple[list[EPMCCitation], int]:
        """Get articles referenced by the given article."""
        url = f"{_BASE_URL}/{source}/{ext_id}/references"
        params = {"format": "json", "page": str(page), "pageSize": str(page_size)}
        data = await self._get_json(url, params=params)

        hit_count = data.get("hitCount", 0)
        raw_list = data.get("referenceList", {}).get("reference", [])

        refs = [
            EPMCCitation(
                source_id=ext_id,
                source_type=source,
                cited_by_count=0,
                citation_id=r.get("id", ""),
                citation_source=r.get("source", ""),
                title=r.get("title", ""),
                authors=r.get("authorString", ""),
                journal=r.get("journalAbbreviation", ""),
                pub_year=_safe_int(r.get("pubYear")),
            )
            for r in raw_list
        ]
        return refs, hit_count

    # ------------------------------------------------------------------
    # Supplementary files
    # ------------------------------------------------------------------

    async def get_supplementary_files(self, pmcid: str) -> list[dict[str, str]]:
        """List supplementary files for a PMC article."""
        url = f"{_BASE_URL}/{pmcid}/supplementaryFiles"
        try:
            data = await self._get_json(url, params={"format": "json"})
            return data.get("supplementaryFiles", {}).get("file", [])
        except APIResponseError as exc:
            if exc.status_code == 404:
                return []
            raise

    # ------------------------------------------------------------------
    # Internal HTTP helpers
    # ------------------------------------------------------------------

    async def _get_json(self, url: str, *, params: Optional[dict[str, str]] = None) -> Any:
        text = await self._get_text(url, params=params)
        import json
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            logger.error("Invalid JSON from Europe PMC: %s", exc)
            raise APIResponseError("EuropePMC", 200, f"Invalid JSON: {text[:200]}")

    async def _get_text(self, url: str, *, params: Optional[dict[str, str]] = None) -> str:
        await self.connect()

        last_exc: Optional[Exception] = None
        for attempt in range(self._max_retries + 1):
            await self._enforce_rate_limit()
            try:
                assert self._client is not None
                resp = await self._client.get(url, params=params)

                if resp.status_code == 429:
                    retry_after = float(resp.headers.get("Retry-After", "1"))
                    logger.warning("Europe PMC rate-limited, sleeping %.1fs", retry_after)
                    await asyncio.sleep(retry_after)
                    continue

                if resp.status_code >= 500:
                    if attempt < self._max_retries:
                        await asyncio.sleep(2 ** attempt)
                        continue
                    raise APIResponseError("EuropePMC", resp.status_code, resp.text[:500])

                if resp.status_code >= 400:
                    raise APIResponseError("EuropePMC", resp.status_code, resp.text[:500])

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
            f"Failed to reach Europe PMC after {self._max_retries + 1} attempts: {last_exc}"
        )

    async def _enforce_rate_limit(self) -> None:
        async with self._rate_lock:
            now = time.monotonic()
            elapsed = now - self._last_request_time
            if elapsed < self._min_interval:
                await asyncio.sleep(self._min_interval - elapsed)
            self._last_request_time = time.monotonic()

    # ------------------------------------------------------------------
    # Response parsing helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_article(raw: dict[str, Any]) -> EPMCArticle:
        """Parse a single search result dict into an EPMCArticle."""
        authors: list[EPMCAuthor] = []
        for a in raw.get("authorList", {}).get("author", []):
            authors.append(EPMCAuthor(
                full_name=a.get("fullName", ""),
                first_name=a.get("firstName", ""),
                last_name=a.get("lastName", ""),
                initials=a.get("initials", ""),
                orcid=a.get("authorId", {}).get("value") if a.get("authorId", {}).get("type") == "ORCID" else None,
                affiliation=a.get("affiliation", ""),
            ))

        journal = None
        ji = raw.get("journalInfo")
        if ji:
            j = ji.get("journal", {})
            journal = EPMCJournal(
                title=j.get("title", ""),
                iso_abbreviation=j.get("isoabbreviation", ""),
                issn=j.get("issn", ""),
                volume=ji.get("volume", ""),
                issue=ji.get("issue", ""),
                pub_year=_safe_int(ji.get("yearOfPublication")),
                medline_abbreviation=j.get("medlineAbbreviation", ""),
            )

        mesh_terms = [
            d.get("descriptorName", "")
            for d in raw.get("meshHeadingList", {}).get("meshHeading", [])
            if d.get("descriptorName")
        ]

        keywords = [
            kw for kw in raw.get("keywordList", {}).get("keyword", []) if kw
        ]

        grants = raw.get("grantsList", {}).get("grant", [])

        pub_types = raw.get("pubTypeList", {}).get("pubType", [])

        return EPMCArticle(
            pmid=raw.get("pmid"),
            pmcid=raw.get("pmcid"),
            doi=raw.get("doi"),
            title=raw.get("title", ""),
            abstract=raw.get("abstractText", ""),
            authors=authors,
            journal=journal,
            pub_year=_safe_int(raw.get("pubYear")),
            pub_date=raw.get("firstPublicationDate"),
            source=raw.get("source", "MED"),
            cited_by_count=raw.get("citedByCount", 0),
            has_full_text=raw.get("hasTextMinedTerms", "N") == "Y" or raw.get("inEPMC", "N") == "Y",
            is_open_access=raw.get("isOpenAccess", "N") == "Y",
            in_epmc=raw.get("inEPMC", "N") == "Y",
            in_pmc=raw.get("inPMC", "N") == "Y",
            publication_types=pub_types,
            mesh_terms=mesh_terms,
            keywords=keywords,
            grants=grants,
            language=raw.get("language", "eng"),
            first_publication_date=raw.get("firstPublicationDate"),
        )

    @staticmethod
    def _parse_full_text_xml(pmcid: str, xml: str) -> EPMCFullText:
        """Parse full-text XML into an EPMCFullText object.

        Extracts title, body sections, figures, and tables from JATS XML.
        """
        from xml.etree import ElementTree as ET

        ft = EPMCFullText(pmcid=pmcid)
        try:
            root = ET.fromstring(xml)
        except ET.ParseError:
            ft.body_text = xml[:5000]
            return ft

        # Title
        title_el = root.find(".//article-title")
        if title_el is not None:
            ft.title = "".join(title_el.itertext()).strip()

        # Extract body sections
        body_parts: list[str] = []
        sections: list[dict[str, str]] = []
        for sec in root.findall(".//body//sec"):
            sec_title_el = sec.find("title")
            sec_title = "".join(sec_title_el.itertext()).strip() if sec_title_el is not None else ""
            sec_text_parts: list[str] = []
            for p in sec.findall(".//p"):
                text = "".join(p.itertext()).strip()
                if text:
                    sec_text_parts.append(text)
            sec_text = " ".join(sec_text_parts)
            if sec_text:
                body_parts.append(sec_text)
                sections.append({"title": sec_title, "text": sec_text})

        ft.body_text = " ".join(body_parts)
        ft.sections = sections

        # Figures
        for fig in root.findall(".//fig"):
            label_el = fig.find("label")
            caption_el = fig.find("caption")
            fig_data: dict[str, str] = {
                "label": "".join(label_el.itertext()).strip() if label_el is not None else "",
                "caption": "".join(caption_el.itertext()).strip() if caption_el is not None else "",
            }
            ft.figures.append(fig_data)

        # Tables
        for table_wrap in root.findall(".//table-wrap"):
            label_el = table_wrap.find("label")
            caption_el = table_wrap.find("caption")
            table_data: dict[str, str] = {
                "label": "".join(label_el.itertext()).strip() if label_el is not None else "",
                "caption": "".join(caption_el.itertext()).strip() if caption_el is not None else "",
            }
            ft.tables.append(table_data)

        # PMID / DOI from article meta
        front = root.find(".//front/article-meta")
        if front is not None:
            for aid in front.findall("article-id"):
                if aid.get("pub-id-type") == "pmid" and aid.text:
                    ft.pmid = aid.text
                elif aid.get("pub-id-type") == "doi" and aid.text:
                    ft.doi = aid.text

        return ft


def _safe_int(val: Any) -> Optional[int]:
    """Safely convert a value to int, returning None on failure."""
    if val is None:
        return None
    try:
        return int(val)
    except (ValueError, TypeError):
        return None
