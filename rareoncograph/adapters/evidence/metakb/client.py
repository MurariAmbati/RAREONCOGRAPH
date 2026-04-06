"""
VICC Meta-Knowledgebase API client.

Queries the harmonised evidence across CIViC, OncoKB, MOAlmanac, and
CancerGenomeInterpreter via the MetaKB REST / GraphQL endpoints.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Sequence

from rareoncograph.adapters.base import BaseAdapter
from rareoncograph.adapters.cache_manager import CacheManager
from rareoncograph.adapters.evidence.metakb.models import (
    MetaKBDisease,
    MetaKBEvidenceLevel,
    MetaKBSourceName,
    MetaKBStatement,
    MetaKBStatementDirection,
    MetaKBTherapy,
    MetaKBVariation,
)
from rareoncograph.constants import DataSource
from rareoncograph.exceptions import APIResponseError, DataTransformError

logger = logging.getLogger(__name__)

_METAKB_API_URL = "https://metakb.cancervariants.org/api/v2"


class MetaKBClient(BaseAdapter):
    """Async client for the VICC Meta-Knowledgebase API.

    Parameters
    ----------
    api_url:
        Base URL for the MetaKB API.
    rate_limit:
        Max requests per second.
    timeout:
        HTTP timeout in seconds.
    max_retries:
        Number of retry attempts.
    """

    def __init__(
        self,
        api_url: str = _METAKB_API_URL,
        rate_limit: float = 5.0,
        timeout: float = 30.0,
        max_retries: int = 3,
        cache_dir: str = "cache/adapters",
        cache_enabled: bool = True,
    ) -> None:
        self._api_url = api_url.rstrip("/")
        super().__init__(
            rate_limit=rate_limit,
            timeout=timeout,
            max_retries=max_retries,
            cache_dir=cache_dir,
            cache_enabled=cache_enabled,
        )

    @property
    def source(self) -> DataSource:
        return DataSource.METAKB

    @property
    def base_url(self) -> str:
        return self._api_url

    async def connect(self) -> None:
        await self._ensure_client()
        logger.info("MetaKBClient connected to %s", self._api_url)

    async def disconnect(self) -> None:
        await self._close_client()
        logger.info("MetaKBClient disconnected")

    async def health_check(self) -> bool:
        try:
            data = await self._request("GET", "/search", params={"q": "BRAF", "limit": 1})
            return isinstance(data, dict)
        except Exception:
            logger.warning("MetaKB health check failed", exc_info=True)
            return False

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    async def search_statements(
        self,
        *,
        gene: Optional[str] = None,
        variant: Optional[str] = None,
        disease: Optional[str] = None,
        therapy: Optional[str] = None,
        source: Optional[MetaKBSourceName] = None,
        limit: int = 100,
    ) -> list[MetaKBStatement]:
        """Search MetaKB statements by gene, variant, disease, or therapy.

        Parameters
        ----------
        gene:
            Gene symbol to search for.
        variant:
            Variant name or HGVS expression.
        disease:
            Disease name substring.
        therapy:
            Therapy / drug name.
        source:
            Filter by originating knowledgebase.
        limit:
            Max results to return.
        """
        query_parts: list[str] = []
        if gene:
            query_parts.append(gene)
        if variant:
            query_parts.append(variant)
        if disease:
            query_parts.append(disease)
        if therapy:
            query_parts.append(therapy)

        q = " ".join(query_parts) if query_parts else "*"
        params: dict[str, Any] = {"q": q, "limit": limit}
        if source:
            params["source"] = source.value

        cache_key = CacheManager.make_key("metakb", "search", **params)
        data = await self._request("GET", "/search", params=params, cache_key=cache_key)

        raw_statements = data.get("statements", data.get("matches", data.get("results", [])))
        if not isinstance(raw_statements, list):
            raw_statements = []

        statements: list[MetaKBStatement] = []
        for raw in raw_statements:
            try:
                statements.append(_parse_statement(raw))
            except Exception:
                logger.debug("Skipping unparseable MetaKB statement", exc_info=True)

        logger.info("MetaKB search returned %d statements for q=%r", len(statements), q)
        return statements

    # ------------------------------------------------------------------
    # By-gene convenience
    # ------------------------------------------------------------------

    async def fetch_statements_for_gene(
        self,
        gene_symbol: str,
        limit: int = 200,
    ) -> list[MetaKBStatement]:
        """Fetch all MetaKB statements for a gene."""
        return await self.search_statements(gene=gene_symbol, limit=limit)

    # ------------------------------------------------------------------
    # By-variant convenience
    # ------------------------------------------------------------------

    async def fetch_statements_for_variant(
        self,
        gene_symbol: str,
        variant_name: str,
        limit: int = 100,
    ) -> list[MetaKBStatement]:
        """Fetch statements for a specific gene + variant."""
        return await self.search_statements(
            gene=gene_symbol, variant=variant_name, limit=limit,
        )

    # ------------------------------------------------------------------
    # By-disease convenience
    # ------------------------------------------------------------------

    async def fetch_statements_for_disease(
        self,
        disease_name: str,
        limit: int = 200,
    ) -> list[MetaKBStatement]:
        """Fetch all statements mentioning a disease."""
        return await self.search_statements(disease=disease_name, limit=limit)

    # ------------------------------------------------------------------
    # Source-specific
    # ------------------------------------------------------------------

    async def fetch_statements_by_source(
        self,
        source: MetaKBSourceName,
        gene_symbol: Optional[str] = None,
        limit: int = 200,
    ) -> list[MetaKBStatement]:
        """Fetch statements from a specific knowledgebase."""
        return await self.search_statements(
            gene=gene_symbol, source=source, limit=limit,
        )


# ── Parsers ──────────────────────────────────────────────────────────────────

def _safe(data: dict, key: str, default: Any = "") -> Any:
    val = data.get(key)
    return val if val is not None else default


def _parse_variation(raw: Optional[dict]) -> Optional[MetaKBVariation]:
    if not raw:
        return None
    source_ids: dict[str, str] = {}
    for mapping in raw.get("mappings", []):
        src = mapping.get("source", "")
        sid = mapping.get("id", "")
        if src and sid:
            source_ids[src] = sid

    return MetaKBVariation(
        id=_safe(raw, "id"),
        label=_safe(raw, "label"),
        gene_symbol=_safe(raw, "gene", _safe(raw, "gene_symbol")),
        gene_id=raw.get("gene_id"),
        hgvs=raw.get("hgvs"),
        variant_type=_safe(raw, "variant_type"),
        vrs_id=raw.get("vrs_id"),
        source_ids=source_ids,
    )


def _parse_disease(raw: Optional[dict]) -> Optional[MetaKBDisease]:
    if not raw:
        return None
    return MetaKBDisease(
        id=_safe(raw, "id"),
        label=_safe(raw, "label", _safe(raw, "name")),
        mondo_id=raw.get("mondo_id"),
        doid=raw.get("doid"),
        oncotree_code=raw.get("oncotree_code"),
    )


def _parse_therapy(raw: dict) -> MetaKBTherapy:
    aliases_raw = raw.get("aliases", [])
    aliases = aliases_raw if isinstance(aliases_raw, list) else []
    return MetaKBTherapy(
        id=_safe(raw, "id"),
        label=_safe(raw, "label", _safe(raw, "name")),
        ncit_id=raw.get("ncit_id"),
        rxnorm_id=raw.get("rxnorm_id"),
        aliases=aliases,
        therapy_type=_safe(raw, "therapy_type"),
    )


def _parse_statement(raw: dict) -> MetaKBStatement:
    direction_str = _safe(raw, "direction", "supports")
    try:
        direction = MetaKBStatementDirection(direction_str.lower().replace(" ", "_"))
    except ValueError:
        direction = MetaKBStatementDirection.SUPPORTS

    level_str = _safe(raw, "evidence_level", "D")
    try:
        level = MetaKBEvidenceLevel(level_str.upper()[:1])
    except ValueError:
        level = MetaKBEvidenceLevel.LEVEL_D

    source_str = _safe(raw, "source", _safe(raw, "source_knowledgebase", "civic"))
    try:
        source_kb = MetaKBSourceName(source_str.lower())
    except ValueError:
        source_kb = MetaKBSourceName.CIVIC

    therapies_raw = raw.get("therapies", raw.get("therapy", []))
    if isinstance(therapies_raw, dict):
        therapies_raw = [therapies_raw]
    therapies = [_parse_therapy(t) for t in (therapies_raw or [])]

    supported_by = raw.get("supported_by", raw.get("publications", []))
    if isinstance(supported_by, str):
        supported_by = [s.strip() for s in supported_by.split(",") if s.strip()]

    return MetaKBStatement(
        id=_safe(raw, "id"),
        description=_safe(raw, "description"),
        direction=direction,
        evidence_level=level,
        variation=_parse_variation(raw.get("variation", raw.get("variant"))),
        disease=_parse_disease(raw.get("disease")),
        therapies=therapies,
        source_knowledgebase=source_kb,
        source_id=_safe(raw, "source_id"),
        source_url=_safe(raw, "source_url"),
        evidence_type=_safe(raw, "evidence_type"),
        clinical_significance=_safe(raw, "clinical_significance"),
        method=_safe(raw, "method"),
        supported_by=supported_by,
    )
