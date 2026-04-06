"""
CIViC GraphQL API client.

Communicates with civicdb.org/api/graphql for genes, variants, evidence
items, molecular profiles, and assertions. Supports cursor-based
pagination, batch fetching, and query composition.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Sequence

from rareoncograph.adapters.base import BaseAdapter
from rareoncograph.adapters.cache_manager import CacheManager
from rareoncograph.adapters.evidence.civic.models import (
    CIViCAssertion,
    CIViCDisease,
    CIViCEvidenceItem,
    CIViCGene,
    CIViCMolecularProfile,
    CIViCTherapy,
    CIViCVariant,
)
from rareoncograph.constants import DataSource
from rareoncograph.exceptions import APIResponseError, DataTransformError

logger = logging.getLogger(__name__)

_CIVIC_GRAPHQL_URL = "https://civicdb.org/api/graphql"

# ── GraphQL query fragments ─────────────────────────────────────────────────

_GENE_FIELDS = """
    id name entrezId description
    aliases { name }
"""

_VARIANT_FIELDS = """
    id name fullName
    variantTypes { name }
    hgvsDescriptions
    alleleRegistryId
    singleVariantMolecularProfileId
    coordinates {
        referenceBuild chromosome start stop
        representativeTranscript
    }
"""

_DISEASE_FIELDS = "id name displayName doid diseaseUrl"
_THERAPY_FIELDS = "id name ncitId therapyUrl aliases { name }"
_SOURCE_FIELDS = """
    id sourceType citationId name title
    authorString journal fullJournalTitle
    publicationYear pmid pmcId abstractText
"""

_EVIDENCE_FIELDS = f"""
    id name description status
    evidenceType evidenceLevel evidenceDirection significance
    variantOrigin rating therapyInteractionType
    disease {{ {_DISEASE_FIELDS} }}
    therapies {{ {_THERAPY_FIELDS} }}
    source {{ {_SOURCE_FIELDS} }}
    molecularProfile {{ id name description molecularProfileScore }}
"""

_ASSERTION_FIELDS = f"""
    id name description status
    assertionType assertionDirection significance
    fdaCompanionTest fdaRegulatoryApproval
    nccnGuideline nccnGuidelineVersion ampLevel
    disease {{ {_DISEASE_FIELDS} }}
    therapies {{ {_THERAPY_FIELDS} }}
    molecularProfile {{ id name }}
    acmgCodes {{ code }}
    phenotypes {{ name }}
"""

_MOLECULAR_PROFILE_FIELDS = f"""
    id name description molecularProfileScore
    aliases {{ name }}
    variants {{ {_VARIANT_FIELDS} }}
"""


def _build_paginated_query(entity: str, fields: str, *, filters: str = "") -> str:
    """Build a paginated GraphQL query for a given entity."""
    filter_arg = f", {filters}" if filters else ""
    return f"""
    query($after: String, $first: Int) {{
        {entity}(after: $after, first: $first{filter_arg}) {{
            totalCount
            pageInfo {{ hasNextPage endCursor }}
            nodes {{ {fields} }}
        }}
    }}
    """


# ── Client ───────────────────────────────────────────────────────────────────

class CIViCClient(BaseAdapter):
    """Async GraphQL client for the CIViC database.

    Parameters
    ----------
    api_url:
        CIViC GraphQL endpoint URL.
    rate_limit:
        Requests per second.
    timeout:
        HTTP timeout in seconds.
    max_retries:
        Retry attempts on transient failures.
    """

    def __init__(
        self,
        api_url: str = _CIVIC_GRAPHQL_URL,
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
        return DataSource.CIVIC

    @property
    def base_url(self) -> str:
        return self._api_url

    async def connect(self) -> None:
        await self._ensure_client()
        logger.info("CIViCClient connected to %s", self._api_url)

    async def disconnect(self) -> None:
        await self._close_client()
        logger.info("CIViCClient disconnected")

    async def health_check(self) -> bool:
        try:
            result = await self._graphql("{ genes(first: 1) { totalCount } }")
            return "genes" in result
        except Exception:
            logger.warning("CIViC health check failed", exc_info=True)
            return False

    # ------------------------------------------------------------------
    # GraphQL transport
    # ------------------------------------------------------------------

    async def _graphql(
        self,
        query: str,
        variables: Optional[dict[str, Any]] = None,
        cache_key: Optional[str] = None,
    ) -> dict[str, Any]:
        """Execute a GraphQL query against the CIViC API."""
        if cache_key:
            cached = await self._cache.get(cache_key)
            if cached is not None:
                return cached  # type: ignore[return-value]

        await self._rate_limiter.acquire(self.source.value)

        async def _execute() -> dict[str, Any]:
            client = await self._ensure_client()
            response = await client.post(
                "",
                json={"query": query, "variables": variables or {}},
            )
            body = self._handle_response(response)
            if "errors" in body:
                msgs = "; ".join(e.get("message", "") for e in body["errors"])
                raise APIResponseError(
                    source="civic",
                    status_code=200,
                    body=f"GraphQL errors: {msgs}",
                )
            return body.get("data", {})

        result = await self._retry_policy.execute(_execute)

        if cache_key:
            await self._cache.put(
                cache_key, result, l1_ttl=self._l1_ttl, l2_ttl=self._l2_ttl,
            )
        return result

    # ------------------------------------------------------------------
    # Pagination helper
    # ------------------------------------------------------------------

    async def _paginate(
        self,
        query: str,
        entity_key: str,
        variables: Optional[dict[str, Any]] = None,
        max_items: int = 5000,
        page_size: int = 50,
    ) -> list[dict[str, Any]]:
        """Paginate a CIViC GraphQL connection and collect all nodes."""
        all_nodes: list[dict[str, Any]] = []
        cursor: Optional[str] = None
        variables = dict(variables or {})

        while len(all_nodes) < max_items:
            variables["after"] = cursor
            variables["first"] = min(page_size, max_items - len(all_nodes))
            data = await self._graphql(query, variables)

            connection = data.get(entity_key, {})
            nodes = connection.get("nodes", [])
            if not nodes:
                break

            all_nodes.extend(nodes)
            page_info = connection.get("pageInfo", {})
            if not page_info.get("hasNextPage", False):
                break
            cursor = page_info.get("endCursor")

        return all_nodes

    # ------------------------------------------------------------------
    # Gene queries
    # ------------------------------------------------------------------

    async def fetch_gene(self, entrez_id: int) -> Optional[CIViCGene]:
        """Fetch a single gene by Entrez ID."""
        query = f"""
        query($entrezId: Int!) {{
            gene(entrezId: $entrezId) {{ {_GENE_FIELDS} }}
        }}
        """
        cache_key = CacheManager.make_key("civic", "gene", entrez_id=entrez_id)
        data = await self._graphql(query, {"entrezId": entrez_id}, cache_key=cache_key)
        raw = data.get("gene")
        return _parse_gene(raw) if raw else None

    async def fetch_genes(
        self, page_size: int = 50, max_items: int = 5000,
    ) -> list[CIViCGene]:
        """Fetch all genes with pagination."""
        query = _build_paginated_query("genes", _GENE_FIELDS)
        nodes = await self._paginate(query, "genes", page_size=page_size, max_items=max_items)
        return [_parse_gene(n) for n in nodes]

    # ------------------------------------------------------------------
    # Variant queries
    # ------------------------------------------------------------------

    async def fetch_variants_for_gene(
        self, gene_id: int, *, page_size: int = 50, max_items: int = 2000,
    ) -> list[CIViCVariant]:
        """Fetch variants for a specific CIViC gene ID."""
        query = f"""
        query($after: String, $first: Int, $geneId: Int!) {{
            variants(after: $after, first: $first, geneId: $geneId) {{
                totalCount
                pageInfo {{ hasNextPage endCursor }}
                nodes {{ {_VARIANT_FIELDS} }}
            }}
        }}
        """
        cache_key = CacheManager.make_key("civic", "gene_variants", gene_id=gene_id)
        nodes = await self._paginate(
            query, "variants", {"geneId": gene_id},
            page_size=page_size, max_items=max_items,
        )
        return [_parse_variant(n) for n in nodes]

    # ------------------------------------------------------------------
    # Evidence queries
    # ------------------------------------------------------------------

    async def fetch_evidence_items(
        self,
        *,
        molecular_profile_id: Optional[int] = None,
        disease_name: Optional[str] = None,
        status: str = "accepted",
        page_size: int = 50,
        max_items: int = 5000,
    ) -> list[CIViCEvidenceItem]:
        """Fetch evidence items with optional filters."""
        filter_parts: list[str] = []
        variables: dict[str, Any] = {}

        if molecular_profile_id is not None:
            filter_parts.append("molecularProfileId: $mpId")
            variables["mpId"] = molecular_profile_id
        if disease_name:
            filter_parts.append("diseaseName: $diseaseName")
            variables["diseaseName"] = disease_name
        if status:
            filter_parts.append("status: $status")
            variables["status"] = status

        filters = ", ".join(filter_parts)
        extra_var_defs = []
        if molecular_profile_id is not None:
            extra_var_defs.append("$mpId: Int")
        if disease_name:
            extra_var_defs.append("$diseaseName: String")
        if status:
            extra_var_defs.append("$status: EvidenceStatusInput")

        var_def_str = ", ".join(["$after: String", "$first: Int"] + extra_var_defs)
        filter_str = f", {filters}" if filters else ""

        query = f"""
        query({var_def_str}) {{
            evidenceItems(after: $after, first: $first{filter_str}) {{
                totalCount
                pageInfo {{ hasNextPage endCursor }}
                nodes {{ {_EVIDENCE_FIELDS} }}
            }}
        }}
        """
        nodes = await self._paginate(
            query, "evidenceItems", variables,
            page_size=page_size, max_items=max_items,
        )
        return [_parse_evidence_item(n) for n in nodes]

    # ------------------------------------------------------------------
    # Assertion queries
    # ------------------------------------------------------------------

    async def fetch_assertions(
        self,
        *,
        page_size: int = 50,
        max_items: int = 2000,
    ) -> list[CIViCAssertion]:
        """Fetch all assertions with pagination."""
        query = _build_paginated_query("assertions", _ASSERTION_FIELDS)
        nodes = await self._paginate(query, "assertions", page_size=page_size, max_items=max_items)
        return [_parse_assertion(n) for n in nodes]

    # ------------------------------------------------------------------
    # Molecular profile queries
    # ------------------------------------------------------------------

    async def fetch_molecular_profile(self, mp_id: int) -> Optional[CIViCMolecularProfile]:
        """Fetch a single molecular profile by ID."""
        query = f"""
        query($id: Int!) {{
            molecularProfile(id: $id) {{ {_MOLECULAR_PROFILE_FIELDS} }}
        }}
        """
        cache_key = CacheManager.make_key("civic", "molecular_profile", id=mp_id)
        data = await self._graphql(query, {"id": mp_id}, cache_key=cache_key)
        raw = data.get("molecularProfile")
        return _parse_molecular_profile(raw) if raw else None

    # ------------------------------------------------------------------
    # Batch helpers
    # ------------------------------------------------------------------

    async def batch_fetch_genes_by_symbols(
        self, symbols: Sequence[str],
    ) -> dict[str, CIViCGene]:
        """Fetch multiple genes by symbol, returning a symbol→gene map."""
        result: dict[str, CIViCGene] = {}
        all_genes = await self.fetch_genes(max_items=10_000)
        symbol_set = {s.upper() for s in symbols}
        for g in all_genes:
            if g.name.upper() in symbol_set:
                result[g.name.upper()] = g
        return result


# ── Parsers ──────────────────────────────────────────────────────────────────

def _safe_get(data: dict, key: str, default: Any = None) -> Any:
    return data.get(key) if data.get(key) is not None else default


def _extract_alias_names(raw: dict, key: str = "aliases") -> list[str]:
    aliases_raw = raw.get(key, []) or []
    return [a["name"] if isinstance(a, dict) else str(a) for a in aliases_raw]


def _parse_gene(raw: dict) -> CIViCGene:
    return CIViCGene(
        id=raw["id"],
        name=raw.get("name", ""),
        entrez_id=raw.get("entrezId", 0),
        description=raw.get("description", "") or "",
        aliases=_extract_alias_names(raw),
    )


def _parse_variant(raw: dict) -> CIViCVariant:
    coords = raw.get("coordinates")
    return CIViCVariant(
        id=raw["id"],
        name=raw.get("name", ""),
        full_name=raw.get("fullName", "") or "",
        variant_types=[vt["name"] for vt in (raw.get("variantTypes") or [])],
        hgvs_expressions=raw.get("hgvsDescriptions") or [],
        allele_registry_id=raw.get("alleleRegistryId"),
        coordinates=coords,
        single_variant_molecular_profile_id=raw.get("singleVariantMolecularProfileId"),
    )


def _parse_disease(raw: Optional[dict]) -> Optional[CIViCDisease]:
    if not raw:
        return None
    return CIViCDisease(
        id=raw["id"],
        name=raw.get("name", ""),
        display_name=raw.get("displayName", "") or "",
        doid=raw.get("doid"),
        disease_url=raw.get("diseaseUrl", "") or "",
    )


def _parse_therapy(raw: dict) -> CIViCTherapy:
    return CIViCTherapy(
        id=raw["id"],
        name=raw.get("name", ""),
        ncit_id=raw.get("ncitId"),
        therapy_url=raw.get("therapyUrl", "") or "",
        aliases=_extract_alias_names(raw),
    )


def _parse_source(raw: Optional[dict]) -> Optional[CIViCSource]:
    if not raw:
        return None
    return CIViCSource(
        id=raw["id"],
        source_type=raw.get("sourceType", "") or "",
        citation_id=raw.get("citationId"),
        name=raw.get("name", "") or "",
        title=raw.get("title", "") or "",
        abstract=raw.get("abstractText", "") or "",
        author_string=raw.get("authorString", "") or "",
        journal=raw.get("journal", "") or "",
        full_journal_title=raw.get("fullJournalTitle", "") or "",
        publication_year=raw.get("publicationYear"),
        pubmed_id=raw.get("pmid"),
        pmc_id=raw.get("pmcId"),
    )


def _parse_evidence_item(raw: dict) -> CIViCEvidenceItem:
    return CIViCEvidenceItem(
        id=raw["id"],
        name=raw.get("name", "") or "",
        description=raw.get("description", "") or "",
        status=raw.get("status", "submitted"),
        evidence_type=raw.get("evidenceType", "Predictive"),
        evidence_level=raw.get("evidenceLevel", "E"),
        evidence_direction=raw.get("evidenceDirection", "Supports"),
        significance=raw.get("significance", "N/A"),
        disease=_parse_disease(raw.get("disease")),
        therapies=[_parse_therapy(t) for t in (raw.get("therapies") or [])],
        source=_parse_source(raw.get("source")),
        variant_origin=raw.get("variantOrigin", "") or "",
        rating=raw.get("rating"),
        therapy_interaction_type=raw.get("therapyInteractionType"),
    )


def _parse_molecular_profile(raw: dict) -> CIViCMolecularProfile:
    return CIViCMolecularProfile(
        id=raw["id"],
        name=raw.get("name", ""),
        description=raw.get("description", "") or "",
        molecular_profile_score=raw.get("molecularProfileScore"),
        variants=[_parse_variant(v) for v in (raw.get("variants") or [])],
        aliases=_extract_alias_names(raw),
    )


def _parse_assertion(raw: dict) -> CIViCAssertion:
    return CIViCAssertion(
        id=raw["id"],
        name=raw.get("name", "") or "",
        description=raw.get("description", "") or "",
        status=raw.get("status", "") or "",
        assertion_type=raw.get("assertionType", "") or "",
        assertion_direction=raw.get("assertionDirection", "") or "",
        significance=raw.get("significance", "") or "",
        fda_companion_test=raw.get("fdaCompanionTest", False),
        fda_regulatory_approval=raw.get("fdaRegulatoryApproval", False),
        nccn_guideline=raw.get("nccnGuideline"),
        nccn_guideline_version=raw.get("nccnGuidelineVersion"),
        amp_level=raw.get("ampLevel"),
        disease=_parse_disease(raw.get("disease")),
        therapies=[_parse_therapy(t) for t in (raw.get("therapies") or [])],
        acmg_codes=[c["code"] for c in (raw.get("acmgCodes") or [])],
        phenotypes=[p["name"] for p in (raw.get("phenotypes") or [])],
    )
