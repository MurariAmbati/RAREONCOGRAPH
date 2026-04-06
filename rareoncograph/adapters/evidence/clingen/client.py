"""
ClinGen API client.

Communicates with the ClinGen Allele Registry, Gene-Disease Validity
Search API, and the ClinGen Knowledge Base REST endpoints.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Sequence

from rareoncograph.adapters.base import BaseAdapter
from rareoncograph.adapters.cache_manager import CacheManager
from rareoncograph.adapters.evidence.clingen.models import (
    ClinGenAllele,
    ClinGenDosage,
    ClinGenGeneValidity,
    ClinGenSomaticActionability,
    DosageSensitivityScore,
    GeneValidityClassification,
    SomaticActionabilityTier,
)
from rareoncograph.constants import DataSource
from rareoncograph.exceptions import APIResponseError, DataTransformError

logger = logging.getLogger(__name__)

_SEARCH_API = "https://search.clinicalgenome.org/kb/downloads"
_ALLELE_REGISTRY = "https://reg.clinicalgenome.org/allele"
_GENE_VALIDITY_URL = "https://search.clinicalgenome.org/kb/gene-validity"
_DOSAGE_URL = "https://search.clinicalgenome.org/kb/gene-dosage"
_ACTIONABILITY_URL = "https://search.clinicalgenome.org/kb/actionability"

# ClinGen provides bulk downloads as well; this client targets the REST/JSON
# endpoints available at search.clinicalgenome.org.


class ClinGenClient(BaseAdapter):
    """Async client for ClinGen REST APIs.

    Parameters
    ----------
    api_url:
        Root URL for the ClinGen Search API (used as base_url for BaseAdapter).
    rate_limit:
        Requests per second.
    timeout:
        HTTP timeout in seconds.
    max_retries:
        Number of retry attempts.
    """

    def __init__(
        self,
        api_url: str = "https://search.clinicalgenome.org",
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
        return DataSource.CLINGEN

    @property
    def base_url(self) -> str:
        return self._api_url

    async def connect(self) -> None:
        await self._ensure_client()
        logger.info("ClinGenClient connected to %s", self._api_url)

    async def disconnect(self) -> None:
        await self._close_client()
        logger.info("ClinGenClient disconnected")

    async def health_check(self) -> bool:
        try:
            client = await self._ensure_client()
            response = await client.get("/kb/gene-validity.json", params={"limit": 1})
            return response.status_code == 200
        except Exception:
            logger.warning("ClinGen health check failed", exc_info=True)
            return False

    # ------------------------------------------------------------------
    # Gene-Disease Validity
    # ------------------------------------------------------------------

    async def fetch_gene_validity(
        self,
        gene_symbol: Optional[str] = None,
        disease: Optional[str] = None,
        limit: int = 100,
    ) -> list[ClinGenGeneValidity]:
        """Fetch gene-disease validity curations.

        Parameters
        ----------
        gene_symbol:
            Filter by gene symbol (case-insensitive match in results).
        disease:
            Filter by disease name substring.
        limit:
            Max records to request from API.
        """
        cache_key = CacheManager.make_key(
            "clingen", "gene_validity", gene=gene_symbol or "", disease=disease or "", limit=limit,
        )
        data = await self._request(
            "GET",
            "/kb/gene-validity.json",
            params={"limit": limit},
            cache_key=cache_key,
        )

        rows: list[dict] = data if isinstance(data, list) else data.get("data", data.get("results", []))
        results: list[ClinGenGeneValidity] = []

        for row in rows:
            try:
                parsed = _parse_gene_validity(row)
            except Exception:
                logger.debug("Skipping unparseable gene-validity row", exc_info=True)
                continue

            if gene_symbol and parsed.gene_symbol.upper() != gene_symbol.upper():
                continue
            if disease and disease.lower() not in parsed.disease_name.lower():
                continue
            results.append(parsed)

        logger.info("Fetched %d gene-validity records from ClinGen", len(results))
        return results

    # ------------------------------------------------------------------
    # Dosage Sensitivity
    # ------------------------------------------------------------------

    async def fetch_dosage_sensitivity(
        self,
        gene_symbol: Optional[str] = None,
        limit: int = 100,
    ) -> list[ClinGenDosage]:
        """Fetch dosage sensitivity data for genes."""
        cache_key = CacheManager.make_key(
            "clingen", "dosage", gene=gene_symbol or "", limit=limit,
        )
        data = await self._request(
            "GET",
            "/kb/gene-dosage.json",
            params={"limit": limit},
            cache_key=cache_key,
        )

        rows: list[dict] = data if isinstance(data, list) else data.get("data", data.get("results", []))
        results: list[ClinGenDosage] = []

        for row in rows:
            try:
                parsed = _parse_dosage(row)
            except Exception:
                logger.debug("Skipping unparseable dosage row", exc_info=True)
                continue
            if gene_symbol and parsed.gene_symbol.upper() != gene_symbol.upper():
                continue
            results.append(parsed)

        logger.info("Fetched %d dosage records from ClinGen", len(results))
        return results

    # ------------------------------------------------------------------
    # Somatic Actionability
    # ------------------------------------------------------------------

    async def fetch_somatic_actionability(
        self,
        gene_symbol: Optional[str] = None,
        disease: Optional[str] = None,
        limit: int = 100,
    ) -> list[ClinGenSomaticActionability]:
        """Fetch somatic clinical actionability ratings."""
        cache_key = CacheManager.make_key(
            "clingen", "somatic", gene=gene_symbol or "", disease=disease or "", limit=limit,
        )
        data = await self._request(
            "GET",
            "/kb/actionability.json",
            params={"limit": limit},
            cache_key=cache_key,
        )

        rows: list[dict] = data if isinstance(data, list) else data.get("data", data.get("results", []))
        results: list[ClinGenSomaticActionability] = []

        for row in rows:
            try:
                parsed = _parse_somatic(row)
            except Exception:
                logger.debug("Skipping unparseable somatic row", exc_info=True)
                continue
            if gene_symbol and parsed.gene_symbol.upper() != gene_symbol.upper():
                continue
            if disease and disease.lower() not in parsed.disease_name.lower():
                continue
            results.append(parsed)

        logger.info("Fetched %d somatic actionability records from ClinGen", len(results))
        return results

    # ------------------------------------------------------------------
    # Allele Registry
    # ------------------------------------------------------------------

    async def lookup_allele(
        self,
        hgvs: str,
    ) -> Optional[ClinGenAllele]:
        """Look up a canonical allele by HGVS expression.

        Queries the ClinGen Allele Registry at reg.clinicalgenome.org.
        """
        cache_key = CacheManager.make_key("clingen", "allele", hgvs=hgvs)

        # The allele registry has its own base URL; use a direct request.
        await self._rate_limiter.acquire(self.source.value)

        async def _do_lookup() -> Optional[ClinGenAllele]:
            client = await self._ensure_client()
            response = await client.get(
                _ALLELE_REGISTRY,
                params={"hgvs": hgvs},
                headers={"Accept": "application/json"},
            )
            if response.status_code == 404:
                return None
            body = self._handle_response(response)
            return _parse_allele(body)

        try:
            result = await self._retry_policy.execute(_do_lookup)
            return result
        except Exception:
            logger.warning("Allele lookup failed for %s", hgvs, exc_info=True)
            return None

    async def lookup_allele_by_id(
        self,
        ca_id: str,
    ) -> Optional[ClinGenAllele]:
        """Look up a canonical allele by its CA ID."""
        cache_key = CacheManager.make_key("clingen", "allele_id", ca_id=ca_id)

        await self._rate_limiter.acquire(self.source.value)

        async def _do_lookup() -> Optional[ClinGenAllele]:
            client = await self._ensure_client()
            response = await client.get(
                f"{_ALLELE_REGISTRY}/{ca_id}",
                headers={"Accept": "application/json"},
            )
            if response.status_code == 404:
                return None
            body = self._handle_response(response)
            return _parse_allele(body)

        try:
            return await self._retry_policy.execute(_do_lookup)
        except Exception:
            logger.warning("Allele lookup failed for %s", ca_id, exc_info=True)
            return None


# ── Parsers ──────────────────────────────────────────────────────────────────

def _safe_str(val: Any) -> str:
    return str(val) if val is not None else ""


def _parse_gene_validity(row: dict) -> ClinGenGeneValidity:
    classification_str = _safe_str(row.get("classification") or row.get("Classification", ""))
    try:
        classification = GeneValidityClassification(classification_str)
    except ValueError:
        classification = GeneValidityClassification.LIMITED

    return ClinGenGeneValidity(
        gene_symbol=row.get("gene", row.get("Gene Symbol", "")),
        gene_id=_safe_str(row.get("gene_id") or row.get("Gene ID")),
        disease_name=row.get("disease", row.get("Disease", "")),
        disease_id=_safe_str(row.get("disease_id") or row.get("Disease ID")),
        classification=classification,
        mode_of_inheritance=row.get("moi", row.get("Mode of Inheritance", "")),
        sop_version=_safe_str(row.get("sop") or row.get("SOP")),
        gcep=row.get("gcep", row.get("GCEP", "")),
        report_url=row.get("report_url", row.get("Report URL", "")),
        online_report=row.get("online_report", ""),
    )


def _parse_dosage(row: dict) -> ClinGenDosage:
    return ClinGenDosage(
        gene_symbol=row.get("gene", row.get("Gene Symbol", "")),
        gene_id=_safe_str(row.get("gene_id") or row.get("HGNC ID")),
        haploinsufficiency_score=_safe_str(row.get("haploinsufficiency", row.get("HI Score"))),
        haploinsufficiency_description=row.get("hi_description", ""),
        triplosensitivity_score=_safe_str(row.get("triplosensitivity", row.get("TS Score"))),
        triplosensitivity_description=row.get("ts_description", ""),
        genomic_location=row.get("location", row.get("Genomic Location", "")),
        report_url=row.get("report_url", ""),
    )


def _parse_somatic(row: dict) -> ClinGenSomaticActionability:
    tier_str = _safe_str(row.get("tier") or row.get("Tier", "N/A"))
    try:
        tier = SomaticActionabilityTier(tier_str)
    except ValueError:
        tier = SomaticActionabilityTier.NA

    therapies_raw = row.get("therapies", row.get("Therapies", ""))
    if isinstance(therapies_raw, str):
        therapies = [t.strip() for t in therapies_raw.split(",") if t.strip()]
    elif isinstance(therapies_raw, list):
        therapies = therapies_raw
    else:
        therapies = []

    return ClinGenSomaticActionability(
        gene_symbol=row.get("gene", row.get("Gene", "")),
        variant_name=row.get("variant", ""),
        disease_name=row.get("disease", row.get("Disease", "")),
        disease_id=_safe_str(row.get("disease_id")),
        tier=tier,
        evidence_summary=row.get("summary", row.get("Evidence Summary", "")),
        therapies=therapies,
        evidence_url=row.get("evidence_url", ""),
    )


def _parse_allele(data: dict) -> ClinGenAllele:
    genomic_alleles = data.get("genomicAlleles", [])
    chrom, pos, ref, alt = None, None, None, None
    if genomic_alleles:
        ga = genomic_alleles[0]
        coords = ga.get("coordinates", [{}])
        if coords:
            c = coords[0] if isinstance(coords, list) else coords
            chrom = _safe_str(c.get("chromosome")) or None
            pos = c.get("start")
            ref = c.get("referenceAllele")
            alt = c.get("allele")

    hgvs_list: list[str] = []
    for ga in genomic_alleles:
        for h in ga.get("hgvs", []):
            hgvs_list.append(h)

    external_records = data.get("externalRecords", {})
    dbsnp_ids = [r.get("id", "") for r in external_records.get("dbSNP", [])]
    clinvar_ids = [str(r.get("variationId", "")) for r in external_records.get("ClinVarVariations", [])]

    return ClinGenAllele(
        canonical_allele_id=data.get("@id", data.get("id", "")),
        hgvs_expressions=hgvs_list,
        gene_symbol=data.get("gene", {}).get("symbol") if isinstance(data.get("gene"), dict) else None,
        dbsnp_ids=dbsnp_ids,
        clinvar_ids=clinvar_ids,
        chromosome=chrom,
        position=pos,
        reference_allele=ref,
        alternate_allele=alt,
        allele_type=data.get("type", ""),
    )
