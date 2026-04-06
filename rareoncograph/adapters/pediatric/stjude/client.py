"""
St. Jude Cloud PeCan API client.

Provides async access to the PeCan Data Portal at ``pecan.stjude.cloud``,
supporting queries for pediatric cancer genomic data including somatic
mutations, structural variants, gene expression, and clinical annotations.

The client uses the PeCan web API (JSON endpoints) and supports pagination,
rate-limiting, caching, and circuit-breaker resilience via :class:`BaseAdapter`.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Sequence

from rareoncograph.adapters.base import BaseAdapter
from rareoncograph.adapters.pediatric.stjude.models import (
    StJudeClinical,
    StJudeExpression,
    StJudeSample,
    StJudeStudy,
    StJudeVariant,
)
from rareoncograph.constants import DataSource
from rareoncograph.exceptions import (
    APIConnectionError,
    APIResponseError,
    DataTransformError,
)

logger = logging.getLogger(__name__)

_PECAN_BASE_URL = "https://pecan.stjude.cloud/api"


class StJudeClient(BaseAdapter):
    """Low-level async client for the St. Jude PeCan Data Portal API.

    Parameters
    ----------
    api_url:
        PeCan REST API base URL.
    rate_limit:
        Maximum requests per second.
    timeout:
        HTTP timeout in seconds.
    max_retries:
        Retry attempts on transient errors.
    cache_dir:
        Root cache directory.
    cache_enabled:
        Whether to enable two-tier caching.
    """

    def __init__(
        self,
        api_url: str = _PECAN_BASE_URL,
        rate_limit: float = 5.0,
        timeout: float = 60.0,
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

    # ------------------------------------------------------------------
    # BaseAdapter implementation
    # ------------------------------------------------------------------

    @property
    def source(self) -> DataSource:
        return DataSource.STJUDE

    @property
    def base_url(self) -> str:
        return self._api_url

    async def connect(self) -> None:
        """Open the HTTP client and verify reachability."""
        await self._ensure_client()
        logger.info("StJudeClient connected to %s", self._api_url)

    async def disconnect(self) -> None:
        """Close the HTTP client and release resources."""
        await self._close_client()
        logger.info("StJudeClient disconnected")

    async def health_check(self) -> bool:
        """Return *True* if the PeCan API is reachable."""
        try:
            data = await self._request("GET", "/health")
            return bool(data)
        except Exception:
            logger.warning("StJude PeCan health check failed", exc_info=True)
            return False

    # ------------------------------------------------------------------
    # Study metadata
    # ------------------------------------------------------------------

    async def get_studies(self) -> list[StJudeStudy]:
        """List all available St. Jude Cloud studies."""
        raw = await self._request(
            "GET", "/studies", cache_key="stjude:studies"
        )
        if not isinstance(raw, list):
            raw = raw.get("results", []) if isinstance(raw, dict) else []
        return [StJudeStudy.model_validate(r) for r in raw]

    async def get_study(self, study_id: str) -> StJudeStudy:
        """Fetch metadata for a single study."""
        raw = await self._request(
            "GET", f"/studies/{study_id}", cache_key=f"stjude:study:{study_id}"
        )
        return StJudeStudy.model_validate(raw)

    # ------------------------------------------------------------------
    # Sample queries
    # ------------------------------------------------------------------

    async def get_samples(
        self,
        *,
        disease: Optional[str] = None,
        sequencing_type: Optional[str] = None,
        study_name: Optional[str] = None,
        limit: int = 1000,
        offset: int = 0,
    ) -> list[StJudeSample]:
        """Query samples with optional filtering.

        Parameters
        ----------
        disease:
            Filter by diagnosis string (case-insensitive partial match).
        sequencing_type:
            Filter by sequencing type (WGS, WES, RNA-Seq).
        study_name:
            Filter by study name.
        limit:
            Maximum records to return.
        offset:
            Pagination offset.
        """
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if disease:
            params["disease"] = disease
        if sequencing_type:
            params["sequencing_type"] = sequencing_type
        if study_name:
            params["study"] = study_name

        cache_key = f"stjude:samples:{disease}:{sequencing_type}:{study_name}:{offset}"
        raw = await self._request(
            "GET", "/samples", params=params, cache_key=cache_key
        )
        results = raw.get("results", raw) if isinstance(raw, dict) else raw
        return [StJudeSample.model_validate(r) for r in results]

    async def get_all_samples(
        self,
        *,
        disease: Optional[str] = None,
        sequencing_type: Optional[str] = None,
        study_name: Optional[str] = None,
        page_size: int = 1000,
    ) -> list[StJudeSample]:
        """Auto-paginate through all matching samples."""
        all_samples: list[StJudeSample] = []
        offset = 0
        while True:
            page = await self.get_samples(
                disease=disease,
                sequencing_type=sequencing_type,
                study_name=study_name,
                limit=page_size,
                offset=offset,
            )
            all_samples.extend(page)
            if len(page) < page_size:
                break
            offset += page_size
        logger.info("StJude: fetched %d total samples", len(all_samples))
        return all_samples

    # ------------------------------------------------------------------
    # Variant / mutation queries
    # ------------------------------------------------------------------

    async def get_variants(
        self,
        sample_ids: Sequence[str],
        *,
        gene_symbols: Optional[list[str]] = None,
        variant_type: Optional[str] = None,
        limit: int = 5000,
    ) -> list[StJudeVariant]:
        """Fetch somatic variants for a set of sample IDs.

        Parameters
        ----------
        sample_ids:
            Sample identifiers to query.
        gene_symbols:
            Optional gene filter.
        variant_type:
            Optional variant type filter (SNV, INDEL, SV).
        limit:
            Maximum records.
        """
        if not sample_ids:
            return []

        payload: dict[str, Any] = {
            "sample_ids": list(sample_ids),
            "limit": limit,
        }
        if gene_symbols:
            payload["genes"] = gene_symbols
        if variant_type:
            payload["variant_type"] = variant_type

        cache_key = (
            f"stjude:variants:{hash(tuple(sorted(sample_ids[:20])))}:"
            f"{variant_type}:{','.join(gene_symbols or [])}"
        )
        raw = await self._request(
            "POST", "/variants", json_body=payload, cache_key=cache_key
        )
        results = raw.get("results", raw) if isinstance(raw, dict) else raw
        variants = [StJudeVariant.model_validate(r) for r in results]
        logger.info("StJude: fetched %d variants for %d samples", len(variants), len(sample_ids))
        return variants

    async def get_structural_variants(
        self,
        sample_ids: Sequence[str],
        *,
        gene_symbols: Optional[list[str]] = None,
        limit: int = 5000,
    ) -> list[StJudeVariant]:
        """Fetch structural variants (fusions, translocations, etc.)."""
        return await self.get_variants(
            sample_ids,
            gene_symbols=gene_symbols,
            variant_type="SV",
            limit=limit,
        )

    # ------------------------------------------------------------------
    # Expression queries
    # ------------------------------------------------------------------

    async def get_expression(
        self,
        sample_ids: Sequence[str],
        *,
        gene_symbols: Optional[list[str]] = None,
        outliers_only: bool = False,
        limit: int = 10000,
    ) -> list[StJudeExpression]:
        """Fetch gene expression data for samples.

        Parameters
        ----------
        sample_ids:
            Sample identifiers.
        gene_symbols:
            Optional gene filter.
        outliers_only:
            When *True*, only return expression outliers.
        limit:
            Maximum records.
        """
        if not sample_ids:
            return []

        payload: dict[str, Any] = {
            "sample_ids": list(sample_ids),
            "limit": limit,
        }
        if gene_symbols:
            payload["genes"] = gene_symbols
        if outliers_only:
            payload["outliers_only"] = True

        cache_key = (
            f"stjude:expression:{hash(tuple(sorted(sample_ids[:20])))}:"
            f"{'outlier' if outliers_only else 'all'}"
        )
        raw = await self._request(
            "POST", "/expression", json_body=payload, cache_key=cache_key
        )
        results = raw.get("results", raw) if isinstance(raw, dict) else raw
        expressions = [StJudeExpression.model_validate(r) for r in results]
        logger.info(
            "StJude: fetched %d expression records for %d samples",
            len(expressions), len(sample_ids),
        )
        return expressions

    # ------------------------------------------------------------------
    # Clinical annotations
    # ------------------------------------------------------------------

    async def get_clinical(
        self,
        subject_ids: Optional[Sequence[str]] = None,
        *,
        disease: Optional[str] = None,
        limit: int = 2000,
        offset: int = 0,
    ) -> list[StJudeClinical]:
        """Fetch clinical annotations for subjects.

        Parameters
        ----------
        subject_ids:
            Specific subject IDs.  If *None*, query by disease.
        disease:
            Filter by diagnosis string.
        limit:
            Maximum records.
        offset:
            Pagination offset.
        """
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        payload: Optional[dict[str, Any]] = None

        if subject_ids:
            payload = {"subject_ids": list(subject_ids)}
            cache_key = f"stjude:clinical:{hash(tuple(sorted(subject_ids[:20])))}"
        else:
            if disease:
                params["disease"] = disease
            cache_key = f"stjude:clinical:disease:{disease}:{offset}"

        if payload:
            raw = await self._request(
                "POST", "/clinical", json_body=payload, params=params,
                cache_key=cache_key,
            )
        else:
            raw = await self._request(
                "GET", "/clinical", params=params, cache_key=cache_key
            )

        results = raw.get("results", raw) if isinstance(raw, dict) else raw
        return [StJudeClinical.model_validate(r) for r in results]

    async def get_diagnoses(self) -> list[dict[str, Any]]:
        """List distinct diagnoses available in PeCan."""
        raw = await self._request(
            "GET", "/diagnoses", cache_key="stjude:diagnoses"
        )
        results = raw.get("results", raw) if isinstance(raw, dict) else raw
        logger.info("StJude: fetched %d diagnosis categories", len(results))
        return results
