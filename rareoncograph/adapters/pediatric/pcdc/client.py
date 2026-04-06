"""
Pediatric Cancer Data Commons (PCDC) API client.

Provides async access to the PCDC API, querying aggregated paediatric
cancer data across multiple consortia (INSTRuCT, INTERACT, MaGIC,
INRG, Global REACH, etc.).

The PCDC provides a GraphQL/REST interface for harmonised clinical,
treatment, and outcome data.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Sequence

from rareoncograph.adapters.base import BaseAdapter
from rareoncograph.adapters.pediatric.pcdc.models import (
    PCDCDiagnosis,
    PCDCOutcome,
    PCDCSubject,
    PCDCTreatment,
)
from rareoncograph.constants import DataSource
from rareoncograph.exceptions import (
    APIConnectionError,
    APIResponseError,
    DataTransformError,
)

logger = logging.getLogger(__name__)

_PCDC_BASE_URL = "https://portal.pedscommons.org/api/v1"

# Known PCDC consortia
PCDC_CONSORTIA = {
    "INSTRuCT": "International Soft Tissue Sarcoma Consortium",
    "INTERACT": "International Neuroblastoma Risk Group",
    "MaGIC": "Malignant Germ Cell International Consortium",
    "INRG": "International Neuroblastoma Risk Group",
    "SIOPE_DIPG": "SIOPE DIPG Registry",
    "GLOBAL_REACH": "Global REACH",
    "NODAL": "NODAL Consortium",
    "LEUKEMIA": "PCDC Leukemia",
}


class PCDCClient(BaseAdapter):
    """Low-level async client for the PCDC REST API.

    Parameters
    ----------
    api_url:
        PCDC API base URL.
    api_token:
        Optional bearer token for authenticated access.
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
        api_url: str = _PCDC_BASE_URL,
        api_token: Optional[str] = None,
        rate_limit: float = 5.0,
        timeout: float = 60.0,
        max_retries: int = 3,
        cache_dir: str = "cache/adapters",
        cache_enabled: bool = True,
    ) -> None:
        self._api_url = api_url.rstrip("/")
        self._api_token = api_token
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
        return DataSource.PCDC

    @property
    def base_url(self) -> str:
        return self._api_url

    async def connect(self) -> None:
        """Open the HTTP client."""
        client = await self._ensure_client()
        if self._api_token:
            client.headers["Authorization"] = f"Bearer {self._api_token}"
        logger.info("PCDCClient connected to %s", self._api_url)

    async def disconnect(self) -> None:
        """Close the HTTP client."""
        await self._close_client()
        logger.info("PCDCClient disconnected")

    async def health_check(self) -> bool:
        """Return *True* if the PCDC API is reachable."""
        try:
            data = await self._request("GET", "/status")
            return bool(data)
        except Exception:
            logger.warning("PCDC health check failed", exc_info=True)
            return False

    # ------------------------------------------------------------------
    # Subject queries
    # ------------------------------------------------------------------

    async def get_subjects(
        self,
        *,
        consortium: Optional[str] = None,
        diagnosis_category: Optional[str] = None,
        limit: int = 1000,
        offset: int = 0,
    ) -> list[PCDCSubject]:
        """Query subjects with optional filtering.

        Parameters
        ----------
        consortium:
            Filter by consortium name.
        diagnosis_category:
            Filter by broad diagnosis category.
        limit:
            Maximum records.
        offset:
            Pagination offset.
        """
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if consortium:
            params["consortium"] = consortium
        if diagnosis_category:
            params["diagnosis_category"] = diagnosis_category

        cache_key = f"pcdc:subjects:{consortium}:{diagnosis_category}:{offset}"
        raw = await self._request(
            "GET", "/subjects", params=params, cache_key=cache_key
        )
        results = raw.get("results", raw) if isinstance(raw, dict) else raw
        return [PCDCSubject.model_validate(r) for r in results]

    async def get_all_subjects(
        self,
        *,
        consortium: Optional[str] = None,
        diagnosis_category: Optional[str] = None,
        page_size: int = 1000,
    ) -> list[PCDCSubject]:
        """Auto-paginate through all matching subjects."""
        all_subjects: list[PCDCSubject] = []
        offset = 0
        while True:
            page = await self.get_subjects(
                consortium=consortium,
                diagnosis_category=diagnosis_category,
                limit=page_size,
                offset=offset,
            )
            all_subjects.extend(page)
            if len(page) < page_size:
                break
            offset += page_size
        logger.info("PCDC: fetched %d total subjects", len(all_subjects))
        return all_subjects

    # ------------------------------------------------------------------
    # Diagnosis queries
    # ------------------------------------------------------------------

    async def get_diagnoses(
        self,
        subject_ids: Optional[Sequence[str]] = None,
        *,
        consortium: Optional[str] = None,
        diagnosis_category: Optional[str] = None,
        limit: int = 2000,
        offset: int = 0,
    ) -> list[PCDCDiagnosis]:
        """Fetch diagnosis records.

        Parameters
        ----------
        subject_ids:
            Specific subject IDs.
        consortium:
            Filter by consortium.
        diagnosis_category:
            Filter by category (Leukemia, Sarcoma, etc.).
        """
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        payload: Optional[dict[str, Any]] = None

        if consortium:
            params["consortium"] = consortium
        if diagnosis_category:
            params["diagnosis_category"] = diagnosis_category

        if subject_ids:
            payload = {"subject_ids": list(subject_ids)}
            cache_key = f"pcdc:diagnoses:{hash(tuple(sorted(subject_ids[:20])))}"
        else:
            cache_key = f"pcdc:diagnoses:{consortium}:{diagnosis_category}:{offset}"

        if payload:
            raw = await self._request(
                "POST", "/diagnoses", json_body=payload, params=params,
                cache_key=cache_key,
            )
        else:
            raw = await self._request(
                "GET", "/diagnoses", params=params, cache_key=cache_key
            )

        results = raw.get("results", raw) if isinstance(raw, dict) else raw
        return [PCDCDiagnosis.model_validate(r) for r in results]

    # ------------------------------------------------------------------
    # Treatment queries
    # ------------------------------------------------------------------

    async def get_treatments(
        self,
        subject_ids: Optional[Sequence[str]] = None,
        *,
        consortium: Optional[str] = None,
        treatment_type: Optional[str] = None,
        limit: int = 5000,
        offset: int = 0,
    ) -> list[PCDCTreatment]:
        """Fetch treatment records."""
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        payload: Optional[dict[str, Any]] = None

        if consortium:
            params["consortium"] = consortium
        if treatment_type:
            params["treatment_type"] = treatment_type

        if subject_ids:
            payload = {"subject_ids": list(subject_ids)}
            cache_key = f"pcdc:treatments:{hash(tuple(sorted(subject_ids[:20])))}"
        else:
            cache_key = f"pcdc:treatments:{consortium}:{treatment_type}:{offset}"

        if payload:
            raw = await self._request(
                "POST", "/treatments", json_body=payload, params=params,
                cache_key=cache_key,
            )
        else:
            raw = await self._request(
                "GET", "/treatments", params=params, cache_key=cache_key
            )

        results = raw.get("results", raw) if isinstance(raw, dict) else raw
        return [PCDCTreatment.model_validate(r) for r in results]

    # ------------------------------------------------------------------
    # Outcome queries
    # ------------------------------------------------------------------

    async def get_outcomes(
        self,
        subject_ids: Optional[Sequence[str]] = None,
        *,
        consortium: Optional[str] = None,
        event_type: Optional[str] = None,
        limit: int = 5000,
        offset: int = 0,
    ) -> list[PCDCOutcome]:
        """Fetch outcome / event records."""
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        payload: Optional[dict[str, Any]] = None

        if consortium:
            params["consortium"] = consortium
        if event_type:
            params["event_type"] = event_type

        if subject_ids:
            payload = {"subject_ids": list(subject_ids)}
            cache_key = f"pcdc:outcomes:{hash(tuple(sorted(subject_ids[:20])))}"
        else:
            cache_key = f"pcdc:outcomes:{consortium}:{event_type}:{offset}"

        if payload:
            raw = await self._request(
                "POST", "/outcomes", json_body=payload, params=params,
                cache_key=cache_key,
            )
        else:
            raw = await self._request(
                "GET", "/outcomes", params=params, cache_key=cache_key
            )

        results = raw.get("results", raw) if isinstance(raw, dict) else raw
        return [PCDCOutcome.model_validate(r) for r in results]

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    async def list_consortia(self) -> list[dict[str, Any]]:
        """List available PCDC consortia."""
        raw = await self._request(
            "GET", "/consortia", cache_key="pcdc:consortia"
        )
        results = raw.get("results", raw) if isinstance(raw, dict) else raw
        logger.info("PCDC: fetched %d consortia", len(results))
        return results

    async def list_diagnosis_categories(self) -> list[str]:
        """List distinct diagnosis categories."""
        raw = await self._request(
            "GET", "/diagnoses/categories", cache_key="pcdc:diag_categories"
        )
        results = raw.get("results", raw) if isinstance(raw, dict) else raw
        if results and isinstance(results[0], dict):
            return [r.get("category", "") for r in results]
        return results

    async def get_aggregated_counts(
        self,
        *,
        consortium: Optional[str] = None,
        group_by: str = "diagnosis_category",
    ) -> dict[str, int]:
        """Get aggregated subject counts grouped by a field."""
        params: dict[str, Any] = {"group_by": group_by}
        if consortium:
            params["consortium"] = consortium

        raw = await self._request(
            "GET", "/subjects/counts", params=params,
            cache_key=f"pcdc:counts:{consortium}:{group_by}",
        )
        if isinstance(raw, dict) and "counts" in raw:
            return raw["counts"]
        if isinstance(raw, list):
            return {r.get("key", ""): r.get("count", 0) for r in raw if isinstance(r, dict)}
        return raw if isinstance(raw, dict) else {}
