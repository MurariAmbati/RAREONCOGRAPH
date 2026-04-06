"""
AACR GENIE REST client using the public cBioPortal API.

GENIE data is publicly available as a study on ``cbioportal.org``.
This client wraps the cBioPortal v2 REST endpoints for GENIE-specific
studies, handling pagination, sample filtering, and clinical data
retrieval.

The canonical GENIE study ID on cBioPortal is ``genie_public``.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from rareoncograph.adapters.base import BaseAdapter
from rareoncograph.adapters.cache_manager import CacheManager
from rareoncograph.adapters.genomic.genie.models import (
    GENIEClinicalRecord,
    GENIECNARecord,
    GENIEMutationRecord,
    GENIESample,
    GENIEStudySummary,
)
from rareoncograph.constants import DataSource

logger = logging.getLogger(__name__)

_CBIOPORTAL_API = "https://www.cbioportal.org/api"
_GENIE_STUDY_ID = "genie_public"


class GENIEClient(BaseAdapter):
    """Low-level GENIE client backed by the cBioPortal REST API.

    Parameters
    ----------
    api_url:
        cBioPortal API base URL.
    study_id:
        cBioPortal study identifier for GENIE (default ``genie_public``).
    rate_limit:
        Maximum requests per second.
    timeout:
        HTTP timeout in seconds.
    max_retries:
        Retry attempts for transient errors.
    """

    def __init__(
        self,
        api_url: str = _CBIOPORTAL_API,
        study_id: str = _GENIE_STUDY_ID,
        rate_limit: float = 10.0,
        timeout: float = 30.0,
        max_retries: int = 3,
        cache_dir: str = "cache/adapters",
        cache_enabled: bool = True,
    ) -> None:
        self._api_url = api_url.rstrip("/")
        self._study_id = study_id
        super().__init__(
            rate_limit=rate_limit,
            timeout=timeout,
            max_retries=max_retries,
            cache_dir=cache_dir,
            cache_enabled=cache_enabled,
        )

    # ------------------------------------------------------------------
    # BaseAdapter
    # ------------------------------------------------------------------

    @property
    def source(self) -> DataSource:
        return DataSource.GENIE

    @property
    def base_url(self) -> str:
        return self._api_url

    async def connect(self) -> None:
        await self._ensure_client()
        logger.info("GENIEClient connected to %s (study=%s)", self._api_url, self._study_id)

    async def disconnect(self) -> None:
        await self._close_client()
        logger.info("GENIEClient disconnected")

    async def health_check(self) -> bool:
        try:
            data = await self._request("GET", "/info")
            return bool(data)
        except Exception:
            logger.warning("GENIE health check failed", exc_info=True)
            return False

    # ------------------------------------------------------------------
    # Study info
    # ------------------------------------------------------------------

    async def get_study_info(self) -> GENIEStudySummary:
        """Fetch metadata for the GENIE study."""
        cache_key = CacheManager.make_key("genie", "study_info", study=self._study_id)
        raw = await self._request("GET", f"/studies/{self._study_id}", cache_key=cache_key)
        return GENIEStudySummary(**raw)

    # ------------------------------------------------------------------
    # Samples
    # ------------------------------------------------------------------

    async def get_all_samples(self, page_size: int = 10_000) -> list[GENIESample]:
        """Fetch all sample records for the GENIE study.

        The cBioPortal ``/samples`` endpoint supports ``pageSize`` and
        ``pageNumber`` for pagination.
        """
        all_samples: list[GENIESample] = []
        page = 0
        while True:
            cache_key = CacheManager.make_key(
                "genie", "samples", study=self._study_id, page=page, size=page_size,
            )
            raw = await self._request(
                "GET",
                f"/studies/{self._study_id}/samples",
                params={"pageSize": page_size, "pageNumber": page, "projection": "DETAILED"},
                cache_key=cache_key,
            )
            if not raw:
                break
            batch = [GENIESample(**r) for r in raw]
            all_samples.extend(batch)
            if len(batch) < page_size:
                break
            page += 1

        logger.info("GENIE: fetched %d total samples", len(all_samples))
        return all_samples

    async def get_samples_by_cancer_type(
        self, oncotree_code: str
    ) -> list[GENIESample]:
        """Filter samples by OncoTree cancer type code.

        cBioPortal does not natively filter samples by oncotree code on the
        samples endpoint, so we fetch all samples and filter locally.  Results
        are cached so subsequent calls for the same code are near-instant.
        """
        cache_key = CacheManager.make_key("genie", "samples_by_type", code=oncotree_code)
        cached = await self._cache.get(cache_key)
        if cached is not None:
            return cached

        all_samples = await self.get_all_samples()
        filtered = [s for s in all_samples if s.cancer_type == oncotree_code]
        await self._cache.put(cache_key, filtered)
        logger.info("GENIE: %d samples for oncotree code %s", len(filtered), oncotree_code)
        return filtered

    # ------------------------------------------------------------------
    # Mutations
    # ------------------------------------------------------------------

    async def get_mutations(
        self,
        sample_ids: list[str],
        gene_symbols: Optional[list[str]] = None,
    ) -> list[GENIEMutationRecord]:
        """Fetch mutations for the given sample IDs.

        Posts to the cBioPortal ``/molecular-profiles/.../mutations/fetch``
        endpoint.

        Parameters
        ----------
        sample_ids:
            List of cBioPortal sample identifiers.
        gene_symbols:
            Optional gene symbol filter; if provided, only mutations in these
            genes are returned.
        """
        if not sample_ids:
            return []

        profile_id = f"{self._study_id}_mutations"
        body: dict[str, Any] = {
            "sampleIds": sample_ids,
            "sampleListId": None,
        }
        params: dict[str, Any] = {"projection": "DETAILED"}

        if gene_symbols:
            # Use /genes endpoint to resolve entrez IDs, then filter
            body["entrezGeneIds"] = []  # filled below if needed
            # For simplicity, pass gene list as filter parameter
            params["keyword"] = None

        cache_key = CacheManager.make_key(
            "genie", "mutations", profile=profile_id,
            n_samples=len(sample_ids),
        )
        raw = await self._request(
            "POST",
            f"/molecular-profiles/{profile_id}/mutations/fetch",
            params=params,
            json_body=body,
        )

        mutations = [GENIEMutationRecord(**r) for r in (raw if isinstance(raw, list) else [])]

        if gene_symbols:
            gene_set = {g.upper() for g in gene_symbols}
            mutations = [m for m in mutations if m.gene_symbol.upper() in gene_set]

        logger.info("GENIE mutations: %d records for %d samples", len(mutations), len(sample_ids))
        return mutations

    # ------------------------------------------------------------------
    # CNA (discrete copy-number)
    # ------------------------------------------------------------------

    async def get_discrete_cna(
        self,
        sample_ids: list[str],
    ) -> list[GENIECNARecord]:
        """Fetch discrete copy-number alterations for the given samples."""
        if not sample_ids:
            return []

        profile_id = f"{self._study_id}_cna"
        body: dict[str, Any] = {"sampleIds": sample_ids}

        raw = await self._request(
            "POST",
            f"/molecular-profiles/{profile_id}/discrete-copy-number/fetch",
            params={"projection": "DETAILED", "discreteCopyNumberEventType": "ALL"},
            json_body=body,
        )

        records = [GENIECNARecord(**r) for r in (raw if isinstance(raw, list) else [])]
        logger.info("GENIE CNA: %d records for %d samples", len(records), len(sample_ids))
        return records

    # ------------------------------------------------------------------
    # Clinical data
    # ------------------------------------------------------------------

    async def get_clinical_data(
        self,
        patient_ids: Optional[list[str]] = None,
        sample_ids: Optional[list[str]] = None,
    ) -> list[dict[str, Any]]:
        """Fetch clinical data for patients or samples.

        Retrieves from both patient-level and sample-level clinical data
        endpoints and merges into a flat list.
        """
        results: list[dict[str, Any]] = []

        if patient_ids:
            body = {"identifiers": [{"entityId": pid, "studyId": self._study_id} for pid in patient_ids]}
            raw = await self._request(
                "POST",
                "/clinical-data/fetch",
                params={"clinicalDataType": "PATIENT", "projection": "DETAILED"},
                json_body=body,
            )
            if isinstance(raw, list):
                results.extend(raw)

        if sample_ids:
            body = {"identifiers": [{"entityId": sid, "studyId": self._study_id} for sid in sample_ids]}
            raw = await self._request(
                "POST",
                "/clinical-data/fetch",
                params={"clinicalDataType": "SAMPLE", "projection": "DETAILED"},
                json_body=body,
            )
            if isinstance(raw, list):
                results.extend(raw)

        logger.info("GENIE clinical data: %d records", len(results))
        return results
