"""
cBioPortal REST API client.

Low-level async client that communicates with the cBioPortal v2 REST API.
Handles studies, samples, molecular profiles, mutations, copy-number data,
and clinical attributes.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Sequence

from rareoncograph.adapters.base import BaseAdapter
from rareoncograph.adapters.cache_manager import CacheManager
from rareoncograph.adapters.genomic.cbioportal.models import (
    CBioClinicalData,
    CBioDiscreteCNA,
    CBioMolecularProfile,
    CBioMutation,
    CBioPatient,
    CBioSample,
    CBioStudy,
)
from rareoncograph.adapters.genomic.cbioportal.query_builder import CBioQueryBuilder
from rareoncograph.constants import DataSource

logger = logging.getLogger(__name__)

_DEFAULT_CBIO_URL = "https://www.cbioportal.org/api"


class CBioPortalClient(BaseAdapter):
    """Async client for the cBioPortal v2 REST API.

    Parameters
    ----------
    api_url:
        Base URL for the cBioPortal API.
    rate_limit:
        Max requests per second.
    timeout:
        HTTP timeout in seconds.
    max_retries:
        Number of retry attempts.
    """

    def __init__(
        self,
        api_url: str = _DEFAULT_CBIO_URL,
        rate_limit: float = 10.0,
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

    # ------------------------------------------------------------------
    # BaseAdapter interface
    # ------------------------------------------------------------------

    @property
    def source(self) -> DataSource:
        return DataSource.CBIOPORTAL

    @property
    def base_url(self) -> str:
        return self._api_url

    async def connect(self) -> None:
        await self._ensure_client()
        logger.info("CBioPortalClient connected to %s", self._api_url)

    async def disconnect(self) -> None:
        await self._close_client()
        logger.info("CBioPortalClient disconnected")

    async def health_check(self) -> bool:
        try:
            data = await self._request("GET", "/info")
            return bool(data)
        except Exception:
            logger.warning("cBioPortal health check failed", exc_info=True)
            return False

    # ------------------------------------------------------------------
    # Studies
    # ------------------------------------------------------------------

    async def list_studies(self, page_size: int = 500) -> list[CBioStudy]:
        """Fetch all available studies."""
        cache_key = CacheManager.make_key("cbio", "studies", size=page_size)
        raw = await self._request(
            "GET", "/studies",
            params={"projection": "DETAILED", "pageSize": page_size},
            cache_key=cache_key,
        )
        if not isinstance(raw, list):
            return []
        return [CBioStudy(**s) for s in raw]

    async def get_study(self, study_id: str) -> CBioStudy:
        """Fetch a single study by ID."""
        cache_key = CacheManager.make_key("cbio", "study", study_id=study_id)
        raw = await self._request("GET", f"/studies/{study_id}", cache_key=cache_key)
        return CBioStudy(**raw)

    # ------------------------------------------------------------------
    # Molecular profiles
    # ------------------------------------------------------------------

    async def get_molecular_profiles(self, study_id: str) -> list[CBioMolecularProfile]:
        """List molecular profiles for a study."""
        cache_key = CacheManager.make_key("cbio", "profiles", study_id=study_id)
        raw = await self._request(
            "GET",
            f"/studies/{study_id}/molecular-profiles",
            params={"projection": "DETAILED"},
            cache_key=cache_key,
        )
        if not isinstance(raw, list):
            return []
        return [CBioMolecularProfile(**p) for p in raw]

    async def find_mutation_profile(self, study_id: str) -> Optional[str]:
        """Return the mutation molecular-profile ID for a study, or None."""
        profiles = await self.get_molecular_profiles(study_id)
        for p in profiles:
            if p.molecular_alteration_type == "MUTATION_EXTENDED":
                return p.molecular_profile_id
        return None

    async def find_cna_profile(self, study_id: str) -> Optional[str]:
        """Return the discrete-CNA molecular-profile ID for a study, or None."""
        profiles = await self.get_molecular_profiles(study_id)
        for p in profiles:
            if p.molecular_alteration_type == "COPY_NUMBER_ALTERATION" and p.datatype == "DISCRETE":
                return p.molecular_profile_id
        return None

    # ------------------------------------------------------------------
    # Samples & patients
    # ------------------------------------------------------------------

    async def get_samples(
        self,
        study_id: str,
        page_size: int = 10_000,
        page_number: int = 0,
    ) -> list[CBioSample]:
        """Fetch samples for a study."""
        cache_key = CacheManager.make_key(
            "cbio", "samples", study_id=study_id, page=page_number, size=page_size,
        )
        raw = await self._request(
            "GET",
            f"/studies/{study_id}/samples",
            params={"projection": "DETAILED", "pageSize": page_size, "pageNumber": page_number},
            cache_key=cache_key,
        )
        if not isinstance(raw, list):
            return []
        return [CBioSample(**s) for s in raw]

    async def get_all_samples(self, study_id: str) -> list[CBioSample]:
        """Paginate through all samples for a study."""
        all_samples: list[CBioSample] = []
        page = 0
        while True:
            batch = await self.get_samples(study_id, page_number=page)
            all_samples.extend(batch)
            if len(batch) < 10_000:
                break
            page += 1
        return all_samples

    async def get_patients(self, study_id: str) -> list[CBioPatient]:
        """Fetch patients for a study."""
        cache_key = CacheManager.make_key("cbio", "patients", study_id=study_id)
        raw = await self._request(
            "GET",
            f"/studies/{study_id}/patients",
            params={"projection": "DETAILED", "pageSize": 10_000},
            cache_key=cache_key,
        )
        if not isinstance(raw, list):
            return []
        return [CBioPatient(**p) for p in raw]

    # ------------------------------------------------------------------
    # Mutations
    # ------------------------------------------------------------------

    async def fetch_mutations(
        self,
        molecular_profile_id: str,
        sample_ids: Optional[list[str]] = None,
        sample_list_id: Optional[str] = None,
        entrez_gene_ids: Optional[list[int]] = None,
    ) -> list[CBioMutation]:
        """Fetch mutations from a molecular profile.

        Supply either ``sample_ids`` or ``sample_list_id``.
        """
        body: dict[str, Any] = {}
        if sample_list_id:
            body["sampleListId"] = sample_list_id
        elif sample_ids:
            body["sampleIds"] = sample_ids

        if entrez_gene_ids:
            body["entrezGeneIds"] = entrez_gene_ids

        raw = await self._request(
            "POST",
            f"/molecular-profiles/{molecular_profile_id}/mutations/fetch",
            params={"projection": "DETAILED"},
            json_body=body,
        )
        if not isinstance(raw, list):
            return []
        return [CBioMutation(**m) for m in raw]

    # ------------------------------------------------------------------
    # Copy Number
    # ------------------------------------------------------------------

    async def fetch_discrete_cna(
        self,
        molecular_profile_id: str,
        sample_ids: Optional[list[str]] = None,
        sample_list_id: Optional[str] = None,
        entrez_gene_ids: Optional[list[int]] = None,
    ) -> list[CBioDiscreteCNA]:
        """Fetch discrete copy-number alterations from a molecular profile."""
        body: dict[str, Any] = {}
        if sample_list_id:
            body["sampleListId"] = sample_list_id
        elif sample_ids:
            body["sampleIds"] = sample_ids

        if entrez_gene_ids:
            body["entrezGeneIds"] = entrez_gene_ids

        raw = await self._request(
            "POST",
            f"/molecular-profiles/{molecular_profile_id}/discrete-copy-number/fetch",
            params={"projection": "DETAILED", "discreteCopyNumberEventType": "ALL"},
            json_body=body,
        )
        if not isinstance(raw, list):
            return []
        return [CBioDiscreteCNA(**c) for c in raw]

    # ------------------------------------------------------------------
    # Clinical data
    # ------------------------------------------------------------------

    async def fetch_clinical_data(
        self,
        study_id: str,
        entity_ids: list[str],
        clinical_data_type: str = "SAMPLE",
    ) -> list[CBioClinicalData]:
        """Fetch clinical data for patients or samples.

        Parameters
        ----------
        study_id:
            The cBioPortal study identifier.
        entity_ids:
            Patient IDs or sample IDs depending on ``clinical_data_type``.
        clinical_data_type:
            ``PATIENT`` or ``SAMPLE``.
        """
        body = {
            "identifiers": [
                {"entityId": eid, "studyId": study_id} for eid in entity_ids
            ]
        }
        raw = await self._request(
            "POST",
            "/clinical-data/fetch",
            params={"clinicalDataType": clinical_data_type, "projection": "DETAILED"},
            json_body=body,
        )
        if not isinstance(raw, list):
            return []
        return [CBioClinicalData(**c) for c in raw]
