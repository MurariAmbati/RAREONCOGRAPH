"""
Query filter builder for the cBioPortal REST API.

cBioPortal's v2 API uses POST bodies with ``sampleIds``,
``entrezGeneIds``, ``sampleListId``, and various projection/filter
parameters.  This builder composes those payloads safely so that
calling code can express intent declaratively.
"""

from __future__ import annotations

import logging
from copy import deepcopy
from typing import Any, Optional, Sequence

logger = logging.getLogger(__name__)


class CBioQueryBuilder:
    """Fluent builder for cBioPortal REST API request payloads.

    Usage
    -----
    >>> qb = CBioQueryBuilder("acc_tcga")
    >>> qb.with_molecular_profile("acc_tcga_mutations") \\
    ...   .with_sample_ids(["TCGA-OR-A5J1-01", "TCGA-OR-A5J2-01"]) \\
    ...   .with_gene_symbols(["BRAF", "TP53"])
    >>> body, params = qb.build_mutation_fetch()
    """

    def __init__(self, study_id: str) -> None:
        self._study_id = study_id
        self._molecular_profile_id: Optional[str] = None
        self._sample_ids: list[str] = []
        self._sample_list_id: Optional[str] = None
        self._entrez_gene_ids: list[int] = []
        self._gene_symbols: list[str] = []
        self._projection: str = "DETAILED"
        self._page_size: int = 10_000
        self._page_number: int = 0
        self._sort_by: Optional[str] = None
        self._direction: str = "ASC"
        self._discrete_cna_event_type: str = "ALL"

    # ── Setters ───────────────────────────────────────────────────────────

    def with_molecular_profile(self, profile_id: str) -> "CBioQueryBuilder":
        """Set the molecular profile ID for mutation/CNA/expression queries."""
        self._molecular_profile_id = profile_id
        return self

    def with_sample_ids(self, ids: Sequence[str]) -> "CBioQueryBuilder":
        """Set the list of sample IDs to query."""
        self._sample_ids = list(ids)
        return self

    def with_sample_list(self, list_id: str) -> "CBioQueryBuilder":
        """Use a named sample list instead of explicit IDs."""
        self._sample_list_id = list_id
        return self

    def with_entrez_gene_ids(self, ids: Sequence[int]) -> "CBioQueryBuilder":
        """Filter by Entrez gene IDs."""
        self._entrez_gene_ids = list(ids)
        return self

    def with_gene_symbols(self, symbols: Sequence[str]) -> "CBioQueryBuilder":
        """Store gene symbols for later resolution or filtering."""
        self._gene_symbols = list(symbols)
        return self

    def with_projection(self, projection: str) -> "CBioQueryBuilder":
        """Set response projection: SUMMARY, DETAILED, ID, or META."""
        self._projection = projection
        return self

    def with_page(self, page_number: int, page_size: int = 10_000) -> "CBioQueryBuilder":
        """Set pagination."""
        self._page_number = max(0, page_number)
        self._page_size = max(1, min(page_size, 10_000))
        return self

    def sorted_by(self, field: str, direction: str = "ASC") -> "CBioQueryBuilder":
        """Sort results."""
        self._sort_by = field
        self._direction = direction.upper()
        return self

    # ── Build methods ─────────────────────────────────────────────────────

    def _base_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {
            "projection": self._projection,
            "pageSize": self._page_size,
            "pageNumber": self._page_number,
        }
        if self._sort_by:
            params["sortBy"] = self._sort_by
            params["direction"] = self._direction
        return params

    def _base_body(self) -> dict[str, Any]:
        body: dict[str, Any] = {}
        if self._sample_list_id:
            body["sampleListId"] = self._sample_list_id
        elif self._sample_ids:
            body["sampleIds"] = self._sample_ids
        if self._entrez_gene_ids:
            body["entrezGeneIds"] = self._entrez_gene_ids
        return body

    def build_mutation_fetch(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """Build (body, params) for ``/molecular-profiles/{id}/mutations/fetch``.

        Returns
        -------
        body : dict
            JSON body for POST request.
        params : dict
            Query-string parameters.
        """
        profile = self._molecular_profile_id or f"{self._study_id}_mutations"
        body = self._base_body()
        params = self._base_params()
        return body, params

    def build_cna_fetch(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """Build (body, params) for ``/molecular-profiles/{id}/discrete-copy-number/fetch``."""
        body = self._base_body()
        params = self._base_params()
        params["discreteCopyNumberEventType"] = self._discrete_cna_event_type
        return body, params

    def build_clinical_data_fetch(
        self,
        clinical_data_type: str = "SAMPLE",
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Build (body, params) for ``/clinical-data/fetch``.

        Parameters
        ----------
        clinical_data_type:
            ``PATIENT`` or ``SAMPLE``.
        """
        ids = self._sample_ids if clinical_data_type == "SAMPLE" else []
        body: dict[str, Any] = {
            "identifiers": [
                {"entityId": eid, "studyId": self._study_id}
                for eid in ids
            ]
        }
        params = self._base_params()
        params["clinicalDataType"] = clinical_data_type
        return body, params

    def build_sample_list_params(self) -> dict[str, Any]:
        """Build query params for ``/studies/{id}/samples``."""
        return self._base_params()

    # ── Convenience: default profile IDs ──────────────────────────────────

    @property
    def mutation_profile_id(self) -> str:
        return self._molecular_profile_id or f"{self._study_id}_mutations"

    @property
    def cna_profile_id(self) -> str:
        return self._molecular_profile_id or f"{self._study_id}_cna"

    @property
    def study_id(self) -> str:
        return self._study_id

    def copy(self) -> "CBioQueryBuilder":
        return deepcopy(self)
