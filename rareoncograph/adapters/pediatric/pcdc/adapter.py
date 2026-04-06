"""
High-level PCDC adapter for RareOncoGraph.

Provides harmonised access to paediatric cancer data from the
Pediatric Cancer Data Commons across multiple consortia (INSTRuCT,
INTERACT, MaGIC, INRG, etc.).  All data are harmonised via
:class:`PCDCHarmonizer` and translated to RareOncoGraph types for
knowledge-graph ingestion.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Sequence

from rareoncograph.adapters.pediatric.pcdc.client import PCDCClient
from rareoncograph.adapters.pediatric.pcdc.harmonizer import PCDCHarmonizer
from rareoncograph.adapters.pediatric.pcdc.models import (
    PCDCDiagnosis,
    PCDCOutcome,
    PCDCSubject,
    PCDCTreatment,
)
from rareoncograph.constants import DataSource
from rareoncograph.exceptions import AdapterError
from rareoncograph.types import CaseInput, DiseaseIdentity

logger = logging.getLogger(__name__)


class PCDCAdapter:
    """High-level adapter for the Pediatric Cancer Data Commons.

    Wraps :class:`PCDCClient` with caching, harmonisation via
    :class:`PCDCHarmonizer`, and convenience methods for
    consortium/diagnosis-centric queries.

    Parameters
    ----------
    client:
        Underlying :class:`PCDCClient`.  Default created when *None*.
    """

    def __init__(self, client: Optional[PCDCClient] = None) -> None:
        self._client = client or PCDCClient()
        self._harmonizer = PCDCHarmonizer()
        self._subject_cache: dict[str, list[PCDCSubject]] = {}
        self._diagnosis_cache: dict[str, PCDCDiagnosis] = {}

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def connect(self) -> None:
        """Initialise the underlying client."""
        await self._client.connect()

    async def disconnect(self) -> None:
        """Tear down the client and clear caches."""
        self._subject_cache.clear()
        self._diagnosis_cache.clear()
        await self._client.disconnect()

    async def health_check(self) -> bool:
        """Verify connectivity to the PCDC API."""
        return await self._client.health_check()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _load_subjects(
        self,
        *,
        consortium: Optional[str] = None,
        diagnosis_category: Optional[str] = None,
    ) -> list[PCDCSubject]:
        """Fetch and cache subjects."""
        key = f"{consortium}:{diagnosis_category}"
        if key not in self._subject_cache:
            self._subject_cache[key] = await self._client.get_all_subjects(
                consortium=consortium, diagnosis_category=diagnosis_category
            )
        return self._subject_cache[key]

    async def _load_diagnosis_map(
        self, subject_ids: Sequence[str]
    ) -> dict[str, PCDCDiagnosis]:
        """Fetch diagnoses and index by subject_id."""
        missing = [sid for sid in subject_ids if sid not in self._diagnosis_cache]
        if missing:
            records = await self._client.get_diagnoses(subject_ids=missing)
            for r in records:
                self._diagnosis_cache[r.subject_id] = r
        return {
            sid: self._diagnosis_cache[sid]
            for sid in subject_ids
            if sid in self._diagnosis_cache
        }

    async def _load_treatments_map(
        self, subject_ids: Sequence[str]
    ) -> dict[str, list[PCDCTreatment]]:
        """Fetch treatments and group by subject_id."""
        records = await self._client.get_treatments(subject_ids=list(subject_ids))
        result: dict[str, list[PCDCTreatment]] = {}
        for r in records:
            result.setdefault(r.subject_id, []).append(r)
        return result

    async def _load_outcomes_map(
        self, subject_ids: Sequence[str]
    ) -> dict[str, list[PCDCOutcome]]:
        """Fetch outcomes and group by subject_id."""
        records = await self._client.get_outcomes(subject_ids=list(subject_ids))
        result: dict[str, list[PCDCOutcome]] = {}
        for r in records:
            result.setdefault(r.subject_id, []).append(r)
        return result

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def get_cases(
        self,
        *,
        consortium: Optional[str] = None,
        diagnosis_category: Optional[str] = None,
        include_treatments: bool = False,
        max_subjects: int = 2000,
    ) -> list[CaseInput]:
        """Fetch paediatric cases as harmonised CaseInputs.

        Parameters
        ----------
        consortium:
            Filter by PCDC consortium name.
        diagnosis_category:
            Filter by broad diagnosis category.
        include_treatments:
            Attach treatment history to each case.
        max_subjects:
            Cap on subjects to process.
        """
        subjects = await self._load_subjects(
            consortium=consortium, diagnosis_category=diagnosis_category
        )
        subjects = subjects[:max_subjects]
        if not subjects:
            logger.warning("PCDCAdapter: no subjects match filters")
            return []

        subject_ids = [s.subject_id for s in subjects]
        diagnosis_map = await self._load_diagnosis_map(subject_ids)

        treatments_map: Optional[dict[str, list[PCDCTreatment]]] = None
        if include_treatments:
            treatments_map = await self._load_treatments_map(subject_ids)

        return self._harmonizer.subjects_to_case_inputs(
            subjects,
            diagnosis_map=diagnosis_map,
            treatments_map=treatments_map,
        )

    async def get_disease_identities(
        self,
        *,
        consortium: Optional[str] = None,
        diagnosis_category: Optional[str] = None,
    ) -> list[DiseaseIdentity]:
        """Extract unique DiseaseIdentity entries from PCDC diagnoses.

        Useful for populating the knowledge graph with paediatric
        disease nodes.
        """
        subjects = await self._load_subjects(
            consortium=consortium, diagnosis_category=diagnosis_category
        )
        subject_ids = [s.subject_id for s in subjects]
        diagnosis_map = await self._load_diagnosis_map(subject_ids)

        seen: set[str] = set()
        identities: list[DiseaseIdentity] = []
        for diag in diagnosis_map.values():
            key = (diag.diagnosis or "").strip().lower()
            if key and key not in seen:
                seen.add(key)
                try:
                    identities.append(
                        self._harmonizer.diagnosis_to_disease_identity(diag)
                    )
                except Exception:
                    logger.debug(
                        "Skipping PCDC diagnosis '%s' during identity mapping",
                        diag.diagnosis, exc_info=True,
                    )
        logger.info(
            "PCDCAdapter: extracted %d unique disease identities", len(identities)
        )
        return identities

    async def get_treatments(
        self,
        *,
        consortium: Optional[str] = None,
        diagnosis_category: Optional[str] = None,
        treatment_type: Optional[str] = None,
    ) -> list[PCDCTreatment]:
        """Query treatments, optionally filtered."""
        return await self._client.get_treatments(
            consortium=consortium, treatment_type=treatment_type
        )

    async def get_outcomes(
        self,
        *,
        consortium: Optional[str] = None,
        event_type: Optional[str] = None,
    ) -> list[PCDCOutcome]:
        """Query outcomes / events, optionally filtered."""
        return await self._client.get_outcomes(
            consortium=consortium, event_type=event_type
        )

    async def outcome_summary(
        self,
        *,
        consortium: Optional[str] = None,
        diagnosis_category: Optional[str] = None,
    ) -> dict[str, Any]:
        """Produce aggregate outcome statistics for a cohort."""
        subjects = await self._load_subjects(
            consortium=consortium, diagnosis_category=diagnosis_category
        )
        subject_ids = [s.subject_id for s in subjects]
        if not subject_ids:
            return {"total_outcomes": 0}
        outcomes_map = await self._load_outcomes_map(subject_ids)
        all_outcomes = [o for outs in outcomes_map.values() for o in outs]
        return self._harmonizer.summarise_outcomes(all_outcomes)

    async def list_consortia(self) -> list[dict[str, Any]]:
        """Return metadata about available PCDC consortia."""
        return await self._client.list_consortia()

    async def list_diagnosis_categories(self) -> list[str]:
        """Return distinct diagnosis categories."""
        return await self._client.list_diagnosis_categories()

    async def consortium_summary(self) -> dict[str, dict[str, Any]]:
        """Produce per-consortium summary statistics."""
        consortia_raw = await self._client.list_consortia()
        summary: dict[str, dict[str, Any]] = {}
        for c in consortia_raw:
            name = c.get("name", c.get("consortium", ""))
            if not name:
                continue
            try:
                counts = await self._client.get_aggregated_counts(
                    consortium=name, group_by="diagnosis_category"
                )
                summary[name] = {
                    "description": c.get("description", ""),
                    "diagnosis_counts": counts,
                    "total_subjects": sum(counts.values()) if isinstance(counts, dict) else 0,
                }
            except Exception:
                logger.debug(
                    "Failed to fetch counts for consortium %s", name,
                    exc_info=True,
                )
                summary[name] = {"description": c.get("description", ""), "error": True}
        return summary

    async def cross_consortium_cases(
        self,
        consortia: Sequence[str],
        *,
        diagnosis_category: Optional[str] = None,
        include_treatments: bool = False,
        max_per_consortium: int = 500,
    ) -> dict[str, list[CaseInput]]:
        """Fetch cases across specific consortia.

        Returns a dict mapping consortium → list of CaseInputs.
        """
        result: dict[str, list[CaseInput]] = {}
        for consortium in consortia:
            try:
                cases = await self.get_cases(
                    consortium=consortium,
                    diagnosis_category=diagnosis_category,
                    include_treatments=include_treatments,
                    max_subjects=max_per_consortium,
                )
                result[consortium] = cases
            except Exception:
                logger.error(
                    "PCDCAdapter: failed to fetch consortium '%s'", consortium,
                    exc_info=True,
                )
                result[consortium] = []
        total = sum(len(v) for v in result.values())
        logger.info(
            "PCDCAdapter: fetched %d total cases across %d consortia",
            total, len(consortia),
        )
        return result
