"""
TARGET pediatric cancer adapter using the GDC REST API.

TARGET (Therapeutically Applicable Research to Generate Effective Treatments)
contains genomic and clinical data for paediatric cancers: neuroblastoma,
Wilms tumour, osteosarcoma, AML, ALL, rhabdoid tumour, and clear-cell
sarcoma of the kidney.

This adapter mirrors the structure of :class:`TCGAAdapter` but is hard-wired
to the ``TARGET`` programme and marks every case as pedagogic (``is_pediatric=True``).
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Sequence

from rareoncograph.adapters.genomic.gdc.client import GDCClient
from rareoncograph.adapters.genomic.gdc.query_builder import GDCQueryBuilder
from rareoncograph.adapters.genomic.gdc.transformers import GDCTransformer
from rareoncograph.constants import DataSource, TARGET_STUDIES
from rareoncograph.types import CaseInput, CopyNumberEvent, VariantInfo

logger = logging.getLogger(__name__)


class TARGETAdapter:
    """High-level adapter for TARGET paediatric data via GDC.

    Parameters
    ----------
    gdc_client:
        Shared :class:`GDCClient` instance.  A default is created if ``None``.
    """

    PROGRAM = "TARGET"

    def __init__(self, gdc_client: Optional[GDCClient] = None) -> None:
        self._gdc = gdc_client or GDCClient()
        self._transformer = GDCTransformer()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def connect(self) -> None:
        await self._gdc.connect()

    async def disconnect(self) -> None:
        await self._gdc.disconnect()

    async def health_check(self) -> bool:
        return await self._gdc.health_check()

    # ------------------------------------------------------------------
    # Study discovery
    # ------------------------------------------------------------------

    @property
    def study_codes(self) -> list[str]:
        """All known TARGET study abbreviations."""
        return list(TARGET_STUDIES.keys())

    def _project_id(self, study_code: str) -> str:
        return f"TARGET-{study_code}"

    async def list_projects(self) -> list[dict[str, Any]]:
        """Retrieve metadata for all TARGET projects from GDC."""
        hits = await self._gdc.get_projects(program=self.PROGRAM)
        return [self._transformer.project_hit_to_dict(h) for h in hits]

    # ------------------------------------------------------------------
    # Per-study accessors
    # ------------------------------------------------------------------

    async def get_cases(self, study_code: str) -> list[CaseInput]:
        """Fetch all cases for a TARGET study.

        Every case has ``is_pediatric`` set to ``True`` and ``source`` set
        to :attr:`DataSource.TARGET`.
        """
        pid = self._project_id(study_code)
        raw = await self._gdc.get_cases(pid)
        cases = self._transformer.cases_to_inputs(raw, source=DataSource.TARGET)
        # Force pediatric flag for all TARGET data
        for c in cases:
            c.is_pediatric = True
        logger.info("TARGET %s: %d cases fetched", study_code, len(cases))
        return cases

    async def get_mutations(self, study_code: str) -> list[VariantInfo]:
        """Fetch all SSMs for a TARGET study."""
        pid = self._project_id(study_code)
        raw = await self._gdc.get_mutations(pid)
        variants = self._transformer.mutations_to_variants(raw)
        logger.info("TARGET %s: %d mutations fetched", study_code, len(variants))
        return variants

    async def get_cnvs(self, study_code: str) -> list[CopyNumberEvent]:
        """Fetch copy-number events for a TARGET study."""
        pid = self._project_id(study_code)
        raw = await self._gdc.get_cnvs(pid)
        events = self._transformer.cnvs_to_copy_number_events(raw)
        logger.info("TARGET %s: %d CNV events fetched", study_code, len(events))
        return events

    async def get_clinical_summary(self, study_code: str) -> dict[str, Any]:
        """Faceted clinical summary for a TARGET study."""
        pid = self._project_id(study_code)
        qb = GDCQueryBuilder("cases").filter_eq("project.project_id", pid)
        facets = [
            "demographic.gender",
            "demographic.vital_status",
            "demographic.race",
            "diagnoses.tumor_stage",
            "diagnoses.primary_diagnosis",
        ]
        aggregations = await self._gdc.get_facets("cases", facets, filters=qb)
        return {
            field: {b.key: b.doc_count for b in agg.buckets}
            for field, agg in aggregations.items()
        }

    # ------------------------------------------------------------------
    # Disease-specific helpers
    # ------------------------------------------------------------------

    async def get_neuroblastoma(self) -> dict[str, Any]:
        """Fetch combined data for TARGET-NBL (neuroblastoma)."""
        return await self._build_study_bundle("NBL")

    async def get_wilms_tumor(self) -> dict[str, Any]:
        """Fetch combined data for TARGET-WT (Wilms tumour)."""
        return await self._build_study_bundle("WT")

    async def get_osteosarcoma(self) -> dict[str, Any]:
        """Fetch combined data for TARGET-OS (osteosarcoma)."""
        return await self._build_study_bundle("OS")

    async def get_aml(self) -> dict[str, Any]:
        """Fetch combined data for TARGET-AML (acute myeloid leukaemia)."""
        return await self._build_study_bundle("AML")

    async def get_all(self) -> dict[str, Any]:
        """Fetch combined data for TARGET-ALL (acute lymphoblastic leukaemia)."""
        return await self._build_study_bundle("ALL")

    # ------------------------------------------------------------------
    # Full paediatric dataset
    # ------------------------------------------------------------------

    async def build_pediatric_dataset(self) -> dict[str, dict[str, Any]]:
        """Build the complete TARGET paediatric dataset.

        Returns a dict keyed by study code with sub-keys
        ``cases``, ``mutations``, ``cnvs``, ``clinical_summary``.
        """
        dataset: dict[str, dict[str, Any]] = {}
        for code in self.study_codes:
            logger.info("TARGET: building dataset for %s (%s)", code, TARGET_STUDIES[code])
            dataset[code] = await self._build_study_bundle(code)
        return dataset

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    async def _build_study_bundle(self, code: str) -> dict[str, Any]:
        """Assemble cases + mutations + CNVs + summary for one study."""
        cases = await self.get_cases(code)
        mutations = await self.get_mutations(code)
        cnvs = await self.get_cnvs(code)
        summary = await self.get_clinical_summary(code)
        return {
            "name": TARGET_STUDIES.get(code, code),
            "program": self.PROGRAM,
            "cases": cases,
            "mutations": mutations,
            "cnvs": cnvs,
            "clinical_summary": summary,
        }
