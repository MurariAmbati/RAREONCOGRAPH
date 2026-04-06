"""
TCGA-specific adapter that queries GDC for TCGA projects, cases,
mutations, CNVs, and clinical data.

Builds on the low-level :class:`GDCClient` and adds TCGA-specific
knowledge: rare-cancer study codes, common donor cohorts, and methods
to retrieve pre-filtered rare vs common cohorts for the RareOncoGraph
transfer-learning pipeline.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Sequence

from rareoncograph.adapters.genomic.gdc.client import GDCClient
from rareoncograph.adapters.genomic.gdc.models import GDCResponse
from rareoncograph.adapters.genomic.gdc.query_builder import GDCQueryBuilder
from rareoncograph.adapters.genomic.gdc.transformers import GDCTransformer
from rareoncograph.constants import (
    DataSource,
    TCGA_COMMON_DONOR_STUDIES,
    TCGA_RARE_STUDIES,
)
from rareoncograph.types import CaseInput, CopyNumberEvent, VariantInfo

logger = logging.getLogger(__name__)


class TCGAAdapter:
    """High-level adapter for TCGA data accessed through the GDC REST API.

    Wraps :class:`GDCClient` with TCGA-specific defaults:

    * Knows which project codes are considered *rare* by NCI criteria.
    * Separates *rare cohorts* (ACC, CHOL, MESO, …) from *common donor cohorts*
      (BRCA, LUAD, COAD, …) to facilitate transfer learning.
    * Provides convenience methods for fetching cases, mutations, CNVs, and
      clinical summaries per study.

    Parameters
    ----------
    gdc_client:
        An already-initialised :class:`GDCClient`.  If ``None``, a default
        client is created (caller is responsible for calling ``connect``).
    """

    PROGRAM = "TCGA"

    def __init__(self, gdc_client: Optional[GDCClient] = None) -> None:
        self._gdc = gdc_client or GDCClient()
        self._transformer = GDCTransformer()
        self._project_cache: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # Lifecycle (delegates to underlying client)
    # ------------------------------------------------------------------

    async def connect(self) -> None:
        await self._gdc.connect()

    async def disconnect(self) -> None:
        await self._gdc.disconnect()

    async def health_check(self) -> bool:
        return await self._gdc.health_check()

    # ------------------------------------------------------------------
    # Project discovery
    # ------------------------------------------------------------------

    async def list_projects(self) -> list[dict[str, Any]]:
        """Return metadata for all TCGA projects from GDC."""
        hits = await self._gdc.get_projects(program=self.PROGRAM)
        projects = [self._transformer.project_hit_to_dict(h) for h in hits]
        for p in projects:
            code = str(p["project_id"]).replace("TCGA-", "")
            self._project_cache[code] = p
        logger.info("TCGA: loaded %d projects", len(projects))
        return projects

    def _project_id(self, study_code: str) -> str:
        """Convert a short study code (e.g. 'ACC') to full GDC project id."""
        return f"TCGA-{study_code}"

    # ------------------------------------------------------------------
    # Rare cohort helpers
    # ------------------------------------------------------------------

    @property
    def rare_study_codes(self) -> list[str]:
        """Return the list of TCGA study codes classified as rare."""
        return list(TCGA_RARE_STUDIES.keys())

    @property
    def common_donor_codes(self) -> list[str]:
        """Return the list of TCGA study codes for common donor cancers."""
        return list(TCGA_COMMON_DONOR_STUDIES.keys())

    async def fetch_rare_cohort_cases(self) -> dict[str, list[CaseInput]]:
        """Fetch CaseInputs for every rare TCGA study.

        Returns a mapping of study code → list of CaseInput.
        """
        result: dict[str, list[CaseInput]] = {}
        for code in self.rare_study_codes:
            pid = self._project_id(code)
            raw_cases = await self._gdc.get_cases(pid)
            result[code] = self._transformer.cases_to_inputs(raw_cases, source=DataSource.TCGA)
            logger.info("TCGA rare cohort %s: %d cases", code, len(result[code]))
        return result

    async def fetch_common_donor_cases(
        self,
        codes: Optional[Sequence[str]] = None,
        max_per_study: int = 500,
    ) -> dict[str, list[CaseInput]]:
        """Fetch CaseInputs for common-cancer donor studies.

        Parameters
        ----------
        codes:
            Subset of common donor codes to fetch.  Defaults to all.
        max_per_study:
            Maximum number of cases per study (to bound data volume).
        """
        target_codes = list(codes) if codes else self.common_donor_codes
        result: dict[str, list[CaseInput]] = {}
        for code in target_codes:
            pid = self._project_id(code)
            qb = GDCQueryBuilder.cases_for_project(pid, page_size=max_per_study)
            resp = await self._gdc.fetch(qb)
            result[code] = self._transformer.cases_to_inputs(resp.hits, source=DataSource.TCGA)
            logger.info("TCGA donor cohort %s: %d cases", code, len(result[code]))
        return result

    # ------------------------------------------------------------------
    # Per-study data accessors
    # ------------------------------------------------------------------

    async def get_cases(self, study_code: str) -> list[CaseInput]:
        """Return all cases for a single TCGA study as CaseInputs."""
        pid = self._project_id(study_code)
        raw = await self._gdc.get_cases(pid)
        return self._transformer.cases_to_inputs(raw, source=DataSource.TCGA)

    async def get_mutations(self, study_code: str) -> list[VariantInfo]:
        """Return all SSMs for a TCGA study as VariantInfo list."""
        pid = self._project_id(study_code)
        raw = await self._gdc.get_mutations(pid)
        return self._transformer.mutations_to_variants(raw)

    async def get_cnvs(self, study_code: str) -> list[CopyNumberEvent]:
        """Return gene-level copy-number events for a TCGA study."""
        pid = self._project_id(study_code)
        raw = await self._gdc.get_cnvs(pid)
        return self._transformer.cnvs_to_copy_number_events(raw)

    async def get_clinical_summary(self, study_code: str) -> dict[str, Any]:
        """Return demographic/diagnosis facet summary for a TCGA study.

        Useful for quick cohort profiling without downloading every case.
        """
        pid = self._project_id(study_code)
        qb = GDCQueryBuilder("cases").filter_eq("project.project_id", pid)
        facet_fields = [
            "demographic.gender",
            "demographic.vital_status",
            "demographic.race",
            "diagnoses.tumor_stage",
            "diagnoses.primary_diagnosis",
        ]
        aggregations = await self._gdc.get_facets("cases", facet_fields, filters=qb)
        summary: dict[str, Any] = {}
        for field_name, agg in aggregations.items():
            summary[field_name] = {b.key: b.doc_count for b in agg.buckets}
        return summary

    # ------------------------------------------------------------------
    # Convenience: combined rare-cancer dataset
    # ------------------------------------------------------------------

    async def build_rare_dataset(self) -> dict[str, dict[str, Any]]:
        """Build a combined dataset for all rare TCGA studies.

        Returns a dict keyed by study code with sub-keys
        ``cases``, ``mutations``, ``cnvs``, ``clinical_summary``.
        """
        dataset: dict[str, dict[str, Any]] = {}
        for code in self.rare_study_codes:
            logger.info("TCGA: building rare dataset for %s", code)
            cases = await self.get_cases(code)
            mutations = await self.get_mutations(code)
            cnvs = await self.get_cnvs(code)
            summary = await self.get_clinical_summary(code)
            dataset[code] = {
                "name": TCGA_RARE_STUDIES[code],
                "cases": cases,
                "mutations": mutations,
                "cnvs": cnvs,
                "clinical_summary": summary,
            }
        return dataset
