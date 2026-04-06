"""
High-level AACR GENIE adapter for RareOncoGraph.

Provides disease-centric queries (by OncoTree code), mutation retrieval,
CNA retrieval, and clinical data merging — all translated into core
RareOncoGraph types for direct graph ingestion.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Sequence

from rareoncograph.adapters.genomic.genie.client import GENIEClient
from rareoncograph.adapters.genomic.genie.models import (
    GENIEClinicalRecord,
    GENIEMutationRecord,
    GENIESample,
)
from rareoncograph.adapters.genomic.genie.transformers import GENIETransformer
from rareoncograph.constants import DataSource
from rareoncograph.types import CaseInput, CopyNumberEvent, VariantInfo

logger = logging.getLogger(__name__)


class GENIEAdapter:
    """High-level GENIE adapter wrapping :class:`GENIEClient`.

    Provides cancer-type–centric access to mutations, copy-number data,
    and clinical records, translated into RareOncoGraph types.

    Parameters
    ----------
    client:
        Underlying :class:`GENIEClient`.  Created with defaults if ``None``.
    """

    def __init__(self, client: Optional[GENIEClient] = None) -> None:
        self._client = client or GENIEClient()
        self._transformer = GENIETransformer()
        self._sample_cache: dict[str, list[GENIESample]] = {}

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def connect(self) -> None:
        await self._client.connect()

    async def disconnect(self) -> None:
        await self._client.disconnect()

    async def health_check(self) -> bool:
        return await self._client.health_check()

    # ------------------------------------------------------------------
    # Cancer-type access
    # ------------------------------------------------------------------

    async def _samples_for_type(self, oncotree_code: str) -> list[GENIESample]:
        """Return cached samples filtered by oncotree code."""
        if oncotree_code not in self._sample_cache:
            self._sample_cache[oncotree_code] = await self._client.get_samples_by_cancer_type(
                oncotree_code
            )
        return self._sample_cache[oncotree_code]

    async def get_cases(self, oncotree_code: str) -> list[CaseInput]:
        """Return minimal CaseInputs from sample records for a cancer type."""
        samples = await self._samples_for_type(oncotree_code)
        return self._transformer.samples_to_case_inputs(samples)

    async def get_mutations(
        self,
        oncotree_code: str,
        gene_symbols: Optional[list[str]] = None,
        max_samples: int = 5000,
    ) -> list[VariantInfo]:
        """Fetch mutations for a cancer type and return as VariantInfo.

        Parameters
        ----------
        oncotree_code:
            OncoTree cancer type code (e.g. ``ACC``, ``PCPG``).
        gene_symbols:
            Optional filter to limit results to specific genes.
        max_samples:
            Maximum number of samples to query (cBioPortal has payload limits).
        """
        samples = await self._samples_for_type(oncotree_code)
        sample_ids = [s.sample_id for s in samples[:max_samples]]
        if not sample_ids:
            logger.warning("GENIE: no samples for oncotree code %s", oncotree_code)
            return []

        records = await self._client.get_mutations(sample_ids, gene_symbols=gene_symbols)
        return self._transformer.mutations_to_variants(records)

    async def get_cnvs(
        self,
        oncotree_code: str,
        max_samples: int = 5000,
    ) -> list[CopyNumberEvent]:
        """Fetch discrete copy-number events for a cancer type."""
        samples = await self._samples_for_type(oncotree_code)
        sample_ids = [s.sample_id for s in samples[:max_samples]]
        if not sample_ids:
            return []

        records = await self._client.get_discrete_cna(sample_ids)
        return self._transformer.cnas_to_copy_number_events(records)

    async def get_clinical_records(
        self,
        oncotree_code: str,
    ) -> list[GENIEClinicalRecord]:
        """Fetch and merge clinical data for a cancer type.

        Combines sample-level and patient-level clinical data into
        :class:`GENIEClinicalRecord` objects.
        """
        samples = await self._samples_for_type(oncotree_code)
        if not samples:
            return []

        sample_ids = [s.sample_id for s in samples]
        patient_ids = list({s.patient_id for s in samples if s.patient_id})

        raw = await self._client.get_clinical_data(
            patient_ids=patient_ids,
            sample_ids=sample_ids,
        )

        # Build lookup maps: entity_id → { attr: value }
        patient_map: dict[str, dict[str, Any]] = {}
        sample_map: dict[str, dict[str, Any]] = {}
        for entry in raw:
            entity_id = entry.get("entityId", "")
            attr_id = entry.get("clinicalAttributeId", "")
            value = entry.get("value", "")
            ctype = entry.get("clinicalDataType", "")
            if ctype == "PATIENT":
                patient_map.setdefault(entity_id, {})[attr_id] = value
            else:
                sample_map.setdefault(entity_id, {})[attr_id] = value

        records: list[GENIEClinicalRecord] = []
        for s in samples:
            sdata = sample_map.get(s.sample_id, {})
            pdata = patient_map.get(s.patient_id, {})
            records.append(GENIEClinicalRecord(
                sample_id=s.sample_id,
                patient_id=s.patient_id,
                cancer_type=s.cancer_type,
                cancer_type_detailed=s.cancer_type_detailed,
                oncotree_code=sdata.get("ONCOTREE_CODE") or s.cancer_type,
                sample_type=sdata.get("SAMPLE_TYPE") or s.sample_type,
                seq_assay_id=sdata.get("SEQ_ASSAY_ID"),
                center=pdata.get("CENTER") or sdata.get("CENTER"),
                sex=pdata.get("SEX"),
                age_at_seq_report=pdata.get("AGE_AT_SEQ_REPORT"),
                primary_race=pdata.get("PRIMARY_RACE"),
            ))

        logger.info(
            "GENIE: built %d clinical records for %s",
            len(records), oncotree_code,
        )
        return records

    # ------------------------------------------------------------------
    # Convenience: combined dataset
    # ------------------------------------------------------------------

    async def build_cancer_type_dataset(
        self,
        oncotree_code: str,
        include_cnvs: bool = True,
    ) -> dict[str, Any]:
        """Build a combined dataset for a single cancer type.

        Returns a dict with ``cases``, ``mutations``, ``cnvs``, and
        ``clinical_records`` keys.
        """
        cases = await self.get_cases(oncotree_code)
        mutations = await self.get_mutations(oncotree_code)
        cnvs = await self.get_cnvs(oncotree_code) if include_cnvs else []
        clinical = await self.get_clinical_records(oncotree_code)

        return {
            "oncotree_code": oncotree_code,
            "source": DataSource.GENIE.value,
            "cases": cases,
            "mutations": mutations,
            "cnvs": cnvs,
            "clinical_records": clinical,
        }

    async def build_multi_type_dataset(
        self,
        oncotree_codes: Sequence[str],
        include_cnvs: bool = True,
    ) -> dict[str, dict[str, Any]]:
        """Build datasets for multiple cancer types at once."""
        result: dict[str, dict[str, Any]] = {}
        for code in oncotree_codes:
            logger.info("GENIE: building dataset for %s", code)
            result[code] = await self.build_cancer_type_dataset(code, include_cnvs=include_cnvs)
        return result
