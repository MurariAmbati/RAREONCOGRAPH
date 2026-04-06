"""
High-level cBioPortal adapter with study-level and patient-level queries.

Wraps :class:`CBioPortalClient` with convenience methods that auto-discover
molecular profiles, handle sample-list negotiation, merge clinical attributes,
and translate results into RareOncoGraph types.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Sequence

from rareoncograph.adapters.genomic.cbioportal.client import CBioPortalClient
from rareoncograph.adapters.genomic.cbioportal.models import (
    CBioClinicalData,
    CBioDiscreteCNA,
    CBioMutation,
    CBioSample,
    CBioStudy,
)
from rareoncograph.constants import DataSource
from rareoncograph.exceptions import AdapterError
from rareoncograph.types import CaseInput, CopyNumberEvent, VariantInfo

logger = logging.getLogger(__name__)

# CNA int → event_type mapping
_CNA_MAP: dict[int, str] = {
    -2: "deletion",
    -1: "loss",
    0: "neutral",
    1: "gain",
    2: "amplification",
}


class CBioPortalAdapter:
    """High-level cBioPortal adapter for RareOncoGraph.

    Provides study-level and patient-level queries that auto-discover
    molecular profiles, paginate results, and translate data into
    RareOncoGraph core types.

    Parameters
    ----------
    client:
        Low-level :class:`CBioPortalClient`.  Created with defaults if ``None``.
    """

    def __init__(self, client: Optional[CBioPortalClient] = None) -> None:
        self._client = client or CBioPortalClient()
        # Profile ID caches per study
        self._mutation_profiles: dict[str, Optional[str]] = {}
        self._cna_profiles: dict[str, Optional[str]] = {}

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
    # Profile discovery helpers
    # ------------------------------------------------------------------

    async def _get_mutation_profile(self, study_id: str) -> Optional[str]:
        if study_id not in self._mutation_profiles:
            self._mutation_profiles[study_id] = await self._client.find_mutation_profile(study_id)
        return self._mutation_profiles[study_id]

    async def _get_cna_profile(self, study_id: str) -> Optional[str]:
        if study_id not in self._cna_profiles:
            self._cna_profiles[study_id] = await self._client.find_cna_profile(study_id)
        return self._cna_profiles[study_id]

    # ------------------------------------------------------------------
    # Study-level queries
    # ------------------------------------------------------------------

    async def list_studies(self) -> list[CBioStudy]:
        """Return all available cBioPortal studies."""
        return await self._client.list_studies()

    async def search_studies(self, keyword: str) -> list[CBioStudy]:
        """Search studies by keyword in name or description."""
        all_studies = await self._client.list_studies()
        kw = keyword.lower()
        return [
            s for s in all_studies
            if kw in s.name.lower() or kw in s.description.lower()
        ]

    async def get_study_summary(self, study_id: str) -> dict[str, Any]:
        """Return a metadata summary for a study."""
        study = await self._client.get_study(study_id)
        samples = await self._client.get_all_samples(study_id)
        profiles = await self._client.get_molecular_profiles(study_id)
        return {
            "study_id": study.study_id,
            "name": study.name,
            "cancer_type": study.cancer_type_id,
            "sample_count": study.all_sample_count,
            "sample_ids_fetched": len(samples),
            "molecular_profiles": [
                {"id": p.molecular_profile_id, "type": p.molecular_alteration_type}
                for p in profiles
            ],
        }

    # ------------------------------------------------------------------
    # Mutation access
    # ------------------------------------------------------------------

    async def get_mutations(
        self,
        study_id: str,
        gene_symbols: Optional[list[str]] = None,
        max_samples: int = 5000,
    ) -> list[VariantInfo]:
        """Fetch mutations for a study and return as VariantInfo.

        Parameters
        ----------
        study_id:
            cBioPortal study identifier.
        gene_symbols:
            Optional gene-level filter.
        max_samples:
            Cap on sample count to avoid API payload limits.
        """
        profile_id = await self._get_mutation_profile(study_id)
        if profile_id is None:
            logger.warning("No mutation profile for study %s", study_id)
            return []

        samples = await self._client.get_all_samples(study_id)
        sample_ids = [s.sample_id for s in samples[:max_samples]]
        if not sample_ids:
            return []

        raw_mutations = await self._client.fetch_mutations(
            molecular_profile_id=profile_id,
            sample_ids=sample_ids,
        )

        variants = self._mutations_to_variants(raw_mutations)

        if gene_symbols:
            gene_set = {g.upper() for g in gene_symbols}
            variants = [v for v in variants if v.gene.upper() in gene_set]

        logger.info("cBioPortal %s: %d variants", study_id, len(variants))
        return variants

    # ------------------------------------------------------------------
    # CNA access
    # ------------------------------------------------------------------

    async def get_cnvs(
        self,
        study_id: str,
        max_samples: int = 5000,
    ) -> list[CopyNumberEvent]:
        """Fetch discrete CNAs for a study and return as CopyNumberEvent."""
        profile_id = await self._get_cna_profile(study_id)
        if profile_id is None:
            logger.warning("No CNA profile for study %s", study_id)
            return []

        samples = await self._client.get_all_samples(study_id)
        sample_ids = [s.sample_id for s in samples[:max_samples]]
        if not sample_ids:
            return []

        raw_cnas = await self._client.fetch_discrete_cna(
            molecular_profile_id=profile_id,
            sample_ids=sample_ids,
        )

        events = self._cnas_to_events(raw_cnas)
        logger.info("cBioPortal %s: %d CNA events", study_id, len(events))
        return events

    # ------------------------------------------------------------------
    # Clinical / case data
    # ------------------------------------------------------------------

    async def get_cases(self, study_id: str) -> list[CaseInput]:
        """Build CaseInputs from samples + clinical data for a study."""
        samples = await self._client.get_all_samples(study_id)
        if not samples:
            return []

        sample_ids = [s.sample_id for s in samples]
        clinical_data = await self._client.fetch_clinical_data(
            study_id, entity_ids=sample_ids, clinical_data_type="SAMPLE",
        )

        # Build attr map: sample_id → { attr: value }
        attr_map: dict[str, dict[str, str]] = {}
        for cd in clinical_data:
            attr_map.setdefault(cd.entity_id, {})[cd.attr_id] = cd.attr_value

        cases: list[CaseInput] = []
        for s in samples:
            attrs = attr_map.get(s.sample_id, {})
            age_raw = attrs.get("AGE") or attrs.get("AGE_AT_DIAGNOSIS")
            age = None
            if age_raw and age_raw.lstrip("-").isdigit():
                age = int(age_raw)

            cases.append(CaseInput(
                case_id=s.sample_id,
                diagnosis=attrs.get("CANCER_TYPE_DETAILED") or attrs.get("CANCER_TYPE"),
                sex=attrs.get("SEX") or attrs.get("GENDER"),
                age_at_diagnosis=age,
                source=DataSource.CBIOPORTAL,
                is_pediatric=(age is not None and age < 18),
            ))

        logger.info("cBioPortal %s: %d case inputs built", study_id, len(cases))
        return cases

    async def get_patient_detail(
        self, study_id: str, patient_id: str
    ) -> dict[str, Any]:
        """Get detailed clinical and molecular data for a single patient."""
        patient_clinical = await self._client.fetch_clinical_data(
            study_id, entity_ids=[patient_id], clinical_data_type="PATIENT",
        )
        # Find patient's samples
        all_samples = await self._client.get_all_samples(study_id)
        patient_samples = [s for s in all_samples if s.patient_id == patient_id]
        sample_ids = [s.sample_id for s in patient_samples]

        sample_clinical = await self._client.fetch_clinical_data(
            study_id, entity_ids=sample_ids, clinical_data_type="SAMPLE",
        ) if sample_ids else []

        # Mutations
        variants: list[VariantInfo] = []
        profile_id = await self._get_mutation_profile(study_id)
        if profile_id and sample_ids:
            raw = await self._client.fetch_mutations(profile_id, sample_ids=sample_ids)
            variants = self._mutations_to_variants(raw)

        return {
            "patient_id": patient_id,
            "study_id": study_id,
            "samples": [s.sample_id for s in patient_samples],
            "patient_clinical": {c.attr_id: c.attr_value for c in patient_clinical},
            "sample_clinical": {c.entity_id: {c.attr_id: c.attr_value} for c in sample_clinical},
            "mutations": variants,
        }

    # ------------------------------------------------------------------
    # Convenience: combined study dataset
    # ------------------------------------------------------------------

    async def build_study_dataset(
        self,
        study_id: str,
        include_cnvs: bool = True,
        max_samples: int = 5000,
    ) -> dict[str, Any]:
        """Build a combined dataset for a cBioPortal study."""
        cases = await self.get_cases(study_id)
        mutations = await self.get_mutations(study_id, max_samples=max_samples)
        cnvs = await self.get_cnvs(study_id, max_samples=max_samples) if include_cnvs else []

        return {
            "study_id": study_id,
            "source": DataSource.CBIOPORTAL.value,
            "cases": cases,
            "mutations": mutations,
            "cnvs": cnvs,
        }

    # ------------------------------------------------------------------
    # Internal transforms
    # ------------------------------------------------------------------

    @staticmethod
    def _mutations_to_variants(mutations: Sequence[CBioMutation]) -> list[VariantInfo]:
        variants: list[VariantInfo] = []
        for m in mutations:
            name_parts = [m.gene_symbol, m.protein_change or m.mutation_type or ""]
            name = " ".join(p for p in name_parts if p).strip() or m.gene_symbol
            variants.append(VariantInfo(
                name=name,
                gene=m.gene_symbol,
                hgvs_protein=m.protein_change,
                variant_type=m.mutation_type or "",
                consequence=m.mutation_type or "",
                chromosome=m.chromosome,
                position=m.start_position,
                reference=m.reference_allele,
                alternate=m.variant_allele,
                allele_frequency=(
                    m.tumor_alt_count / (m.tumor_alt_count + m.tumor_ref_count)
                    if m.tumor_alt_count is not None and m.tumor_ref_count is not None
                    and (m.tumor_alt_count + m.tumor_ref_count) > 0
                    else None
                ),
            ))
        return variants

    @staticmethod
    def _cnas_to_events(cnas: Sequence[CBioDiscreteCNA]) -> list[CopyNumberEvent]:
        events: list[CopyNumberEvent] = []
        for c in cnas:
            event_type = _CNA_MAP.get(c.alteration, "neutral")
            if event_type == "neutral":
                continue
            events.append(CopyNumberEvent(
                gene=c.gene_symbol,
                event_type=event_type,
                copy_number=float(c.alteration),
                is_focal=False,
            ))
        return events
