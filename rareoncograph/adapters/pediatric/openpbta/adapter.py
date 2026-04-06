"""
High-level OpenPBTA adapter for RareOncoGraph.

Wraps :class:`OpenPBTALoader` with in-memory caching and
histology/cohort-based filtering.  Exposes disease-centric access to
somatic mutations, gene fusions, CNVs, and clinical data from the Open
Pediatric Brain Tumor Atlas.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional, Sequence, Union

from rareoncograph.adapters.pediatric.openpbta.loader import OpenPBTALoader
from rareoncograph.adapters.pediatric.openpbta.models import (
    OpenPBTACNV,
    OpenPBTAFusion,
    OpenPBTAHistology,
    OpenPBTAMutation,
    OpenPBTASample,
)
from rareoncograph.adapters.pediatric.openpbta.transformers import OpenPBTATransformer
from rareoncograph.constants import DataSource
from rareoncograph.exceptions import AdapterError
from rareoncograph.types import CaseInput, CopyNumberEvent, FusionInfo, VariantInfo

logger = logging.getLogger(__name__)


class OpenPBTAAdapter:
    """High-level adapter for the Open Pediatric Brain Tumor Atlas.

    Provides cached, filterable access to OpenPBTA data through the
    :class:`OpenPBTALoader` and converts all outputs to RareOncoGraph
    core types.

    Parameters
    ----------
    loader:
        Underlying :class:`OpenPBTALoader`.  One is created with defaults
        when *None*.
    preload:
        When *True*, histologies (and optionally mutations) are loaded
        up-front during :meth:`connect`.
    """

    def __init__(
        self,
        loader: Optional[OpenPBTALoader] = None,
        preload: bool = False,
    ) -> None:
        self._loader = loader or OpenPBTALoader()
        self._transformer = OpenPBTATransformer()
        self._preload = preload

        # In-memory caches keyed by histology filter string
        self._histology_cache: Optional[list[OpenPBTAHistology]] = None
        self._mutation_cache: Optional[list[OpenPBTAMutation]] = None
        self._fusion_cache: Optional[list[OpenPBTAFusion]] = None
        self._cnv_cache: Optional[list[OpenPBTACNV]] = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def connect(self) -> None:
        """Open the loader and optionally pre-load data."""
        await self._loader.open()
        if self._preload:
            await self._ensure_histologies()
        logger.info("OpenPBTAAdapter connected")

    async def disconnect(self) -> None:
        """Release resources."""
        self._histology_cache = None
        self._mutation_cache = None
        self._fusion_cache = None
        self._cnv_cache = None
        await self._loader.close()
        logger.info("OpenPBTAAdapter disconnected")

    # ------------------------------------------------------------------
    # Cache helpers
    # ------------------------------------------------------------------

    async def _ensure_histologies(self) -> list[OpenPBTAHistology]:
        if self._histology_cache is None:
            self._histology_cache = await self._loader.load_histologies()
        return self._histology_cache

    async def _ensure_mutations(self) -> list[OpenPBTAMutation]:
        if self._mutation_cache is None:
            self._mutation_cache = await self._loader.load_mutations()
        return self._mutation_cache

    async def _ensure_fusions(self) -> list[OpenPBTAFusion]:
        if self._fusion_cache is None:
            self._fusion_cache = await self._loader.load_fusions()
        return self._fusion_cache

    async def _ensure_cnvs(self) -> list[OpenPBTACNV]:
        if self._cnv_cache is None:
            self._cnv_cache = await self._loader.load_cnvs()
        return self._cnv_cache

    # ------------------------------------------------------------------
    # Filtering helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _matches_histology(h: OpenPBTAHistology, histology_filter: str) -> bool:
        """Case-insensitive substring match across histology fields."""
        term = histology_filter.lower()
        fields = [
            h.short_histology,
            h.broad_histology,
            h.integrated_diagnosis,
            h.pathology_diagnosis,
            h.cancer_group,
            h.molecular_subtype,
        ]
        return any(term in (f or "").lower() for f in fields)

    @staticmethod
    def _matches_cohort(h: OpenPBTAHistology, cohort: str) -> bool:
        """Case-insensitive exact match on cohort."""
        return (h.cohort or "").lower() == cohort.lower()

    def _filter_histologies(
        self,
        histologies: list[OpenPBTAHistology],
        *,
        histology_filter: Optional[str] = None,
        cohort: Optional[str] = None,
    ) -> list[OpenPBTAHistology]:
        """Apply histology and cohort filters."""
        result = histologies
        if histology_filter:
            result = [h for h in result if self._matches_histology(h, histology_filter)]
        if cohort:
            result = [h for h in result if self._matches_cohort(h, cohort)]
        return result

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def get_histologies(
        self,
        *,
        histology_filter: Optional[str] = None,
        cohort: Optional[str] = None,
    ) -> list[OpenPBTAHistology]:
        """Return histology records, optionally filtered."""
        all_h = await self._ensure_histologies()
        return self._filter_histologies(all_h, histology_filter=histology_filter, cohort=cohort)

    async def get_cases(
        self,
        *,
        histology_filter: Optional[str] = None,
        cohort: Optional[str] = None,
        include_mutations: bool = False,
        include_fusions: bool = False,
        include_cnvs: bool = False,
        max_cases: int = 5000,
    ) -> list[CaseInput]:
        """Fetch cases as RareOncoGraph CaseInputs.

        Parameters
        ----------
        histology_filter:
            Substring match against histology fields.
        cohort:
            Exact cohort match (CBTTC, PNOC, etc.).
        include_mutations:
            Attach somatic mutations to each case.
        include_fusions:
            Attach gene fusions to each case.
        include_cnvs:
            Attach copy-number events to each case.
        max_cases:
            Cap on number of cases returned.
        """
        histologies = await self.get_histologies(
            histology_filter=histology_filter, cohort=cohort
        )
        histologies = histologies[:max_cases]
        if not histologies:
            logger.warning("OpenPBTAAdapter: no histologies match filters")
            return []

        sample_ids = {h.sample_id for h in histologies if h.sample_id}

        mutations_map: dict[str, list[OpenPBTAMutation]] = {}
        fusions_map: dict[str, list[OpenPBTAFusion]] = {}
        cnvs_map: dict[str, list[OpenPBTACNV]] = {}

        if include_mutations:
            all_muts = await self._ensure_mutations()
            for m in all_muts:
                if m.sample_id in sample_ids:
                    mutations_map.setdefault(m.sample_id, []).append(m)

        if include_fusions:
            all_fusions = await self._ensure_fusions()
            for f in all_fusions:
                if f.sample_id in sample_ids:
                    fusions_map.setdefault(f.sample_id, []).append(f)

        if include_cnvs:
            all_cnvs = await self._ensure_cnvs()
            for c in all_cnvs:
                if c.sample_id in sample_ids:
                    cnvs_map.setdefault(c.sample_id, []).append(c)

        return self._transformer.histologies_to_case_inputs(
            histologies,
            mutations_map=mutations_map,
            fusions_map=fusions_map,
            cnvs_map=cnvs_map,
        )

    async def get_mutations(
        self,
        *,
        histology_filter: Optional[str] = None,
        cohort: Optional[str] = None,
        gene_symbols: Optional[list[str]] = None,
    ) -> list[VariantInfo]:
        """Fetch somatic mutations as VariantInfo, filtered by histology/cohort/gene."""
        histologies = await self.get_histologies(
            histology_filter=histology_filter, cohort=cohort
        )
        sample_ids = {h.sample_id for h in histologies if h.sample_id} or None
        gene_set = set(gene_symbols) if gene_symbols else None

        all_muts = await self._ensure_mutations()
        filtered = [
            m for m in all_muts
            if (sample_ids is None or m.sample_id in sample_ids)
            and (gene_set is None or m.hugo_symbol in gene_set)
        ]
        return self._transformer.mutations_to_variants(filtered)

    async def get_fusions(
        self,
        *,
        histology_filter: Optional[str] = None,
        cohort: Optional[str] = None,
    ) -> list[FusionInfo]:
        """Fetch gene fusions as FusionInfo, filtered."""
        histologies = await self.get_histologies(
            histology_filter=histology_filter, cohort=cohort
        )
        sample_ids = {h.sample_id for h in histologies if h.sample_id} or None

        all_fusions = await self._ensure_fusions()
        filtered = [
            f for f in all_fusions
            if sample_ids is None or f.sample_id in sample_ids
        ]
        return self._transformer.fusions_to_fusion_infos(filtered)

    async def get_cnvs(
        self,
        *,
        histology_filter: Optional[str] = None,
        cohort: Optional[str] = None,
        gene_symbols: Optional[list[str]] = None,
    ) -> list[CopyNumberEvent]:
        """Fetch copy-number events as CopyNumberEvent, filtered."""
        histologies = await self.get_histologies(
            histology_filter=histology_filter, cohort=cohort
        )
        sample_ids = {h.sample_id for h in histologies if h.sample_id} or None
        gene_set = set(gene_symbols) if gene_symbols else None

        all_cnvs = await self._ensure_cnvs()
        filtered = [
            c for c in all_cnvs
            if (sample_ids is None or c.sample_id in sample_ids)
            and (gene_set is None or (c.gene_symbol or "") in gene_set)
        ]
        return self._transformer.cnvs_to_copy_number_events(filtered)

    async def list_cohorts(self) -> list[str]:
        """Return distinct cohort names in the dataset."""
        histologies = await self._ensure_histologies()
        return sorted({h.cohort for h in histologies if h.cohort})

    async def list_histology_types(self) -> list[str]:
        """Return distinct short_histology values."""
        histologies = await self._ensure_histologies()
        return sorted({h.short_histology for h in histologies if h.short_histology})

    async def summary(self) -> dict[str, Any]:
        """Return a summary of the loaded dataset."""
        histologies = await self._ensure_histologies()
        cohorts = {h.cohort for h in histologies if h.cohort}
        types = {h.short_histology for h in histologies if h.short_histology}
        return {
            "source": DataSource.OPENPBTA.value,
            "total_samples": len(histologies),
            "cohorts": sorted(cohorts),
            "histology_types": sorted(types),
            "is_pediatric": True,
        }
