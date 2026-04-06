"""
High-level OpenPedCan adapter for RareOncoGraph.

Provides cross-cohort access to pediatric cancer data aggregated by the
OpenPedCan project, covering CBTTC, PNOC, GMKF, and TARGET cohorts.
All data are translated to RareOncoGraph core types for knowledge-graph
ingestion.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Sequence

from rareoncograph.adapters.pediatric.openpedcan.loader import (
    OpenPedCanLoader,
    SUPPORTED_COHORTS,
)
from rareoncograph.adapters.pediatric.openpedcan.models import (
    PedCanExpression,
    PedCanFusion,
    PedCanMutation,
    PedCanSample,
)
from rareoncograph.adapters.pediatric.openpedcan.transformers import OpenPedCanTransformer
from rareoncograph.constants import DataSource
from rareoncograph.exceptions import AdapterError
from rareoncograph.types import CaseInput, FusionInfo, VariantInfo

logger = logging.getLogger(__name__)


class OpenPedCanAdapter:
    """High-level adapter for the OpenPedCan multi-cohort dataset.

    Wraps :class:`OpenPedCanLoader` with in-memory caching and
    cross-cohort filtering.

    Parameters
    ----------
    loader:
        Underlying data loader.  Default created when *None*.
    preload:
        Pre-load sample metadata during :meth:`connect`.
    """

    def __init__(
        self,
        loader: Optional[OpenPedCanLoader] = None,
        preload: bool = False,
    ) -> None:
        self._loader = loader or OpenPedCanLoader()
        self._transformer = OpenPedCanTransformer()
        self._preload = preload

        self._sample_cache: Optional[list[PedCanSample]] = None
        self._mutation_cache: Optional[list[PedCanMutation]] = None
        self._fusion_cache: Optional[list[PedCanFusion]] = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def connect(self) -> None:
        """Open the loader and optionally pre-load data."""
        await self._loader.open()
        if self._preload:
            await self._ensure_samples()
        logger.info("OpenPedCanAdapter connected")

    async def disconnect(self) -> None:
        """Release resources and clear caches."""
        self._sample_cache = None
        self._mutation_cache = None
        self._fusion_cache = None
        await self._loader.close()
        logger.info("OpenPedCanAdapter disconnected")

    # ------------------------------------------------------------------
    # Cache helpers
    # ------------------------------------------------------------------

    async def _ensure_samples(self) -> list[PedCanSample]:
        if self._sample_cache is None:
            self._sample_cache = await self._loader.load_samples()
        return self._sample_cache

    async def _ensure_mutations(self) -> list[PedCanMutation]:
        if self._mutation_cache is None:
            self._mutation_cache = await self._loader.load_mutations()
        return self._mutation_cache

    async def _ensure_fusions(self) -> list[PedCanFusion]:
        if self._fusion_cache is None:
            self._fusion_cache = await self._loader.load_fusions()
        return self._fusion_cache

    # ------------------------------------------------------------------
    # Filtering
    # ------------------------------------------------------------------

    @staticmethod
    def _matches_cohort(s: PedCanSample, cohort: str) -> bool:
        return (s.cohort or "").upper() == cohort.upper()

    @staticmethod
    def _matches_cancer_group(s: PedCanSample, cancer_group: str) -> bool:
        return cancer_group.lower() in (s.cancer_group or "").lower()

    @staticmethod
    def _matches_histology(s: PedCanSample, histology: str) -> bool:
        term = histology.lower()
        fields = [
            s.short_histology,
            s.broad_histology,
            s.integrated_diagnosis,
            s.pathology_diagnosis,
            s.cancer_group,
        ]
        return any(term in (f or "").lower() for f in fields)

    def _filter_samples(
        self,
        samples: list[PedCanSample],
        *,
        cohort: Optional[str] = None,
        cancer_group: Optional[str] = None,
        histology: Optional[str] = None,
    ) -> list[PedCanSample]:
        result = samples
        if cohort:
            result = [s for s in result if self._matches_cohort(s, cohort)]
        if cancer_group:
            result = [s for s in result if self._matches_cancer_group(s, cancer_group)]
        if histology:
            result = [s for s in result if self._matches_histology(s, histology)]
        return result

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def get_samples(
        self,
        *,
        cohort: Optional[str] = None,
        cancer_group: Optional[str] = None,
        histology: Optional[str] = None,
    ) -> list[PedCanSample]:
        """Return samples, optionally filtered by cohort/cancer group/histology."""
        all_s = await self._ensure_samples()
        return self._filter_samples(
            all_s, cohort=cohort, cancer_group=cancer_group, histology=histology
        )

    async def get_cases(
        self,
        *,
        cohort: Optional[str] = None,
        cancer_group: Optional[str] = None,
        histology: Optional[str] = None,
        include_mutations: bool = False,
        include_fusions: bool = False,
        max_cases: int = 5000,
    ) -> list[CaseInput]:
        """Fetch cases as RareOncoGraph CaseInputs.

        Parameters
        ----------
        cohort:
            Filter by cohort name (CBTTC, TARGET, etc.).
        cancer_group:
            Substring match on cancer_group field.
        histology:
            Substring match across histology fields.
        include_mutations:
            Attach somatic mutations.
        include_fusions:
            Attach gene fusions.
        max_cases:
            Maximum cases to return.
        """
        samples = await self.get_samples(
            cohort=cohort, cancer_group=cancer_group, histology=histology
        )
        samples = samples[:max_cases]
        if not samples:
            logger.warning("OpenPedCanAdapter: no samples match filters")
            return []

        sample_ids = {s.sample_id for s in samples}

        mutations_map: dict[str, list[PedCanMutation]] = {}
        fusions_map: dict[str, list[PedCanFusion]] = {}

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

        return self._transformer.samples_to_case_inputs(
            samples, mutations_map=mutations_map, fusions_map=fusions_map
        )

    async def get_mutations(
        self,
        *,
        cohort: Optional[str] = None,
        cancer_group: Optional[str] = None,
        gene_symbols: Optional[list[str]] = None,
    ) -> list[VariantInfo]:
        """Fetch mutations as VariantInfo, filtered by cohort/cancer group/gene."""
        samples = await self.get_samples(cohort=cohort, cancer_group=cancer_group)
        sample_ids = {s.sample_id for s in samples} or None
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
        cohort: Optional[str] = None,
        cancer_group: Optional[str] = None,
    ) -> list[FusionInfo]:
        """Fetch fusions as FusionInfo for a cohort/cancer group."""
        samples = await self.get_samples(cohort=cohort, cancer_group=cancer_group)
        sample_ids = {s.sample_id for s in samples} or None

        all_fusions = await self._ensure_fusions()
        filtered = [
            f for f in all_fusions
            if sample_ids is None or f.sample_id in sample_ids
        ]
        return self._transformer.fusions_to_fusion_infos(filtered)

    async def get_expression(
        self,
        *,
        sample_ids: Optional[set[str]] = None,
        gene_symbols: Optional[set[str]] = None,
        max_rows: Optional[int] = 50000,
    ) -> list[PedCanExpression]:
        """Load gene expression data with filters."""
        return await self._loader.load_expression(
            sample_ids=sample_ids,
            gene_symbols=gene_symbols,
            max_rows=max_rows,
        )

    async def list_cohorts(self) -> list[str]:
        """Return distinct cohort names in the dataset."""
        samples = await self._ensure_samples()
        return sorted({s.cohort for s in samples if s.cohort})

    async def list_cancer_groups(self) -> list[str]:
        """Return distinct cancer_group values."""
        samples = await self._ensure_samples()
        return sorted({s.cancer_group for s in samples if s.cancer_group})

    async def list_histology_types(self) -> list[str]:
        """Return distinct short_histology values."""
        samples = await self._ensure_samples()
        return sorted({s.short_histology for s in samples if s.short_histology})

    async def cohort_summary(self) -> dict[str, dict[str, Any]]:
        """Return per-cohort summary statistics."""
        samples = await self._ensure_samples()
        summary: dict[str, dict[str, Any]] = {}
        for s in samples:
            cohort = s.cohort or "unknown"
            if cohort not in summary:
                summary[cohort] = {
                    "sample_count": 0,
                    "cancer_groups": set(),
                    "histology_types": set(),
                }
            summary[cohort]["sample_count"] += 1
            if s.cancer_group:
                summary[cohort]["cancer_groups"].add(s.cancer_group)
            if s.short_histology:
                summary[cohort]["histology_types"].add(s.short_histology)
        # Convert sets to sorted lists for serialization
        for stats in summary.values():
            stats["cancer_groups"] = sorted(stats["cancer_groups"])
            stats["histology_types"] = sorted(stats["histology_types"])
        return summary

    async def cross_cohort_cases(
        self,
        cohorts: Sequence[str],
        *,
        cancer_group: Optional[str] = None,
        max_per_cohort: int = 1000,
    ) -> dict[str, list[CaseInput]]:
        """Fetch cases across specific cohorts.

        Returns a dict mapping cohort name → list of CaseInputs.
        """
        result: dict[str, list[CaseInput]] = {}
        for cohort in cohorts:
            try:
                cases = await self.get_cases(
                    cohort=cohort,
                    cancer_group=cancer_group,
                    max_cases=max_per_cohort,
                )
                result[cohort] = cases
            except Exception:
                logger.error(
                    "OpenPedCanAdapter: failed to load cohort '%s'", cohort,
                    exc_info=True,
                )
                result[cohort] = []
        total = sum(len(v) for v in result.values())
        logger.info(
            "OpenPedCanAdapter: fetched %d cases across %d cohorts",
            total, len(cohorts),
        )
        return result
