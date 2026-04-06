"""
High-level St. Jude Cloud adapter for RareOncoGraph.

Provides disease-centric access to pediatric cancer genomic data from
St. Jude Cloud PeCan, including somatic mutations, structural variants,
gene expression, and clinical annotations.  Results are translated into
core RareOncoGraph types for direct knowledge-graph ingestion.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Sequence

from rareoncograph.adapters.pediatric.stjude.client import StJudeClient
from rareoncograph.adapters.pediatric.stjude.models import (
    StJudeClinical,
    StJudeExpression,
    StJudeSample,
    StJudeStudy,
    StJudeVariant,
)
from rareoncograph.adapters.pediatric.stjude.transformers import StJudeTransformer
from rareoncograph.constants import DataSource
from rareoncograph.exceptions import AdapterError, DataTransformError
from rareoncograph.types import CaseInput, FusionInfo, VariantInfo

logger = logging.getLogger(__name__)

# Common pediatric diagnoses supported by St. Jude
PEDIATRIC_DIAGNOSES: set[str] = {
    "neuroblastoma",
    "medulloblastoma",
    "ependymoma",
    "acute lymphoblastic leukemia",
    "acute myeloid leukemia",
    "osteosarcoma",
    "ewing sarcoma",
    "rhabdomyosarcoma",
    "wilms tumor",
    "retinoblastoma",
    "hepatoblastoma",
    "glioma",
    "diffuse intrinsic pontine glioma",
    "atypical teratoid rhabdoid tumor",
    "craniopharyngioma",
    "non-hodgkin lymphoma",
    "hodgkin lymphoma",
}


class StJudeAdapter:
    """High-level adapter for St. Jude Cloud PeCan data.

    Wraps :class:`StJudeClient` with caching, disease-centric queries,
    and data transformation to RareOncoGraph types.

    Parameters
    ----------
    client:
        Underlying :class:`StJudeClient`.  A default instance is
        created when *None*.
    """

    def __init__(self, client: Optional[StJudeClient] = None) -> None:
        self._client = client or StJudeClient()
        self._transformer = StJudeTransformer()
        self._sample_cache: dict[str, list[StJudeSample]] = {}
        self._clinical_cache: dict[str, StJudeClinical] = {}

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def connect(self) -> None:
        """Initialise the underlying client."""
        await self._client.connect()

    async def disconnect(self) -> None:
        """Tear down the underlying client."""
        self._sample_cache.clear()
        self._clinical_cache.clear()
        await self._client.disconnect()

    async def health_check(self) -> bool:
        """Verify connectivity to St. Jude PeCan."""
        return await self._client.health_check()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _load_samples(self, disease: str) -> list[StJudeSample]:
        """Fetch and cache samples for a disease string."""
        key = disease.lower().strip()
        if key not in self._sample_cache:
            self._sample_cache[key] = await self._client.get_all_samples(
                disease=disease
            )
        return self._sample_cache[key]

    async def _load_clinical_map(
        self, subject_ids: Sequence[str]
    ) -> dict[str, StJudeClinical]:
        """Fetch clinical records and index by subject_id."""
        missing = [sid for sid in subject_ids if sid not in self._clinical_cache]
        if missing:
            records = await self._client.get_clinical(subject_ids=missing)
            for r in records:
                self._clinical_cache[r.subject_id] = r
        return {sid: self._clinical_cache[sid] for sid in subject_ids if sid in self._clinical_cache}

    # ------------------------------------------------------------------
    # Disease-centric queries
    # ------------------------------------------------------------------

    async def get_cases(
        self,
        disease: str,
        *,
        include_variants: bool = False,
        max_samples: int = 2000,
    ) -> list[CaseInput]:
        """Fetch paediatric cases for a diagnosis, optionally with variants.

        Parameters
        ----------
        disease:
            Diagnosis string (e.g. ``"neuroblastoma"``).
        include_variants:
            When *True*, also fetch somatic variants for each sample
            and attach them to the :class:`CaseInput`.
        max_samples:
            Cap on number of samples to process.
        """
        samples = await self._load_samples(disease)
        samples = samples[:max_samples]
        if not samples:
            logger.warning("StJudeAdapter: no samples for disease '%s'", disease)
            return []

        subject_ids = list({s.subject_id for s in samples if s.subject_id})
        clinical_map = await self._load_clinical_map(subject_ids)

        variants_map: dict[str, list[StJudeVariant]] = {}
        if include_variants:
            sample_ids = [s.sample_id for s in samples]
            all_vars = await self._client.get_variants(sample_ids)
            for v in all_vars:
                variants_map.setdefault(v.sample_id, []).append(v)

        return self._transformer.samples_to_case_inputs(
            samples, clinical_map=clinical_map, variants_map=variants_map
        )

    async def get_mutations(
        self,
        disease: str,
        *,
        gene_symbols: Optional[list[str]] = None,
        max_samples: int = 2000,
    ) -> list[VariantInfo]:
        """Fetch somatic mutations for a paediatric disease.

        Parameters
        ----------
        disease:
            Diagnosis string.
        gene_symbols:
            Optional gene-level filter.
        max_samples:
            Cap on number of samples to query.
        """
        samples = await self._load_samples(disease)
        sample_ids = [s.sample_id for s in samples[:max_samples]]
        if not sample_ids:
            logger.warning("StJudeAdapter: no samples for disease '%s'", disease)
            return []

        raw_variants = await self._client.get_variants(
            sample_ids, gene_symbols=gene_symbols
        )
        return self._transformer.variants_to_variant_infos(raw_variants)

    async def get_fusions(
        self,
        disease: str,
        *,
        gene_symbols: Optional[list[str]] = None,
        max_samples: int = 2000,
    ) -> list[FusionInfo]:
        """Fetch structural variant fusions for a paediatric disease."""
        samples = await self._load_samples(disease)
        sample_ids = [s.sample_id for s in samples[:max_samples]]
        if not sample_ids:
            return []

        raw_svs = await self._client.get_structural_variants(
            sample_ids, gene_symbols=gene_symbols
        )
        return self._transformer.svs_to_fusions(raw_svs)

    async def get_expression_outliers(
        self,
        disease: str,
        *,
        gene_symbols: Optional[list[str]] = None,
        z_threshold: float = 2.0,
        max_samples: int = 500,
    ) -> list[StJudeExpression]:
        """Fetch expression outliers for a disease.

        Parameters
        ----------
        disease:
            Diagnosis string.
        gene_symbols:
            Optional gene filter.
        z_threshold:
            Absolute z-score threshold for outlier classification.
        max_samples:
            Cap on samples (expression queries are heavy).
        """
        samples = await self._load_samples(disease)
        sample_ids = [
            s.sample_id for s in samples[:max_samples]
            if s.sequencing_type and "RNA" in s.sequencing_type.upper()
        ]
        if not sample_ids:
            logger.info("StJudeAdapter: no RNA-Seq samples for '%s'", disease)
            return []

        raw_expr = await self._client.get_expression(
            sample_ids, gene_symbols=gene_symbols, outliers_only=True
        )
        return self._transformer.filter_expression_outliers(raw_expr, z_threshold=z_threshold)

    async def list_studies(self) -> list[StJudeStudy]:
        """Return metadata about all available St. Jude Cloud studies."""
        return await self._client.get_studies()

    async def get_available_diagnoses(self) -> list[str]:
        """Return distinct diagnosis strings from PeCan."""
        raw = await self._client.get_diagnoses()
        return [d.get("name", d.get("diagnosis", "")) for d in raw if isinstance(d, dict)]

    async def get_cases_multi_disease(
        self,
        diseases: Sequence[str],
        *,
        include_variants: bool = False,
        max_samples_per_disease: int = 500,
    ) -> dict[str, list[CaseInput]]:
        """Fetch cases across multiple paediatric diseases.

        Returns a dict mapping disease name → list of CaseInputs.
        """
        result: dict[str, list[CaseInput]] = {}
        for disease in diseases:
            try:
                cases = await self.get_cases(
                    disease,
                    include_variants=include_variants,
                    max_samples=max_samples_per_disease,
                )
                result[disease] = cases
            except Exception:
                logger.error(
                    "StJudeAdapter: failed to fetch cases for '%s'", disease,
                    exc_info=True,
                )
                result[disease] = []
        total = sum(len(v) for v in result.values())
        logger.info(
            "StJudeAdapter: fetched %d total cases across %d diseases",
            total, len(diseases),
        )
        return result
