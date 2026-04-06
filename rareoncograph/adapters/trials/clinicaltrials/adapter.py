"""
High-level ClinicalTrials.gov adapter for RareOncoGraph.

Wraps :class:`ClinicalTrialsClient` with convenience methods for searching
trials by disease, gene/biomarker, drug, finding rare cancer trials, and
extracting structured eligibility criteria.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Optional, Sequence

from rareoncograph.adapters.trials.clinicaltrials.client import ClinicalTrialsClient
from rareoncograph.adapters.trials.clinicaltrials.models import (
    CTEligibility,
    CTPhase,
    CTSearchResult,
    CTStatus,
    CTStudy,
)
from rareoncograph.adapters.trials.clinicaltrials.query_builder import CTQueryBuilder
from rareoncograph.constants import DataSource
from rareoncograph.exceptions import AdapterError

logger = logging.getLogger(__name__)

# Statuses that indicate a trial is actively enrolling
_ACTIVE_STATUSES = [
    CTStatus.RECRUITING.value,
    CTStatus.NOT_YET_RECRUITING.value,
    CTStatus.ENROLLING_BY_INVITATION.value,
]


class ClinicalTrialsAdapter:
    """High-level ClinicalTrials.gov adapter for rare cancer trial discovery.

    Provides convenience methods for searching trials by disease,
    gene/biomarker, drug name, finding rare cancer trials, and
    extracting structured eligibility criteria.

    Parameters
    ----------
    client:
        Low-level :class:`ClinicalTrialsClient`. Created with defaults if ``None``.
    """

    def __init__(self, client: Optional[ClinicalTrialsClient] = None) -> None:
        self._client = client or ClinicalTrialsClient()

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
    # Disease-based search
    # ------------------------------------------------------------------

    async def search_by_disease(
        self,
        disease: str,
        recruiting_only: bool = True,
        max_results: int = 100,
    ) -> CTSearchResult:
        """Search for trials by disease name or condition."""
        status = _ACTIVE_STATUSES if recruiting_only else None
        return await self._client.search_studies(
            condition=disease,
            status=status,
            page_size=min(max_results, 100),
        )

    async def search_rare_cancer_trials(
        self,
        disease: str,
        recruiting_only: bool = True,
        include_basket: bool = True,
        max_results: int = 200,
    ) -> list[CTStudy]:
        """Search for trials relevant to a rare cancer.

        Performs multiple searches: exact disease, basket trials,
        biomarker-driven trials, and rare disease designations.
        """
        all_studies: dict[str, CTStudy] = {}

        # Direct disease search
        result = await self._client.search_studies(
            condition=disease,
            status=_ACTIVE_STATUSES if recruiting_only else None,
            page_size=100,
        )
        for s in result.studies:
            all_studies[s.nct_id] = s

        # Search with "rare" qualifier
        rare_result = await self._client.search_studies(
            query_term=f"{disease} rare",
            status=_ACTIVE_STATUSES if recruiting_only else None,
            page_size=50,
        )
        for s in rare_result.studies:
            all_studies[s.nct_id] = s

        # Basket / umbrella trial search
        if include_basket:
            for term in ["basket trial", "umbrella trial", "platform trial"]:
                basket_result = await self._client.search_studies(
                    query_term=f"{disease} {term}",
                    status=_ACTIVE_STATUSES if recruiting_only else None,
                    page_size=20,
                )
                for s in basket_result.studies:
                    all_studies[s.nct_id] = s

        # Mark rare disease trials
        studies = list(all_studies.values())
        for study in studies:
            study.is_rare_disease_trial = self._is_rare_disease_trial(study, disease)

        studies.sort(key=lambda s: (not s.is_rare_disease_trial, s.nct_id))
        logger.info(
            "Found %d trials for rare cancer: %s", len(studies), disease,
        )
        return studies[:max_results]

    # ------------------------------------------------------------------
    # Biomarker-driven search
    # ------------------------------------------------------------------

    async def search_by_biomarker(
        self,
        gene_symbol: str,
        variant: Optional[str] = None,
        recruiting_only: bool = True,
        max_results: int = 100,
    ) -> CTSearchResult:
        """Search for biomarker-driven trials by gene/variant."""
        query_parts = [gene_symbol]
        if variant:
            query_parts.append(variant)
        query = " ".join(query_parts)

        status = _ACTIVE_STATUSES if recruiting_only else None
        result = await self._client.search_studies(
            query_term=query,
            status=status,
            page_size=min(max_results, 100),
        )

        # Filter to trials that actually mention the gene
        gene_upper = gene_symbol.upper()
        result.studies = [
            s for s in result.studies
            if gene_upper in [b.upper() for b in s.biomarkers_mentioned]
            or gene_upper in [g.upper() for g in s.target_genes]
            or gene_upper in s.brief_title.upper()
            or gene_upper in s.official_title.upper()
        ]
        result.total_count = len(result.studies)

        return result

    async def search_by_drug(
        self,
        drug_name: str,
        disease: Optional[str] = None,
        recruiting_only: bool = True,
        max_results: int = 100,
    ) -> CTSearchResult:
        """Search for trials by drug/intervention name."""
        status = _ACTIVE_STATUSES if recruiting_only else None
        return await self._client.search_studies(
            intervention=drug_name,
            condition=disease,
            status=status,
            page_size=min(max_results, 100),
        )

    # ------------------------------------------------------------------
    # Trial details
    # ------------------------------------------------------------------

    async def get_trial_details(self, nct_id: str) -> CTStudy:
        """Get full details for a specific trial."""
        return await self._client.get_study(nct_id)

    async def get_trial_eligibility(self, nct_id: str) -> Optional[CTEligibility]:
        """Get parsed eligibility criteria for a trial."""
        study = await self._client.get_study(nct_id)
        return study.eligibility

    async def check_biomarker_eligibility(
        self,
        nct_id: str,
        gene_symbol: str,
        variant: Optional[str] = None,
    ) -> dict[str, Any]:
        """Check if a biomarker is mentioned in trial eligibility.

        Returns a structured assessment of whether the gene/variant
        appears in inclusion or exclusion criteria.
        """
        study = await self._client.get_study(nct_id)
        eligibility = study.eligibility
        if not eligibility:
            return {
                "nct_id": nct_id,
                "gene_symbol": gene_symbol,
                "has_eligibility": False,
                "mentioned_in_inclusion": False,
                "mentioned_in_exclusion": False,
            }

        gene_upper = gene_symbol.upper()
        in_inclusion = any(gene_upper in c.upper() for c in eligibility.inclusion_criteria)
        in_exclusion = any(gene_upper in c.upper() for c in eligibility.exclusion_criteria)

        variant_in_inclusion = False
        variant_in_exclusion = False
        if variant:
            variant_upper = variant.upper()
            variant_in_inclusion = any(variant_upper in c.upper() for c in eligibility.inclusion_criteria)
            variant_in_exclusion = any(variant_upper in c.upper() for c in eligibility.exclusion_criteria)

        return {
            "nct_id": nct_id,
            "gene_symbol": gene_symbol,
            "variant": variant,
            "has_eligibility": True,
            "mentioned_in_inclusion": in_inclusion,
            "mentioned_in_exclusion": in_exclusion,
            "variant_in_inclusion": variant_in_inclusion,
            "variant_in_exclusion": variant_in_exclusion,
            "is_biomarker_required": gene_upper in [b.upper() for b in eligibility.biomarker_requirements],
            "accepts_pediatric": eligibility.accepts_pediatric,
        }

    # ------------------------------------------------------------------
    # Aggregation and statistics
    # ------------------------------------------------------------------

    async def get_trial_landscape(
        self,
        disease: str,
        max_results: int = 500,
    ) -> dict[str, Any]:
        """Get an overview of the trial landscape for a disease."""
        studies = await self._client.iter_all_studies(
            condition=disease, max_results=max_results,
        )

        phase_counts: dict[str, int] = {}
        status_counts: dict[str, int] = {}
        intervention_types: dict[str, int] = {}
        biomarkers_seen: dict[str, int] = {}
        sponsors: dict[str, int] = {}

        for study in studies:
            # Phase distribution
            for phase in study.phase:
                phase_counts[phase.value] = phase_counts.get(phase.value, 0) + 1

            # Status distribution
            if study.status:
                status_counts[study.status.value] = status_counts.get(study.status.value, 0) + 1

            # Intervention types
            for intervention in study.interventions:
                if intervention.intervention_type:
                    it = intervention.intervention_type.value
                    intervention_types[it] = intervention_types.get(it, 0) + 1

            # Biomarkers
            for bm in study.biomarkers_mentioned:
                biomarkers_seen[bm] = biomarkers_seen.get(bm, 0) + 1

            # Sponsors
            if study.sponsor:
                sponsors[study.sponsor.name] = sponsors.get(study.sponsor.name, 0) + 1

        recruiting = sum(
            1 for s in studies
            if s.status in (CTStatus.RECRUITING, CTStatus.NOT_YET_RECRUITING)
        )

        return {
            "disease": disease,
            "total_trials": len(studies),
            "actively_recruiting": recruiting,
            "phase_distribution": phase_counts,
            "status_distribution": status_counts,
            "intervention_types": intervention_types,
            "top_biomarkers": dict(
                sorted(biomarkers_seen.items(), key=lambda x: x[1], reverse=True)[:20]
            ),
            "top_sponsors": dict(
                sorted(sponsors.items(), key=lambda x: x[1], reverse=True)[:10]
            ),
            "biomarker_driven_count": sum(1 for s in studies if s.is_biomarker_driven),
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _is_rare_disease_trial(study: CTStudy, disease: str) -> bool:
        """Heuristic to determine if a trial is specifically for a rare disease."""
        disease_lower = disease.lower()
        text = " ".join([
            study.brief_title,
            study.official_title,
            study.brief_summary,
            " ".join(study.conditions),
        ]).lower()

        # Direct disease mention
        if disease_lower in text:
            return True

        # Rare / orphan keywords
        rare_keywords = ["rare", "orphan", "uncommon", "ultra-rare"]
        if any(kw in text for kw in rare_keywords):
            return True

        # Basket trial that might include the disease
        basket_keywords = ["basket", "umbrella", "platform", "histology-agnostic", "tumor-agnostic"]
        if any(kw in text for kw in basket_keywords):
            return True

        return False
