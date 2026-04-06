"""
High-level ClinVar adapter for RareOncoGraph.

Wraps :class:`ClinVarClient` with convenience methods for variant
pathogenicity lookup. Returns canonical :class:`EvidenceStatement`
objects with ClinVar review-status–derived tiers.
"""

from __future__ import annotations

import logging
from typing import Optional, Sequence

from rareoncograph.adapters.evidence.clinvar.client import ClinVarClient
from rareoncograph.adapters.evidence.clinvar.models import (
    ClinicalSignificance,
    ClinVarVariant,
    ReviewStatus,
    star_rating_for,
)
from rareoncograph.adapters.evidence.clinvar.parser import ClinVarParser
from rareoncograph.constants import (
    AMPTier,
    DataSource,
    EvidenceDirection,
    EvidenceTier,
)
from rareoncograph.exceptions import AdapterError
from rareoncograph.types import EvidenceStatement, GeneSymbol

logger = logging.getLogger(__name__)


# ── Significance → EvidenceDirection ─────────────────────────────────────────

_SIG_TO_DIRECTION: dict[ClinicalSignificance, EvidenceDirection] = {
    ClinicalSignificance.PATHOGENIC: EvidenceDirection.PREDISPOSING,
    ClinicalSignificance.LIKELY_PATHOGENIC: EvidenceDirection.PREDISPOSING,
    ClinicalSignificance.BENIGN: EvidenceDirection.UNCERTAIN,
    ClinicalSignificance.LIKELY_BENIGN: EvidenceDirection.UNCERTAIN,
    ClinicalSignificance.UNCERTAIN_SIGNIFICANCE: EvidenceDirection.UNCERTAIN,
    ClinicalSignificance.DRUG_RESPONSE: EvidenceDirection.SUPPORTS_SENSITIVITY,
    ClinicalSignificance.RISK_FACTOR: EvidenceDirection.ONCOGENIC,
    ClinicalSignificance.PROTECTIVE: EvidenceDirection.SUPPORTS_SENSITIVITY,
}

# ── Review status → EvidenceTier ─────────────────────────────────────────────

_REVIEW_TO_TIER: dict[int, EvidenceTier] = {
    4: EvidenceTier.CURATED_DIRECT,   # practice guideline
    3: EvidenceTier.CURATED_DIRECT,   # expert panel
    2: EvidenceTier.CURATED_DIRECT,   # multiple submitters
    1: EvidenceTier.LITERATURE_DIRECT, # single submitter / conflicting
    0: EvidenceTier.INSUFFICIENT,
}

_STARS_TO_AMP: dict[int, AMPTier] = {
    4: AMPTier.TIER_IA,
    3: AMPTier.TIER_IB,
    2: AMPTier.TIER_IIC,
    1: AMPTier.TIER_IID,
}


class ClinVarAdapter:
    """High-level ClinVar adapter for variant pathogenicity classification.

    Parameters
    ----------
    client:
        Low-level :class:`ClinVarClient`.  Created with defaults if ``None``.
    """

    def __init__(self, client: Optional[ClinVarClient] = None) -> None:
        self._client = client or ClinVarClient()
        self._parser = ClinVarParser()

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
    # Pathogenicity lookup
    # ------------------------------------------------------------------

    async def fetch_variant_pathogenicity(
        self,
        gene_symbol: GeneSymbol,
        variant_name: Optional[str] = None,
        *,
        min_stars: int = 0,
    ) -> list[EvidenceStatement]:
        """Fetch ClinVar pathogenicity classifications for a gene/variant.

        Parameters
        ----------
        gene_symbol:
            HGNC gene symbol.
        variant_name:
            Optional variant name or HGVS expression.
        min_stars:
            Minimum ClinVar star rating (0–4) to include.
        """
        summaries = await self._client.search_and_fetch(
            gene=gene_symbol,
            variant=variant_name,
        )
        variants = self._parser.parse_summary_records(summaries)

        if min_stars > 0:
            variants = [v for v in variants if v.overall_star_rating >= min_stars]

        return [_transform_variant(v) for v in variants]

    async def fetch_pathogenic_variants(
        self,
        gene_symbol: GeneSymbol,
        *,
        min_stars: int = 1,
    ) -> list[EvidenceStatement]:
        """Fetch only pathogenic/likely-pathogenic variants for a gene."""
        summaries = await self._client.search_and_fetch(
            gene=gene_symbol,
            significance="pathogenic",
        )
        variants = self._parser.parse_summary_records(summaries)
        variants = [v for v in variants if v.overall_star_rating >= min_stars]

        pathogenic_sigs = {
            ClinicalSignificance.PATHOGENIC,
            ClinicalSignificance.LIKELY_PATHOGENIC,
            ClinicalSignificance.PATHOGENIC_LOW_PENETRANCE,
            ClinicalSignificance.LIKELY_PATHOGENIC_LOW_PENETRANCE,
        }
        variants = [v for v in variants if v.overall_significance in pathogenic_sigs]
        return [_transform_variant(v) for v in variants]

    async def fetch_by_disease(
        self,
        disease_name: str,
        *,
        gene_symbol: Optional[GeneSymbol] = None,
        min_stars: int = 0,
    ) -> list[EvidenceStatement]:
        """Fetch ClinVar variants associated with a disease."""
        summaries = await self._client.search_and_fetch(
            gene=gene_symbol,
            disease=disease_name,
        )
        variants = self._parser.parse_summary_records(summaries)
        if min_stars > 0:
            variants = [v for v in variants if v.overall_star_rating >= min_stars]
        return [_transform_variant(v) for v in variants]

    async def fetch_drug_response_variants(
        self,
        gene_symbol: GeneSymbol,
    ) -> list[EvidenceStatement]:
        """Fetch variants annotated as drug-response in ClinVar."""
        summaries = await self._client.search_and_fetch(
            gene=gene_symbol,
            significance="drug response",
        )
        variants = self._parser.parse_summary_records(summaries)
        return [_transform_variant(v) for v in variants]

    async def fetch_all_evidence_for_gene(
        self,
        gene_symbol: GeneSymbol,
        *,
        min_stars: int = 0,
    ) -> list[EvidenceStatement]:
        """Fetch all ClinVar evidence for a gene."""
        return await self.fetch_variant_pathogenicity(
            gene_symbol, min_stars=min_stars,
        )


# ── Transformer ──────────────────────────────────────────────────────────────

def _transform_variant(variant: ClinVarVariant) -> EvidenceStatement:
    """Transform a ClinVarVariant into an EvidenceStatement."""
    stars = variant.overall_star_rating
    tier = _REVIEW_TO_TIER.get(stars, EvidenceTier.INSUFFICIENT)
    amp = _STARS_TO_AMP.get(stars)
    direction = _SIG_TO_DIRECTION.get(
        variant.overall_significance, EvidenceDirection.UNCERTAIN,
    )

    disease_names: list[str] = []
    disease_codes: list[str] = []
    for assertion in variant.assertions:
        for cond in assertion.conditions:
            if cond.name:
                disease_names.append(cond.name)
            if cond.medgen_id:
                disease_codes.append(cond.medgen_id)
            elif cond.omim_id:
                disease_codes.append(cond.omim_id)

    disease = "; ".join(dict.fromkeys(disease_names))  # deduplicate preserving order
    disease_code = disease_codes[0] if disease_codes else None

    variant_display = variant.name or variant.hgvs_coding or variant.hgvs_protein or ""

    return EvidenceStatement(
        source=DataSource.CLINVAR,
        source_id=str(variant.variation_id),
        disease=disease,
        disease_code=disease_code,
        gene=variant.gene_symbol or "",
        variant=variant_display,
        evidence_type="pathogenicity",
        evidence_direction=direction,
        evidence_level=f"{stars}-star",
        amp_tier=amp,
        tier=tier,
        clinical_significance=variant.overall_significance.value,
        description=(
            f"ClinVar {variant.overall_significance.value} "
            f"({variant.overall_review_status.value}, "
            f"{stars} stars, {variant.total_submissions} submissions)"
        ),
        rating=stars,
        status="accepted",
    )
