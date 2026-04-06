"""
High-level ClinGen adapter for RareOncoGraph.

Provides methods for querying gene-disease validity, dosage sensitivity,
and somatic clinical actionability from ClinGen. Returns canonical
RareOncoGraph :class:`EvidenceStatement` objects.
"""

from __future__ import annotations

import logging
from typing import Optional, Sequence

from rareoncograph.adapters.evidence.clingen.client import ClinGenClient
from rareoncograph.adapters.evidence.clingen.models import (
    ClinGenDosage,
    ClinGenGeneValidity,
    ClinGenSomaticActionability,
    GeneValidityClassification,
    SomaticActionabilityTier,
)
from rareoncograph.adapters.evidence.clingen.somatic import (
    ClinGenSomaticParser,
    SomaticScoringResult,
)
from rareoncograph.constants import (
    AMPTier,
    DataSource,
    EvidenceDirection,
    EvidenceTier,
)
from rareoncograph.exceptions import AdapterError
from rareoncograph.types import EvidenceStatement, GeneSymbol

logger = logging.getLogger(__name__)

# ── Validity → EvidenceTier ──────────────────────────────────────────────────

_VALIDITY_TO_TIER: dict[GeneValidityClassification, EvidenceTier] = {
    GeneValidityClassification.DEFINITIVE: EvidenceTier.CURATED_DIRECT,
    GeneValidityClassification.STRONG: EvidenceTier.CURATED_DIRECT,
    GeneValidityClassification.MODERATE: EvidenceTier.LITERATURE_DIRECT,
    GeneValidityClassification.LIMITED: EvidenceTier.LITERATURE_DONOR,
    GeneValidityClassification.DISPUTED: EvidenceTier.INSUFFICIENT,
    GeneValidityClassification.REFUTED: EvidenceTier.INSUFFICIENT,
    GeneValidityClassification.NO_KNOWN_DISEASE_RELATIONSHIP: EvidenceTier.INSUFFICIENT,
    GeneValidityClassification.ANIMAL_MODEL_ONLY: EvidenceTier.PRECLINICAL_DIRECT,
}

_VALIDITY_TO_AMP: dict[GeneValidityClassification, Optional[AMPTier]] = {
    GeneValidityClassification.DEFINITIVE: AMPTier.TIER_IA,
    GeneValidityClassification.STRONG: AMPTier.TIER_IB,
    GeneValidityClassification.MODERATE: AMPTier.TIER_IIC,
    GeneValidityClassification.LIMITED: AMPTier.TIER_IID,
}


class ClinGenAdapter:
    """High-level ClinGen adapter for querying gene-disease evidence.

    Parameters
    ----------
    client:
        Low-level :class:`ClinGenClient`.  Created with defaults if ``None``.
    """

    def __init__(self, client: Optional[ClinGenClient] = None) -> None:
        self._client = client or ClinGenClient()
        self._somatic_parser = ClinGenSomaticParser()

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
    # Gene-Disease Validity
    # ------------------------------------------------------------------

    async def fetch_gene_validity(
        self,
        gene_symbol: GeneSymbol,
        disease: Optional[str] = None,
    ) -> list[EvidenceStatement]:
        """Fetch gene-disease validity curations as EvidenceStatements.

        Parameters
        ----------
        gene_symbol:
            HGNC gene symbol.
        disease:
            Optional disease name filter.
        """
        records = await self._client.fetch_gene_validity(
            gene_symbol=gene_symbol,
            disease=disease,
        )
        return [_transform_validity(r) for r in records]

    # ------------------------------------------------------------------
    # Dosage Sensitivity
    # ------------------------------------------------------------------

    async def fetch_dosage_sensitivity(
        self,
        gene_symbol: GeneSymbol,
    ) -> list[EvidenceStatement]:
        """Fetch dosage sensitivity data as EvidenceStatements."""
        records = await self._client.fetch_dosage_sensitivity(gene_symbol=gene_symbol)
        return [_transform_dosage(r) for r in records]

    # ------------------------------------------------------------------
    # Somatic Clinical Actionability
    # ------------------------------------------------------------------

    async def fetch_somatic_actionability(
        self,
        gene_symbol: Optional[GeneSymbol] = None,
        disease: Optional[str] = None,
        min_tier: SomaticActionabilityTier = SomaticActionabilityTier.TIER_3,
    ) -> list[EvidenceStatement]:
        """Fetch somatic clinical actionability as EvidenceStatements.

        Parameters
        ----------
        gene_symbol:
            Filter by gene.
        disease:
            Filter by disease.
        min_tier:
            Minimum actionability tier to include.
        """
        records = await self._client.fetch_somatic_actionability(
            gene_symbol=gene_symbol,
            disease=disease,
        )
        scored = self._somatic_parser.score_batch(records)
        filtered = self._somatic_parser.filter_actionable(scored, min_tier=min_tier)
        return [_transform_somatic(s) for s in filtered]

    # ------------------------------------------------------------------
    # Combined query
    # ------------------------------------------------------------------

    async def fetch_all_evidence_for_gene(
        self,
        gene_symbol: GeneSymbol,
    ) -> list[EvidenceStatement]:
        """Fetch all ClinGen evidence for a gene (validity + dosage + somatic)."""
        validity = await self.fetch_gene_validity(gene_symbol)
        dosage = await self.fetch_dosage_sensitivity(gene_symbol)
        somatic = await self.fetch_somatic_actionability(gene_symbol=gene_symbol)
        combined = validity + dosage + somatic
        logger.info(
            "ClinGen: %d total evidence statements for %s "
            "(validity=%d, dosage=%d, somatic=%d)",
            len(combined), gene_symbol, len(validity), len(dosage), len(somatic),
        )
        return combined


# ── Transformers ─────────────────────────────────────────────────────────────

def _transform_validity(record: ClinGenGeneValidity) -> EvidenceStatement:
    tier = _VALIDITY_TO_TIER.get(record.classification, EvidenceTier.INSUFFICIENT)
    amp = _VALIDITY_TO_AMP.get(record.classification)

    return EvidenceStatement(
        source=DataSource.CLINGEN,
        source_id=record.report_url or f"validity:{record.gene_symbol}:{record.disease_name}",
        disease=record.disease_name,
        disease_code=record.disease_id,
        gene=record.gene_symbol,
        evidence_type="gene-disease validity",
        evidence_level=record.classification.value,
        tier=tier,
        amp_tier=amp,
        clinical_significance=record.classification.value,
        description=(
            f"ClinGen gene-disease validity: {record.gene_symbol} – "
            f"{record.disease_name} ({record.classification.value}). "
            f"MOI: {record.mode_of_inheritance}. GCEP: {record.gcep}."
        ),
        status="accepted",
    )


def _transform_dosage(record: ClinGenDosage) -> EvidenceStatement:
    hi = record.haploinsufficiency_score or "0"
    ts = record.triplosensitivity_score or "0"
    has_evidence = hi not in ("0", "") or ts not in ("0", "")

    tier = EvidenceTier.CURATED_DIRECT if has_evidence else EvidenceTier.INSUFFICIENT

    return EvidenceStatement(
        source=DataSource.CLINGEN,
        source_id=record.report_url or f"dosage:{record.gene_symbol}",
        gene=record.gene_symbol,
        evidence_type="dosage sensitivity",
        evidence_level=f"HI:{hi}, TS:{ts}",
        tier=tier,
        clinical_significance=f"Haploinsufficiency: {hi}, Triplosensitivity: {ts}",
        description=(
            f"ClinGen dosage sensitivity for {record.gene_symbol}. "
            f"HI score: {hi} – {record.haploinsufficiency_description}. "
            f"TS score: {ts} – {record.triplosensitivity_description}."
        ),
        status="accepted",
    )


def _transform_somatic(result: SomaticScoringResult) -> EvidenceStatement:
    return EvidenceStatement(
        source=DataSource.CLINGEN,
        source_id=f"somatic:{result.gene_symbol}:{result.disease_name}",
        disease=result.disease_name,
        gene=result.gene_symbol,
        evidence_type="somatic actionability",
        evidence_level=result.tier.value,
        tier=result.evidence_tier,
        amp_tier=result.amp_tier,
        drugs=result.therapies,
        clinical_significance=result.category.value,
        description=(
            f"ClinGen somatic actionability: {result.gene_symbol} in "
            f"{result.disease_name}. {result.tier.value} "
            f"(composite score: {result.composite_score:.2f}). "
            f"{result.notes}"
        ),
        status="accepted",
    )
