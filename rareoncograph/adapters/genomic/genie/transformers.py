"""
Transform GENIE data models to core RareOncoGraph types.

Bridges :mod:`rareoncograph.adapters.genomic.genie.models` →
:mod:`rareoncograph.types`.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Sequence

from rareoncograph.adapters.genomic.genie.models import (
    GENIEClinicalRecord,
    GENIECNARecord,
    GENIEMutationRecord,
    GENIESample,
)
from rareoncograph.constants import DataSource
from rareoncograph.types import CaseInput, CopyNumberEvent, VariantInfo

logger = logging.getLogger(__name__)

# Mapping from GENIE discrete CNA integer codes to event type strings
_CNA_EVENT_MAP: dict[int, str] = {
    -2: "deletion",
    -1: "loss",
    0: "neutral",
    1: "gain",
    2: "amplification",
}


class GENIETransformer:
    """Stateless transformer from GENIE models to RareOncoGraph types."""

    # ------------------------------------------------------------------
    # Mutations → VariantInfo
    # ------------------------------------------------------------------

    @staticmethod
    def mutation_to_variant(rec: GENIEMutationRecord) -> VariantInfo:
        """Convert a single GENIE mutation record to VariantInfo."""
        name_parts = [rec.gene_symbol, rec.protein_change or rec.mutation_type or ""]
        name = " ".join(p for p in name_parts if p).strip() or rec.gene_symbol

        return VariantInfo(
            name=name,
            gene=rec.gene_symbol,
            hgvs_protein=rec.protein_change,
            variant_type=rec.mutation_type or "",
            consequence=rec.mutation_type or "",
            chromosome=rec.chromosome,
            position=rec.start_position,
            reference=rec.reference_allele,
            alternate=rec.variant_allele,
        )

    @classmethod
    def mutations_to_variants(
        cls, records: Sequence[GENIEMutationRecord]
    ) -> list[VariantInfo]:
        """Batch-convert GENIE mutation records to VariantInfo."""
        variants: list[VariantInfo] = []
        for rec in records:
            try:
                variants.append(cls.mutation_to_variant(rec))
            except Exception:
                logger.debug("Skipping unparseable GENIE mutation", exc_info=True)
        logger.info(
            "GENIE: transformed %d / %d mutations to VariantInfo",
            len(variants), len(records),
        )
        return variants

    # ------------------------------------------------------------------
    # CNA → CopyNumberEvent
    # ------------------------------------------------------------------

    @staticmethod
    def cna_to_copy_number(rec: GENIECNARecord) -> Optional[CopyNumberEvent]:
        """Convert a GENIE discrete CNA record to CopyNumberEvent.

        Returns None for neutral (diploid) entries.
        """
        event_type = _CNA_EVENT_MAP.get(rec.alteration, "neutral")
        if event_type == "neutral":
            return None
        return CopyNumberEvent(
            gene=rec.gene_symbol,
            event_type=event_type,
            copy_number=float(rec.alteration),
            is_focal=False,
        )

    @classmethod
    def cnas_to_copy_number_events(
        cls, records: Sequence[GENIECNARecord]
    ) -> list[CopyNumberEvent]:
        """Batch-convert CNA records, filtering out neutral entries."""
        events: list[CopyNumberEvent] = []
        for rec in records:
            try:
                ev = cls.cna_to_copy_number(rec)
                if ev is not None:
                    events.append(ev)
            except Exception:
                logger.debug("Skipping unparseable GENIE CNA", exc_info=True)
        logger.info(
            "GENIE: transformed %d / %d CNA records to CopyNumberEvent",
            len(events), len(records),
        )
        return events

    # ------------------------------------------------------------------
    # Clinical → CaseInput
    # ------------------------------------------------------------------

    @staticmethod
    def clinical_to_case_input(rec: GENIEClinicalRecord) -> CaseInput:
        """Convert a merged GENIE clinical record to CaseInput."""
        age_years: int | None = None
        if rec.age_at_seq_report:
            text = rec.age_at_seq_report.strip()
            if text.startswith("<"):
                age_years = int(text.lstrip("<").strip()) - 1
            elif text.startswith(">"):
                age_years = int(text.lstrip(">").strip()) + 1
            elif "-" in text:
                lo, hi = text.split("-", 1)
                age_years = (int(lo.strip()) + int(hi.strip())) // 2
            elif text.isdigit():
                age_years = int(text)

        return CaseInput(
            case_id=rec.sample_id,
            diagnosis=rec.cancer_type_detailed or rec.cancer_type,
            diagnosis_code=rec.oncotree_code,
            sex=rec.sex,
            age_at_diagnosis=age_years,
            source=DataSource.GENIE,
            is_pediatric=(age_years is not None and age_years < 18),
        )

    @classmethod
    def clinicals_to_case_inputs(
        cls, records: Sequence[GENIEClinicalRecord]
    ) -> list[CaseInput]:
        """Batch-convert clinical records to CaseInput."""
        inputs: list[CaseInput] = []
        for rec in records:
            try:
                inputs.append(cls.clinical_to_case_input(rec))
            except Exception:
                logger.debug("Skipping unparseable GENIE clinical record", exc_info=True)
        logger.info(
            "GENIE: transformed %d / %d clinical records to CaseInput",
            len(inputs), len(records),
        )
        return inputs

    # ------------------------------------------------------------------
    # Sample ↔ CaseInput (minimal)
    # ------------------------------------------------------------------

    @staticmethod
    def sample_to_case_input(sample: GENIESample) -> CaseInput:
        """Create a minimal CaseInput from a GENIE sample."""
        return CaseInput(
            case_id=sample.sample_id,
            diagnosis=sample.cancer_type_detailed or sample.cancer_type,
            source=DataSource.GENIE,
        )

    @classmethod
    def samples_to_case_inputs(
        cls, samples: Sequence[GENIESample]
    ) -> list[CaseInput]:
        return [cls.sample_to_case_input(s) for s in samples]
