"""
Transform OpenPBTA data models to core RareOncoGraph types.

Bridges :mod:`rareoncograph.adapters.pediatric.openpbta.models` →
:mod:`rareoncograph.types`.
"""

from __future__ import annotations

import logging
from typing import Optional, Sequence

from rareoncograph.adapters.pediatric.openpbta.models import (
    OpenPBTACNV,
    OpenPBTAFusion,
    OpenPBTAHistology,
    OpenPBTAMutation,
    OpenPBTASample,
)
from rareoncograph.constants import DataSource
from rareoncograph.exceptions import DataTransformError
from rareoncograph.types import (
    CaseInput,
    CopyNumberEvent,
    FusionInfo,
    VariantInfo,
)

logger = logging.getLogger(__name__)

# Map MAF Variant_Classification → canonical variant_type
_VARIANT_CLASS_MAP: dict[str, str] = {
    "Missense_Mutation": "missense",
    "Nonsense_Mutation": "nonsense",
    "Frame_Shift_Del": "frameshift",
    "Frame_Shift_Ins": "frameshift",
    "In_Frame_Del": "in_frame_deletion",
    "In_Frame_Ins": "in_frame_insertion",
    "Splice_Site": "splice_site",
    "Splice_Region": "splice_region",
    "Translation_Start_Site": "start_lost",
    "Nonstop_Mutation": "stop_lost",
    "Silent": "synonymous",
    "3'UTR": "3_prime_utr",
    "5'UTR": "5_prime_utr",
    "Intron": "intron",
    "3'Flank": "3_prime_flank",
    "5'Flank": "5_prime_flank",
    "IGR": "intergenic",
    "RNA": "rna",
}

# Map OpenPBTA CNV status → canonical event_type
_CNV_STATUS_MAP: dict[str, str] = {
    "deep deletion": "deletion",
    "loss": "loss",
    "neutral": "neutral",
    "gain": "gain",
    "amplification": "amplification",
}


class OpenPBTATransformer:
    """Stateless transformer from OpenPBTA models to RareOncoGraph types."""

    # ------------------------------------------------------------------
    # Mutations → VariantInfo
    # ------------------------------------------------------------------

    @staticmethod
    def mutation_to_variant(rec: OpenPBTAMutation) -> VariantInfo:
        """Convert a single OpenPBTA mutation record to :class:`VariantInfo`."""
        name_parts = [
            rec.hugo_symbol,
            rec.hgvsp_short or rec.hgvsp or rec.variant_classification or "",
        ]
        name = " ".join(p for p in name_parts if p).strip() or rec.hugo_symbol

        return VariantInfo(
            name=name,
            gene=rec.hugo_symbol,
            hgvs_coding=rec.hgvsc,
            hgvs_protein=rec.hgvsp_short or rec.hgvsp,
            variant_type=_VARIANT_CLASS_MAP.get(
                rec.variant_classification or "", rec.variant_classification or ""
            ),
            consequence=rec.variant_classification or "",
            chromosome=rec.chromosome,
            position=rec.start_position,
            reference=rec.reference_allele,
            alternate=rec.tumor_seq_allele2 or rec.tumor_seq_allele1,
            allele_frequency=rec.vaf,
            cosmic_id=rec.cosmic_id,
            dbsnp_id=rec.dbsnp_id,
        )

    @classmethod
    def mutations_to_variants(
        cls, records: Sequence[OpenPBTAMutation]
    ) -> list[VariantInfo]:
        """Batch-convert mutations, skipping malformed records."""
        variants: list[VariantInfo] = []
        for rec in records:
            try:
                variants.append(cls.mutation_to_variant(rec))
            except Exception:
                logger.debug("Skipping unparseable OpenPBTA mutation", exc_info=True)
        logger.info(
            "OpenPBTA: transformed %d / %d mutations to VariantInfo",
            len(variants), len(records),
        )
        return variants

    # ------------------------------------------------------------------
    # Fusions → FusionInfo
    # ------------------------------------------------------------------

    @staticmethod
    def fusion_to_fusion_info(rec: OpenPBTAFusion) -> Optional[FusionInfo]:
        """Convert an OpenPBTA fusion record to :class:`FusionInfo`.

        The OpenPBTA fusion name format is ``GENE1--GENE2``.
        """
        parts = rec.fusion_name.split("--") if rec.fusion_name else []
        gene_5p = rec.gene1a or (parts[0] if len(parts) >= 1 else "")
        gene_3p = rec.gene2a or (parts[1] if len(parts) >= 2 else "")
        if not gene_5p:
            return None

        return FusionInfo(
            name=rec.fusion_name or f"{gene_5p}--{gene_3p}",
            gene_5prime=gene_5p,
            gene_3prime=gene_3p or "",
            breakpoint_5prime=rec.breakpoint1,
            breakpoint_3prime=rec.breakpoint2,
            fusion_type=rec.frame or rec.fusion_type or "",
            is_driver=rec.is_driver,
        )

    @classmethod
    def fusions_to_fusion_infos(
        cls, records: Sequence[OpenPBTAFusion]
    ) -> list[FusionInfo]:
        """Batch-convert fusions."""
        fusions: list[FusionInfo] = []
        for rec in records:
            try:
                f = cls.fusion_to_fusion_info(rec)
                if f is not None:
                    fusions.append(f)
            except Exception:
                logger.debug("Skipping unparseable OpenPBTA fusion", exc_info=True)
        logger.info(
            "OpenPBTA: transformed %d / %d fusions to FusionInfo",
            len(fusions), len(records),
        )
        return fusions

    # ------------------------------------------------------------------
    # CNV → CopyNumberEvent
    # ------------------------------------------------------------------

    @staticmethod
    def cnv_to_copy_number(rec: OpenPBTACNV) -> Optional[CopyNumberEvent]:
        """Convert a CNV record to :class:`CopyNumberEvent`.

        Returns *None* for neutral/diploid segments.
        """
        event_type = _CNV_STATUS_MAP.get(
            (rec.status or "").lower(), rec.status or "neutral"
        )
        if event_type == "neutral":
            return None
        return CopyNumberEvent(
            gene=rec.gene_symbol or "",
            event_type=event_type,
            copy_number=rec.copy_number,
            segment_mean=rec.segment_mean,
            is_focal=rec.is_focal,
        )

    @classmethod
    def cnvs_to_copy_number_events(
        cls, records: Sequence[OpenPBTACNV]
    ) -> list[CopyNumberEvent]:
        """Batch-convert CNVs, filtering out neutral entries."""
        events: list[CopyNumberEvent] = []
        for rec in records:
            try:
                e = cls.cnv_to_copy_number(rec)
                if e is not None:
                    events.append(e)
            except Exception:
                logger.debug("Skipping unparseable OpenPBTA CNV", exc_info=True)
        logger.info(
            "OpenPBTA: transformed %d / %d CNVs to CopyNumberEvent",
            len(events), len(records),
        )
        return events

    # ------------------------------------------------------------------
    # Histology → CaseInput
    # ------------------------------------------------------------------

    @staticmethod
    def _age_days_to_years(age_days: Optional[int]) -> Optional[int]:
        if age_days is None:
            return None
        return age_days // 365

    @classmethod
    def histology_to_case_input(
        cls,
        h: OpenPBTAHistology,
        mutations: Optional[Sequence[OpenPBTAMutation]] = None,
        fusions: Optional[Sequence[OpenPBTAFusion]] = None,
        cnvs: Optional[Sequence[OpenPBTACNV]] = None,
    ) -> CaseInput:
        """Build a :class:`CaseInput` from a histology record and optional molecular data."""
        variant_infos = cls.mutations_to_variants(mutations) if mutations else []
        fusion_infos = cls.fusions_to_fusion_infos(fusions) if fusions else []
        cn_events = cls.cnvs_to_copy_number_events(cnvs) if cnvs else []

        return CaseInput(
            case_id=h.sample_id or h.participant_id,
            diagnosis=h.integrated_diagnosis or h.pathology_diagnosis,
            histology=h.short_histology or h.broad_histology,
            anatomical_site=h.primary_site or h.tumor_location,
            age_at_diagnosis=cls._age_days_to_years(h.age_at_diagnosis_days),
            sex=h.reported_gender,
            mutations=variant_infos,
            fusions=fusion_infos,
            copy_number_events=cn_events,
            source=DataSource.OPENPBTA,
            is_pediatric=True,
        )

    @classmethod
    def histologies_to_case_inputs(
        cls,
        histologies: Sequence[OpenPBTAHistology],
        mutations_map: Optional[dict[str, list[OpenPBTAMutation]]] = None,
        fusions_map: Optional[dict[str, list[OpenPBTAFusion]]] = None,
        cnvs_map: Optional[dict[str, list[OpenPBTACNV]]] = None,
    ) -> list[CaseInput]:
        """Batch-convert histology records to CaseInput, joining molecular data."""
        mutations_map = mutations_map or {}
        fusions_map = fusions_map or {}
        cnvs_map = cnvs_map or {}
        cases: list[CaseInput] = []
        for h in histologies:
            try:
                cases.append(
                    cls.histology_to_case_input(
                        h,
                        mutations=mutations_map.get(h.sample_id),
                        fusions=fusions_map.get(h.sample_id),
                        cnvs=cnvs_map.get(h.sample_id),
                    )
                )
            except Exception:
                logger.debug(
                    "Skipping histology %s during case conversion",
                    h.sample_id, exc_info=True,
                )
        logger.info(
            "OpenPBTA: built %d CaseInputs from %d histology records",
            len(cases), len(histologies),
        )
        return cases
