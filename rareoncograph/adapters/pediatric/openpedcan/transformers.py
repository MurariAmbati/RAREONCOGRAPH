"""
Transform OpenPedCan data models to core RareOncoGraph types.

Bridges :mod:`rareoncograph.adapters.pediatric.openpedcan.models` →
:mod:`rareoncograph.types`.
"""

from __future__ import annotations

import logging
from typing import Optional, Sequence

from rareoncograph.adapters.pediatric.openpedcan.models import (
    PedCanExpression,
    PedCanFusion,
    PedCanMutation,
    PedCanSample,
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

# MAF Variant_Classification → canonical type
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
    "IGR": "intergenic",
}


class OpenPedCanTransformer:
    """Stateless transformer from OpenPedCan models to RareOncoGraph types."""

    # ------------------------------------------------------------------
    # Mutations → VariantInfo
    # ------------------------------------------------------------------

    @staticmethod
    def mutation_to_variant(rec: PedCanMutation) -> VariantInfo:
        """Convert a PedCan mutation to :class:`VariantInfo`."""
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
            alternate=rec.tumor_seq_allele2,
            allele_frequency=rec.vaf,
            cosmic_id=rec.cosmic_id,
            dbsnp_id=rec.dbsnp_id,
        )

    @classmethod
    def mutations_to_variants(
        cls, records: Sequence[PedCanMutation]
    ) -> list[VariantInfo]:
        """Batch-convert PedCan mutations to VariantInfo."""
        variants: list[VariantInfo] = []
        for rec in records:
            try:
                variants.append(cls.mutation_to_variant(rec))
            except Exception:
                logger.debug("Skipping unparseable PedCan mutation", exc_info=True)
        logger.info(
            "OpenPedCan: transformed %d / %d mutations to VariantInfo",
            len(variants), len(records),
        )
        return variants

    # ------------------------------------------------------------------
    # Fusions → FusionInfo
    # ------------------------------------------------------------------

    @staticmethod
    def fusion_to_fusion_info(rec: PedCanFusion) -> Optional[FusionInfo]:
        """Convert a PedCan fusion to :class:`FusionInfo`."""
        parts = rec.fusion_name.split("--") if rec.fusion_name else []
        gene_5p = rec.gene1a or (parts[0] if len(parts) >= 1 else "")
        gene_3p = rec.gene2a or (parts[1] if len(parts) >= 2 else "")
        if not gene_5p:
            return None
        return FusionInfo(
            name=rec.fusion_name or f"{gene_5p}--{gene_3p}",
            gene_5prime=gene_5p,
            gene_3prime=gene_3p or "",
            breakpoint_5prime=rec.breakpoint_left,
            breakpoint_3prime=rec.breakpoint_right,
            fusion_type=rec.frame or rec.fusion_type or "",
            is_driver=rec.is_driver,
        )

    @classmethod
    def fusions_to_fusion_infos(
        cls, records: Sequence[PedCanFusion]
    ) -> list[FusionInfo]:
        """Batch-convert fusions."""
        fusions: list[FusionInfo] = []
        for rec in records:
            try:
                f = cls.fusion_to_fusion_info(rec)
                if f is not None:
                    fusions.append(f)
            except Exception:
                logger.debug("Skipping unparseable PedCan fusion", exc_info=True)
        logger.info(
            "OpenPedCan: transformed %d / %d fusions to FusionInfo",
            len(fusions), len(records),
        )
        return fusions

    # ------------------------------------------------------------------
    # Sample → CaseInput
    # ------------------------------------------------------------------

    @staticmethod
    def _age_days_to_years(age_days: Optional[int]) -> Optional[int]:
        if age_days is None:
            return None
        return age_days // 365

    @classmethod
    def sample_to_case_input(
        cls,
        sample: PedCanSample,
        mutations: Optional[Sequence[PedCanMutation]] = None,
        fusions: Optional[Sequence[PedCanFusion]] = None,
    ) -> CaseInput:
        """Build a :class:`CaseInput` from a PedCan sample record."""
        variant_infos = cls.mutations_to_variants(mutations) if mutations else []
        fusion_infos = cls.fusions_to_fusion_infos(fusions) if fusions else []

        return CaseInput(
            case_id=sample.sample_id,
            diagnosis=sample.integrated_diagnosis or sample.pathology_diagnosis,
            histology=sample.short_histology or sample.broad_histology,
            anatomical_site=sample.primary_site or sample.tumor_location,
            age_at_diagnosis=cls._age_days_to_years(sample.age_at_diagnosis_days),
            sex=sample.reported_gender,
            mutations=variant_infos,
            fusions=fusion_infos,
            source=DataSource.OPENPEDCAN,
            is_pediatric=True,
        )

    @classmethod
    def samples_to_case_inputs(
        cls,
        samples: Sequence[PedCanSample],
        mutations_map: Optional[dict[str, list[PedCanMutation]]] = None,
        fusions_map: Optional[dict[str, list[PedCanFusion]]] = None,
    ) -> list[CaseInput]:
        """Batch-convert samples to CaseInput objects."""
        mutations_map = mutations_map or {}
        fusions_map = fusions_map or {}
        cases: list[CaseInput] = []
        for s in samples:
            try:
                cases.append(
                    cls.sample_to_case_input(
                        s,
                        mutations=mutations_map.get(s.sample_id),
                        fusions=fusions_map.get(s.sample_id),
                    )
                )
            except Exception:
                logger.debug(
                    "Skipping PedCan sample %s during case conversion",
                    s.sample_id, exc_info=True,
                )
        logger.info(
            "OpenPedCan: built %d CaseInputs from %d samples",
            len(cases), len(samples),
        )
        return cases

    # ------------------------------------------------------------------
    # Expression helpers
    # ------------------------------------------------------------------

    @staticmethod
    def filter_expression_outliers(
        records: Sequence[PedCanExpression],
        z_threshold: float = 2.0,
    ) -> list[PedCanExpression]:
        """Return expression records exceeding the z-score threshold."""
        outliers = [
            r for r in records
            if r.z_score is not None and abs(r.z_score) >= z_threshold
        ]
        logger.info(
            "OpenPedCan: %d / %d expression records are outliers (|z| >= %.1f)",
            len(outliers), len(records), z_threshold,
        )
        return outliers

    @staticmethod
    def group_expression_by_gene(
        records: Sequence[PedCanExpression],
    ) -> dict[str, list[PedCanExpression]]:
        """Group expression records by gene symbol."""
        grouped: dict[str, list[PedCanExpression]] = {}
        for r in records:
            if r.gene_symbol:
                grouped.setdefault(r.gene_symbol, []).append(r)
        return grouped

    @staticmethod
    def group_expression_by_cohort(
        records: Sequence[PedCanExpression],
    ) -> dict[str, list[PedCanExpression]]:
        """Group expression records by cohort."""
        grouped: dict[str, list[PedCanExpression]] = {}
        for r in records:
            key = r.cohort or "unknown"
            grouped.setdefault(key, []).append(r)
        return grouped
