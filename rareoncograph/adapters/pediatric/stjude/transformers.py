"""
Transform St. Jude Cloud data models to core RareOncoGraph types.

Bridges :mod:`rareoncograph.adapters.pediatric.stjude.models` →
:mod:`rareoncograph.types`.
"""

from __future__ import annotations

import logging
from typing import Optional, Sequence

from rareoncograph.adapters.pediatric.stjude.models import (
    StJudeClinical,
    StJudeExpression,
    StJudeSample,
    StJudeVariant,
)
from rareoncograph.constants import DataSource, OntologySource
from rareoncograph.exceptions import DataTransformError
from rareoncograph.types import (
    CaseInput,
    CopyNumberEvent,
    FusionInfo,
    VariantInfo,
)

logger = logging.getLogger(__name__)

# Map PeCan variant classes to canonical RareOncoGraph variant_type strings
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


class StJudeTransformer:
    """Stateless transformer converting St. Jude models to RareOncoGraph types."""

    # ------------------------------------------------------------------
    # Variants → VariantInfo
    # ------------------------------------------------------------------

    @staticmethod
    def variant_to_variant_info(rec: StJudeVariant) -> VariantInfo:
        """Convert a single St. Jude variant record to :class:`VariantInfo`."""
        name_parts = [
            rec.gene_symbol,
            rec.protein_change or rec.hgvs_coding or rec.variant_class or "",
        ]
        name = " ".join(p for p in name_parts if p).strip() or rec.gene_symbol

        return VariantInfo(
            name=name,
            gene=rec.gene_symbol,
            hgvs_coding=rec.hgvs_coding,
            hgvs_protein=rec.hgvs_protein or rec.protein_change,
            variant_type=_VARIANT_CLASS_MAP.get(rec.variant_class or "", rec.variant_class or ""),
            consequence=rec.variant_class or "",
            chromosome=rec.chromosome,
            position=rec.start_position,
            reference=rec.reference_allele,
            alternate=rec.alternate_allele,
            allele_frequency=rec.allele_frequency,
            cosmic_id=rec.cosmic_id,
            dbsnp_id=rec.dbsnp_id,
        )

    @classmethod
    def variants_to_variant_infos(
        cls, records: Sequence[StJudeVariant]
    ) -> list[VariantInfo]:
        """Batch-convert St. Jude variants, skipping malformed records."""
        variants: list[VariantInfo] = []
        for rec in records:
            if rec.sv_type:
                continue  # skip structural variants — handled separately
            try:
                variants.append(cls.variant_to_variant_info(rec))
            except Exception:
                logger.debug("Skipping unparseable StJude variant", exc_info=True)
        logger.info(
            "StJude: transformed %d / %d variants to VariantInfo",
            len(variants), len(records),
        )
        return variants

    # ------------------------------------------------------------------
    # Structural variants → FusionInfo
    # ------------------------------------------------------------------

    @staticmethod
    def sv_to_fusion(rec: StJudeVariant) -> Optional[FusionInfo]:
        """Convert a structural variant to :class:`FusionInfo` if applicable.

        Returns *None* when the record is not a recognisable fusion.
        """
        if not rec.partner_gene or not rec.gene_symbol:
            return None
        gene_5p = rec.gene_symbol
        gene_3p = rec.partner_gene
        fusion_name = f"{gene_5p}--{gene_3p}"
        return FusionInfo(
            name=fusion_name,
            gene_5prime=gene_5p,
            gene_3prime=gene_3p,
            breakpoint_5prime=(
                f"{rec.chromosome}:{rec.start_position}" if rec.chromosome else None
            ),
            breakpoint_3prime=(
                f"{rec.mate_chromosome}:{rec.mate_position}"
                if rec.mate_chromosome
                else None
            ),
            fusion_type=rec.sv_type or "",
            is_driver=rec.is_driver or False,
        )

    @classmethod
    def svs_to_fusions(
        cls, records: Sequence[StJudeVariant]
    ) -> list[FusionInfo]:
        """Batch-convert structural variants to FusionInfo."""
        fusions: list[FusionInfo] = []
        for rec in records:
            try:
                f = cls.sv_to_fusion(rec)
                if f is not None:
                    fusions.append(f)
            except Exception:
                logger.debug("Skipping unparseable StJude SV", exc_info=True)
        logger.info("StJude: transformed %d structural variants to FusionInfo", len(fusions))
        return fusions

    # ------------------------------------------------------------------
    # Sample + Clinical → CaseInput
    # ------------------------------------------------------------------

    @staticmethod
    def _age_days_to_years(age_days: Optional[int]) -> Optional[int]:
        """Convert age in days to whole years."""
        if age_days is None:
            return None
        return age_days // 365

    @classmethod
    def sample_to_case_input(
        cls,
        sample: StJudeSample,
        clinical: Optional[StJudeClinical] = None,
        variants: Optional[Sequence[StJudeVariant]] = None,
    ) -> CaseInput:
        """Build a :class:`CaseInput` from a sample, optional clinical record,
        and optional list of variants.
        """
        mutations: list[VariantInfo] = []
        fusions: list[FusionInfo] = []
        if variants:
            somatic = [v for v in variants if not v.sv_type]
            svs = [v for v in variants if v.sv_type]
            mutations = cls.variants_to_variant_infos(somatic)
            fusions = cls.svs_to_fusions(svs)

        diagnosis = sample.disease
        sex: Optional[str] = None
        age: Optional[int] = None
        site: Optional[str] = None
        stage: Optional[str] = None
        histology: Optional[str] = None

        if clinical:
            diagnosis = clinical.diagnosis or diagnosis
            sex = clinical.sex
            age = cls._age_days_to_years(clinical.age_at_diagnosis_days)
            site = clinical.primary_site
            stage = clinical.stage
            histology = clinical.diagnosis_subtype

        return CaseInput(
            case_id=sample.sample_id,
            diagnosis=diagnosis,
            histology=histology,
            anatomical_site=site,
            age_at_diagnosis=age,
            sex=sex,
            stage=stage,
            mutations=mutations,
            fusions=fusions,
            source=DataSource.STJUDE,
            is_pediatric=True,
        )

    @classmethod
    def samples_to_case_inputs(
        cls,
        samples: Sequence[StJudeSample],
        clinical_map: Optional[dict[str, StJudeClinical]] = None,
        variants_map: Optional[dict[str, list[StJudeVariant]]] = None,
    ) -> list[CaseInput]:
        """Batch-convert samples to CaseInput, joining optional clinical and variants."""
        clinical_map = clinical_map or {}
        variants_map = variants_map or {}
        cases: list[CaseInput] = []
        for s in samples:
            try:
                clin = clinical_map.get(s.subject_id)
                vars_ = variants_map.get(s.sample_id)
                cases.append(cls.sample_to_case_input(s, clin, vars_))
            except Exception:
                logger.debug(
                    "Skipping StJude sample %s during case conversion", s.sample_id,
                    exc_info=True,
                )
        logger.info("StJude: built %d CaseInputs from %d samples", len(cases), len(samples))
        return cases

    # ------------------------------------------------------------------
    # Expression helpers
    # ------------------------------------------------------------------

    @staticmethod
    def filter_expression_outliers(
        records: Sequence[StJudeExpression],
        z_threshold: float = 2.0,
    ) -> list[StJudeExpression]:
        """Return expression records exceeding the z-score threshold."""
        outliers = [
            r for r in records
            if r.z_score is not None and abs(r.z_score) >= z_threshold
        ]
        logger.info(
            "StJude: %d / %d expression records are outliers (|z| >= %.1f)",
            len(outliers), len(records), z_threshold,
        )
        return outliers
