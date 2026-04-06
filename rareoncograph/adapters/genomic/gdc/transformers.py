"""
Transform GDC API responses into core RareOncoGraph types.

Bridges the gap between raw GDC JSON dictionaries / Pydantic models and the
canonical types defined in ``rareoncograph.types`` (VariantInfo,
CopyNumberEvent, CaseInput, GeneInfo, etc.).
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Sequence

from rareoncograph.adapters.genomic.gdc.models import (
    GDCCase,
    GDCCopyNumber,
    GDCMutation,
    GDCMutationOccurrence,
    GDCProject,
)
from rareoncograph.constants import DataSource
from rareoncograph.exceptions import DataTransformError
from rareoncograph.types import (
    CaseInput,
    CopyNumberEvent,
    GeneInfo,
    VariantInfo,
)

logger = logging.getLogger(__name__)


class GDCTransformer:
    """Stateless transformer from GDC response dicts to RareOncoGraph types."""

    # ------------------------------------------------------------------
    # Variant / Mutation
    # ------------------------------------------------------------------

    @staticmethod
    def mutation_hit_to_variant(hit: dict[str, Any]) -> Optional[VariantInfo]:
        """Convert a raw GDC SSM occurrence hit dict into a VariantInfo.

        Returns ``None`` if essential data is missing.
        """
        ssm = hit.get("ssm", hit)
        if not ssm:
            return None

        consequences = ssm.get("consequence", [])
        gene_symbol = ""
        hgvs_c = None
        hgvs_p = None
        variant_type = ""
        consequence_term = ""

        if consequences:
            first = consequences[0] if isinstance(consequences, list) else consequences
            transcript = first.get("transcript", {}) if isinstance(first, dict) else {}
            gene_symbol = transcript.get("gene", {}).get("symbol", "") if isinstance(transcript.get("gene"), dict) else ""
            aa_change = transcript.get("aa_change")
            hgvs_c = transcript.get("annotation", {}).get("hgvsc") if isinstance(transcript.get("annotation"), dict) else None
            hgvs_p = aa_change
            consequence_term = transcript.get("consequence_type", "")

        genomic_change = ssm.get("genomic_dna_change", "")
        variant_name = hgvs_p or genomic_change or ssm.get("ssm_id", "unknown")

        return VariantInfo(
            name=f"{gene_symbol} {variant_name}".strip() if gene_symbol else variant_name,
            gene=gene_symbol,
            hgvs_genomic=genomic_change or None,
            hgvs_coding=hgvs_c,
            hgvs_protein=hgvs_p,
            variant_type=ssm.get("mutation_subtype", ""),
            consequence=consequence_term,
            chromosome=ssm.get("chromosome"),
            position=ssm.get("start_position"),
            reference=ssm.get("reference_allele"),
            alternate=ssm.get("tumor_allele"),
            cosmic_id=ssm.get("cosmic_id", [None])[0] if ssm.get("cosmic_id") else None,
        )

    @classmethod
    def mutations_to_variants(cls, hits: Sequence[dict[str, Any]]) -> list[VariantInfo]:
        """Batch-convert SSM occurrence hits to VariantInfo list."""
        variants: list[VariantInfo] = []
        for hit in hits:
            try:
                v = cls.mutation_hit_to_variant(hit)
                if v is not None:
                    variants.append(v)
            except Exception:
                logger.debug("Skipping unparseable mutation hit", exc_info=True)
        logger.info("Transformed %d / %d mutation hits to VariantInfo", len(variants), len(hits))
        return variants

    # ------------------------------------------------------------------
    # Copy Number
    # ------------------------------------------------------------------

    @staticmethod
    def cnv_hit_to_copy_number(hit: dict[str, Any]) -> Optional[CopyNumberEvent]:
        """Convert a GDC CNV occurrence hit to CopyNumberEvent."""
        cnv = hit.get("cnv", hit)
        if not cnv:
            return None

        gene_cns = cnv.get("gene_level_cn", [])
        if not gene_cns:
            return None

        results: list[CopyNumberEvent] = []
        for glc in gene_cns:
            gene_symbol = glc.get("gene", {}).get("symbol", "") if isinstance(glc.get("gene"), dict) else ""
            cn_value = glc.get("copy_number")
            if not gene_symbol:
                continue

            event_type = "neutral"
            if cn_value is not None:
                if cn_value >= 4:
                    event_type = "amplification"
                elif cn_value >= 3:
                    event_type = "gain"
                elif cn_value <= 0:
                    event_type = "deletion"
                elif cn_value <= 1:
                    event_type = "loss"

            results.append(CopyNumberEvent(
                gene=gene_symbol,
                event_type=event_type,
                copy_number=cn_value,
                is_focal=False,
            ))

        return results[0] if results else None

    @classmethod
    def cnvs_to_copy_number_events(
        cls, hits: Sequence[dict[str, Any]]
    ) -> list[CopyNumberEvent]:
        """Batch-convert CNV hits to CopyNumberEvent list."""
        events: list[CopyNumberEvent] = []
        for hit in hits:
            try:
                ev = cls.cnv_hit_to_copy_number(hit)
                if ev is not None:
                    events.append(ev)
            except Exception:
                logger.debug("Skipping unparseable CNV hit", exc_info=True)
        logger.info("Transformed %d / %d CNV hits to CopyNumberEvent", len(events), len(hits))
        return events

    # ------------------------------------------------------------------
    # Case
    # ------------------------------------------------------------------

    @staticmethod
    def case_hit_to_input(hit: dict[str, Any], source: DataSource = DataSource.GDC) -> CaseInput:
        """Convert a GDC case hit into a CaseInput for graph ingestion."""
        demographics = hit.get("demographic", {}) or {}
        diagnoses = hit.get("diagnoses", []) or []
        primary_diag = diagnoses[0] if diagnoses else {}

        treatments_raw: list[dict[str, Any]] = []
        for diag in diagnoses:
            treatments_raw.extend(diag.get("treatments", []) or [])
        treatments_raw.extend(hit.get("treatments", []) or [])

        age_at_diag = primary_diag.get("age_at_diagnosis")
        # GDC stores age_at_diagnosis in days
        age_years = None
        if age_at_diag is not None:
            age_years = int(age_at_diag / 365.25)

        return CaseInput(
            case_id=hit.get("submitter_id") or hit.get("case_id", ""),
            diagnosis=primary_diag.get("primary_diagnosis"),
            histology=primary_diag.get("morphology"),
            histology_code=primary_diag.get("morphology"),
            anatomical_site=primary_diag.get("tissue_or_organ_of_origin") or hit.get("primary_site"),
            site_code=primary_diag.get("tissue_or_organ_of_origin"),
            age_at_diagnosis=age_years,
            sex=demographics.get("gender"),
            stage=primary_diag.get("tumor_stage"),
            grade=primary_diag.get("tumor_grade"),
            prior_treatments=[
                t.get("therapeutic_agents", "")
                for t in treatments_raw
                if t.get("therapeutic_agents")
            ],
            source=source,
            is_pediatric=(age_years is not None and age_years < 18),
        )

    @classmethod
    def cases_to_inputs(
        cls,
        hits: Sequence[dict[str, Any]],
        source: DataSource = DataSource.GDC,
    ) -> list[CaseInput]:
        """Batch-convert case hits to CaseInput list."""
        inputs: list[CaseInput] = []
        for hit in hits:
            try:
                inputs.append(cls.case_hit_to_input(hit, source=source))
            except Exception:
                logger.debug("Skipping unparseable case hit", exc_info=True)
        logger.info("Transformed %d / %d case hits to CaseInput", len(inputs), len(hits))
        return inputs

    # ------------------------------------------------------------------
    # Project → metadata dict
    # ------------------------------------------------------------------

    @staticmethod
    def project_hit_to_dict(hit: dict[str, Any]) -> dict[str, Any]:
        """Extract a flat metadata dictionary from a project hit."""
        summary = hit.get("summary", {}) or {}
        return {
            "project_id": hit.get("project_id", ""),
            "name": hit.get("name", ""),
            "disease_type": hit.get("disease_type", []),
            "primary_site": hit.get("primary_site", []),
            "case_count": summary.get("case_count", 0),
            "file_count": summary.get("file_count", 0),
        }

    # ------------------------------------------------------------------
    # Gene
    # ------------------------------------------------------------------

    @staticmethod
    def gene_hit_to_info(hit: dict[str, Any]) -> GeneInfo:
        """Convert a GDC /genes hit to GeneInfo."""
        return GeneInfo(
            symbol=hit.get("symbol", ""),
            entrez_id=hit.get("gene_id") if str(hit.get("gene_id", "")).isdigit() else None,
            name=hit.get("name", ""),
            chromosome=hit.get("cytoband", [""])[0].split("p")[0].split("q")[0] if hit.get("cytoband") else None,
            is_oncogene=hit.get("is_cancer_gene_census", False),
        )
