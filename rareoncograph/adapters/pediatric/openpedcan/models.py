"""
Pydantic models for the OpenPedCan (Open Pediatric Cancer) project.

OpenPedCan aggregates data across multiple pediatric cancer cohorts
(CBTTC, PNOC, GMKF, TARGET).  These models cover sample metadata,
somatic mutations, gene expression, and fusions.
"""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


# ─────────────────────────────────────────────────────────────────────
# Sample
# ─────────────────────────────────────────────────────────────────────

class PedCanSample(BaseModel):
    """A sample from the OpenPedCan multi-cohort dataset."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    sample_id: str = Field(..., alias="Kids_First_Biospecimen_ID")
    participant_id: str = Field("", alias="Kids_First_Participant_ID")
    cohort: Optional[str] = Field(None, description="CBTTC, PNOC, GMKF, TARGET, etc.")
    experimental_strategy: Optional[str] = Field(None, alias="experimental_strategy")
    sample_type: Optional[str] = Field(None, alias="sample_type")
    composition: Optional[str] = None
    tumor_descriptor: Optional[str] = None

    # Clinical / histology (from histologies file)
    reported_gender: Optional[str] = None
    race: Optional[str] = None
    ethnicity: Optional[str] = None
    age_at_diagnosis_days: Optional[int] = None
    pathology_diagnosis: Optional[str] = None
    integrated_diagnosis: Optional[str] = None
    short_histology: Optional[str] = None
    broad_histology: Optional[str] = None
    cancer_group: Optional[str] = None
    primary_site: Optional[str] = None
    tumor_location: Optional[str] = None
    molecular_subtype: Optional[str] = None

    # Survival
    os_days: Optional[int] = None
    os_status: Optional[str] = None
    efs_days: Optional[int] = None
    efs_status: Optional[str] = None


# ─────────────────────────────────────────────────────────────────────
# Mutations (MAF-like)
# ─────────────────────────────────────────────────────────────────────

class PedCanMutation(BaseModel):
    """A somatic mutation from OpenPedCan consensus MAF."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    sample_id: str = Field("", alias="Tumor_Sample_Barcode")
    hugo_symbol: str = Field("", alias="Hugo_Symbol")
    entrez_gene_id: Optional[int] = Field(None, alias="Entrez_Gene_Id")
    chromosome: Optional[str] = Field(None, alias="Chromosome")
    start_position: Optional[int] = Field(None, alias="Start_Position")
    end_position: Optional[int] = Field(None, alias="End_Position")
    variant_classification: Optional[str] = Field(None, alias="Variant_Classification")
    variant_type: Optional[str] = Field(None, alias="Variant_Type")
    reference_allele: Optional[str] = Field(None, alias="Reference_Allele")
    tumor_seq_allele2: Optional[str] = Field(None, alias="Tumor_Seq_Allele2")
    hgvsc: Optional[str] = Field(None, alias="HGVSc")
    hgvsp: Optional[str] = Field(None, alias="HGVSp")
    hgvsp_short: Optional[str] = Field(None, alias="HGVSp_Short")
    t_depth: Optional[int] = None
    t_alt_count: Optional[int] = None
    vaf: Optional[float] = None
    polyphen: Optional[str] = None
    sift: Optional[str] = None
    cosmic_id: Optional[str] = None
    dbsnp_id: Optional[str] = None
    hotspot: bool = False
    cohort: Optional[str] = None


# ─────────────────────────────────────────────────────────────────────
# Gene expression
# ─────────────────────────────────────────────────────────────────────

class PedCanExpression(BaseModel):
    """Gene-level expression data from OpenPedCan."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    sample_id: str = ""
    gene_symbol: str = ""
    ensembl_id: Optional[str] = None
    tpm: Optional[float] = Field(None, description="Transcripts per million")
    fpkm: Optional[float] = None
    counts: Optional[int] = None
    z_score: Optional[float] = Field(None, description="Z-score vs. cohort")
    cohort: Optional[str] = None
    cancer_group: Optional[str] = None
    is_outlier: bool = False
    outlier_direction: Optional[str] = None


# ─────────────────────────────────────────────────────────────────────
# Gene fusions
# ─────────────────────────────────────────────────────────────────────

class PedCanFusion(BaseModel):
    """A gene fusion from cross-cohort OpenPedCan fusion calls."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    sample_id: str = Field("", alias="Sample")
    fusion_name: str = Field("", alias="FusionName")
    gene1a: Optional[str] = Field(None, alias="Gene1A")
    gene1b: Optional[str] = Field(None, alias="Gene1B")
    gene2a: Optional[str] = Field(None, alias="Gene2A")
    gene2b: Optional[str] = Field(None, alias="Gene2B")
    breakpoint_left: Optional[str] = Field(None, alias="LeftBreakpoint")
    breakpoint_right: Optional[str] = Field(None, alias="RightBreakpoint")
    fusion_type: Optional[str] = None
    frame: Optional[str] = None
    caller: Optional[str] = None
    confidence: Optional[str] = None
    annots: Optional[str] = None
    is_driver: bool = False
    cohort: Optional[str] = None
    cancer_group: Optional[str] = None
