"""
Pydantic models for the Open Pediatric Brain Tumor Atlas (OpenPBTA).

These models capture fields from the TSV/MAF files in the OpenPBTA
S3 bucket, covering histology metadata, somatic mutations, gene
fusions, and copy-number variants.
"""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


# ─────────────────────────────────────────────────────────────────────
# Sample / Histology
# ─────────────────────────────────────────────────────────────────────

class OpenPBTASample(BaseModel):
    """A biospecimen sample from the OpenPBTA dataset."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    sample_id: str = Field(..., alias="Kids_First_Biospecimen_ID")
    participant_id: str = Field("", alias="Kids_First_Participant_ID")
    sample_type: Optional[str] = Field(None, alias="sample_type")
    composition: Optional[str] = Field(None, alias="composition")
    tumor_descriptor: Optional[str] = Field(None, alias="tumor_descriptor")
    experimental_strategy: Optional[str] = Field(None, alias="experimental_strategy")
    cohort: Optional[str] = Field(None, alias="cohort")
    cohort_participant_id: Optional[str] = None
    aliquot_id: Optional[str] = None


class OpenPBTAHistology(BaseModel):
    """Histology and clinical metadata for an OpenPBTA participant."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    participant_id: str = Field(..., alias="Kids_First_Participant_ID")
    sample_id: str = Field("", alias="Kids_First_Biospecimen_ID")
    cohort: Optional[str] = Field(None, alias="cohort")
    reported_gender: Optional[str] = None
    race: Optional[str] = None
    ethnicity: Optional[str] = None
    age_at_diagnosis_days: Optional[int] = Field(None, alias="age_at_diagnosis_days")
    os_days: Optional[int] = Field(None, alias="OS_days")
    os_status: Optional[str] = Field(None, alias="OS_status")
    efs_days: Optional[int] = Field(None, alias="EFS_days")
    efs_status: Optional[str] = Field(None, alias="EFS_status")
    pathology_diagnosis: Optional[str] = Field(None, alias="pathology_diagnosis")
    integrated_diagnosis: Optional[str] = Field(None, alias="integrated_diagnosis")
    short_histology: Optional[str] = Field(None, alias="short_histology")
    broad_histology: Optional[str] = Field(None, alias="broad_histology")
    cancer_group: Optional[str] = Field(None, alias="cancer_group")
    tumor_location: Optional[str] = Field(None, alias="tumor_location")
    primary_site: Optional[str] = Field(None, alias="primary_site")
    molecular_subtype: Optional[str] = Field(None, alias="molecular_subtype")
    extent_of_tumor_resection: Optional[str] = None
    cns_region: Optional[str] = None


# ─────────────────────────────────────────────────────────────────────
# Somatic mutations (MAF)
# ─────────────────────────────────────────────────────────────────────

class OpenPBTAMutation(BaseModel):
    """A somatic mutation from OpenPBTA consensus MAF files."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    sample_id: str = Field("", alias="Tumor_Sample_Barcode")
    hugo_symbol: str = Field("", alias="Hugo_Symbol")
    entrez_gene_id: Optional[int] = Field(None, alias="Entrez_Gene_Id")
    chromosome: Optional[str] = Field(None, alias="Chromosome")
    start_position: Optional[int] = Field(None, alias="Start_Position")
    end_position: Optional[int] = Field(None, alias="End_Position")
    strand: Optional[str] = Field(None, alias="Strand")
    variant_classification: Optional[str] = Field(None, alias="Variant_Classification")
    variant_type: Optional[str] = Field(None, alias="Variant_Type")
    reference_allele: Optional[str] = Field(None, alias="Reference_Allele")
    tumor_seq_allele1: Optional[str] = Field(None, alias="Tumor_Seq_Allele1")
    tumor_seq_allele2: Optional[str] = Field(None, alias="Tumor_Seq_Allele2")
    hgvsc: Optional[str] = Field(None, alias="HGVSc")
    hgvsp: Optional[str] = Field(None, alias="HGVSp")
    hgvsp_short: Optional[str] = Field(None, alias="HGVSp_Short")
    t_depth: Optional[int] = Field(None, alias="t_depth")
    t_alt_count: Optional[int] = Field(None, alias="t_alt_count")
    t_ref_count: Optional[int] = Field(None, alias="t_ref_count")
    n_depth: Optional[int] = Field(None, alias="n_depth")
    vaf: Optional[float] = Field(None, alias="VAF")
    polyphen: Optional[str] = Field(None, alias="PolyPhen")
    sift: Optional[str] = Field(None, alias="SIFT")
    cosmic_id: Optional[str] = None
    dbsnp_id: Optional[str] = Field(None, alias="dbSNP_RS")
    hotspot: bool = False


# ─────────────────────────────────────────────────────────────────────
# Gene fusions
# ─────────────────────────────────────────────────────────────────────

class OpenPBTAFusion(BaseModel):
    """A gene fusion from OpenPBTA fusion files."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    sample_id: str = Field("", alias="Sample")
    fusion_name: str = Field("", alias="FusionName")
    gene1a: Optional[str] = Field(None, alias="Gene1A")
    gene1b: Optional[str] = Field(None, alias="Gene1B")
    gene2a: Optional[str] = Field(None, alias="Gene2A")
    gene2b: Optional[str] = Field(None, alias="Gene2B")
    breakpoint1: Optional[str] = Field(None, alias="LeftBreakpoint")
    breakpoint2: Optional[str] = Field(None, alias="RightBreakpoint")
    fusion_type: Optional[str] = Field(None, alias="Fusion_Type")
    frame: Optional[str] = Field(None, alias="Frame")
    caller: Optional[str] = Field(None, alias="Caller")
    confidence: Optional[str] = Field(None, alias="Confidence")
    reciprocal_exists: bool = False
    is_driver: bool = False
    annots: Optional[str] = Field(None, alias="annots")
    spanning_frag_count: Optional[int] = None
    junction_read_count: Optional[int] = None


# ─────────────────────────────────────────────────────────────────────
# Copy-number variants
# ─────────────────────────────────────────────────────────────────────

class OpenPBTACNV(BaseModel):
    """A copy-number variant from OpenPBTA consensus CNV files."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    sample_id: str = Field("", alias="Kids_First_Biospecimen_ID")
    gene_symbol: Optional[str] = Field(None, alias="gene_symbol")
    chromosome: Optional[str] = Field(None, alias="chrom")
    start: Optional[int] = Field(None, alias="start")
    end: Optional[int] = Field(None, alias="end")
    copy_number: Optional[float] = Field(None, alias="copy.number")
    status: Optional[str] = Field(
        None, alias="status", description="deep deletion, loss, neutral, gain, amplification"
    )
    ploidy: Optional[float] = None
    segment_mean: Optional[float] = Field(None, alias="seg.mean")
    num_probes: Optional[int] = None
    is_focal: bool = False
    cytoband: Optional[str] = None
