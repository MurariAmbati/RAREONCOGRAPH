"""
Pydantic models for St. Jude Cloud / PeCan data.

These models capture the essential fields returned by the PeCan
GraphQL/REST endpoints, including sample metadata, somatic variants,
structural variants, gene expression values, and clinical annotations.
"""

from __future__ import annotations

import datetime
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


# ─────────────────────────────────────────────────────────────────────
# Sample
# ─────────────────────────────────────────────────────────────────────

class StJudeSample(BaseModel):
    """A sequencing sample from St. Jude Cloud."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    sample_id: str = Field(..., description="Unique sample identifier")
    subject_id: str = Field("", description="Patient / subject identifier")
    sample_type: Optional[str] = Field(
        None, description="e.g. Diagnosis, Relapse, Germline"
    )
    sequencing_type: Optional[str] = Field(
        None, description="WGS, WES, RNA-Seq, etc."
    )
    disease: Optional[str] = Field(None, description="Diagnosis string")
    disease_subtype: Optional[str] = None
    tissue_type: Optional[str] = None
    library_strategy: Optional[str] = None
    platform: Optional[str] = None
    study_name: Optional[str] = None
    file_type: Optional[str] = None
    is_paired_end: bool = True
    genome_build: str = "GRCh38"


class StJudeVariant(BaseModel):
    """A somatic variant (SNV/Indel/SV) from St. Jude Cloud."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    variant_id: Optional[str] = None
    sample_id: str = ""
    gene_symbol: str = Field("", description="HUGO gene symbol")
    chromosome: Optional[str] = None
    start_position: Optional[int] = None
    end_position: Optional[int] = None
    reference_allele: Optional[str] = None
    alternate_allele: Optional[str] = None
    variant_type: Optional[str] = Field(
        None, description="SNV, INS, DEL, SV, etc."
    )
    variant_class: Optional[str] = Field(
        None, description="Missense, Nonsense, Frameshift, Splice, etc."
    )
    protein_change: Optional[str] = None
    hgvs_coding: Optional[str] = None
    hgvs_protein: Optional[str] = None
    allele_frequency: Optional[float] = None
    read_depth: Optional[int] = None
    alt_read_count: Optional[int] = None
    cosmic_id: Optional[str] = None
    dbsnp_id: Optional[str] = None
    is_somatic: bool = True
    is_driver: Optional[bool] = None
    pathogenicity: Optional[str] = None

    # Structural variant specific fields
    sv_type: Optional[str] = Field(None, description="BND, DUP, INV, DEL, etc.")
    mate_chromosome: Optional[str] = None
    mate_position: Optional[int] = None
    partner_gene: Optional[str] = None


class StJudeClinical(BaseModel):
    """Clinical annotations for a St. Jude Cloud subject."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    subject_id: str = Field(..., description="Patient / subject identifier")
    diagnosis: Optional[str] = None
    diagnosis_group: Optional[str] = Field(
        None, description="Broad diagnostic grouping, e.g. CNS Tumors"
    )
    diagnosis_subtype: Optional[str] = None
    age_at_diagnosis_days: Optional[int] = None
    sex: Optional[str] = None
    race: Optional[str] = None
    ethnicity: Optional[str] = None
    vital_status: Optional[str] = None
    survival_days: Optional[int] = None
    disease_phase: Optional[str] = Field(
        None, description="Diagnosis, Relapse, Refractory, etc."
    )
    primary_site: Optional[str] = None
    stage: Optional[str] = None
    risk_group: Optional[str] = None
    treatment_protocol: Optional[str] = None
    transplant_status: Optional[str] = None
    molecular_subtype: Optional[str] = None


class StJudeExpression(BaseModel):
    """Gene expression data for a St. Jude Cloud sample."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    sample_id: str = ""
    gene_symbol: str = ""
    ensembl_id: Optional[str] = None
    tpm: Optional[float] = Field(None, description="Transcripts per million")
    fpkm: Optional[float] = Field(None, description="Fragments per kilobase million")
    counts: Optional[int] = Field(None, description="Raw read counts")
    z_score: Optional[float] = Field(
        None, description="Z-score relative to cohort"
    )
    is_outlier: bool = False
    outlier_direction: Optional[str] = Field(
        None, description="over or under"
    )


class StJudeStudy(BaseModel):
    """Metadata about a St. Jude Cloud study / dataset."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    study_id: str = Field(..., description="Study identifier")
    name: str = ""
    description: str = ""
    disease_focus: list[str] = Field(default_factory=list)
    sample_count: int = 0
    subject_count: int = 0
    data_types: list[str] = Field(
        default_factory=list,
        description="WGS, WES, RNA-Seq, etc.",
    )
    publication_doi: Optional[str] = None
    publication_pmid: Optional[str] = None
    access_level: str = "controlled"
    release_date: Optional[datetime.date] = None
    pi_name: Optional[str] = None
    consortium: Optional[str] = None
