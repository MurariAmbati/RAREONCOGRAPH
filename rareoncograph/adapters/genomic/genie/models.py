"""
Pydantic models for AACR Project GENIE data.

GENIE data is accessed through the cBioPortal REST API or Synapse.
These models capture the essential fields needed for RareOncoGraph
integration: clinical attributes, mutation records, and sample metadata.
"""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


class GENIESample(BaseModel):
    """A GENIE sequencing sample associated with a patient."""
    model_config = ConfigDict(extra="allow")

    sample_id: str = Field(..., alias="sampleId")
    patient_id: str = Field("", alias="patientId")
    study_id: str = Field("", alias="studyId")
    sample_type: Optional[str] = Field(None, alias="sampleType")
    cancer_type: Optional[str] = Field(None, alias="cancerType")
    cancer_type_detailed: Optional[str] = Field(None, alias="cancerTypeDetailed")
    sequencing_center: Optional[str] = Field(None, alias="sequencedCenter")  # SEQ_ASSAY_ID source


class GENIEClinicalPatient(BaseModel):
    """Patient-level clinical attributes from GENIE."""
    model_config = ConfigDict(extra="allow")

    patient_id: str = Field(..., alias="patientId")
    study_id: str = Field("", alias="studyId")
    sex: Optional[str] = None
    primary_race: Optional[str] = None
    ethnicity: Optional[str] = None
    age_at_seq_report: Optional[str] = None  # often binned: "<18", "18-25", …
    center: Optional[str] = None


class GENIEClinicalRecord(BaseModel):
    """Combined sample + patient clinical record from GENIE.

    Some fields come from sample-level clinical data, others from
    patient-level.  This model merges both.
    """
    model_config = ConfigDict(extra="allow")

    sample_id: str
    patient_id: str = ""
    cancer_type: Optional[str] = None
    cancer_type_detailed: Optional[str] = None
    oncotree_code: Optional[str] = None
    sample_type: Optional[str] = None
    seq_assay_id: Optional[str] = None
    center: Optional[str] = None
    sex: Optional[str] = None
    age_at_seq_report: Optional[str] = None
    primary_race: Optional[str] = None
    year_of_birth: Optional[int] = None


class GENIEMutationRecord(BaseModel):
    """A single mutation record from GENIE (MAF-like)."""
    model_config = ConfigDict(extra="allow")

    sample_id: str = Field("", alias="sampleId")
    patient_id: str = ""
    gene_symbol: str = Field("", alias="gene")
    entrez_gene_id: Optional[int] = Field(None, alias="entrezGeneId")
    mutation_type: Optional[str] = Field(None, alias="mutationType")
    protein_change: Optional[str] = Field(None, alias="proteinChange")
    chromosome: Optional[str] = Field(None, alias="chr")
    start_position: Optional[int] = Field(None, alias="startPosition")
    end_position: Optional[int] = Field(None, alias="endPosition")
    reference_allele: Optional[str] = Field(None, alias="referenceAllele")
    variant_allele: Optional[str] = Field(None, alias="variantAllele")
    variant_type: Optional[str] = Field(None, alias="variantType")
    ncbi_build: Optional[str] = Field(None, alias="ncbiBuild")
    mutation_status: Optional[str] = Field(None, alias="mutationStatus")
    functional_impact_score: Optional[str] = Field(None, alias="functionalImpactScore")
    cosmic_count: Optional[int] = None
    keyword: Optional[str] = None


class GENIECNARecord(BaseModel):
    """Discrete copy-number alteration from GENIE."""
    model_config = ConfigDict(extra="allow")

    sample_id: str = Field("", alias="sampleId")
    gene_symbol: str = Field("", alias="hugoGeneSymbol")
    entrez_gene_id: Optional[int] = Field(None, alias="entrezGeneId")
    alteration: int = 0  # -2=homdel, -1=hetloss, 0=diploid, 1=gain, 2=amp


class GENIEStudySummary(BaseModel):
    """Summary metadata for a GENIE study on cBioPortal."""
    model_config = ConfigDict(extra="allow")

    study_id: str = Field("", alias="studyId")
    name: str = ""
    description: str = ""
    cancer_type_id: Optional[str] = Field(None, alias="cancerTypeId")
    reference_genome: Optional[str] = Field(None, alias="referenceGenome")
    all_sample_count: int = Field(0, alias="allSampleCount")
    groups: Optional[str] = None
