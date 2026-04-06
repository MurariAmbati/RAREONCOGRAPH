"""
Pydantic models for cBioPortal REST API responses.

These models correspond to the JSON objects returned by the cBioPortal
v2 REST API (``/api/studies``, ``/api/patients``, ``/api/samples``,
``/api/mutations``, etc.).
"""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


class CBioStudy(BaseModel):
    """A cBioPortal cancer study."""
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    study_id: str = Field(..., alias="studyId")
    name: str = ""
    description: str = ""
    cancer_type_id: Optional[str] = Field(None, alias="cancerTypeId")
    reference_genome: Optional[str] = Field(None, alias="referenceGenome")
    all_sample_count: int = Field(0, alias="allSampleCount")
    citation: Optional[str] = None
    groups: Optional[str] = None
    pmid: Optional[str] = None
    status: Optional[int] = None
    import_date: Optional[str] = Field(None, alias="importDate")


class CBioPatient(BaseModel):
    """A patient record in cBioPortal."""
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    patient_id: str = Field(..., alias="patientId")
    study_id: str = Field("", alias="studyId")
    unique_patient_key: Optional[str] = Field(None, alias="uniquePatientKey")


class CBioSample(BaseModel):
    """A sample associated with a patient in cBioPortal."""
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    sample_id: str = Field(..., alias="sampleId")
    patient_id: str = Field("", alias="patientId")
    study_id: str = Field("", alias="studyId")
    sample_type: Optional[str] = Field(None, alias="sampleType")
    unique_sample_key: Optional[str] = Field(None, alias="uniqueSampleKey")
    unique_patient_key: Optional[str] = Field(None, alias="uniquePatientKey")
    cancer_type: Optional[str] = None
    cancer_type_detailed: Optional[str] = None


class CBioCancerType(BaseModel):
    """Cancer type definition from cBioPortal."""
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    cancer_type_id: str = Field(..., alias="cancerTypeId")
    name: str = ""
    clinical_trial_keywords: Optional[str] = Field(None, alias="clinicalTrialKeywords")
    dedicated_color: Optional[str] = Field(None, alias="dedicatedColor")
    short_name: Optional[str] = Field(None, alias="shortName")
    parent: Optional[str] = None


class CBioMolecularProfile(BaseModel):
    """Molecular data profile (mutation, CNA, expression, etc.)."""
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    molecular_profile_id: str = Field(..., alias="molecularProfileId")
    study_id: str = Field("", alias="studyId")
    name: str = ""
    description: str = ""
    molecular_alteration_type: Optional[str] = Field(None, alias="molecularAlterationType")
    datatype: Optional[str] = None
    show_profile_in_analysis_tab: bool = Field(False, alias="showProfileInAnalysisTab")


class CBioMutation(BaseModel):
    """A mutation record from cBioPortal."""
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    sample_id: str = Field("", alias="sampleId")
    patient_id: str = Field("", alias="patientId")
    study_id: str = Field("", alias="studyId")
    molecular_profile_id: str = Field("", alias="molecularProfileId")
    unique_sample_key: Optional[str] = Field(None, alias="uniqueSampleKey")

    # Gene info
    gene_symbol: str = Field("", alias="gene")
    entrez_gene_id: Optional[int] = Field(None, alias="entrezGeneId")

    # Variant details
    mutation_type: Optional[str] = Field(None, alias="mutationType")
    protein_change: Optional[str] = Field(None, alias="proteinChange")
    mutation_status: Optional[str] = Field(None, alias="mutationStatus")
    validation_status: Optional[str] = Field(None, alias="validationStatus")
    functional_impact_score: Optional[str] = Field(None, alias="functionalImpactScore")

    # Coordinates
    chromosome: Optional[str] = Field(None, alias="chr")
    start_position: Optional[int] = Field(None, alias="startPosition")
    end_position: Optional[int] = Field(None, alias="endPosition")
    reference_allele: Optional[str] = Field(None, alias="referenceAllele")
    variant_allele: Optional[str] = Field(None, alias="variantAllele")
    variant_type: Optional[str] = Field(None, alias="variantType")
    ncbi_build: Optional[str] = Field(None, alias="ncbiBuild")

    # Frequency
    tumor_alt_count: Optional[int] = Field(None, alias="tumorAltCount")
    tumor_ref_count: Optional[int] = Field(None, alias="tumorRefCount")
    normal_alt_count: Optional[int] = Field(None, alias="normalAltCount")
    normal_ref_count: Optional[int] = Field(None, alias="normalRefCount")

    keyword: Optional[str] = None


class CBioDiscreteCNA(BaseModel):
    """Discrete copy-number alteration record."""
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    sample_id: str = Field("", alias="sampleId")
    patient_id: str = Field("", alias="patientId")
    study_id: str = Field("", alias="studyId")
    molecular_profile_id: str = Field("", alias="molecularProfileId")
    gene_symbol: str = Field("", alias="hugoGeneSymbol")
    entrez_gene_id: Optional[int] = Field(None, alias="entrezGeneId")
    alteration: int = 0  # -2, -1, 0, 1, 2


class CBioClinicalAttribute(BaseModel):
    """A clinical data attribute definition."""
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    attr_id: str = Field(..., alias="clinicalAttributeId")
    display_name: str = Field("", alias="displayName")
    description: str = ""
    datatype: str = ""
    patient_attribute: bool = Field(False, alias="patientAttribute")
    priority: Optional[str] = None


class CBioClinicalData(BaseModel):
    """A single clinical data point."""
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    attr_id: str = Field("", alias="clinicalAttributeId")
    attr_value: str = Field("", alias="value")
    entity_id: str = Field("", alias="entityId")
    study_id: str = Field("", alias="studyId")
    unique_key: Optional[str] = Field(None, alias="uniquePatientKey")
