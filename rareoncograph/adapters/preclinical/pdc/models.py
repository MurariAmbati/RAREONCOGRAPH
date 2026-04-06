"""
Pydantic models for Proteomic Data Commons (PDC) data.

Represents proteomic studies, protein expression quantification,
phosphosite measurements, samples, and quantification records
from the PDC GraphQL API.
"""

from __future__ import annotations

from enum import Enum, unique
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


@unique
class PDCExperimentType(str, Enum):
    """Types of proteomic experiments in PDC."""
    TMT = "TMT"
    ITRAQ = "iTRAQ"
    LABEL_FREE = "Label Free"
    DIA = "DIA"
    OTHER = "Other"


@unique
class PDCAnalyticalFraction(str, Enum):
    """Analytical fractions in proteomic experiments."""
    PROTEOME = "Proteome"
    PHOSPHOPROTEOME = "Phosphoproteome"
    ACETYLOME = "Acetylome"
    GLYCOPROTEOME = "Glycoproteome"
    UBIQUITYLOME = "Ubiquitylome"


class PDCStudy(BaseModel):
    """A proteomic study registered in PDC."""
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    study_id: str = Field("", alias="study_id")
    pdc_study_id: str = Field("", alias="pdc_study_id")
    study_submitter_id: Optional[str] = None
    study_name: str = ""
    program_name: Optional[str] = None
    project_name: Optional[str] = None
    disease_type: str = ""
    primary_site: str = ""
    analytical_fraction: str = ""
    experiment_type: str = ""
    cases_count: int = 0
    aliquots_count: int = 0
    filesCount: list[dict[str, Any]] = Field(default_factory=list)
    supplementary_files_count: int = 0
    study_description: str = ""
    embargo_date: Optional[str] = None
    is_latest_version: bool = True


class PDCProtein(BaseModel):
    """A protein detected in a PDC proteomic study."""
    model_config = ConfigDict(extra="allow")

    gene_symbol: str = ""
    ncbi_gene_id: Optional[int] = None
    authority: Optional[str] = None
    description: str = ""
    organism: str = "Homo sapiens"
    chromosome: Optional[str] = None
    locus: Optional[str] = None
    proteins: list[str] = Field(default_factory=list, description="UniProt accessions")
    assays: Optional[int] = None
    spectral_count: Optional[int] = None
    distinct_peptide: Optional[int] = None
    unshared_peptide: Optional[int] = None
    log2_ratio: Optional[float] = Field(None, description="Log2 ratio relative to reference")
    mean_expression: Optional[float] = None
    std_expression: Optional[float] = None
    num_samples: Optional[int] = None


class PDCPhosphosite(BaseModel):
    """A phosphorylation site measured in a PDC study."""
    model_config = ConfigDict(extra="allow")

    gene_symbol: str = ""
    phosphosite: str = Field("", description="e.g. S123, T456, Y789")
    peptide: str = ""
    protein_accession: Optional[str] = None
    site_position: Optional[int] = None
    residue: Optional[str] = None
    log2_ratio: Optional[float] = None
    mean_expression: Optional[float] = None
    std_expression: Optional[float] = None
    num_samples: Optional[int] = None
    study_id: Optional[str] = None
    is_known_functional: bool = False
    kinase_substrate: Optional[str] = Field(None, description="Known upstream kinase")


class PDCSample(BaseModel):
    """A sample (aliquot) within a PDC study."""
    model_config = ConfigDict(extra="allow")

    sample_id: str = ""
    aliquot_id: Optional[str] = None
    case_id: Optional[str] = None
    sample_submitter_id: Optional[str] = None
    sample_type: str = ""
    disease_type: str = ""
    primary_site: str = ""
    tissue_or_organ_of_origin: Optional[str] = None
    tumor_grade: Optional[str] = None
    tumor_stage: Optional[str] = None
    diagnosis: Optional[str] = None
    age_at_diagnosis: Optional[int] = None
    gender: Optional[str] = None
    race: Optional[str] = None
    ethnicity: Optional[str] = None
    study_id: Optional[str] = None


class PDCQuantification(BaseModel):
    """A single protein quantification measurement linking sample and protein."""
    model_config = ConfigDict(extra="allow")

    study_id: str = ""
    sample_id: str = ""
    aliquot_id: Optional[str] = None
    gene_symbol: str = ""
    protein_accession: Optional[str] = None
    log2_ratio: Optional[float] = None
    unshared_log2_ratio: Optional[float] = None
    unshared_precursor_area: Optional[float] = None
    precursor_area: Optional[float] = None
    spectral_count: Optional[int] = None
    distinct_peptide: Optional[int] = None
    analytical_fraction: str = ""


class PDCSearchResult(BaseModel):
    """Wrapper for paginated PDC query results."""
    studies: list[PDCStudy] = Field(default_factory=list)
    proteins: list[PDCProtein] = Field(default_factory=list)
    phosphosites: list[PDCPhosphosite] = Field(default_factory=list)
    samples: list[PDCSample] = Field(default_factory=list)
    quantifications: list[PDCQuantification] = Field(default_factory=list)
    total_count: int = 0
