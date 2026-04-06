"""
Pydantic v2 models for CIViC (Clinical Interpretation of Variants in Cancer).

Covers genes, variants, molecular profiles, evidence items, assertions,
therapies, diseases, and literature sources as returned by the CIViC
GraphQL API.
"""

from __future__ import annotations

import datetime
from enum import Enum, unique
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


# ── Enumerations ─────────────────────────────────────────────────────────────

@unique
class CIViCEvidenceLevel(str, Enum):
    """CIViC evidence levels (strongest → weakest)."""
    A = "A"  # Validated association
    B = "B"  # Clinical evidence
    C = "C"  # Case study
    D = "D"  # Preclinical
    E = "E"  # Inferential


@unique
class CIViCEvidenceType(str, Enum):
    """CIViC evidence type categories."""
    PREDICTIVE = "Predictive"
    DIAGNOSTIC = "Diagnostic"
    PROGNOSTIC = "Prognostic"
    PREDISPOSING = "Predisposing"
    ONCOGENIC = "Oncogenic"
    FUNCTIONAL = "Functional"


@unique
class CIViCEvidenceDirection(str, Enum):
    """Whether evidence supports or opposes the clinical significance."""
    SUPPORTS = "Supports"
    DOES_NOT_SUPPORT = "Does Not Support"
    NA = "N/A"


@unique
class CIViCEvidenceSignificance(str, Enum):
    """Clinical significance values."""
    SENSITIVITY_RESPONSE = "Sensitivity/Response"
    RESISTANCE = "Resistance"
    ADVERSE_RESPONSE = "Adverse Response"
    REDUCED_SENSITIVITY = "Reduced Sensitivity"
    POSITIVE = "Positive"
    NEGATIVE = "Negative"
    BETTER_OUTCOME = "Better Outcome"
    POOR_OUTCOME = "Poor Outcome"
    PATHOGENIC = "Pathogenic"
    LIKELY_PATHOGENIC = "Likely Pathogenic"
    BENIGN = "Benign"
    LIKELY_BENIGN = "Likely Benign"
    UNCERTAIN_SIGNIFICANCE = "Uncertain Significance"
    GAIN_OF_FUNCTION = "Gain of Function"
    LOSS_OF_FUNCTION = "Loss of Function"
    NEOMORPHIC = "Neomorphic"
    DOMINANT_NEGATIVE = "Dominant Negative"
    NA = "N/A"


@unique
class CIViCEvidenceStatus(str, Enum):
    """Curation status of an evidence item."""
    SUBMITTED = "submitted"
    ACCEPTED = "accepted"
    REJECTED = "rejected"


# ── Domain Models ────────────────────────────────────────────────────────────

class CIViCSource(BaseModel):
    """Literature source backing an evidence item."""
    model_config = ConfigDict(populate_by_name=True)

    id: int
    source_type: str = ""
    citation_id: Optional[str] = None
    name: str = ""
    title: str = ""
    abstract: str = ""
    asco_abstract_id: Optional[int] = None
    author_string: str = ""
    journal: str = ""
    full_journal_title: str = ""
    publication_year: Optional[int] = None
    pubmed_id: Optional[str] = None
    pmc_id: Optional[str] = None


class CIViCDisease(BaseModel):
    """Disease entity in CIViC."""
    model_config = ConfigDict(populate_by_name=True)

    id: int
    name: str
    display_name: str = ""
    doid: Optional[str] = None
    disease_url: str = ""
    aliases: list[str] = Field(default_factory=list)


class CIViCTherapy(BaseModel):
    """Therapy / drug entity in CIViC."""
    model_config = ConfigDict(populate_by_name=True)

    id: int
    name: str
    ncit_id: Optional[str] = None
    therapy_url: str = ""
    aliases: list[str] = Field(default_factory=list)


class CIViCGene(BaseModel):
    """Gene entity in CIViC."""
    model_config = ConfigDict(populate_by_name=True)

    id: int
    name: str
    entrez_id: int
    description: str = ""
    aliases: list[str] = Field(default_factory=list)
    sources: list[CIViCSource] = Field(default_factory=list)


class CIViCVariant(BaseModel):
    """Variant entity in CIViC."""
    model_config = ConfigDict(populate_by_name=True)

    id: int
    name: str
    full_name: str = ""
    gene_id: int = 0
    gene: Optional[CIViCGene] = None
    entrez_id: Optional[int] = None
    variant_types: list[str] = Field(default_factory=list)
    hgvs_expressions: list[str] = Field(default_factory=list)
    clinvar_entries: list[str] = Field(default_factory=list)
    allele_registry_id: Optional[str] = None
    coordinates: Optional[dict] = None
    single_variant_molecular_profile_id: Optional[int] = None


class CIViCMolecularProfile(BaseModel):
    """Molecular profile (single-variant or compound)."""
    model_config = ConfigDict(populate_by_name=True)

    id: int
    name: str
    description: str = ""
    molecular_profile_score: Optional[float] = None
    variants: list[CIViCVariant] = Field(default_factory=list)
    aliases: list[str] = Field(default_factory=list)
    parsed_name: Optional[list[dict]] = None


class CIViCEvidenceItem(BaseModel):
    """A single evidence item curated by the CIViC community."""
    model_config = ConfigDict(populate_by_name=True)

    id: int
    name: str = ""
    description: str = ""
    status: CIViCEvidenceStatus = CIViCEvidenceStatus.SUBMITTED
    evidence_type: CIViCEvidenceType = CIViCEvidenceType.PREDICTIVE
    evidence_level: CIViCEvidenceLevel = CIViCEvidenceLevel.E
    evidence_direction: CIViCEvidenceDirection = CIViCEvidenceDirection.SUPPORTS
    significance: CIViCEvidenceSignificance = CIViCEvidenceSignificance.NA

    disease: Optional[CIViCDisease] = None
    therapies: list[CIViCTherapy] = Field(default_factory=list)
    molecular_profile: Optional[CIViCMolecularProfile] = None
    source: Optional[CIViCSource] = None

    variant_origin: str = ""
    rating: Optional[int] = None
    therapy_interaction_type: Optional[str] = None

    created_at: Optional[datetime.datetime] = None
    updated_at: Optional[datetime.datetime] = None


class CIViCAssertion(BaseModel):
    """A CIViC assertion aggregating evidence for a clinical claim."""
    model_config = ConfigDict(populate_by_name=True)

    id: int
    name: str = ""
    description: str = ""
    status: str = ""
    assertion_type: str = ""
    assertion_direction: str = ""
    significance: str = ""
    fda_companion_test: bool = False
    fda_regulatory_approval: bool = False
    nccn_guideline: Optional[str] = None
    nccn_guideline_version: Optional[str] = None
    amp_level: Optional[str] = None

    disease: Optional[CIViCDisease] = None
    therapies: list[CIViCTherapy] = Field(default_factory=list)
    molecular_profile: Optional[CIViCMolecularProfile] = None
    evidence_items: list[CIViCEvidenceItem] = Field(default_factory=list)

    acmg_codes: list[str] = Field(default_factory=list)
    phenotypes: list[str] = Field(default_factory=list)

    submitted_at: Optional[datetime.datetime] = None
    accepted_at: Optional[datetime.datetime] = None
