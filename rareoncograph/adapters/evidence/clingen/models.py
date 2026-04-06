"""
Pydantic v2 models for ClinGen resources.

Covers gene-disease validity classifications, dosage sensitivity,
somatic clinical actionability ratings, and ClinGen Allele Registry entries.
"""

from __future__ import annotations

import datetime
from enum import Enum, unique
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


# ── Enumerations ─────────────────────────────────────────────────────────────

@unique
class GeneValidityClassification(str, Enum):
    """ClinGen gene-disease validity classifications."""
    DEFINITIVE = "Definitive"
    STRONG = "Strong"
    MODERATE = "Moderate"
    LIMITED = "Limited"
    NO_KNOWN_DISEASE_RELATIONSHIP = "No Known Disease Relationship"
    DISPUTED = "Disputed"
    REFUTED = "Refuted"
    ANIMAL_MODEL_ONLY = "Animal Model Only"


@unique
class DosageSensitivityScore(str, Enum):
    """ClinGen dosage sensitivity scores."""
    SUFFICIENT_EVIDENCE = "3"
    SOME_EVIDENCE = "2"
    LITTLE_EVIDENCE = "1"
    NO_EVIDENCE = "0"
    GENE_ASSOCIATED_RECESSIVE = "40"
    AUTOSOMAL_RECESSIVE = "30"


@unique
class SomaticActionabilityTier(str, Enum):
    """ClinGen Somatic Clinical Actionability tiers."""
    TIER_1 = "Tier 1"  # Strong actionability
    TIER_2 = "Tier 2"  # Potential actionability
    TIER_3 = "Tier 3"  # Unknown actionability
    NA = "N/A"


# ── Domain Models ────────────────────────────────────────────────────────────

class ClinGenGeneValidity(BaseModel):
    """ClinGen gene-disease validity curation."""
    model_config = ConfigDict(populate_by_name=True)

    gene_symbol: str
    gene_id: Optional[str] = None  # HGNC or NCBI Gene ID
    disease_name: str = ""
    disease_id: Optional[str] = None  # MONDO or OMIM ID
    classification: GeneValidityClassification = GeneValidityClassification.LIMITED
    mode_of_inheritance: str = ""
    sop_version: str = ""  # Standard Operating Procedure version
    gcep: str = ""  # Gene Curation Expert Panel name
    classification_date: Optional[datetime.date] = None
    report_url: str = ""
    online_report: str = ""
    genetic_evidence_score: Optional[float] = None
    experimental_evidence_score: Optional[float] = None
    total_score: Optional[float] = None
    animal_model_only: bool = False


class ClinGenDosage(BaseModel):
    """ClinGen dosage sensitivity assessment."""
    model_config = ConfigDict(populate_by_name=True)

    gene_symbol: str
    gene_id: Optional[str] = None
    haploinsufficiency_score: Optional[str] = None
    haploinsufficiency_description: str = ""
    triplosensitivity_score: Optional[str] = None
    triplosensitivity_description: str = ""
    genomic_location: str = ""
    last_evaluated: Optional[datetime.date] = None
    report_url: str = ""
    omim_id: Optional[str] = None


class ClinGenSomaticActionability(BaseModel):
    """ClinGen somatic clinical actionability rating."""
    model_config = ConfigDict(populate_by_name=True)

    gene_symbol: str
    variant_name: str = ""
    disease_name: str = ""
    disease_id: Optional[str] = None
    tier: SomaticActionabilityTier = SomaticActionabilityTier.NA
    actionability_score: Optional[float] = None
    evidence_summary: str = ""
    therapies: list[str] = Field(default_factory=list)
    evidence_url: str = ""
    last_evaluated: Optional[datetime.date] = None

    # Sub-scores
    efficacy_score: Optional[float] = None
    strength_of_evidence: Optional[float] = None
    likelihood_actionability: Optional[float] = None
    safety_tolerability: Optional[float] = None
    feasibility: Optional[float] = None


class ClinGenAllele(BaseModel):
    """ClinGen Allele Registry entry for a canonical allele."""
    model_config = ConfigDict(populate_by_name=True)

    canonical_allele_id: str  # CA ID (e.g. "CA123456")
    hgvs_expressions: list[str] = Field(default_factory=list)
    gene_symbol: Optional[str] = None
    protein_effect: Optional[str] = None
    dbsnp_ids: list[str] = Field(default_factory=list)
    clinvar_ids: list[str] = Field(default_factory=list)
    cosmic_ids: list[str] = Field(default_factory=list)
    reference_genome: str = "GRCh38"
    chromosome: Optional[str] = None
    position: Optional[int] = None
    reference_allele: Optional[str] = None
    alternate_allele: Optional[str] = None
    allele_type: str = ""
