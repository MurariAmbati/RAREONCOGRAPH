"""
Pydantic v2 models for ClinVar.

Covers variant records, clinical assertions, submitter submissions,
and associated conditions/diseases.
"""

from __future__ import annotations

import datetime
from enum import Enum, unique
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


@unique
class ClinicalSignificance(str, Enum):
    """ClinVar clinical significance classifications."""
    PATHOGENIC = "Pathogenic"
    LIKELY_PATHOGENIC = "Likely pathogenic"
    UNCERTAIN_SIGNIFICANCE = "Uncertain significance"
    LIKELY_BENIGN = "Likely benign"
    BENIGN = "Benign"
    PATHOGENIC_LOW_PENETRANCE = "Pathogenic, low penetrance"
    LIKELY_PATHOGENIC_LOW_PENETRANCE = "Likely pathogenic, low penetrance"
    RISK_FACTOR = "risk factor"
    DRUG_RESPONSE = "drug response"
    ASSOCIATION = "association"
    PROTECTIVE = "protective"
    CONFLICTING = "Conflicting classifications of pathogenicity"
    NOT_PROVIDED = "not provided"
    OTHER = "other"


@unique
class ReviewStatus(str, Enum):
    """ClinVar review status (star rating)."""
    PRACTICE_GUIDELINE = "practice guideline"  # 4 stars
    EXPERT_PANEL = "reviewed by expert panel"  # 3 stars
    CRITERIA_PROVIDED_MULTIPLE = "criteria provided, multiple submitters, no conflicts"  # 2 stars
    CRITERIA_PROVIDED_CONFLICTING = "criteria provided, conflicting classifications"  # 1 star
    CRITERIA_PROVIDED_SINGLE = "criteria provided, single submitter"  # 1 star
    NO_ASSERTION_CRITERIA = "no assertion criteria provided"  # 0 stars
    NO_ASSERTION = "no assertion provided"  # 0 stars
    NO_CLASSIFICATION = "no classification provided"  # 0 stars


# Star assignment
_STAR_RATING: dict[ReviewStatus, int] = {
    ReviewStatus.PRACTICE_GUIDELINE: 4,
    ReviewStatus.EXPERT_PANEL: 3,
    ReviewStatus.CRITERIA_PROVIDED_MULTIPLE: 2,
    ReviewStatus.CRITERIA_PROVIDED_CONFLICTING: 1,
    ReviewStatus.CRITERIA_PROVIDED_SINGLE: 1,
    ReviewStatus.NO_ASSERTION_CRITERIA: 0,
    ReviewStatus.NO_ASSERTION: 0,
    ReviewStatus.NO_CLASSIFICATION: 0,
}


def star_rating_for(status: ReviewStatus) -> int:
    """Return the star rating (0-4) for a ClinVar review status."""
    return _STAR_RATING.get(status, 0)


class ClinVarCondition(BaseModel):
    """A condition (disease) associated with a ClinVar variant."""
    model_config = ConfigDict(populate_by_name=True)

    name: str = ""
    medgen_id: Optional[str] = None
    omim_id: Optional[str] = None
    orphanet_id: Optional[str] = None
    mondo_id: Optional[str] = None
    identifiers: dict[str, str] = Field(default_factory=dict)


class ClinVarSubmission(BaseModel):
    """A single submitter's assertion within ClinVar."""
    model_config = ConfigDict(populate_by_name=True)

    submitter: str = ""
    submitter_id: Optional[str] = None
    clinical_significance: ClinicalSignificance = ClinicalSignificance.NOT_PROVIDED
    review_status: ReviewStatus = ReviewStatus.NO_ASSERTION
    last_evaluated: Optional[datetime.date] = None
    method: str = ""
    condition: Optional[ClinVarCondition] = None
    comment: str = ""
    scv_accession: str = ""  # SCV accession


class ClinVarAssertion(BaseModel):
    """Aggregate assertion for a ClinVar variant-condition pair."""
    model_config = ConfigDict(populate_by_name=True)

    clinical_significance: ClinicalSignificance = ClinicalSignificance.NOT_PROVIDED
    review_status: ReviewStatus = ReviewStatus.NO_ASSERTION
    star_rating: int = 0
    last_evaluated: Optional[datetime.date] = None
    conditions: list[ClinVarCondition] = Field(default_factory=list)
    submissions: list[ClinVarSubmission] = Field(default_factory=list)
    num_submitters: int = 0
    assertion_accession: str = ""  # RCV accession


class ClinVarVariant(BaseModel):
    """A ClinVar variant record."""
    model_config = ConfigDict(populate_by_name=True)

    variation_id: int
    name: str = ""
    variant_type: str = ""
    gene_symbol: Optional[str] = None
    gene_id: Optional[int] = None
    hgvs_coding: Optional[str] = None
    hgvs_protein: Optional[str] = None
    hgvs_genomic: Optional[str] = None
    dbsnp_id: Optional[str] = None
    chromosome: Optional[str] = None
    position_start: Optional[int] = None
    position_end: Optional[int] = None
    reference_allele: Optional[str] = None
    alternate_allele: Optional[str] = None
    assembly: str = "GRCh38"

    assertions: list[ClinVarAssertion] = Field(default_factory=list)

    # Aggregate fields
    overall_significance: ClinicalSignificance = ClinicalSignificance.NOT_PROVIDED
    overall_review_status: ReviewStatus = ReviewStatus.NO_ASSERTION
    overall_star_rating: int = 0
    total_submissions: int = 0
    last_updated: Optional[datetime.date] = None
