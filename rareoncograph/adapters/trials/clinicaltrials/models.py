"""
Pydantic models for ClinicalTrials.gov v2 API responses.

Represents clinical trial studies, interventions, eligibility criteria,
outcomes, locations, sponsors, and search result wrappers.
"""

from __future__ import annotations

import datetime
from enum import Enum, unique
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


@unique
class CTPhase(str, Enum):
    """Clinical trial phases."""
    EARLY_PHASE_1 = "EARLY_PHASE1"
    PHASE_1 = "PHASE1"
    PHASE_2 = "PHASE2"
    PHASE_3 = "PHASE3"
    PHASE_4 = "PHASE4"
    NA = "NA"


@unique
class CTStatus(str, Enum):
    """Recruitment status of a clinical trial."""
    NOT_YET_RECRUITING = "NOT_YET_RECRUITING"
    RECRUITING = "RECRUITING"
    ENROLLING_BY_INVITATION = "ENROLLING_BY_INVITATION"
    ACTIVE_NOT_RECRUITING = "ACTIVE_NOT_RECRUITING"
    SUSPENDED = "SUSPENDED"
    TERMINATED = "TERMINATED"
    COMPLETED = "COMPLETED"
    WITHDRAWN = "WITHDRAWN"
    UNKNOWN = "UNKNOWN"


@unique
class CTInterventionType(str, Enum):
    """Types of clinical trial interventions."""
    DRUG = "DRUG"
    BIOLOGICAL = "BIOLOGICAL"
    DEVICE = "DEVICE"
    PROCEDURE = "PROCEDURE"
    RADIATION = "RADIATION"
    BEHAVIORAL = "BEHAVIORAL"
    GENETIC = "GENETIC"
    DIETARY_SUPPLEMENT = "DIETARY_SUPPLEMENT"
    COMBINATION_PRODUCT = "COMBINATION_PRODUCT"
    DIAGNOSTIC_TEST = "DIAGNOSTIC_TEST"
    OTHER = "OTHER"


@unique
class CTStudyType(str, Enum):
    """Types of clinical studies."""
    INTERVENTIONAL = "INTERVENTIONAL"
    OBSERVATIONAL = "OBSERVATIONAL"
    EXPANDED_ACCESS = "EXPANDED_ACCESS"


class CTSponsor(BaseModel):
    """A sponsor or collaborator for a clinical trial."""
    model_config = ConfigDict(extra="allow")

    name: str = ""
    class_type: Optional[str] = Field(None, description="INDUSTRY, NIH, FED, NETWORK, OTHER")
    is_lead: bool = False


class CTLocation(BaseModel):
    """A geographic location for trial enrollment."""
    model_config = ConfigDict(extra="allow")

    facility: str = ""
    city: str = ""
    state: Optional[str] = None
    country: str = ""
    zip_code: Optional[str] = None
    status: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None


class CTIntervention(BaseModel):
    """An intervention (drug, biological, device, etc.) being studied."""
    model_config = ConfigDict(extra="allow")

    name: str = ""
    intervention_type: Optional[CTInterventionType] = None
    description: str = ""
    arm_group_labels: list[str] = Field(default_factory=list)
    other_names: list[str] = Field(default_factory=list)


class CTEligibility(BaseModel):
    """Eligibility criteria for a clinical trial."""
    model_config = ConfigDict(extra="allow")

    criteria_text: str = ""
    gender: str = "ALL"
    minimum_age: Optional[str] = None
    maximum_age: Optional[str] = None
    healthy_volunteers: bool = False
    inclusion_criteria: list[str] = Field(default_factory=list)
    exclusion_criteria: list[str] = Field(default_factory=list)
    accepts_pediatric: bool = False
    biomarker_requirements: list[str] = Field(default_factory=list)


class CTOutcome(BaseModel):
    """A primary or secondary outcome measure."""
    model_config = ConfigDict(extra="allow")

    measure: str = ""
    description: str = ""
    time_frame: str = ""
    is_primary: bool = True


class CTStudy(BaseModel):
    """A clinical trial study from ClinicalTrials.gov."""
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    nct_id: str = ""
    org_study_id: Optional[str] = None
    brief_title: str = ""
    official_title: str = ""
    acronym: Optional[str] = None
    status: Optional[CTStatus] = None
    phase: list[CTPhase] = Field(default_factory=list)
    study_type: Optional[CTStudyType] = None
    brief_summary: str = ""
    detailed_description: str = ""
    conditions: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)

    # Dates
    start_date: Optional[str] = None
    completion_date: Optional[str] = None
    first_posted: Optional[str] = None
    last_update_posted: Optional[str] = None

    # Enrollment
    enrollment: Optional[int] = None
    enrollment_type: Optional[str] = None

    # Design
    interventions: list[CTIntervention] = Field(default_factory=list)
    primary_outcomes: list[CTOutcome] = Field(default_factory=list)
    secondary_outcomes: list[CTOutcome] = Field(default_factory=list)
    eligibility: Optional[CTEligibility] = None

    # Organizations
    sponsor: Optional[CTSponsor] = None
    collaborators: list[CTSponsor] = Field(default_factory=list)
    locations: list[CTLocation] = Field(default_factory=list)

    # Biomarkers
    biomarkers_mentioned: list[str] = Field(default_factory=list)
    target_genes: list[str] = Field(default_factory=list)
    is_biomarker_driven: bool = False
    is_rare_disease_trial: bool = False


class CTSearchResult(BaseModel):
    """Paginated search result from ClinicalTrials.gov."""
    studies: list[CTStudy] = Field(default_factory=list)
    total_count: int = 0
    next_page_token: Optional[str] = None
    query_terms: list[str] = Field(default_factory=list)
