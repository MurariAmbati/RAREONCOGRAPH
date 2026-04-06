"""
Pydantic models for the Pediatric Cancer Data Commons (PCDC).

PCDC aggregates clinical, treatment, and outcome data across multiple
pediatric cancer consortia (INSTRuCT, INTERACT, MaGIC, INRG, etc.).
These models capture the harmonised data elements exposed by the
PCDC API.
"""

from __future__ import annotations

import datetime
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


# ─────────────────────────────────────────────────────────────────────
# Subject
# ─────────────────────────────────────────────────────────────────────

class PCDCSubject(BaseModel):
    """A study subject from PCDC."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    subject_id: str = Field(..., description="PCDC subject identifier")
    consortium: Optional[str] = Field(
        None, description="Source consortium (INSTRuCT, INTERACT, MaGIC, etc.)"
    )
    study: Optional[str] = Field(None, description="Source study within consortium")
    sex: Optional[str] = None
    race: Optional[str] = None
    ethnicity: Optional[str] = None
    year_of_birth: Optional[int] = None
    country: Optional[str] = None
    age_at_enrollment_days: Optional[int] = None
    vital_status: Optional[str] = Field(
        None, description="Alive, Dead, Unknown"
    )
    last_known_status_date: Optional[datetime.date] = None
    cause_of_death: Optional[str] = None
    data_contributor: Optional[str] = None


# ─────────────────────────────────────────────────────────────────────
# Diagnosis
# ─────────────────────────────────────────────────────────────────────

class PCDCDiagnosis(BaseModel):
    """Diagnosis information for a PCDC subject."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    subject_id: str = ""
    diagnosis_id: Optional[str] = None
    diagnosis: str = Field("", description="Harmonised diagnosis term")
    diagnosis_category: Optional[str] = Field(
        None, description="Broad category: Leukemia, CNS Tumor, Sarcoma, etc."
    )
    diagnosis_subtype: Optional[str] = None
    morphology: Optional[str] = None
    morphology_code: Optional[str] = Field(None, description="ICD-O-3 morphology code")
    topography: Optional[str] = None
    topography_code: Optional[str] = Field(None, description="ICD-O-3 topography code")
    age_at_diagnosis_days: Optional[int] = None
    stage: Optional[str] = None
    risk_group: Optional[str] = Field(
        None, description="e.g. Low, Intermediate, High, Very High"
    )
    molecular_markers: list[str] = Field(
        default_factory=list,
        description="Known molecular markers at diagnosis",
    )
    cytogenetics: Optional[str] = None
    ploidy: Optional[str] = None
    mrd_status: Optional[str] = Field(
        None, description="Minimal residual disease status"
    )
    cns_involvement: Optional[str] = None
    metastatic_at_diagnosis: Optional[bool] = None
    primary_site: Optional[str] = None
    laterality: Optional[str] = None
    consortium: Optional[str] = None


# ─────────────────────────────────────────────────────────────────────
# Treatment
# ─────────────────────────────────────────────────────────────────────

class PCDCTreatment(BaseModel):
    """Treatment information for a PCDC subject."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    subject_id: str = ""
    treatment_id: Optional[str] = None
    treatment_type: Optional[str] = Field(
        None,
        description="Chemotherapy, Radiation, Surgery, Immunotherapy, "
                    "Stem Cell Transplant, Targeted Therapy, etc.",
    )
    treatment_agent: Optional[str] = Field(
        None, description="Drug or agent name"
    )
    treatment_protocol: Optional[str] = None
    treatment_arm: Optional[str] = None
    treatment_phase: Optional[str] = Field(
        None, description="Induction, Consolidation, Maintenance, etc."
    )
    age_at_treatment_start_days: Optional[int] = None
    treatment_duration_days: Optional[int] = None
    cumulative_dose: Optional[float] = None
    dose_unit: Optional[str] = None
    radiation_site: Optional[str] = None
    radiation_dose_gy: Optional[float] = None
    transplant_type: Optional[str] = Field(
        None, description="Autologous, Allogeneic MRD, Allogeneic MUD, etc."
    )
    response: Optional[str] = Field(
        None, description="CR, PR, SD, PD, etc."
    )
    response_date: Optional[datetime.date] = None
    consortium: Optional[str] = None


# ─────────────────────────────────────────────────────────────────────
# Outcome
# ─────────────────────────────────────────────────────────────────────

class PCDCOutcome(BaseModel):
    """Outcome / event data for a PCDC subject."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    subject_id: str = ""
    outcome_id: Optional[str] = None
    event_type: Optional[str] = Field(
        None,
        description="Relapse, Progression, Second Malignancy, Death, etc.",
    )
    event_date: Optional[datetime.date] = None
    age_at_event_days: Optional[int] = None
    time_to_event_days: Optional[int] = Field(
        None, description="Days from diagnosis to event"
    )
    relapse_site: Optional[str] = None
    relapse_type: Optional[str] = Field(
        None, description="Local, Distant, Combined, Isolated CNS, etc."
    )
    second_malignancy_type: Optional[str] = None
    overall_survival_days: Optional[int] = None
    overall_survival_status: Optional[str] = Field(
        None, description="Alive, Dead, Censored"
    )
    event_free_survival_days: Optional[int] = None
    event_free_survival_status: Optional[str] = None
    cause_of_death: Optional[str] = None
    follow_up_days: Optional[int] = None
    consortium: Optional[str] = None
