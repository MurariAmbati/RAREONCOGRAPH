"""
Outcome Extractor for RareOncoGraph Real-World Evidence Engine.

Extracts clinical endpoints from EHR-derived data: time-to-event analysis,
RECIST-based response assessment, line-of-therapy identification,
progression-free survival, overall survival, and toxicity events.
"""

from __future__ import annotations

import datetime
import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np

from rareoncograph.constants import DataSource
from rareoncograph.exceptions import (
    DataTransformError,
    DataValidationError,
)
from rareoncograph.types import ConfidenceScore

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Domain models
# ---------------------------------------------------------------------------

RECIST_CATEGORIES = {"CR", "PR", "SD", "PD", "NE"}  # Complete, Partial, Stable, Progressive, Not Evaluable

CTCAE_GRADES = {1: "Mild", 2: "Moderate", 3: "Severe", 4: "Life-threatening", 5: "Death"}


@dataclass
class ProgressionEvent:
    """A dated progression event."""
    date: datetime.date
    evidence_type: str = ""  # imaging, clinical, lab, biopsy
    description: str = ""
    confidence: ConfidenceScore = 1.0
    recist_category: str = ""


@dataclass
class ImagingAssessment:
    """A single imaging assessment with response categorisation."""
    date: datetime.date
    modality: str = ""  # CT, MRI, PET
    target_sum_mm: Optional[float] = None
    baseline_sum_mm: Optional[float] = None
    nadir_sum_mm: Optional[float] = None
    new_lesions: bool = False
    recist_response: str = ""  # CR, PR, SD, PD, NE
    notes: str = ""


@dataclass
class TherapyLine:
    """Identified line of therapy with drug regimen."""
    line_number: int
    regimen: list[str] = field(default_factory=list)
    category: str = ""
    start_date: Optional[datetime.date] = None
    end_date: Optional[datetime.date] = None
    best_response: str = ""
    reason_for_discontinuation: str = ""


@dataclass
class SurvivalResult:
    """Survival endpoint computation result."""
    endpoint: str  # "PFS" or "OS"
    time_months: Optional[float] = None
    event_observed: bool = False
    index_date: Optional[datetime.date] = None
    event_date: Optional[datetime.date] = None
    censoring_date: Optional[datetime.date] = None
    is_censored: bool = False


@dataclass
class ToxicityEvent:
    """Adverse event / toxicity record."""
    term: str
    ctcae_grade: int = 0
    system_organ_class: str = ""
    onset_date: Optional[datetime.date] = None
    resolution_date: Optional[datetime.date] = None
    is_serious: bool = False
    led_to_discontinuation: bool = False
    relatedness: str = ""  # related, possibly related, unrelated


# ---------------------------------------------------------------------------
# Constants for NLP-lite extraction
# ---------------------------------------------------------------------------

_PROGRESSION_KEYWORDS = [
    "progressive disease", "progressed", "progression", "new lesion",
    "new metast", "increase in size", "enlarging", "worsening",
    "recurrence", "relapse",
]

_TOXICITY_SOC_MAP: dict[str, str] = {
    "nausea": "Gastrointestinal disorders",
    "vomiting": "Gastrointestinal disorders",
    "diarrhea": "Gastrointestinal disorders",
    "fatigue": "General disorders",
    "anemia": "Blood and lymphatic system disorders",
    "neutropenia": "Blood and lymphatic system disorders",
    "thrombocytopenia": "Blood and lymphatic system disorders",
    "neuropathy": "Nervous system disorders",
    "rash": "Skin and subcutaneous tissue disorders",
    "hand-foot syndrome": "Skin and subcutaneous tissue disorders",
    "hepatotoxicity": "Hepatobiliary disorders",
    "nephrotoxicity": "Renal and urinary disorders",
    "cardiotoxicity": "Cardiac disorders",
    "pneumonitis": "Respiratory disorders",
    "colitis": "Gastrointestinal disorders",
    "thyroiditis": "Endocrine disorders",
    "mucositis": "Gastrointestinal disorders",
    "alopecia": "Skin and subcutaneous tissue disorders",
    "febrile neutropenia": "Blood and lymphatic system disorders",
}


def _days_to_months(days: int) -> float:
    return round(days / 30.4375, 2)


def _safe_date(raw: Any) -> Optional[datetime.date]:
    if isinstance(raw, datetime.date):
        return raw
    if isinstance(raw, datetime.datetime):
        return raw.date()
    if isinstance(raw, str):
        for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%d-%b-%Y"):
            try:
                return datetime.datetime.strptime(raw[:10], fmt).date()
            except (ValueError, TypeError):
                continue
    return None


# ---------------------------------------------------------------------------
# OutcomeExtractor
# ---------------------------------------------------------------------------

class OutcomeExtractor:
    """Extract clinical outcomes from EHR-derived structured data."""

    def __init__(
        self,
        *,
        recist_threshold_pr: float = -30.0,
        recist_threshold_pd: float = 20.0,
        min_pd_absolute_mm: float = 5.0,
        lot_gap_days: int = 90,
    ) -> None:
        self._pr_threshold = recist_threshold_pr
        self._pd_threshold = recist_threshold_pd
        self._pd_abs_min = min_pd_absolute_mm
        self._lot_gap = lot_gap_days

    # ------------------------------------------------------------------
    # Progression dates
    # ------------------------------------------------------------------

    def extract_progression_dates(
        self,
        imaging_assessments: Sequence[dict[str, Any]],
        clinical_notes: Optional[Sequence[str]] = None,
    ) -> list[ProgressionEvent]:
        """Extract dates of disease progression from imaging and notes."""
        events: list[ProgressionEvent] = []

        parsed = [self._parse_imaging_dict(a) for a in imaging_assessments]
        parsed.sort(key=lambda a: a.date)

        for assess in parsed:
            if assess.recist_response == "PD" or assess.new_lesions:
                events.append(ProgressionEvent(
                    date=assess.date,
                    evidence_type="imaging",
                    description=f"RECIST {assess.recist_response}"
                                + (" + new lesions" if assess.new_lesions else ""),
                    recist_category="PD",
                ))

        if clinical_notes:
            for note_text in clinical_notes:
                note_date, body = self._split_dated_note(note_text)
                if not body:
                    continue
                body_lower = body.lower()
                if any(kw in body_lower for kw in _PROGRESSION_KEYWORDS):
                    events.append(ProgressionEvent(
                        date=note_date or datetime.date.today(),
                        evidence_type="clinical",
                        description="Progression keyword detected in clinical note",
                        confidence=0.75,
                        recist_category="PD",
                    ))

        events.sort(key=lambda e: e.date)
        return events

    # ------------------------------------------------------------------
    # Imaging-based RECIST response
    # ------------------------------------------------------------------

    def extract_response_from_imaging(
        self, imaging_assessments: Sequence[dict[str, Any]]
    ) -> list[ImagingAssessment]:
        """Compute RECIST 1.1 response for each imaging time point."""
        parsed = [self._parse_imaging_dict(a) for a in imaging_assessments]
        parsed.sort(key=lambda a: a.date)

        if not parsed:
            return []

        baseline = parsed[0].target_sum_mm
        nadir = baseline

        results: list[ImagingAssessment] = []
        for assess in parsed:
            if assess.target_sum_mm is not None and baseline is not None:
                if nadir is None or assess.target_sum_mm < nadir:
                    nadir = assess.target_sum_mm
                assess.baseline_sum_mm = baseline
                assess.nadir_sum_mm = nadir
                assess.recist_response = self._classify_recist(
                    baseline, nadir, assess.target_sum_mm, assess.new_lesions
                )
            elif assess.new_lesions:
                assess.recist_response = "PD"
            else:
                assess.recist_response = "NE"
            results.append(assess)

        return results

    def _classify_recist(
        self,
        baseline: float,
        nadir: float,
        current: float,
        new_lesions: bool,
    ) -> str:
        if new_lesions:
            return "PD"
        if baseline == 0:
            return "CR" if current == 0 else "PD"
        if current == 0:
            return "CR"
        pct_change_from_baseline = ((current - baseline) / baseline) * 100
        pct_change_from_nadir = ((current - nadir) / nadir) * 100 if nadir > 0 else 0
        abs_increase = current - nadir

        if pct_change_from_nadir >= self._pd_threshold and abs_increase >= self._pd_abs_min:
            return "PD"
        if pct_change_from_baseline <= self._pr_threshold:
            return "PR"
        return "SD"

    # ------------------------------------------------------------------
    # Lines of therapy
    # ------------------------------------------------------------------

    def identify_lines_of_therapy(
        self, medication_records: Sequence[dict[str, Any]]
    ) -> list[TherapyLine]:
        """Identify sequential lines of therapy from medication records."""
        meds = sorted(
            [self._parse_med_dict(m) for m in medication_records],
            key=lambda m: m.get("start_date") or datetime.date.min,
        )

        if not meds:
            return []

        lines: list[TherapyLine] = []
        current_drugs: list[str] = []
        current_start: Optional[datetime.date] = None
        current_end: Optional[datetime.date] = None
        line_num = 1

        for med in meds:
            med_start = med.get("start_date")
            med_end = med.get("end_date")
            drug = med.get("drug_name", "")

            if current_end and med_start:
                gap = (med_start - current_end).days
                if gap > self._lot_gap:
                    lines.append(TherapyLine(
                        line_number=line_num,
                        regimen=list(current_drugs),
                        start_date=current_start,
                        end_date=current_end,
                    ))
                    line_num += 1
                    current_drugs = []
                    current_start = med_start

            if not current_start:
                current_start = med_start

            current_drugs.append(drug)
            if med_end:
                if current_end is None or med_end > current_end:
                    current_end = med_end

        if current_drugs:
            lines.append(TherapyLine(
                line_number=line_num,
                regimen=list(current_drugs),
                start_date=current_start,
                end_date=current_end,
            ))

        return lines

    # ------------------------------------------------------------------
    # Progression-Free Survival
    # ------------------------------------------------------------------

    def compute_pfs(
        self,
        index_date: Any,
        progression_events: Sequence[ProgressionEvent],
        death_date: Any = None,
        last_contact_date: Any = None,
    ) -> SurvivalResult:
        """Compute PFS from index date to first progression or death."""
        idx = _safe_date(index_date)
        if idx is None:
            raise DataValidationError("index_date is required for PFS computation")

        death_d = _safe_date(death_date)
        last_contact = _safe_date(last_contact_date)

        prog_dates = [e.date for e in progression_events if e.date >= idx]
        prog_dates.sort()

        event_date: Optional[datetime.date] = None
        event_observed = False

        if prog_dates:
            event_date = prog_dates[0]
            event_observed = True
        if death_d and (event_date is None or death_d < event_date):
            event_date = death_d
            event_observed = True

        if event_observed and event_date:
            time_months = _days_to_months((event_date - idx).days)
            return SurvivalResult(
                endpoint="PFS",
                time_months=time_months,
                event_observed=True,
                index_date=idx,
                event_date=event_date,
                is_censored=False,
            )

        censor = last_contact or datetime.date.today()
        time_months = _days_to_months((censor - idx).days)
        return SurvivalResult(
            endpoint="PFS",
            time_months=time_months,
            event_observed=False,
            index_date=idx,
            censoring_date=censor,
            is_censored=True,
        )

    # ------------------------------------------------------------------
    # Overall Survival
    # ------------------------------------------------------------------

    def compute_os(
        self,
        index_date: Any,
        death_date: Any = None,
        last_contact_date: Any = None,
    ) -> SurvivalResult:
        """Compute OS from index date to death or censoring."""
        idx = _safe_date(index_date)
        if idx is None:
            raise DataValidationError("index_date is required for OS computation")

        death_d = _safe_date(death_date)
        last_contact = _safe_date(last_contact_date)

        if death_d and death_d >= idx:
            return SurvivalResult(
                endpoint="OS",
                time_months=_days_to_months((death_d - idx).days),
                event_observed=True,
                index_date=idx,
                event_date=death_d,
                is_censored=False,
            )

        censor = last_contact or datetime.date.today()
        return SurvivalResult(
            endpoint="OS",
            time_months=_days_to_months((censor - idx).days),
            event_observed=False,
            index_date=idx,
            censoring_date=censor,
            is_censored=True,
        )

    # ------------------------------------------------------------------
    # Toxicity extraction
    # ------------------------------------------------------------------

    def extract_toxicity_events(
        self,
        adverse_events: Sequence[dict[str, Any]],
    ) -> list[ToxicityEvent]:
        """Extract structured toxicity events from adverse-event records."""
        results: list[ToxicityEvent] = []
        for ae in adverse_events:
            term = ae.get("term", ae.get("description", "")).strip()
            if not term:
                continue

            grade = ae.get("grade", ae.get("ctcae_grade", 0))
            if isinstance(grade, str):
                try:
                    grade = int(grade)
                except ValueError:
                    grade = 0
            grade = max(0, min(grade, 5))

            soc = ae.get("system_organ_class", "")
            if not soc:
                term_lower = term.lower()
                for tox_term, mapped_soc in _TOXICITY_SOC_MAP.items():
                    if tox_term in term_lower:
                        soc = mapped_soc
                        break

            onset = _safe_date(ae.get("onset_date") or ae.get("start_date"))
            resolution = _safe_date(ae.get("resolution_date") or ae.get("end_date"))
            is_serious = ae.get("is_serious", grade >= 3)
            discontinued = ae.get("led_to_discontinuation", False)
            relatedness = ae.get("relatedness", "possibly related")

            results.append(ToxicityEvent(
                term=term,
                ctcae_grade=grade,
                system_organ_class=soc,
                onset_date=onset,
                resolution_date=resolution,
                is_serious=bool(is_serious),
                led_to_discontinuation=bool(discontinued),
                relatedness=relatedness,
            ))

        results.sort(key=lambda t: t.onset_date or datetime.date.max)
        return results

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_imaging_dict(raw: dict[str, Any]) -> ImagingAssessment:
        d = _safe_date(raw.get("date"))
        if d is None:
            raise DataValidationError("Imaging assessment must have a date")
        return ImagingAssessment(
            date=d,
            modality=raw.get("modality", ""),
            target_sum_mm=raw.get("target_sum_mm"),
            new_lesions=bool(raw.get("new_lesions", False)),
            recist_response=raw.get("recist_response", ""),
            notes=raw.get("notes", ""),
        )

    @staticmethod
    def _parse_med_dict(raw: dict[str, Any]) -> dict[str, Any]:
        return {
            "drug_name": raw.get("drug_name", ""),
            "start_date": _safe_date(raw.get("start_date")),
            "end_date": _safe_date(raw.get("end_date")),
            "category": raw.get("category", ""),
        }

    @staticmethod
    def _split_dated_note(note: str) -> tuple[Optional[datetime.date], str]:
        """Split a note in 'YYYY-MM-DD: text' format."""
        if len(note) >= 10 and note[4] == "-" and note[7] == "-":
            d = _safe_date(note[:10])
            if d:
                body = note[10:].lstrip(": ")
                return d, body
        return None, note
