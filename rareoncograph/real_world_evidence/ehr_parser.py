"""
EHR Parser for RareOncoGraph Real-World Evidence Engine.

Extracts structured oncology data from Electronic Health Records via FHIR
resources, ICD-10 codes, medication records, lab results, and free-text
pathology reports with NLP-based entity extraction.
"""

from __future__ import annotations

import datetime
import hashlib
import logging
import re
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

@dataclass
class DiagnosisRecord:
    """Extracted diagnosis entry."""
    icd10_code: str
    display_name: str
    coding_system: str = "ICD-10"
    onset_date: Optional[datetime.date] = None
    status: str = "active"
    is_primary: bool = False
    confidence: ConfidenceScore = 1.0


@dataclass
class MedicationRecord:
    """Extracted medication entry."""
    drug_name: str
    rxnorm_code: Optional[str] = None
    atc_code: Optional[str] = None
    route: str = ""
    dose: str = ""
    unit: str = ""
    frequency: str = ""
    start_date: Optional[datetime.date] = None
    end_date: Optional[datetime.date] = None
    status: str = "active"
    is_chemotherapy: bool = False
    is_immunotherapy: bool = False
    is_targeted: bool = False


@dataclass
class LabResult:
    """Extracted laboratory result."""
    test_name: str
    loinc_code: Optional[str] = None
    value: Optional[float] = None
    unit: str = ""
    reference_low: Optional[float] = None
    reference_high: Optional[float] = None
    is_abnormal: bool = False
    collected_date: Optional[datetime.date] = None
    interpretation: str = ""


@dataclass
class PathologyFinding:
    """Structured pathology report finding."""
    specimen_type: str = ""
    histology: str = ""
    grade: str = ""
    stage_t: str = ""
    stage_n: str = ""
    stage_m: str = ""
    overall_stage: str = ""
    margin_status: str = ""
    ki67_percent: Optional[float] = None
    biomarkers: dict[str, str] = field(default_factory=dict)
    report_date: Optional[datetime.date] = None
    raw_text: str = ""


@dataclass
class TreatmentTimelineEntry:
    """A single entry in a treatment timeline."""
    treatment_name: str
    category: str = ""  # chemotherapy, radiation, surgery, immunotherapy, targeted
    start_date: Optional[datetime.date] = None
    end_date: Optional[datetime.date] = None
    line_of_therapy: Optional[int] = None
    regimen: str = ""
    status: str = ""  # completed, ongoing, discontinued
    discontinuation_reason: str = ""


# ---------------------------------------------------------------------------
# NLP helpers
# ---------------------------------------------------------------------------

_ICD10_ONCOLOGY_PREFIXES = {"C", "D0", "D1", "D2", "D3", "D4"}

_CHEMO_KEYWORDS = frozenset({
    "carboplatin", "cisplatin", "oxaliplatin", "doxorubicin", "epirubicin",
    "cyclophosphamide", "ifosfamide", "paclitaxel", "docetaxel", "etoposide",
    "vincristine", "vinblastine", "gemcitabine", "capecitabine", "fluorouracil",
    "5-fu", "methotrexate", "bleomycin", "temozolomide", "irinotecan",
    "topotecan", "pemetrexed", "dacarbazine", "melphalan", "busulfan",
})

_IMMUNO_KEYWORDS = frozenset({
    "nivolumab", "pembrolizumab", "atezolizumab", "durvalumab", "avelumab",
    "ipilimumab", "tremelimumab", "cemiplimab", "dostarlimab",
})

_TARGETED_KEYWORDS = frozenset({
    "imatinib", "erlotinib", "gefitinib", "osimertinib", "crizotinib",
    "alectinib", "lorlatinib", "entrectinib", "larotrectinib", "selpercatinib",
    "vemurafenib", "dabrafenib", "trametinib", "cobimetinib", "encorafenib",
    "binimetinib", "olaparib", "rucaparib", "niraparib", "talazoparib",
    "trastuzumab", "pertuzumab", "bevacizumab", "cetuximab", "rituximab",
    "sunitinib", "sorafenib", "lenvatinib", "cabozantinib", "axitinib",
    "everolimus", "temsirolimus", "palbociclib", "ribociclib", "abemaciclib",
    "regorafenib", "ponatinib", "bosutinib", "dasatinib", "nilotinib",
})

_BIOMARKER_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("ER", re.compile(r"\b(?:estrogen\s+receptor|ER)\s*[:\-]?\s*(positive|negative|pos|neg|\+|\-)", re.I)),
    ("PR", re.compile(r"\b(?:progesterone\s+receptor|PR)\s*[:\-]?\s*(positive|negative|pos|neg|\+|\-)", re.I)),
    ("HER2", re.compile(r"\bHER2(?:/neu)?\s*[:\-]?\s*(positive|negative|pos|neg|\+|\-|[0-3]\+|equivocal)", re.I)),
    ("Ki-67", re.compile(r"\bKi[\-\s]?67\s*[:\-]?\s*(\d{1,3})\s*%?", re.I)),
    ("PD-L1", re.compile(r"\bPD[\-\s]?L1\s*(?:TPS|CPS)?\s*[:\-]?\s*(\d{1,3})\s*%?", re.I)),
    ("MSI", re.compile(r"\b(MSI[\-\s]?(?:high|low|stable|H|L|S))\b", re.I)),
    ("TMB", re.compile(r"\bTMB\s*[:\-]?\s*(\d+(?:\.\d+)?)\s*(?:mut(?:ation)?s?/Mb)?", re.I)),
]

_GRADE_PATTERN = re.compile(
    r"(?:grade|Gleason|Fuhrman|WHO\s+grade)\s*[:\-]?\s*(I{1,3}V?|[1-4]|low|high|well|moderate|poor)",
    re.I,
)

_STAGE_PATTERN = re.compile(
    r"\b(?:p?T)([0-4][a-c]?)\s*(?:p?N)([0-3][a-c]?)\s*(?:p?M)([01][a-c]?)",
    re.I,
)

_MARGIN_PATTERN = re.compile(
    r"\bmargins?\s*[:\-]?\s*(positive|negative|involved|clear|close)\b", re.I
)


def _classify_drug(name: str) -> tuple[bool, bool, bool]:
    low = name.lower()
    return (
        low in _CHEMO_KEYWORDS,
        low in _IMMUNO_KEYWORDS,
        low in _TARGETED_KEYWORDS,
    )


def _safe_parse_date(raw: Optional[str]) -> Optional[datetime.date]:
    if not raw:
        return None
    for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%S%z",
                "%m/%d/%Y", "%d-%b-%Y"):
        try:
            return datetime.datetime.strptime(raw[:26], fmt).date()
        except (ValueError, TypeError):
            continue
    return None


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class EHRParser:
    """Extract structured oncology data from EHR (FHIR-based) records."""

    def __init__(self, *, nlp_confidence_threshold: float = 0.6) -> None:
        self._nlp_threshold = nlp_confidence_threshold

    # ------------------------------------------------------------------
    # FHIR bundle parsing
    # ------------------------------------------------------------------

    def parse_fhir_bundle(self, bundle: dict[str, Any]) -> dict[str, Any]:
        """Parse an entire FHIR Bundle and return structured oncology data."""
        if not isinstance(bundle, dict):
            raise DataValidationError("FHIR bundle must be a JSON object")

        resource_type = bundle.get("resourceType", "")
        entries = bundle.get("entry", [])
        if resource_type != "Bundle" or not isinstance(entries, list):
            raise DataValidationError("Invalid FHIR Bundle structure")

        resources_by_type: dict[str, list[dict]] = {}
        for entry in entries:
            res = entry.get("resource", {})
            rt = res.get("resourceType", "Unknown")
            resources_by_type.setdefault(rt, []).append(res)

        patient_id = self._extract_patient_id(resources_by_type)
        diagnoses = self._parse_conditions(resources_by_type.get("Condition", []))
        medications = self._parse_medication_requests(
            resources_by_type.get("MedicationRequest", [])
            + resources_by_type.get("MedicationStatement", [])
            + resources_by_type.get("MedicationAdministration", [])
        )
        labs = self._parse_observations(resources_by_type.get("Observation", []))
        pathology_findings: list[PathologyFinding] = []
        for dr in resources_by_type.get("DiagnosticReport", []):
            finding = self._parse_diagnostic_report(dr)
            if finding:
                pathology_findings.append(finding)

        timeline = self.extract_treatment_timeline(medications)

        return {
            "patient_id": patient_id,
            "diagnoses": diagnoses,
            "medications": medications,
            "labs": labs,
            "pathology_findings": pathology_findings,
            "treatment_timeline": timeline,
            "resource_counts": {k: len(v) for k, v in resources_by_type.items()},
        }

    # ------------------------------------------------------------------
    # Diagnosis extraction
    # ------------------------------------------------------------------

    def extract_diagnoses(
        self, conditions: Sequence[dict[str, Any]]
    ) -> list[DiagnosisRecord]:
        return self._parse_conditions(list(conditions))

    def _parse_conditions(self, conditions: list[dict]) -> list[DiagnosisRecord]:
        results: list[DiagnosisRecord] = []
        for cond in conditions:
            codings = self._get_codings(cond.get("code", {}))
            for coding in codings:
                code = coding.get("code", "")
                system = coding.get("system", "")
                display = coding.get("display", code)
                if self._is_oncology_code(code, system):
                    onset = _safe_parse_date(
                        cond.get("onsetDateTime") or cond.get("recordedDate")
                    )
                    clinical_status = (
                        cond.get("clinicalStatus", {})
                        .get("coding", [{}])[0]
                        .get("code", "active")
                        if isinstance(cond.get("clinicalStatus"), dict)
                        else "active"
                    )
                    is_primary = any(
                        cat.get("coding", [{}])[0].get("code") == "encounter-diagnosis"
                        for cat in cond.get("category", [])
                        if isinstance(cat, dict)
                    )
                    results.append(DiagnosisRecord(
                        icd10_code=code,
                        display_name=display,
                        coding_system=self._normalise_system(system),
                        onset_date=onset,
                        status=clinical_status,
                        is_primary=is_primary,
                    ))
        return results

    # ------------------------------------------------------------------
    # Medication extraction
    # ------------------------------------------------------------------

    def extract_medications(
        self, resources: Sequence[dict[str, Any]]
    ) -> list[MedicationRecord]:
        return self._parse_medication_requests(list(resources))

    def _parse_medication_requests(self, resources: list[dict]) -> list[MedicationRecord]:
        results: list[MedicationRecord] = []
        for res in resources:
            med_codeable = res.get("medicationCodeableConcept", {})
            codings = self._get_codings(med_codeable)
            if not codings:
                codings = self._get_codings(res.get("medicationReference", {}))

            drug_name = (
                med_codeable.get("text", "")
                or (codings[0].get("display", "") if codings else "")
            )
            if not drug_name:
                continue

            rxnorm = next(
                (c["code"] for c in codings if "rxnorm" in c.get("system", "").lower()),
                None,
            )
            atc = next(
                (c["code"] for c in codings if "atc" in c.get("system", "").lower()),
                None,
            )

            dosage = res.get("dosageInstruction", [{}])
            dose_text = dosage[0].get("text", "") if dosage else ""
            route_coding = dosage[0].get("route", {}).get("text", "") if dosage else ""

            period = res.get("effectivePeriod", {}) or res.get("dispenseRequest", {}).get("validityPeriod", {})
            start = _safe_parse_date(period.get("start"))
            end = _safe_parse_date(period.get("end"))

            is_chemo, is_immuno, is_targeted = _classify_drug(drug_name)

            results.append(MedicationRecord(
                drug_name=drug_name,
                rxnorm_code=rxnorm,
                atc_code=atc,
                route=route_coding,
                dose=dose_text,
                start_date=start,
                end_date=end,
                status=res.get("status", "unknown"),
                is_chemotherapy=is_chemo,
                is_immunotherapy=is_immuno,
                is_targeted=is_targeted,
            ))
        return results

    # ------------------------------------------------------------------
    # Lab extraction
    # ------------------------------------------------------------------

    def extract_labs(
        self, observations: Sequence[dict[str, Any]]
    ) -> list[LabResult]:
        return self._parse_observations(list(observations))

    def _parse_observations(self, observations: list[dict]) -> list[LabResult]:
        results: list[LabResult] = []
        for obs in observations:
            categories = obs.get("category", [])
            is_lab = any(
                any(c.get("code") == "laboratory" for c in cat.get("coding", []))
                for cat in categories
                if isinstance(cat, dict)
            )
            if not is_lab:
                continue

            code_obj = obs.get("code", {})
            codings = self._get_codings(code_obj)
            test_name = code_obj.get("text", "") or (
                codings[0].get("display", "") if codings else ""
            )
            loinc = next(
                (c["code"] for c in codings if "loinc" in c.get("system", "").lower()),
                None,
            )

            value_quantity = obs.get("valueQuantity", {})
            value = value_quantity.get("value")
            unit = value_quantity.get("unit", "")

            ref_range = obs.get("referenceRange", [{}])
            ref_low = ref_range[0].get("low", {}).get("value") if ref_range else None
            ref_high = ref_range[0].get("high", {}).get("value") if ref_range else None

            is_abnormal = False
            if value is not None:
                if ref_low is not None and value < ref_low:
                    is_abnormal = True
                if ref_high is not None and value > ref_high:
                    is_abnormal = True

            interp_codings = obs.get("interpretation", [{}])
            interp = (
                interp_codings[0].get("coding", [{}])[0].get("code", "")
                if interp_codings and isinstance(interp_codings[0], dict)
                else ""
            )

            collected = _safe_parse_date(obs.get("effectiveDateTime"))
            results.append(LabResult(
                test_name=test_name,
                loinc_code=loinc,
                value=value,
                unit=unit,
                reference_low=ref_low,
                reference_high=ref_high,
                is_abnormal=is_abnormal,
                collected_date=collected,
                interpretation=interp,
            ))
        return results

    # ------------------------------------------------------------------
    # Pathology report parsing (NLP)
    # ------------------------------------------------------------------

    def parse_pathology_report(self, text: str) -> PathologyFinding:
        """Parse free-text pathology report into structured findings."""
        if not text or not text.strip():
            raise DataValidationError("Empty pathology report text")

        finding = PathologyFinding(raw_text=text)

        stage_match = _STAGE_PATTERN.search(text)
        if stage_match:
            finding.stage_t = f"T{stage_match.group(1)}"
            finding.stage_n = f"N{stage_match.group(2)}"
            finding.stage_m = f"M{stage_match.group(3)}"
            finding.overall_stage = self._derive_overall_stage(
                stage_match.group(1), stage_match.group(2), stage_match.group(3)
            )

        grade_match = _GRADE_PATTERN.search(text)
        if grade_match:
            finding.grade = grade_match.group(1)

        margin_match = _MARGIN_PATTERN.search(text)
        if margin_match:
            finding.margin_status = margin_match.group(1).lower()

        for marker_name, pattern in _BIOMARKER_PATTERNS:
            m = pattern.search(text)
            if m:
                finding.biomarkers[marker_name] = m.group(1).strip()
                if marker_name == "Ki-67":
                    try:
                        finding.ki67_percent = float(m.group(1))
                    except ValueError:
                        pass

        histology_patterns = [
            re.compile(r"(?:adenocarcinoma|squamous\s+cell\s+carcinoma|"
                       r"sarcoma|melanoma|lymphoma|carcinoma|glioblastoma|"
                       r"mesothelioma|neuroblastoma|rhabdomyosarcoma)", re.I),
        ]
        for pat in histology_patterns:
            hm = pat.search(text)
            if hm:
                finding.histology = hm.group(0).strip()
                break

        return finding

    # ------------------------------------------------------------------
    # Treatment timeline
    # ------------------------------------------------------------------

    def extract_treatment_timeline(
        self, medications: list[MedicationRecord]
    ) -> list[TreatmentTimelineEntry]:
        """Build treatment timeline from medication records."""
        sorted_meds = sorted(
            medications,
            key=lambda m: m.start_date or datetime.date.min,
        )

        entries: list[TreatmentTimelineEntry] = []
        for med in sorted_meds:
            category = "other"
            if med.is_chemotherapy:
                category = "chemotherapy"
            elif med.is_immunotherapy:
                category = "immunotherapy"
            elif med.is_targeted:
                category = "targeted"

            entries.append(TreatmentTimelineEntry(
                treatment_name=med.drug_name,
                category=category,
                start_date=med.start_date,
                end_date=med.end_date,
                status=med.status,
            ))

        self._assign_lines_of_therapy(entries)
        return entries

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _assign_lines_of_therapy(self, entries: list[TreatmentTimelineEntry]) -> None:
        if not entries:
            return
        current_line = 1
        prev_end: Optional[datetime.date] = None
        gap_days = 90

        for entry in entries:
            if entry.category == "other":
                continue
            if prev_end and entry.start_date:
                delta = (entry.start_date - prev_end).days
                if delta > gap_days:
                    current_line += 1
            entry.line_of_therapy = current_line
            if entry.end_date:
                prev_end = entry.end_date

    @staticmethod
    def _extract_patient_id(resources_by_type: dict[str, list[dict]]) -> str:
        patients = resources_by_type.get("Patient", [])
        if patients:
            return patients[0].get("id", "unknown")
        return "unknown"

    @staticmethod
    def _get_codings(codeable_concept: dict) -> list[dict]:
        codings = codeable_concept.get("coding", [])
        return [c for c in codings if isinstance(c, dict)]

    @staticmethod
    def _is_oncology_code(code: str, system: str) -> bool:
        if "icd-10" in system.lower() or "icd10" in system.lower():
            return any(code.upper().startswith(p) for p in _ICD10_ONCOLOGY_PREFIXES)
        return True

    @staticmethod
    def _normalise_system(system: str) -> str:
        low = system.lower()
        if "icd-10" in low or "icd10" in low:
            return "ICD-10"
        if "snomed" in low:
            return "SNOMED-CT"
        if "icd-o" in low:
            return "ICD-O-3"
        return system

    def _parse_diagnostic_report(self, report: dict) -> Optional[PathologyFinding]:
        presented = report.get("presentedForm", [])
        text_parts: list[str] = []
        conclusion = report.get("conclusion", "")
        if conclusion:
            text_parts.append(conclusion)
        for form in presented:
            data = form.get("data")
            if data:
                import base64
                try:
                    text_parts.append(base64.b64decode(data).decode("utf-8", errors="replace"))
                except Exception:
                    pass
        if report.get("text", {}).get("div"):
            raw_html = report["text"]["div"]
            clean = re.sub(r"<[^>]+>", " ", raw_html)
            text_parts.append(clean)

        full_text = "\n".join(text_parts).strip()
        if not full_text:
            return None
        return self.parse_pathology_report(full_text)

    @staticmethod
    def _derive_overall_stage(t: str, n: str, m: str) -> str:
        if m.startswith("1"):
            return "IV"
        t_num = int(t[0]) if t and t[0].isdigit() else 0
        n_num = int(n[0]) if n and n[0].isdigit() else 0
        if t_num == 0 and n_num == 0:
            return "0"
        if t_num <= 2 and n_num == 0:
            return "I" if t_num == 1 else "II"
        if n_num >= 1:
            return "III"
        if t_num >= 3:
            return "III"
        return "II"
