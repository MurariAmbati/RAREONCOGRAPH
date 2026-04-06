"""
ClinicalFeatureExtractor — extract and normalise clinical features from a CaseModel.

Covers age grouping, AJCC 8th-edition stage mapping, histological grade
standardisation, ECOG ↔ Karnofsky conversion, survival data parsing,
and Charlson Comorbidity Index coding.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Optional

from rareoncograph.constants import PEDIATRIC_AGE_CUTOFF, AYA_AGE_RANGE

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Age groups (NCI / WHO aligned)
# ---------------------------------------------------------------------------

_AGE_GROUPS: list[tuple[int, int, str]] = [
    (0, 0, "infant"),
    (1, 4, "early_childhood"),
    (5, 9, "mid_childhood"),
    (10, 14, "adolescent"),
    (15, 19, "late_adolescent"),
    (20, 29, "young_adult"),
    (30, 39, "adult_30s"),
    (40, 49, "adult_40s"),
    (50, 59, "adult_50s"),
    (60, 69, "adult_60s"),
    (70, 79, "elderly_70s"),
    (80, 89, "elderly_80s"),
    (90, 120, "very_elderly"),
]


def age_to_group(age: Optional[int]) -> Optional[str]:
    """Map age in years to a categorical group."""
    if age is None:
        return None
    for lo, hi, label in _AGE_GROUPS:
        if lo <= age <= hi:
            return label
    return "unknown"


def is_aya(age: Optional[int]) -> bool:
    """Return True if age falls in the Adolescent/Young Adult range."""
    if age is None:
        return False
    return AYA_AGE_RANGE[0] <= age <= AYA_AGE_RANGE[1]


def is_pediatric(age: Optional[int]) -> bool:
    """Return True if age is below the pediatric cutoff."""
    if age is None:
        return False
    return age < PEDIATRIC_AGE_CUTOFF


# ---------------------------------------------------------------------------
# AJCC 8th Edition stage mapping
# ---------------------------------------------------------------------------

# Overall stage from TNM combinations (simplified ruleset)
_STAGE_ROMAN = {
    "0": 0, "I": 1, "IA": 1, "IB": 1, "IC": 1,
    "II": 2, "IIA": 2, "IIB": 2, "IIC": 2,
    "III": 3, "IIIA": 3, "IIIB": 3, "IIIC": 3, "IIID": 3,
    "IV": 4, "IVA": 4, "IVB": 4, "IVC": 4,
}

# Numeric stage codes used in some datasets
_STAGE_NUMERIC = {
    "0": "0", "1": "I", "1A": "IA", "1B": "IB", "1C": "IC",
    "2": "II", "2A": "IIA", "2B": "IIB", "2C": "IIC",
    "3": "III", "3A": "IIIA", "3B": "IIIB", "3C": "IIIC",
    "4": "IV", "4A": "IVA", "4B": "IVB",
}


def normalize_stage(raw_stage: Optional[str]) -> Optional[str]:
    """Normalise a stage string to AJCC Roman numeral form.

    Accepts: 'Stage IIIA', 'IIIA', '3A', 'stage_3a', 'pT2N1M0', etc.
    """
    if not raw_stage:
        return None
    s = raw_stage.strip().upper()
    s = re.sub(r"^STAGE[\s_-]*", "", s)
    s = s.replace(" ", "")

    # Try direct Roman lookup
    if s in _STAGE_ROMAN:
        return s

    # Try numeric → Roman
    if s in _STAGE_NUMERIC:
        return _STAGE_NUMERIC[s]

    # Try extracting from TNM (e.g. pT2N1M0 → look for stage suffix)
    stage_match = re.search(r"(?:STAGE)?\s*(IV[ABC]?|III[ABCD]?|II[ABC]?|I[ABC]?|0)", s)
    if stage_match:
        return stage_match.group(1)

    # Infer from M component
    m_match = re.search(r"M1", s)
    if m_match:
        return "IV"

    return s  # return cleaned but unmapped


def stage_to_numeric(stage: Optional[str]) -> Optional[int]:
    """Convert a normalised stage to a numeric 0–4 value."""
    if not stage:
        return None
    norm = normalize_stage(stage)
    if norm and norm in _STAGE_ROMAN:
        return _STAGE_ROMAN[norm]
    return None


def parse_tnm(tnm_string: str) -> dict[str, Optional[str]]:
    """Parse an AJCC pTNM string into its T, N, M components.

    Returns: {prefix, t, n, m}
    """
    s = tnm_string.strip().upper()
    prefix = None
    if s and s[0] in ("P", "C", "Y"):
        prefix = s[0].lower()
        s = s[1:]

    result: dict[str, Optional[str]] = {"prefix": prefix, "t": None, "n": None, "m": None}
    t_m = re.search(r"(T[0-4ISX][A-C]?)", s)
    n_m = re.search(r"(N[0-3X][A-C]?)", s)
    m_m = re.search(r"(M[01X][A-C]?)", s)
    if t_m:
        result["t"] = t_m.group(1)
    if n_m:
        result["n"] = n_m.group(1)
    if m_m:
        result["m"] = m_m.group(1)
    return result


# ---------------------------------------------------------------------------
# Grade standardisation
# ---------------------------------------------------------------------------

_GRADE_MAP: dict[str, str] = {
    "1": "G1", "G1": "G1", "WELL DIFFERENTIATED": "G1", "LOW GRADE": "G1", "LOW": "G1",
    "2": "G2", "G2": "G2", "MODERATELY DIFFERENTIATED": "G2", "INTERMEDIATE": "G2",
    "3": "G3", "G3": "G3", "POORLY DIFFERENTIATED": "G3", "HIGH GRADE": "G3", "HIGH": "G3",
    "4": "G4", "G4": "G4", "UNDIFFERENTIATED": "G4", "ANAPLASTIC": "G4",
    "X": "GX", "GX": "GX", "NOT ASSESSED": "GX", "UNKNOWN": "GX",
}


def normalize_grade(raw_grade: Optional[str]) -> Optional[str]:
    """Normalise a histological grade string to G1/G2/G3/G4/GX format."""
    if not raw_grade:
        return None
    cleaned = raw_grade.strip().upper()
    cleaned = re.sub(r"^GRADE[\s_-]*", "", cleaned)

    if cleaned in _GRADE_MAP:
        return _GRADE_MAP[cleaned]

    # Try extracting number
    m = re.search(r"(\d)", cleaned)
    if m and m.group(1) in _GRADE_MAP:
        return _GRADE_MAP[m.group(1)]

    return "GX"


def grade_to_numeric(grade: Optional[str]) -> Optional[int]:
    """Convert grade to numeric 1-4."""
    norm = normalize_grade(grade)
    if not norm or norm == "GX":
        return None
    try:
        return int(norm[1])
    except (IndexError, ValueError):
        return None


# ---------------------------------------------------------------------------
# ECOG / Karnofsky performance status conversion
# ---------------------------------------------------------------------------

# ECOG → Karnofsky midpoint mapping
_ECOG_TO_KPS: dict[int, int] = {0: 100, 1: 80, 2: 60, 3: 40, 4: 20, 5: 0}

# Karnofsky ranges → ECOG
_KPS_TO_ECOG: list[tuple[int, int, int]] = [
    (90, 100, 0),
    (70, 80, 1),
    (50, 60, 2),
    (30, 40, 3),
    (10, 20, 4),
    (0, 0, 5),
]


def ecog_to_karnofsky(ecog: int) -> Optional[int]:
    """Convert ECOG performance status (0-5) to Karnofsky score (0-100)."""
    return _ECOG_TO_KPS.get(ecog)


def karnofsky_to_ecog(kps: int) -> Optional[int]:
    """Convert Karnofsky score (0-100) to ECOG performance status (0-5)."""
    for lo, hi, ecog in _KPS_TO_ECOG:
        if lo <= kps <= hi:
            return ecog
    return None


def normalize_performance_status(
    ecog: Optional[int] = None,
    karnofsky: Optional[int] = None,
) -> dict[str, Optional[int]]:
    """Return both ECOG and Karnofsky, converting whichever is available."""
    result: dict[str, Optional[int]] = {"ecog": ecog, "karnofsky": karnofsky}
    if ecog is not None and karnofsky is None:
        result["karnofsky"] = ecog_to_karnofsky(ecog)
    elif karnofsky is not None and ecog is None:
        result["ecog"] = karnofsky_to_ecog(karnofsky)
    return result


# ---------------------------------------------------------------------------
# Charlson Comorbidity Index
# ---------------------------------------------------------------------------

# Condition → (weight, regex)
_CHARLSON_CONDITIONS: list[tuple[str, int, re.Pattern[str]]] = [
    ("myocardial_infarction",    1, re.compile(r"myocardial infarction|mi\b|heart attack", re.I)),
    ("congestive_heart_failure", 1, re.compile(r"congestive heart failure|chf\b|heart failure", re.I)),
    ("peripheral_vascular",      1, re.compile(r"peripheral vascular|pvd\b|claudication", re.I)),
    ("cerebrovascular",          1, re.compile(r"cerebrovascular|stroke|tia\b|cva\b", re.I)),
    ("dementia",                 1, re.compile(r"dementia|alzheimer", re.I)),
    ("chronic_pulmonary",        1, re.compile(r"copd|chronic pulmonary|chronic lung|emphysema|chronic bronchitis", re.I)),
    ("connective_tissue",        1, re.compile(r"connective tissue|lupus|rheumatoid|sle\b|scleroderma|polymyositis", re.I)),
    ("peptic_ulcer",             1, re.compile(r"peptic ulcer|gastric ulcer|duodenal ulcer", re.I)),
    ("mild_liver",               1, re.compile(r"mild liver|chronic hepatitis|fatty liver", re.I)),
    ("diabetes_uncomplicated",   1, re.compile(r"diabetes(?!.*(?:complicat|organ|end.organ|renal|retino))", re.I)),
    ("diabetes_complicated",     2, re.compile(r"diabetes.*(?:complicat|organ|end.organ|renal|retino)", re.I)),
    ("hemiplegia",               2, re.compile(r"hemiplegia|paraplegia|quadriplegia", re.I)),
    ("renal_disease",            2, re.compile(r"renal disease|chronic kidney|ckd\b|dialysis|kidney failure", re.I)),
    ("solid_tumor_no_mets",      2, re.compile(r"solid tumor|solid tumour|malignant neoplasm(?!.*metast)", re.I)),
    ("leukemia",                 2, re.compile(r"leukemia|leukaemia", re.I)),
    ("lymphoma",                 2, re.compile(r"lymphoma|hodgkin|non.hodgkin", re.I)),
    ("moderate_severe_liver",    3, re.compile(r"severe liver|cirrhosis|portal hypertension|variceal", re.I)),
    ("metastatic_solid_tumor",   6, re.compile(r"metastatic|metastases|stage iv|distant spread", re.I)),
    ("aids_hiv",                 6, re.compile(r"aids\b|hiv\b|human immunodeficiency", re.I)),
]


def compute_charlson_index(
    comorbidities: list[str],
    age: Optional[int] = None,
) -> int:
    """Compute the Charlson Comorbidity Index from free-text comorbidity strings.

    Optionally includes an age component (1 point per decade over 40, up to 4).
    """
    score = 0
    matched: set[str] = set()
    all_text = " ".join(comorbidities).lower()

    for name, weight, pattern in _CHARLSON_CONDITIONS:
        if name not in matched and pattern.search(all_text):
            score += weight
            matched.add(name)

    # Age component
    if age is not None and age > 40:
        age_points = min((age - 40) // 10, 4)
        score += age_points

    return score


# ---------------------------------------------------------------------------
# Survival data parsing
# ---------------------------------------------------------------------------

def parse_survival_months(
    raw_value: Any,
    unit: str = "months",
) -> Optional[float]:
    """Parse a survival value from various representations.

    Handles numeric, string ('12.5 months'), and date-difference inputs.
    """
    if raw_value is None:
        return None

    if isinstance(raw_value, (int, float)):
        val = float(raw_value)
        if unit == "days":
            return val / 30.44
        if unit == "years":
            return val * 12.0
        return val

    if isinstance(raw_value, str):
        # Try extracting a number
        m = re.search(r"([\d.]+)\s*(months?|days?|years?|mo|yr|d)?", raw_value, re.I)
        if m:
            num = float(m.group(1))
            detected_unit = (m.group(2) or unit).lower()
            if detected_unit.startswith("d"):
                return num / 30.44
            if detected_unit.startswith("y"):
                return num * 12.0
            return num

    return None


def parse_vital_status(raw: Optional[str]) -> Optional[str]:
    """Normalise vital status to 'alive', 'dead', or 'unknown'."""
    if not raw:
        return None
    r = raw.strip().lower()
    if r in ("alive", "living", "a", "1"):
        return "alive"
    if r in ("dead", "deceased", "d", "0", "died"):
        return "dead"
    return "unknown"


# ---------------------------------------------------------------------------
# ClinicalFeatureExtractor
# ---------------------------------------------------------------------------

class ClinicalFeatureExtractor:
    """Extract and normalise clinical features from a case dict or CaseModel.

    This stateless class groups all clinical feature normalisation into a
    single pipeline that can be called per-case.
    """

    def extract(self, raw: dict[str, Any]) -> dict[str, Any]:
        """Extract normalised clinical features from a raw case dict.

        Expected keys (all optional): age, sex, stage, grade, ecog,
        karnofsky, comorbidities, vital_status, survival_months,
        histology, anatomical_site, pathology_features.
        """
        age = raw.get("age") or raw.get("age_at_diagnosis")
        if age is not None:
            age = int(age)

        ps = normalize_performance_status(
            ecog=raw.get("ecog") or raw.get("ecog_ps"),
            karnofsky=raw.get("karnofsky") or raw.get("karnofsky_ps"),
        )

        comorbidities = raw.get("comorbidities", [])
        if isinstance(comorbidities, str):
            comorbidities = [c.strip() for c in comorbidities.split(",") if c.strip()]

        features: dict[str, Any] = {
            "age": age,
            "age_group": age_to_group(age),
            "is_pediatric": is_pediatric(age),
            "is_aya": is_aya(age),
            "sex": self._normalize_sex(raw.get("sex")),
            "stage": normalize_stage(raw.get("stage")),
            "stage_numeric": stage_to_numeric(raw.get("stage")),
            "grade": normalize_grade(raw.get("grade")),
            "grade_numeric": grade_to_numeric(raw.get("grade")),
            "ecog_ps": ps["ecog"],
            "karnofsky_ps": ps["karnofsky"],
            "charlson_index": compute_charlson_index(comorbidities, age),
            "vital_status": parse_vital_status(raw.get("vital_status")),
            "overall_survival_months": parse_survival_months(
                raw.get("os_months") or raw.get("overall_survival_months") or raw.get("survival_months"),
            ),
            "progression_free_survival_months": parse_survival_months(
                raw.get("pfs_months") or raw.get("progression_free_survival_months"),
            ),
            "histology": raw.get("histology"),
            "anatomical_site": raw.get("anatomical_site") or raw.get("site"),
            "pathology_features": raw.get("pathology_features", []),
        }

        # TNM components if a TNM string is provided
        tnm_str = raw.get("tnm") or raw.get("tnm_stage")
        if tnm_str:
            tnm = parse_tnm(tnm_str)
            features["stage_t"] = tnm["t"]
            features["stage_n"] = tnm["n"]
            features["stage_m"] = tnm["m"]
            features["tnm_prefix"] = tnm["prefix"]

        return features

    @staticmethod
    def _normalize_sex(raw: Optional[str]) -> Optional[str]:
        """Normalise sex to 'male', 'female', 'other', or None."""
        if not raw:
            return None
        r = raw.strip().lower()
        if r in ("m", "male", "man", "boy"):
            return "male"
        if r in ("f", "female", "woman", "girl"):
            return "female"
        if r in ("other", "intersex", "non-binary"):
            return "other"
        return None

    def extract_from_case_model(self, case: Any) -> dict[str, Any]:
        """Extract features directly from a CaseModel instance."""
        raw: dict[str, Any] = {}
        clinical = getattr(case, "clinical", None)
        if clinical:
            raw["age"] = getattr(clinical, "age_at_diagnosis", None)
            raw["sex"] = getattr(clinical, "sex", None)
            raw["stage"] = getattr(clinical, "stage", None)
            raw["grade"] = getattr(clinical, "grade", None)
            raw["ecog"] = getattr(clinical, "ecog_ps", None)
            raw["karnofsky"] = getattr(clinical, "karnofsky_ps", None)
            raw["comorbidities"] = getattr(clinical, "comorbidities", [])
            raw["histology"] = getattr(clinical, "histology", None)
            raw["anatomical_site"] = getattr(clinical, "anatomical_site", None)
            raw["pathology_features"] = getattr(clinical, "pathology_features", [])

        outcome = getattr(case, "outcome", None)
        if outcome:
            raw["vital_status"] = getattr(outcome, "vital_status", None)
            raw["os_months"] = getattr(outcome, "overall_survival_months", None)
            raw["pfs_months"] = getattr(outcome, "progression_free_survival_months", None)

        return self.extract(raw)
