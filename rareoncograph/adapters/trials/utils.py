"""
Trial utilities for RareOncoGraph.

Shared helper functions for clinical trial data processing:
- Trial phase normalization
- Recruitment status mapping
- Eligibility criteria parsing (age, biomarkers, diseases)
- NCT ID validation
"""

from __future__ import annotations

import re
from typing import Any, Optional, Sequence

# ── NCT ID validation ────────────────────────────────────────────────────

_NCT_PATTERN = re.compile(r"^NCT\d{8}$")


def is_valid_nct_id(nct_id: str) -> bool:
    """Validate an NCT ID format (NCT followed by 8 digits)."""
    return bool(_NCT_PATTERN.match(nct_id.strip().upper()))


def normalize_nct_id(nct_id: str) -> str:
    """Normalize an NCT ID: strip whitespace and uppercase."""
    cleaned = nct_id.strip().upper()
    if not cleaned.startswith("NCT"):
        cleaned = "NCT" + cleaned
    if not _NCT_PATTERN.match(cleaned):
        raise ValueError(f"Invalid NCT ID format: {nct_id!r}")
    return cleaned


def extract_nct_ids(text: str) -> list[str]:
    """Extract all NCT IDs found in a block of text."""
    return re.findall(r"NCT\d{8}", text.upper())


# ── Phase normalization ──────────────────────────────────────────────────

_PHASE_MAP: dict[str, str] = {
    "early phase 1": "EARLY_PHASE1",
    "early_phase1": "EARLY_PHASE1",
    "early phase1": "EARLY_PHASE1",
    "phase 1": "PHASE1",
    "phase1": "PHASE1",
    "phase i": "PHASE1",
    "i": "PHASE1",
    "1": "PHASE1",
    "phase 1/phase 2": "PHASE1|PHASE2",
    "phase 1/2": "PHASE1|PHASE2",
    "phase i/ii": "PHASE1|PHASE2",
    "1/2": "PHASE1|PHASE2",
    "phase 2": "PHASE2",
    "phase2": "PHASE2",
    "phase ii": "PHASE2",
    "ii": "PHASE2",
    "2": "PHASE2",
    "phase 2/phase 3": "PHASE2|PHASE3",
    "phase 2/3": "PHASE2|PHASE3",
    "phase ii/iii": "PHASE2|PHASE3",
    "2/3": "PHASE2|PHASE3",
    "phase 3": "PHASE3",
    "phase3": "PHASE3",
    "phase iii": "PHASE3",
    "iii": "PHASE3",
    "3": "PHASE3",
    "phase 4": "PHASE4",
    "phase4": "PHASE4",
    "phase iv": "PHASE4",
    "iv": "PHASE4",
    "4": "PHASE4",
    "n/a": "NA",
    "na": "NA",
    "not applicable": "NA",
}


def normalize_phase(phase: str) -> list[str]:
    """Normalize a trial phase string to canonical CT.gov v2 API values.

    Returns a list because some phases (e.g. "Phase 1/2") map to multiple.

    Examples
    --------
    >>> normalize_phase("Phase II")
    ['PHASE2']
    >>> normalize_phase("Phase 1/2")
    ['PHASE1', 'PHASE2']
    """
    cleaned = phase.strip().lower()
    mapped = _PHASE_MAP.get(cleaned, "")
    if not mapped:
        # Try partial matching
        for key, value in _PHASE_MAP.items():
            if key in cleaned:
                mapped = value
                break
    if not mapped:
        return ["NA"]
    return mapped.split("|")


# ── Status mapping ───────────────────────────────────────────────────────

_STATUS_MAP: dict[str, str] = {
    "not yet recruiting": "NOT_YET_RECRUITING",
    "recruiting": "RECRUITING",
    "enrolling by invitation": "ENROLLING_BY_INVITATION",
    "active, not recruiting": "ACTIVE_NOT_RECRUITING",
    "active not recruiting": "ACTIVE_NOT_RECRUITING",
    "suspended": "SUSPENDED",
    "terminated": "TERMINATED",
    "completed": "COMPLETED",
    "withdrawn": "WITHDRAWN",
    "unknown status": "UNKNOWN",
    "unknown": "UNKNOWN",
    "available": "UNKNOWN",
    "no longer available": "TERMINATED",
    "temporarily not available": "SUSPENDED",
    "approved for marketing": "COMPLETED",
}


def normalize_status(status: str) -> str:
    """Normalize a recruitment status string to a canonical value.

    Examples
    --------
    >>> normalize_status("Active, not recruiting")
    'ACTIVE_NOT_RECRUITING'
    >>> normalize_status("Recruiting")
    'RECRUITING'
    """
    cleaned = status.strip().lower()
    return _STATUS_MAP.get(cleaned, "UNKNOWN")


def is_active_status(status: str) -> bool:
    """Check if a status indicates the trial is actively enrolling."""
    normalized = normalize_status(status)
    return normalized in {
        "NOT_YET_RECRUITING",
        "RECRUITING",
        "ENROLLING_BY_INVITATION",
    }


# ── Eligibility criteria parsing ─────────────────────────────────────────

_AGE_PATTERN = re.compile(
    r"(\d+)\s*(years?|months?|weeks?|days?)",
    re.IGNORECASE,
)


def parse_age_string(age_str: str) -> Optional[int]:
    """Parse an age string like '18 Years' into integer years.

    Examples
    --------
    >>> parse_age_string("18 Years")
    18
    >>> parse_age_string("6 Months")
    0
    """
    if not age_str:
        return None

    match = _AGE_PATTERN.search(age_str)
    if not match:
        return None

    value = int(match.group(1))
    unit = match.group(2).lower()

    if "year" in unit:
        return value
    if "month" in unit:
        return value // 12
    if "week" in unit:
        return value // 52
    if "day" in unit:
        return value // 365
    return value


def parse_eligibility_criteria(criteria_text: str) -> dict[str, list[str]]:
    """Parse eligibility criteria text into inclusion and exclusion lists.

    Splits on 'Inclusion Criteria' and 'Exclusion Criteria' headers,
    then extracts individual bullet-point criteria.

    Returns
    -------
    Dictionary with 'inclusion' and 'exclusion' lists of strings.
    """
    inclusion: list[str] = []
    exclusion: list[str] = []
    current = "inclusion"

    for line in criteria_text.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue

        lower = stripped.lower()
        if "inclusion" in lower and "criteria" in lower:
            current = "inclusion"
            continue
        if "exclusion" in lower and "criteria" in lower:
            current = "exclusion"
            continue

        # Remove bullet markers
        clean = stripped.lstrip("•-*·–1234567890). ").strip()
        if not clean:
            continue

        if current == "inclusion":
            inclusion.append(clean)
        else:
            exclusion.append(clean)

    return {"inclusion": inclusion, "exclusion": exclusion}


_BIOMARKER_PATTERN = re.compile(
    r"\b(?:BRAF|KRAS|NRAS|EGFR|ALK|ROS1|HER2|ERBB2|TP53|PIK3CA|"
    r"BRCA[12]|IDH[12]|FGFR[1-4]|MET|RET|NTRK[1-3]|KIT|PDGFRA|"
    r"CDK[46]|PTEN|APC|MSI-H|TMB-H|PD-L1|MMR|dMMR|MSS|BRAF\s*V600|"
    r"KRAS\s*G12|EGFR\s*(?:L858R|T790M|exon\s*\d+))\b",
    re.IGNORECASE,
)


def extract_biomarkers_from_criteria(criteria_text: str) -> list[str]:
    """Extract gene/biomarker mentions from eligibility criteria text.

    Returns a sorted deduplicated list of biomarker names.
    """
    matches = _BIOMARKER_PATTERN.findall(criteria_text)
    return sorted(set(m.upper().strip() for m in matches))


def extract_age_range(criteria_text: str) -> dict[str, Optional[int]]:
    """Extract minimum and maximum age from criteria text.

    Looks for patterns like 'at least 18 years', 'ages 18-65',
    'under 18 years', etc.
    """
    min_age: Optional[int] = None
    max_age: Optional[int] = None

    # Common patterns
    range_match = re.search(r"ages?\s*(\d+)\s*(?:to|-)\s*(\d+)", criteria_text, re.IGNORECASE)
    if range_match:
        min_age = int(range_match.group(1))
        max_age = int(range_match.group(2))
        return {"min_age": min_age, "max_age": max_age}

    at_least = re.search(r"(?:at\s+least|>=?|minimum\s+(?:age\s+)?(?:of\s+)?)\s*(\d+)\s*years?", criteria_text, re.IGNORECASE)
    if at_least:
        min_age = int(at_least.group(1))

    under = re.search(r"(?:under|<=?|less\s+than|maximum\s+(?:age\s+)?(?:of\s+)?|no\s+(?:older|more)\s+than)\s*(\d+)\s*years?", criteria_text, re.IGNORECASE)
    if under:
        max_age = int(under.group(1))

    return {"min_age": min_age, "max_age": max_age}


def is_pediatric_eligible(
    min_age: Optional[str] = None,
    max_age: Optional[str] = None,
    criteria_text: str = "",
) -> bool:
    """Determine if a trial accepts pediatric patients.

    Checks minimum age (< 18) and scans criteria text for pediatric terms.
    """
    if min_age:
        parsed = parse_age_string(min_age)
        if parsed is not None and parsed < 18:
            return True

    pediatric_terms = [
        "pediatric", "children", "adolescent", "infant",
        "neonatal", "juvenile", "childhood",
    ]
    lower_text = criteria_text.lower()
    return any(term in lower_text for term in pediatric_terms)


# ── Disease term utilities ───────────────────────────────────────────────

def expand_disease_synonyms(disease: str) -> list[str]:
    """Expand a disease name into common synonyms for broader search.

    Returns the original term plus common synonyms / abbreviations.
    """
    synonyms: dict[str, list[str]] = {
        "cholangiocarcinoma": ["bile duct cancer", "biliary tract cancer", "CCA"],
        "mesothelioma": ["malignant mesothelioma", "pleural mesothelioma"],
        "adrenocortical carcinoma": ["adrenal cortex cancer", "ACC"],
        "uveal melanoma": ["ocular melanoma", "eye melanoma", "UM"],
        "thymoma": ["thymic carcinoma", "thymic epithelial tumor"],
        "pheochromocytoma": ["paraganglioma", "PCPG", "pheo/para"],
        "gist": ["gastrointestinal stromal tumor", "gastrointestinal stromal tumour"],
        "sarcoma": ["soft tissue sarcoma", "bone sarcoma"],
        "neuroblastoma": ["peripheral neuroblastic tumor"],
        "medulloblastoma": ["embryonal tumor", "PNET"],
        "glioblastoma": ["GBM", "glioblastoma multiforme"],
        "retinoblastoma": ["RB", "retinal cancer"],
    }

    disease_lower = disease.lower().strip()
    result = [disease]

    for key, syns in synonyms.items():
        if key in disease_lower or disease_lower in key:
            result.extend(syns)
            break

    return list(dict.fromkeys(result))  # Deduplicate, preserve order
