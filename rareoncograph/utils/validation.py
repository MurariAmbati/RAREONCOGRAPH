"""
Validation utilities for RareOncoGraph.

Provides:
- validate_gene_symbol  — check against HGNC-style pattern
- validate_hgvs         — validate HGVS protein/cDNA syntax
- validate_icd_o3       — ICD-O-3 morphology/topography codes
- validate_pmid         — PubMed identifier
- validate_nct_id       — ClinicalTrials.gov NCT number
- validate_email        — RFC-like email check
- validate_url          — URL format check
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ValidationResult:
    """Outcome of a validation check."""

    valid: bool
    normalized: str
    message: str = ""


# ---------------------------------------------------------------------------
# Gene symbol
# ---------------------------------------------------------------------------

_GENE_SYMBOL_RE = re.compile(r"^[A-Z][A-Z0-9\-]{0,19}$")
_KNOWN_PREFIXES = {"LOC", "LINC", "MIR", "SNORD", "SNORA", "RNU"}


def validate_gene_symbol(symbol: str) -> ValidationResult:
    """Validate a gene symbol against HGNC naming conventions.

    Rules:
    - 1-20 uppercase alphanumeric characters (hyphens allowed)
    - Must start with a letter
    - Known prefixes (LOC, LINC, MIR…) are accepted
    """
    norm = symbol.strip().upper()
    if not norm:
        return ValidationResult(False, norm, "Empty gene symbol")
    if _GENE_SYMBOL_RE.match(norm):
        return ValidationResult(True, norm)
    return ValidationResult(False, norm, f"Invalid gene symbol format: '{norm}'")


# ---------------------------------------------------------------------------
# HGVS
# ---------------------------------------------------------------------------

_HGVS_PROTEIN_RE = re.compile(
    r"^p\."
    r"("
    r"[A-Z][a-z]{2}\d+[A-Z][a-z]{2}"    # missense (e.g. Val600Glu)
    r"|[A-Z][a-z]{2}\d+\*"               # stop-gain
    r"|[A-Z][a-z]{2}\d+="                # synonymous
    r"|[A-Z][a-z]{2}\d+del"              # deletion
    r"|[A-Z][a-z]{2}\d+dup"              # duplication
    r"|[A-Z][a-z]{2}\d+fs(\*\d+)?"       # frameshift
    r"|[A-Z]\d+[A-Z\*=]"                 # 1-letter forms
    r")"
    r"$"
)

_HGVS_CDNA_RE = re.compile(
    r"^c\."
    r"("
    r"\d+[ACGT]>[ACGT]"                  # substitution
    r"|\d+_\d+del[ACGT]*"               # deletion
    r"|\d+_\d+ins[ACGT]+"               # insertion
    r"|\d+_\d+dup"                       # duplication
    r"|\d+[+\-]\d+[ACGT]>[ACGT]"        # intronic
    r"|\*\d+[ACGT]>[ACGT]"              # 3'UTR
    r"|\-\d+[ACGT]>[ACGT]"              # 5'UTR
    r")"
    r"$"
)

_HGVS_GENOMIC_RE = re.compile(
    r"^g\.\d+([_\d]+)?(del|ins|dup|[ACGT]>[ACGT])"
)


def validate_hgvs(expression: str) -> ValidationResult:
    """Validate an HGVS expression (protein, cDNA, or genomic)."""
    norm = expression.strip()
    if not norm:
        return ValidationResult(False, norm, "Empty HGVS expression")

    if norm.startswith("p."):
        if _HGVS_PROTEIN_RE.match(norm):
            return ValidationResult(True, norm)
        return ValidationResult(False, norm, "Invalid HGVS protein syntax")

    if norm.startswith("c."):
        if _HGVS_CDNA_RE.match(norm):
            return ValidationResult(True, norm)
        return ValidationResult(False, norm, "Invalid HGVS cDNA syntax")

    if norm.startswith("g."):
        if _HGVS_GENOMIC_RE.match(norm):
            return ValidationResult(True, norm)
        return ValidationResult(False, norm, "Invalid HGVS genomic syntax")

    return ValidationResult(False, norm, "Unrecognised HGVS prefix (expected p., c., or g.)")


# ---------------------------------------------------------------------------
# ICD-O-3
# ---------------------------------------------------------------------------

_ICD_O3_MORPHOLOGY_RE = re.compile(r"^\d{4}/[0-3]$")
_ICD_O3_TOPOGRAPHY_RE = re.compile(r"^C\d{2}\.\d$")


def validate_icd_o3(code: str, *, code_type: str = "auto") -> ValidationResult:
    """Validate an ICD-O-3 morphology or topography code.

    Parameters
    ----------
    code_type:
        ``"morphology"``, ``"topography"``, or ``"auto"`` (detect).
    """
    norm = code.strip().upper()
    if not norm:
        return ValidationResult(False, norm, "Empty ICD-O-3 code")

    if code_type == "auto":
        code_type = "topography" if norm.startswith("C") else "morphology"

    if code_type == "morphology":
        if _ICD_O3_MORPHOLOGY_RE.match(norm):
            return ValidationResult(True, norm)
        return ValidationResult(False, norm, "Invalid morphology format (expected NNNN/B)")

    if code_type == "topography":
        if _ICD_O3_TOPOGRAPHY_RE.match(norm):
            return ValidationResult(True, norm)
        return ValidationResult(False, norm, "Invalid topography format (expected CNN.N)")

    return ValidationResult(False, norm, f"Unknown code_type: {code_type}")


# ---------------------------------------------------------------------------
# PMID
# ---------------------------------------------------------------------------

_PMID_RE = re.compile(r"^\d{1,8}$")


def validate_pmid(pmid: str | int) -> ValidationResult:
    """Validate a PubMed ID (1-8 digit integer)."""
    norm = str(pmid).strip()
    if _PMID_RE.match(norm):
        return ValidationResult(True, norm)
    return ValidationResult(False, norm, "Invalid PMID format (expected 1-8 digits)")


# ---------------------------------------------------------------------------
# NCT ID
# ---------------------------------------------------------------------------

_NCT_RE = re.compile(r"^NCT\d{8}$")


def validate_nct_id(nct: str) -> ValidationResult:
    """Validate a ClinicalTrials.gov identifier (NCT + 8 digits)."""
    norm = nct.strip().upper()
    if _NCT_RE.match(norm):
        return ValidationResult(True, norm)
    return ValidationResult(False, norm, "Invalid NCT ID (expected NCT followed by 8 digits)")


# ---------------------------------------------------------------------------
# Email
# ---------------------------------------------------------------------------

_EMAIL_RE = re.compile(
    r"^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$"
)


def validate_email(email: str) -> ValidationResult:
    """Basic email format validation."""
    norm = email.strip()
    if _EMAIL_RE.match(norm):
        return ValidationResult(True, norm)
    return ValidationResult(False, norm, "Invalid email format")


# ---------------------------------------------------------------------------
# URL
# ---------------------------------------------------------------------------

_URL_RE = re.compile(
    r"^https?://"
    r"[a-zA-Z0-9\-]+(\.[a-zA-Z0-9\-]+)+"
    r"(/[^\s]*)?$"
)


def validate_url(url: str) -> ValidationResult:
    """Basic URL format validation (http/https)."""
    norm = url.strip()
    if _URL_RE.match(norm):
        return ValidationResult(True, norm)
    return ValidationResult(False, norm, "Invalid URL format")


# ---------------------------------------------------------------------------
# Batch validator
# ---------------------------------------------------------------------------


def validate_batch(
    items: list[tuple[str, str]],
) -> list[ValidationResult]:
    """Validate a batch of ``(type, value)`` pairs.

    Supported types: ``gene``, ``hgvs``, ``pmid``, ``nct``, ``icd_o3``,
    ``email``, ``url``.
    """
    dispatchers = {
        "gene": validate_gene_symbol,
        "hgvs": validate_hgvs,
        "pmid": validate_pmid,
        "nct": validate_nct_id,
        "icd_o3": validate_icd_o3,
        "email": validate_email,
        "url": validate_url,
    }
    results: list[ValidationResult] = []
    for type_key, value in items:
        fn = dispatchers.get(type_key)
        if fn is None:
            results.append(ValidationResult(False, value, f"Unknown type: {type_key}"))
        else:
            results.append(fn(value))
    return results
