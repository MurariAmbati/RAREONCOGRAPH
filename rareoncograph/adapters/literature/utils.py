"""
Shared literature utilities for RareOncoGraph.

Provides common helpers used across all literature adapters:
PMID/DOI/PMC identifier normalization, abstract text cleaning,
citation formatting, and relevance scoring heuristics.
"""

from __future__ import annotations

import html
import logging
import re
import unicodedata
from typing import Optional, Sequence

logger = logging.getLogger(__name__)

# ── Identifier patterns ──────────────────────────────────────────────────────

_PMID_RE = re.compile(r"(?:PMID[:\s]*)?(\d{1,9})", re.IGNORECASE)
_DOI_RE = re.compile(r"(10\.\d{4,9}/[^\s]+)")
_PMC_RE = re.compile(r"(?:PMC)(\d{4,9})", re.IGNORECASE)


# =============================================================================
# Identifier normalisation
# =============================================================================


def normalize_pmid(raw: str) -> Optional[str]:
    """Extract and normalise a PubMed ID from free-form text.

    Strips prefixes like ``PMID:`` and validates the numeric range.

    Returns
    -------
    str or None
        The bare numeric PMID, or ``None`` if parsing fails.
    """
    if not raw:
        return None
    raw = raw.strip()
    m = _PMID_RE.search(raw)
    if m:
        pmid = m.group(1).lstrip("0")
        if pmid and int(pmid) > 0:
            return pmid
    return None


def normalize_doi(raw: str) -> Optional[str]:
    """Extract and normalise a DOI from free-form text.

    Strips URL prefixes (``https://doi.org/``) and trailing punctuation.

    Returns
    -------
    str or None
        The canonical DOI string (e.g. ``10.1234/example``), or ``None``.
    """
    if not raw:
        return None
    raw = raw.strip().rstrip(".")
    # Strip common URL prefixes
    for prefix in ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "http://dx.doi.org/"):
        if raw.lower().startswith(prefix):
            raw = raw[len(prefix):]
            break
    m = _DOI_RE.search(raw)
    if m:
        doi = m.group(1).rstrip(".,;)")
        return doi
    return None


def normalize_pmcid(raw: str) -> Optional[str]:
    """Extract and normalise a PubMed Central ID.

    Returns the canonical form ``PMC1234567``.
    """
    if not raw:
        return None
    raw = raw.strip()
    m = _PMC_RE.search(raw)
    if m:
        return f"PMC{m.group(1)}"
    # Already bare digits?
    digits = raw.strip().lstrip("0")
    if digits.isdigit() and len(digits) >= 4:
        return f"PMC{digits}"
    return None


# =============================================================================
# Abstract text cleaning
# =============================================================================

_WHITESPACE_RE = re.compile(r"\s+")
_TAG_RE = re.compile(r"<[^>]+>")
_LABEL_PREFIXES = re.compile(
    r"^(BACKGROUND|OBJECTIVE|METHODS?|RESULTS?|CONCLUSIONS?|PURPOSE|INTRODUCTION"
    r"|AIM|DESIGN|SETTING|PATIENTS?|INTERVENTIONS?|MAIN\s+OUTCOME\s+MEASURES?)[:\s]*",
    re.IGNORECASE | re.MULTILINE,
)


def clean_abstract_text(raw: str) -> str:
    """Clean and normalise abstract text from PubMed or Europe PMC.

    * Decodes HTML entities
    * Strips inline XML/HTML tags
    * Normalises Unicode (NFKC)
    * Collapses whitespace
    * Removes leading section label prefixes if desired
    """
    if not raw:
        return ""
    text = html.unescape(raw)
    text = _TAG_RE.sub("", text)
    text = unicodedata.normalize("NFKC", text)
    text = _WHITESPACE_RE.sub(" ", text)
    return text.strip()


def extract_abstract_sections(raw: str) -> list[dict[str, str]]:
    """Split a structured abstract into labelled sections.

    Many PubMed abstracts use ``BACKGROUND: …  METHODS: …`` patterns.
    This returns a list of ``{"label": …, "text": …}`` dicts.
    If the abstract is not structured, returns a single section with
    label ``"ABSTRACT"``.
    """
    if not raw:
        return []
    lines = raw.strip().split("\n")
    sections: list[dict[str, str]] = []
    current_label = "ABSTRACT"
    current_parts: list[str] = []

    for line in lines:
        m = _LABEL_PREFIXES.match(line.strip())
        if m:
            if current_parts:
                sections.append({
                    "label": current_label,
                    "text": clean_abstract_text(" ".join(current_parts)),
                })
                current_parts = []
            current_label = m.group(1).upper()
            remainder = line[m.end():].strip()
            if remainder:
                current_parts.append(remainder)
        else:
            stripped = line.strip()
            if stripped:
                current_parts.append(stripped)

    if current_parts:
        sections.append({
            "label": current_label,
            "text": clean_abstract_text(" ".join(current_parts)),
        })

    return sections


# =============================================================================
# Citation formatting
# =============================================================================


def format_citation(
    *,
    authors: Sequence[str],
    title: str,
    journal: str,
    year: Optional[int] = None,
    volume: str = "",
    issue: str = "",
    pages: str = "",
    doi: Optional[str] = None,
    pmid: Optional[str] = None,
) -> str:
    """Format a bibliographic citation in AMA-like style.

    Example output::

        Smith J, Doe A et al. Rare Cancer Genomics. *Nature*. 2024;12(3):45-67.
        doi:10.1234/example PMID:39876543
    """
    # Authors
    if not authors:
        author_str = "[No authors listed]"
    elif len(authors) <= 3:
        author_str = ", ".join(authors)
    else:
        author_str = f"{authors[0]}, {authors[1]} et al."

    parts = [f"{author_str}. {title.rstrip('.')}. *{journal}*."]

    if year:
        vol_issue = ""
        if volume:
            vol_issue = volume
            if issue:
                vol_issue += f"({issue})"
        year_str = str(year)
        if vol_issue:
            year_str += f";{vol_issue}"
            if pages:
                year_str += f":{pages}"
        parts.append(f"{year_str}.")

    if doi:
        parts.append(f"doi:{doi}")
    if pmid:
        parts.append(f"PMID:{pmid}")

    return " ".join(parts)


# =============================================================================
# Relevance scoring heuristics
# =============================================================================

# Weights for different signal types
_WEIGHT_TITLE_MATCH = 3.0
_WEIGHT_ABSTRACT_MATCH = 1.5
_WEIGHT_MESH_MATCH = 2.0
_WEIGHT_KEYWORD_MATCH = 1.0
_WEIGHT_RECENCY = 0.5
_WEIGHT_CITATION_COUNT = 0.3
_WEIGHT_CASE_REPORT = -0.2
_WEIGHT_REVIEW = 0.1

import datetime as _dt


def score_relevance(
    *,
    title: str = "",
    abstract: str = "",
    mesh_terms: Sequence[str] = (),
    keywords: Sequence[str] = (),
    query_terms: Sequence[str] = (),
    pub_year: Optional[int] = None,
    citation_count: int = 0,
    is_review: bool = False,
    is_case_report: bool = False,
) -> float:
    """Compute a heuristic relevance score for a literature result.

    Score is in the range [0.0, 1.0]. The scoring combines:
    * Term matches in title, abstract, MeSH headings, and keywords
    * Publication recency (newer = slight boost)
    * Citation count (log-scaled)
    * Publication type adjustments

    Parameters
    ----------
    query_terms:
        Disease, gene, or variant terms to match against.
    """
    if not query_terms:
        return 0.5  # neutral when no query context

    score = 0.0
    max_possible = 0.0

    title_lower = title.lower()
    abstract_lower = abstract.lower()
    mesh_lower = [m.lower() for m in mesh_terms]
    kw_lower = [k.lower() for k in keywords]

    for term in query_terms:
        tl = term.lower()
        # Title match
        max_possible += _WEIGHT_TITLE_MATCH
        if tl in title_lower:
            score += _WEIGHT_TITLE_MATCH

        # Abstract match
        max_possible += _WEIGHT_ABSTRACT_MATCH
        if tl in abstract_lower:
            score += _WEIGHT_ABSTRACT_MATCH

        # MeSH match
        max_possible += _WEIGHT_MESH_MATCH
        if any(tl in m for m in mesh_lower):
            score += _WEIGHT_MESH_MATCH

        # Keyword match
        max_possible += _WEIGHT_KEYWORD_MATCH
        if any(tl in k for k in kw_lower):
            score += _WEIGHT_KEYWORD_MATCH

    # Recency bonus (last 5 years get a boost)
    max_possible += _WEIGHT_RECENCY
    if pub_year and pub_year >= (_dt.datetime.now().year - 5):
        score += _WEIGHT_RECENCY

    # Citation count (log-scaled, capped)
    max_possible += _WEIGHT_CITATION_COUNT
    if citation_count > 0:
        import math
        citation_bonus = min(_WEIGHT_CITATION_COUNT, _WEIGHT_CITATION_COUNT * math.log10(citation_count + 1) / 3)
        score += citation_bonus

    # Publication type adjustments (applied after normalisation)
    type_adj = 0.0
    if is_review:
        type_adj += _WEIGHT_REVIEW
    if is_case_report:
        type_adj += _WEIGHT_CASE_REPORT

    if max_possible > 0:
        normalised = score / max_possible
    else:
        normalised = 0.5

    return max(0.0, min(1.0, normalised + type_adj))
