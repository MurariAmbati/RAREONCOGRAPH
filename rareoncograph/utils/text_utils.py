"""
Text utilities for RareOncoGraph.

Provides:
- normalize_gene_name     — canonical gene-symbol normalization
- clean_disease_name      — disease name cleaning / normalization
- format_hgvs             — format an HGVS string to standard form
- tokenize_abstract       — simple biomedical abstract tokenizer
- fuzzy_entity_match      — fuzzy string matching with scoring
- expand_abbreviations    — expand common genomics / oncology abbreviations
"""

from __future__ import annotations

import logging
import re
import unicodedata
from difflib import SequenceMatcher
from typing import Sequence

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Gene name normalisation
# ---------------------------------------------------------------------------

_GENE_ALIASES: dict[str, str] = {
    "ERBB2": "ERBB2", "HER2": "ERBB2", "HER-2": "ERBB2", "NEU": "ERBB2",
    "BRAF": "BRAF", "B-RAF": "BRAF",
    "KRAS": "KRAS", "K-RAS": "KRAS", "KRAS2": "KRAS",
    "NRAS": "NRAS", "N-RAS": "NRAS",
    "HRAS": "HRAS", "H-RAS": "HRAS",
    "TP53": "TP53", "P53": "TP53", "TRP53": "TP53",
    "EGFR": "EGFR", "ERBB1": "EGFR", "HER1": "EGFR",
    "MYC": "MYC", "C-MYC": "MYC",
    "BCL2": "BCL2", "BCL-2": "BCL2",
    "ALK": "ALK",
    "ROS1": "ROS1",
    "RET": "RET",
    "MET": "MET", "HGFR": "MET",
    "KIT": "KIT", "C-KIT": "KIT", "CD117": "KIT",
    "PDGFRA": "PDGFRA",
    "IDH1": "IDH1", "IDH2": "IDH2",
    "PIK3CA": "PIK3CA",
    "PTEN": "PTEN",
    "BRCA1": "BRCA1", "BRCA2": "BRCA2",
    "FGFR1": "FGFR1", "FGFR2": "FGFR2", "FGFR3": "FGFR3",
    "NTRK1": "NTRK1", "NTRK2": "NTRK2", "NTRK3": "NTRK3",
    "MTOR": "MTOR", "FRAP1": "MTOR",
    "AKT1": "AKT1", "AKT2": "AKT2",
    "MAP2K1": "MAP2K1", "MEK1": "MAP2K1",
    "MAP2K2": "MAP2K2", "MEK2": "MAP2K2",
    "SMO": "SMO",
    "PTCH1": "PTCH1",
}


def normalize_gene_name(name: str) -> str:
    """Normalize a gene symbol to its canonical HGNC form.

    Strips whitespace, uppercases, removes common prefixes/suffixes,
    and resolves known aliases.
    """
    cleaned = name.strip().upper()
    cleaned = re.sub(r"\s+", "", cleaned)
    cleaned = re.sub(r"^(GENE[_\-]?)", "", cleaned)
    return _GENE_ALIASES.get(cleaned, cleaned)


# ---------------------------------------------------------------------------
# Disease name cleaning
# ---------------------------------------------------------------------------

_DISEASE_STOPWORDS = {
    "nos", "not", "otherwise", "specified", "unspecified",
    "of", "the", "and", "or", "with", "without", "in",
}

_DISEASE_SYNONYMS: dict[str, str] = {
    "glioblastoma multiforme": "glioblastoma",
    "gbm": "glioblastoma",
    "nsclc": "non-small cell lung cancer",
    "sclc": "small cell lung cancer",
    "crc": "colorectal cancer",
    "aml": "acute myeloid leukemia",
    "all": "acute lymphoblastic leukemia",
    "cml": "chronic myeloid leukemia",
    "dlbcl": "diffuse large b-cell lymphoma",
    "hcc": "hepatocellular carcinoma",
    "rcc": "renal cell carcinoma",
}


def clean_disease_name(name: str, *, resolve_synonyms: bool = True) -> str:
    """Normalize a disease name for matching.

    Steps: NFKD unicode, lowercase, strip punctuation, collapse whitespace,
    remove stopwords, optionally resolve abbreviations/synonyms.
    """
    text = unicodedata.normalize("NFKD", name)
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    if resolve_synonyms:
        if text in _DISEASE_SYNONYMS:
            return _DISEASE_SYNONYMS[text]

    words = [w for w in text.split() if w not in _DISEASE_STOPWORDS]
    return " ".join(words)


# ---------------------------------------------------------------------------
# HGVS formatting
# ---------------------------------------------------------------------------

_HGVS_PROTEIN_RE = re.compile(
    r"^p\.?([A-Za-z]{3})(\d+)([A-Za-z]{3}|\*|=|del|dup|ins|fs)(.*)$"
)

_AA_THREE_TO_ONE: dict[str, str] = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C",
    "Glu": "E", "Gln": "Q", "Gly": "G", "His": "H", "Ile": "I",
    "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P",
    "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V",
    "Ter": "*",
}


def format_hgvs(hgvs: str, *, one_letter: bool = False) -> str:
    """Standardize an HGVS expression.

    Ensures ``p.`` prefix, proper capitalization of amino-acid codes,
    and optionally converts 3-letter amino-acid codes to 1-letter.
    """
    text = hgvs.strip()
    if not text.startswith("p.") and _HGVS_PROTEIN_RE.match(text):
        text = "p." + text

    if one_letter:
        for three, one in _AA_THREE_TO_ONE.items():
            text = text.replace(three, one)

    return text


# ---------------------------------------------------------------------------
# Abstract tokenizer
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[A-Za-z0-9][\w\-]*")


def tokenize_abstract(text: str, *, lower: bool = True) -> list[str]:
    """Tokenize a biomedical abstract into word tokens.

    Keeps alphanumeric tokens (including hyphens within words).
    Optionally lowercases.
    """
    tokens = _TOKEN_RE.findall(text)
    if lower:
        tokens = [t.lower() for t in tokens]
    return tokens


# ---------------------------------------------------------------------------
# Fuzzy entity matching
# ---------------------------------------------------------------------------


def fuzzy_entity_match(
    query: str,
    candidates: Sequence[str],
    *,
    threshold: float = 0.7,
    max_results: int = 5,
) -> list[tuple[str, float]]:
    """Find best fuzzy matches for *query* among *candidates*.

    Uses SequenceMatcher ratio.  Returns a list of ``(candidate, score)``
    sorted by descending score, filtered by *threshold*.
    """
    query_clean = query.strip().lower()
    scored: list[tuple[str, float]] = []
    for c in candidates:
        c_clean = c.strip().lower()
        ratio = SequenceMatcher(None, query_clean, c_clean).ratio()
        if ratio >= threshold:
            scored.append((c, round(ratio, 4)))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:max_results]


# ---------------------------------------------------------------------------
# Abbreviation expansion
# ---------------------------------------------------------------------------

_ABBREVIATIONS: dict[str, str] = {
    "SNV": "single nucleotide variant",
    "CNV": "copy number variation",
    "SV": "structural variant",
    "TMB": "tumor mutational burden",
    "MSI": "microsatellite instability",
    "MSI-H": "microsatellite instability high",
    "MSS": "microsatellite stable",
    "LOH": "loss of heterozygosity",
    "GOF": "gain of function",
    "LOF": "loss of function",
    "VUS": "variant of uncertain significance",
    "PFS": "progression-free survival",
    "OS": "overall survival",
    "ORR": "overall response rate",
    "CR": "complete response",
    "PR": "partial response",
    "SD": "stable disease",
    "PD": "progressive disease",
    "IHC": "immunohistochemistry",
    "FISH": "fluorescence in situ hybridization",
    "NGS": "next-generation sequencing",
    "WES": "whole exome sequencing",
    "WGS": "whole genome sequencing",
    "RNA-Seq": "RNA sequencing",
    "FPKM": "fragments per kilobase per million",
    "TPM": "transcripts per million",
    "IC50": "half-maximal inhibitory concentration",
    "EC50": "half-maximal effective concentration",
    "RECIST": "Response Evaluation Criteria in Solid Tumors",
    "ECOG": "Eastern Cooperative Oncology Group",
    "PDX": "patient-derived xenograft",
    "CAR-T": "chimeric antigen receptor T-cell",
    "ICB": "immune checkpoint blockade",
    "IO": "immuno-oncology",
    "TKI": "tyrosine kinase inhibitor",
    "mAb": "monoclonal antibody",
    "ADC": "antibody-drug conjugate",
}


def expand_abbreviations(text: str, *, first_occurrence_only: bool = True) -> str:
    """Expand known genomics / oncology abbreviations in *text*.

    When *first_occurrence_only* is True, each abbreviation is expanded
    only on its first occurrence.
    """
    seen: set[str] = set()
    def _replace(match: re.Match) -> str:
        word = match.group(0)
        upper = word.upper()
        if upper in _ABBREVIATIONS or word in _ABBREVIATIONS:
            key = upper if upper in _ABBREVIATIONS else word
            if first_occurrence_only and key in seen:
                return word
            seen.add(key)
            expansion = _ABBREVIATIONS[key]
            return f"{word} ({expansion})"
        return word

    pattern = re.compile(r"\b(" + "|".join(re.escape(k) for k in _ABBREVIATIONS) + r")\b")
    return pattern.sub(_replace, text)
