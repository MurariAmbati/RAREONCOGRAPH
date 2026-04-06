"""
Shared preclinical utilities for RareOncoGraph.

Provides common helper functions used across preclinical adapters:
- Cell line name normalization
- Tissue / lineage mapping and normalization
- Dependency score statistics
"""

from __future__ import annotations

import math
import re
import statistics
from typing import Any, Optional, Sequence

# ── Cell line name normalization ─────────────────────────────────────────

# Common suffixes and tokens stripped during normalization
_STRIP_SUFFIXES = re.compile(
    r"\s*\[(.*?)\]\s*$"   # e.g., "A549 [NSCLC]"
)
_PARENS = re.compile(r"\s*\(.*?\)\s*")
_WHITESPACE = re.compile(r"\s+")
_NON_ALNUM = re.compile(r"[^a-z0-9]")


def normalize_cell_line_name(name: str) -> str:
    """Normalize a cell line name for matching.

    Lowercases, strips brackets/parenthetical annotations, collapses
    whitespace and special characters to produce a canonical form.

    Examples
    --------
    >>> normalize_cell_line_name("A-549")
    'a549'
    >>> normalize_cell_line_name("HCT 116 [Colon]")
    'hct116'
    >>> normalize_cell_line_name("SK-MEL-28 (melanoma)")
    'skmel28'
    """
    text = name.strip()
    text = _STRIP_SUFFIXES.sub("", text)
    text = _PARENS.sub("", text)
    text = text.lower()
    text = _NON_ALNUM.sub("", text)
    return text


def cell_line_names_match(name_a: str, name_b: str) -> bool:
    """Check if two cell line names refer to the same cell line."""
    return normalize_cell_line_name(name_a) == normalize_cell_line_name(name_b)


# ── Lineage / tissue normalization ───────────────────────────────────────

# Common aliases for lineage names
_LINEAGE_ALIASES: dict[str, str] = {
    "lung nsc": "lung_nsclc",
    "lung nsclc": "lung_nsclc",
    "lung sc": "lung_small_cell",
    "lung sclc": "lung_small_cell",
    "lung small cell": "lung_small_cell",
    "lung non-small cell": "lung_nsclc",
    "lung adenocarcinoma": "lung_nsclc",
    "lung squamous": "lung_nsclc",
    "cns": "central_nervous_system",
    "cns/brain": "central_nervous_system",
    "brain": "central_nervous_system",
    "glioma": "central_nervous_system",
    "haematopoietic and lymphoid tissue": "haematopoietic_and_lymphoid",
    "haematopoietic and lymphoid": "haematopoietic_and_lymphoid",
    "blood": "haematopoietic_and_lymphoid",
    "heme": "haematopoietic_and_lymphoid",
    "aero digestive": "upper_aerodigestive",
    "upper aerodigestive tract": "upper_aerodigestive",
    "head and neck": "upper_aerodigestive",
    "head neck": "upper_aerodigestive",
    "colorectal": "bowel",
    "colon": "bowel",
    "large intestine": "bowel",
    "gi": "bowel",
    "gastric": "stomach",
    "urinary tract": "urinary_tract",
    "bladder": "urinary_tract",
    "uterus": "endometrium",
    "bile duct": "bile_duct",
    "biliary tract": "bile_duct",
    "biliary": "bile_duct",
    "cholangiocarcinoma": "bile_duct",
    "pns": "peripheral_nervous_system",
    "neuroblastoma": "peripheral_nervous_system",
    "soft tissue": "soft_tissue",
    "fibroblast": "fibroblast",
    "eye": "eye",
    "uveal melanoma": "eye",
    "mesothelioma": "mesothelioma",
    "pleura": "mesothelioma",
    "adrenal cortex": "adrenal",
    "adrenocortical": "adrenal",
    "ampulla of vater": "ampulla_of_vater",
    "thymus": "thymus",
    "thymoma": "thymus",
    "testicular": "testis",
    "germ cell": "testis",
}


def normalize_lineage(lineage: str) -> str:
    """Normalize a lineage string to a canonical form.

    Handles common aliases, whitespace, and punctuation.

    Examples
    --------
    >>> normalize_lineage("Lung NSC")
    'lung_nsclc'
    >>> normalize_lineage("CNS/Brain")
    'central_nervous_system'
    >>> normalize_lineage("Haematopoietic and Lymphoid Tissue")
    'haematopoietic_and_lymphoid'
    """
    text = lineage.strip().lower()
    text = re.sub(r"[_\-/]+", " ", text)
    text = _WHITESPACE.sub(" ", text).strip()

    if text in _LINEAGE_ALIASES:
        return _LINEAGE_ALIASES[text]

    # Try partial matching for multi-word
    for alias, canonical in _LINEAGE_ALIASES.items():
        if alias in text or text in alias:
            return canonical

    # Default: replace spaces with underscores
    return text.replace(" ", "_")


def get_tissue_for_lineage(lineage: str) -> str:
    """Get the broad anatomical tissue category for a lineage."""
    norm = normalize_lineage(lineage)
    tissue_map: dict[str, str] = {
        "lung_nsclc": "lung",
        "lung_small_cell": "lung",
        "lung": "lung",
        "central_nervous_system": "brain",
        "haematopoietic_and_lymphoid": "blood",
        "upper_aerodigestive": "head_neck",
        "bowel": "gastrointestinal",
        "stomach": "gastrointestinal",
        "bile_duct": "gastrointestinal",
        "liver": "gastrointestinal",
        "pancreas": "gastrointestinal",
        "esophagus": "gastrointestinal",
        "kidney": "genitourinary",
        "urinary_tract": "genitourinary",
        "prostate": "genitourinary",
        "testis": "genitourinary",
        "breast": "breast",
        "ovary": "gynecologic",
        "endometrium": "gynecologic",
        "cervix": "gynecologic",
        "vulva": "gynecologic",
        "skin": "skin",
        "eye": "skin",
        "bone": "musculoskeletal",
        "soft_tissue": "musculoskeletal",
        "thyroid": "endocrine",
        "adrenal": "endocrine",
        "peripheral_nervous_system": "nervous_system",
        "mesothelioma": "thoracic",
        "thymus": "thoracic",
    }
    return tissue_map.get(norm, norm)


# ── Dependency score statistics ──────────────────────────────────────────


def compute_dependency_stats(scores: Sequence[float]) -> dict[str, Any]:
    """Compute summary statistics for a list of dependency scores.

    Parameters
    ----------
    scores:
        Gene effect scores (e.g. Chronos) across cell lines.

    Returns
    -------
    Dictionary with mean, median, stdev, min, max, count, and
    fraction below various thresholds.
    """
    if not scores:
        return {
            "mean": None,
            "median": None,
            "stdev": None,
            "min": None,
            "max": None,
            "n": 0,
            "fraction_below_05": 0.0,
            "fraction_below_10": 0.0,
        }

    n = len(scores)
    return {
        "mean": round(statistics.mean(scores), 5),
        "median": round(statistics.median(scores), 5),
        "stdev": round(statistics.stdev(scores), 5) if n > 1 else 0.0,
        "min": round(min(scores), 5),
        "max": round(max(scores), 5),
        "n": n,
        "fraction_below_05": round(sum(1 for s in scores if s < -0.5) / n, 4),
        "fraction_below_10": round(sum(1 for s in scores if s < -1.0) / n, 4),
    }


def compute_selectivity_score(
    target_scores: Sequence[float],
    background_scores: Sequence[float],
) -> dict[str, Any]:
    """Compute a selectivity score comparing target vs. background.

    Parameters
    ----------
    target_scores:
        Gene effect scores in the target lineage.
    background_scores:
        Gene effect scores in all other lineages.

    Returns
    -------
    Dictionary with delta_mean, z_score, effect_size (Cohen's d),
    and a boolean is_selective flag.
    """
    if not target_scores or not background_scores:
        return {
            "delta_mean": None,
            "z_score": None,
            "effect_size": None,
            "is_selective": False,
        }

    t_mean = statistics.mean(target_scores)
    b_mean = statistics.mean(background_scores)
    delta = b_mean - t_mean  # positive = more essential in target

    b_stdev = statistics.stdev(background_scores) if len(background_scores) > 1 else 1.0
    z_score = delta / b_stdev if b_stdev > 0 else 0.0

    # Cohen's d effect size
    t_stdev = statistics.stdev(target_scores) if len(target_scores) > 1 else 0.0
    pooled_std = math.sqrt(
        ((len(target_scores) - 1) * t_stdev**2 + (len(background_scores) - 1) * b_stdev**2)
        / (len(target_scores) + len(background_scores) - 2)
    ) if (len(target_scores) + len(background_scores)) > 2 else 1.0
    effect_size = delta / pooled_std if pooled_std > 0 else 0.0

    return {
        "delta_mean": round(delta, 5),
        "z_score": round(z_score, 5),
        "effect_size": round(effect_size, 5),
        "is_selective": delta > 0.3 and z_score > 1.0,
    }


def rank_genes_by_selectivity(
    gene_stats: dict[str, dict[str, Any]],
    min_fraction_dependent: float = 0.2,
) -> list[dict[str, Any]]:
    """Rank genes by their selectivity score.

    Parameters
    ----------
    gene_stats:
        Mapping of gene_symbol -> stats dict (must include
        ``selectivity_score`` and ``fraction_dependent``).
    min_fraction_dependent:
        Minimum fraction of cell lines showing dependency.

    Returns
    -------
    Sorted list of gene entries by selectivity score (descending).
    """
    candidates: list[dict[str, Any]] = []
    for gene, stats in gene_stats.items():
        fraction = stats.get("fraction_dependent", 0.0)
        if fraction < min_fraction_dependent:
            continue
        candidates.append({"gene_symbol": gene, **stats})

    candidates.sort(
        key=lambda x: x.get("selectivity_score", 0.0),
        reverse=True,
    )
    for i, entry in enumerate(candidates, 1):
        entry["rank"] = i

    return candidates
