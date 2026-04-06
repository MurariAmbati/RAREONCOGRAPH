"""
Case mapper utilities — HGVS parsing, gene symbol normalization, variant classification,
TMB calculation, and other shared helpers for the case_mapper package.
"""

from __future__ import annotations

import math
import re
import logging
from typing import Any, Optional

from rareoncograph.constants import DataSource
from rareoncograph.types import GeneSymbol, VariantInfo, VariantName

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Gene symbol normalization
# ---------------------------------------------------------------------------

# Common aliases for frequently queried cancer genes
_GENE_ALIASES: dict[str, str] = {
    "P53": "TP53",
    "ERBB1": "EGFR",
    "HER2": "ERBB2",
    "HER-2": "ERBB2",
    "HER2/NEU": "ERBB2",
    "NEU": "ERBB2",
    "ERBB-2": "ERBB2",
    "C-MYC": "MYC",
    "N-MYC": "MYCN",
    "L-MYC": "MYCL",
    "C-KIT": "KIT",
    "C-MET": "MET",
    "C-RET": "RET",
    "PDGFRA": "PDGFRA",
    "PDGFR-A": "PDGFRA",
    "PDGFR-ALPHA": "PDGFRA",
    "PDL1": "CD274",
    "PD-L1": "CD274",
    "PDL-1": "CD274",
    "CTLA4": "CTLA4",
    "CTLA-4": "CTLA4",
    "B-RAF": "BRAF",
    "C-RAF": "RAF1",
    "K-RAS": "KRAS",
    "H-RAS": "HRAS",
    "N-RAS": "NRAS",
    "PI3KCA": "PIK3CA",
    "PI3K-CA": "PIK3CA",
    "APC1": "APC",
    "MLH-1": "MLH1",
    "MSH-2": "MSH2",
    "MSH-6": "MSH6",
    "PMS-2": "PMS2",
    "PTEN/MMAC1": "PTEN",
    "NF-1": "NF1",
    "NF-2": "NF2",
    "VHL1": "VHL",
    "RB": "RB1",
    "WT-1": "WT1",
    "P16": "CDKN2A",
    "P14ARF": "CDKN2A",
    "P21": "CDKN1A",
    "P27": "CDKN1B",
    "CDK4/6": "CDK4",
    "FGFR-1": "FGFR1",
    "FGFR-2": "FGFR2",
    "FGFR-3": "FGFR3",
    "FGFR-4": "FGFR4",
    "ALK1": "ALK",
    "NTRKL": "NTRK1",
    "NTRK-1": "NTRK1",
    "NTRK-2": "NTRK2",
    "NTRK-3": "NTRK3",
    "ROS-1": "ROS1",
    "IDH-1": "IDH1",
    "IDH-2": "IDH2",
}

# Regex to strip version suffixes or trailing whitespace
_GENE_CLEANUP_RE = re.compile(r"[.\-_]?\d*$")


def normalize_gene_symbol(raw: str) -> GeneSymbol:
    """Normalize a gene symbol to its canonical HGNC form.

    Handles common aliases, case normalization, and cleanup of trailing
    version numbers or whitespace.
    """
    cleaned = raw.strip().upper().replace(" ", "")
    # Check alias table first
    if cleaned in _GENE_ALIASES:
        return _GENE_ALIASES[cleaned]
    # Remove trailing version numbers like .1, -2, _3
    cleaned = _GENE_CLEANUP_RE.sub("", cleaned) or cleaned
    if cleaned in _GENE_ALIASES:
        return _GENE_ALIASES[cleaned]
    return cleaned


# ---------------------------------------------------------------------------
# HGVS parsing and validation
# ---------------------------------------------------------------------------

# Matches patterns like p.V600E, p.Gly12Cys, p.R175H, p.Lys27Met
_HGVS_PROTEIN_RE = re.compile(
    r"^p\.(?:"
    r"(?P<aa3_ref>[A-Z][a-z]{2})(?P<pos3>\d+)(?P<aa3_alt>[A-Z][a-z]{2}(?:fs|del|ins|dup|ext)?)"
    r"|"
    r"(?P<aa1_ref>[A-Z])(?P<pos1>\d+)(?P<aa1_alt>[A-Z*=](?:fs|del|ins|dup|ext)?)"
    r"|"
    r"(?P<special>[A-Z][a-z]{0,2}\d+[_]?.*)"
    r")$"
)

_HGVS_CODING_RE = re.compile(
    r"^c\.\d+[-+]?\d*[ACGT]?>[ACGT]?$"
    r"|^c\.\d+[-+]?\d*(?:del|ins|dup|inv).*$"
    r"|^c\.\d+[-+]?\d*_\d+[-+]?\d*(?:del|ins|dup|inv).*$"
)

_HGVS_GENOMIC_RE = re.compile(
    r"^(?:NC_\d+\.\d+:)?g\.\d+[ACGT]?>[ACGT]?$"
    r"|^(?:NC_\d+\.\d+:)?g\.\d+(?:del|ins|dup|inv).*$"
    r"|^(?:NC_\d+\.\d+:)?g\.\d+_\d+(?:del|ins|dup|inv).*$"
)

# Three-letter to one-letter amino acid mapping
_AA3_TO_AA1: dict[str, str] = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C",
    "Glu": "E", "Gln": "Q", "Gly": "G", "His": "H", "Ile": "I",
    "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P",
    "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V",
    "Ter": "*", "Sec": "U", "Pyl": "O",
}

_AA1_TO_AA3: dict[str, str] = {v: k for k, v in _AA3_TO_AA1.items()}


def validate_hgvs_protein(hgvs: str) -> bool:
    """Return True if the string looks like a valid HGVS protein notation."""
    return bool(_HGVS_PROTEIN_RE.match(hgvs))


def validate_hgvs_coding(hgvs: str) -> bool:
    """Return True if the string looks like valid HGVS coding notation."""
    return bool(_HGVS_CODING_RE.match(hgvs))


def validate_hgvs_genomic(hgvs: str) -> bool:
    """Return True if the string looks like valid HGVS genomic notation."""
    return bool(_HGVS_GENOMIC_RE.match(hgvs))


def parse_protein_change(hgvs_protein: str) -> Optional[dict[str, str]]:
    """Parse an HGVS protein change into its components.

    Returns a dict with keys: ref_aa, position, alt_aa (all in 1-letter code),
    or None if parsing fails.
    """
    if not hgvs_protein or not hgvs_protein.startswith("p."):
        return None

    m = _HGVS_PROTEIN_RE.match(hgvs_protein)
    if not m:
        return None

    # Three-letter notation (e.g., p.Val600Glu)
    if m.group("aa3_ref"):
        ref_3 = m.group("aa3_ref")
        pos = m.group("pos3")
        alt_raw = m.group("aa3_alt")
        alt_3 = alt_raw[:3] if len(alt_raw) >= 3 else alt_raw
        ref_1 = _AA3_TO_AA1.get(ref_3, "?")
        alt_1 = _AA3_TO_AA1.get(alt_3, "?")
        suffix = alt_raw[3:] if len(alt_raw) > 3 else ""
        return {
            "ref_aa": ref_1,
            "position": pos,
            "alt_aa": alt_1,
            "suffix": suffix,
            "notation": f"{ref_1}{pos}{alt_1}{suffix}",
        }

    # One-letter notation (e.g., p.V600E)
    if m.group("aa1_ref"):
        ref = m.group("aa1_ref")
        pos = m.group("pos1")
        alt_raw = m.group("aa1_alt")
        alt = alt_raw[0]
        suffix = alt_raw[1:] if len(alt_raw) > 1 else ""
        return {
            "ref_aa": ref,
            "position": pos,
            "alt_aa": alt,
            "suffix": suffix,
            "notation": f"{ref}{pos}{alt}{suffix}",
        }

    return None


def protein_change_to_short(hgvs_protein: str) -> Optional[str]:
    """Convert an HGVS protein change to its short one-letter form.

    Example: p.Val600Glu -> V600E, p.Gly12Cys -> G12C
    """
    parsed = parse_protein_change(hgvs_protein)
    if not parsed:
        return None
    return parsed["notation"]


def protein_change_to_long(short: str) -> Optional[str]:
    """Convert a short protein change to three-letter HGVS notation.

    Example: V600E -> p.Val600Glu
    """
    m = re.match(r"^([A-Z*])(\d+)([A-Z*])(.*)$", short)
    if not m:
        return None
    ref_1, pos, alt_1, suffix = m.groups()
    ref_3 = _AA1_TO_AA3.get(ref_1)
    alt_3 = _AA1_TO_AA3.get(alt_1)
    if not ref_3 or not alt_3:
        return None
    return f"p.{ref_3}{pos}{alt_3}{suffix}"


# ---------------------------------------------------------------------------
# Variant classification helpers
# ---------------------------------------------------------------------------

_LOF_VARIANT_TYPES = frozenset({
    "nonsense", "frameshift", "splice_acceptor", "splice_donor",
    "start_lost", "stop_gained", "frameshift_deletion",
    "frameshift_insertion", "splice_site",
})

_GOF_HOTSPOTS: dict[str, set[str]] = {
    "BRAF": {"V600E", "V600K", "V600D", "V600R", "K601E"},
    "KRAS": {"G12C", "G12D", "G12V", "G12A", "G12R", "G12S", "G13D", "Q61H", "Q61L", "Q61R"},
    "NRAS": {"Q61R", "Q61K", "Q61L", "Q61H", "G12D", "G12V", "G13D"},
    "HRAS": {"G12V", "G12D", "G13R", "Q61R", "Q61L"},
    "PIK3CA": {"E545K", "H1047R", "H1047L", "E542K", "C420R", "N345K"},
    "EGFR": {"L858R", "T790M", "C797S", "G719S", "G719A", "L861Q", "S768I"},
    "IDH1": {"R132H", "R132C", "R132G", "R132S", "R132L"},
    "IDH2": {"R140Q", "R172K", "R172M", "R172S"},
    "KIT": {"D816V", "D816H", "D816Y", "V560D"},
    "PDGFRA": {"D842V", "D842Y"},
    "FGFR2": {"S252W", "P253R", "N549K", "K659E"},
    "FGFR3": {"S249C", "R248C", "Y373C", "K650E", "K650M"},
    "TP53": set(),  # TP53 hotspots are loss-of-function / dominant negative
    "MET": {"M1268T", "Y1235D", "D1246N"},
    "AKT1": {"E17K"},
    "MTOR": {"S2215Y", "S2215F"},
    "CTNNB1": {"S33C", "S33F", "S37F", "T41A", "S45F"},
    "SMAD4": set(),
    "GNA11": {"Q209L", "Q209P"},
    "GNAQ": {"Q209L", "Q209P", "R183Q"},
    "SF3B1": {"K700E", "K666N", "R625H"},
    "SPOP": {"F133V", "F133L", "W131G"},
}


def classify_variant_effect(
    gene: str,
    variant_type: str,
    protein_change: Optional[str] = None,
) -> str:
    """Classify a variant as gain-of-function (GOF), loss-of-function (LOF),
    or variant of unknown significance (VUS).

    Uses variant type and known hotspot tables to make the call.
    """
    gene_upper = normalize_gene_symbol(gene)
    vtype = variant_type.lower().strip().replace(" ", "_")

    # Check for loss-of-function variant types
    if vtype in _LOF_VARIANT_TYPES:
        return "loss_of_function"

    # Check known gain-of-function hotspots
    if protein_change and gene_upper in _GOF_HOTSPOTS:
        short = protein_change_to_short(protein_change) if protein_change.startswith("p.") else protein_change
        if short and short in _GOF_HOTSPOTS[gene_upper]:
            return "gain_of_function"

    # Tumor suppressor frameshift/truncations
    if gene_upper in {"TP53", "RB1", "PTEN", "APC", "BRCA1", "BRCA2", "NF1", "NF2",
                       "VHL", "WT1", "SMAD4", "STK11", "CDKN2A", "BAP1", "ARID1A",
                       "ARID1B", "ARID2", "SMARCA4", "SMARCB1", "KDM6A", "KMT2D"}:
        if vtype in {"missense", "missense_variant", "inframe_deletion", "inframe_insertion"}:
            return "likely_loss_of_function"

    # Known oncogene missense at non-hotspot site
    if gene_upper in _GOF_HOTSPOTS and vtype in {"missense", "missense_variant"}:
        return "variant_of_unknown_significance"

    return "variant_of_unknown_significance"


def is_actionable_fusion_gene(gene: str) -> bool:
    """Return True if the gene is a known actionable fusion partner."""
    actionable = {
        "ALK", "ROS1", "RET", "NTRK1", "NTRK2", "NTRK3",
        "FGFR1", "FGFR2", "FGFR3", "BRAF", "MET", "NRG1",
        "NUTM1", "EWSR1", "ETV6", "ABL1", "BCR", "PDGFRA",
        "PDGFRB", "RAF1", "MAML2", "SS18", "PAX3", "PAX7",
        "FOXO1", "CIC", "BCOR", "YWHAE",
    }
    return normalize_gene_symbol(gene) in actionable


# ---------------------------------------------------------------------------
# TMB calculation from MAF data
# ---------------------------------------------------------------------------

# Default exome capture size in megabases
DEFAULT_EXOME_SIZE_MB = 38.0

# Variant classifications that count toward TMB
_TMB_INCLUDED_CLASSIFICATIONS = frozenset({
    "missense_mutation", "nonsense_mutation", "frame_shift_del",
    "frame_shift_ins", "in_frame_del", "in_frame_ins",
    "splice_site", "nonstop_mutation", "translation_start_site",
})

# Variant classifications explicitly excluded from TMB
_TMB_EXCLUDED_CLASSIFICATIONS = frozenset({
    "silent", "intron", "igr", "3'utr", "5'utr", "3'flank", "5'flank",
    "rna", "splice_region",
})


def compute_tmb_from_maf(
    maf_records: list[dict[str, Any]],
    exome_size_mb: float = DEFAULT_EXOME_SIZE_MB,
    variant_class_key: str = "Variant_Classification",
    af_key: str = "t_alt_count",
    depth_key: str = "t_depth",
    min_af: float = 0.05,
    min_depth: int = 20,
) -> float:
    """Compute TMB (mutations/Mb) from a list of MAF records.

    Filters to non-synonymous somatic variants with adequate coverage,
    then divides by exome capture size.

    Args:
        maf_records: List of dicts representing MAF rows.
        exome_size_mb: Panel/exome size in megabases.
        variant_class_key: Column name for variant classification.
        af_key: Column name for alt read count.
        depth_key: Column name for total depth.
        min_af: Minimum allele fraction to include.
        min_depth: Minimum total depth to include.

    Returns:
        TMB as mutations per megabase.
    """
    if exome_size_mb <= 0:
        return 0.0

    count = 0
    for record in maf_records:
        vc = record.get(variant_class_key, "").lower().replace(" ", "_")
        if vc in _TMB_EXCLUDED_CLASSIFICATIONS:
            continue
        if vc not in _TMB_INCLUDED_CLASSIFICATIONS:
            continue

        # Filter by allele fraction / depth if available
        try:
            alt = int(record.get(af_key, 0))
            depth = int(record.get(depth_key, 0))
        except (ValueError, TypeError):
            alt, depth = 0, 0

        if depth > 0:
            if depth < min_depth:
                continue
            if alt / depth < min_af:
                continue

        count += 1

    return count / exome_size_mb


# ---------------------------------------------------------------------------
# Miscellaneous utilities
# ---------------------------------------------------------------------------

def extract_gene_from_variant_name(variant_name: str) -> Optional[GeneSymbol]:
    """Extract the gene symbol from a variant name like 'BRAF V600E' or 'BRAF:p.V600E'."""
    if not variant_name:
        return None
    for sep in (" ", ":", "_", "-"):
        if sep in variant_name:
            parts = variant_name.split(sep, 1)
            candidate = parts[0].strip()
            if re.match(r"^[A-Z][A-Z0-9]{1,10}$", candidate, re.IGNORECASE):
                return normalize_gene_symbol(candidate)
    return None


def extract_variant_from_name(variant_name: str) -> Optional[str]:
    """Extract the protein or coding change from a variant name."""
    if not variant_name:
        return None
    for sep in (" ", ":", "_"):
        if sep in variant_name:
            parts = variant_name.split(sep, 1)
            return parts[1].strip() if len(parts) > 1 else None
    return None


def normalize_variant_name(gene: str, protein_change: Optional[str] = None) -> VariantName:
    """Create a canonical variant name from gene + protein change."""
    gene_norm = normalize_gene_symbol(gene)
    if protein_change:
        short = protein_change_to_short(protein_change) if protein_change.startswith("p.") else protein_change
        return f"{gene_norm} {short}" if short else gene_norm
    return gene_norm


def chromosome_sort_key(chrom: str) -> tuple[int, str]:
    """Sort key for chromosome identifiers (1-22, X, Y, MT)."""
    c = chrom.upper().replace("CHR", "").strip()
    try:
        return (int(c), "")
    except ValueError:
        order = {"X": 23, "Y": 24, "MT": 25, "M": 25}
        return (order.get(c, 99), c)


def calculate_mutational_signatures_summary(
    classification_counts: dict[str, int],
) -> dict[str, float]:
    """Compute simple mutational signature proportions from variant classification counts.

    Returns fraction of each classification type (sums to 1.0).
    """
    total = sum(classification_counts.values())
    if total == 0:
        return {}
    return {k: v / total for k, v in classification_counts.items()}


def msi_status_from_score(msi_score: float, threshold: float = 3.5) -> str:
    """Classify MSI status from a numeric MSI sensor score.

    Default threshold of 3.5 used by MSIsensor for MSI-H.
    """
    if msi_score >= threshold:
        return "MSI-H"
    return "MSS"


def parse_stage_components(stage_str: str) -> dict[str, Optional[str]]:
    """Parse an AJCC stage string into T, N, M components.

    Example: 'pT2N1M0' -> {'t': 'T2', 'n': 'N1', 'm': 'M0', 'prefix': 'p'}
    """
    if not stage_str:
        return {"t": None, "n": None, "m": None, "prefix": None}

    s = stage_str.strip().upper()
    prefix = None
    if s and s[0] in ("P", "C", "Y"):
        prefix = s[0].lower()
        s = s[1:]

    result: dict[str, Optional[str]] = {"prefix": prefix, "t": None, "n": None, "m": None}

    t_match = re.search(r"(T[0-4ISX][A-C]?)", s)
    n_match = re.search(r"(N[0-3X][A-C]?)", s)
    m_match = re.search(r"(M[01X])", s)

    if t_match:
        result["t"] = t_match.group(1)
    if n_match:
        result["n"] = n_match.group(1)
    if m_match:
        result["m"] = m_match.group(1)

    return result
