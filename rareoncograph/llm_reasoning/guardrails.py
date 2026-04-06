"""
ClinicalGuardrails — safety checks on LLM outputs.

Validates drug names against known lists, checks for contraindications,
flags hallucinated evidence (unverifiable PubMed IDs), verifies gene /
variant names, and ensures dosage ranges are plausible.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional, Sequence

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Severity / alert types
# ---------------------------------------------------------------------------

class AlertSeverity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class AlertCategory(str, Enum):
    UNKNOWN_DRUG = "unknown_drug"
    CONTRAINDICATION = "contraindication"
    HALLUCINATED_CITATION = "hallucinated_citation"
    INVALID_GENE = "invalid_gene"
    INVALID_VARIANT = "invalid_variant"
    DOSAGE_OUT_OF_RANGE = "dosage_out_of_range"
    OFF_LABEL_USE = "off_label_use"
    UNSUPPORTED_CLAIM = "unsupported_claim"
    PEDIATRIC_SAFETY = "pediatric_safety"
    PREGNANCY_RISK = "pregnancy_risk"


@dataclass
class GuardrailAlert:
    """An alert raised by clinical guardrails."""
    severity: AlertSeverity
    category: AlertCategory
    message: str
    context: dict[str, Any] = field(default_factory=dict)


@dataclass
class GuardrailResult:
    """Result of running guardrail checks on LLM output."""
    passed: bool
    alerts: list[GuardrailAlert] = field(default_factory=list)
    checked_drugs: list[str] = field(default_factory=list)
    checked_genes: list[str] = field(default_factory=list)
    checked_variants: list[str] = field(default_factory=list)
    checked_pmids: list[str] = field(default_factory=list)

    @property
    def critical_count(self) -> int:
        return sum(1 for a in self.alerts if a.severity == AlertSeverity.CRITICAL)

    @property
    def warning_count(self) -> int:
        return sum(1 for a in self.alerts if a.severity == AlertSeverity.WARNING)


# ---------------------------------------------------------------------------
# Reference data (curated subsets; production would load from DB / file)
# ---------------------------------------------------------------------------

# Well-known oncology drugs (non-exhaustive representative set)
_KNOWN_ONCOLOGY_DRUGS: set[str] = {
    "pembrolizumab", "nivolumab", "atezolizumab", "durvalumab", "ipilimumab",
    "trastuzumab", "pertuzumab", "bevacizumab", "cetuximab", "panitumumab",
    "rituximab", "obinutuzumab", "daratumumab", "elotuzumab",
    "imatinib", "dasatinib", "nilotinib", "bosutinib", "ponatinib",
    "erlotinib", "gefitinib", "afatinib", "osimertinib", "lapatinib",
    "crizotinib", "alectinib", "ceritinib", "lorlatinib", "brigatinib",
    "vemurafenib", "dabrafenib", "encorafenib", "trametinib", "binimetinib", "cobimetinib",
    "olaparib", "rucaparib", "niraparib", "talazoparib",
    "sotorasib", "adagrasib",
    "entrectinib", "larotrectinib", "selpercatinib", "pralsetinib",
    "capmatinib", "tepotinib",
    "temozolomide", "cisplatin", "carboplatin", "oxaliplatin",
    "doxorubicin", "epirubicin", "idarubicin",
    "paclitaxel", "docetaxel", "vincristine", "vinblastine",
    "5-fluorouracil", "capecitabine", "gemcitabine", "pemetrexed",
    "cyclophosphamide", "ifosfamide", "melphalan",
    "etoposide", "topotecan", "irinotecan",
    "tamoxifen", "letrozole", "anastrozole", "exemestane", "fulvestrant",
    "enzalutamide", "abiraterone", "apalutamide", "darolutamide",
    "lenalidomide", "pomalidomide", "thalidomide",
    "bortezomib", "carfilzomib", "ixazomib",
    "ibrutinib", "acalabrutinib", "zanubrutinib",
    "venetoclax", "idelalisib", "duvelisib",
    "everolimus", "temsirolimus",
    "sorafenib", "sunitinib", "pazopanib", "cabozantinib", "axitinib", "lenvatinib",
    "regorafenib", "ramucirumab",
    "tucatinib", "neratinib", "sacituzumab govitecan",
    "trastuzumab deruxtecan", "enfortumab vedotin", "tisotumab vedotin",
    "palbociclib", "ribociclib", "abemaciclib",
    "alpelisib", "enasidenib", "ivosidenib", "gilteritinib",
    "midostaurin", "quizartinib",
}

# Well-known cancer genes
_KNOWN_CANCER_GENES: set[str] = {
    "TP53", "KRAS", "NRAS", "HRAS", "BRAF", "EGFR", "ALK", "ROS1", "RET",
    "MET", "HER2", "ERBB2", "ERBB3", "PIK3CA", "PTEN", "AKT1", "MTOR",
    "BRCA1", "BRCA2", "ATM", "CHEK2", "PALB2", "RAD51C", "RAD51D",
    "CDK4", "CDK6", "CDKN2A", "RB1", "CCND1", "CCNE1",
    "MYC", "MYCN", "MYCL",
    "IDH1", "IDH2", "FLT3", "NPM1", "DNMT3A", "TET2", "ASXL1",
    "JAK2", "MPL", "CALR", "BCR", "ABL1",
    "VHL", "NF1", "NF2", "TSC1", "TSC2", "APC", "SMAD4",
    "KIT", "PDGFRA", "PDGFRB", "FGFR1", "FGFR2", "FGFR3",
    "NTRK1", "NTRK2", "NTRK3",
    "EZH2", "ARID1A", "SMARCB1", "SMARCE1",
    "MLH1", "MSH2", "MSH6", "PMS2",
    "POLE", "POLD1",
    "DDR2", "MAP2K1", "MAP2K2", "STK11", "KEAP1",
    "CTNNB1", "NOTCH1", "NOTCH2", "FBXW7",
    "WT1", "EWSR1", "SS18", "MDM2", "CDH1",
    "BAP1", "SETD2", "KDM5C", "KDM6A",
    "TERT", "ATRX", "H3F3A", "HIST1H3B",
}

_KNOWN_CONTRAINDICATIONS: dict[str, list[str]] = {
    "pembrolizumab": ["active autoimmune disease requiring systemic immunosuppression"],
    "nivolumab": ["active autoimmune disease requiring systemic immunosuppression"],
    "ipilimumab": ["active autoimmune disease requiring systemic immunosuppression"],
    "cisplatin": ["severe renal impairment (CrCl < 30 mL/min)", "hearing loss"],
    "doxorubicin": ["severe cardiac dysfunction (LVEF < 40%)", "cumulative dose > 550 mg/m2"],
    "bleomycin": ["severe pulmonary fibrosis", "cumulative dose > 400 units"],
    "methotrexate": ["severe hepatic impairment", "severe renal impairment", "pregnancy"],
    "thalidomide": ["pregnancy"],
    "lenalidomide": ["pregnancy"],
    "vincristine": ["Charcot-Marie-Tooth disease", "demyelinating neuropathy"],
    "tamoxifen": ["concurrent warfarin use with high bleeding risk", "pregnancy"],
    "olaparib": ["concurrent strong CYP3A4 inhibitors"],
}

# Plausible max doses (mg) for safety checks
_MAX_DAILY_DOSES_MG: dict[str, float] = {
    "imatinib": 800.0,
    "pembrolizumab": 400.0,
    "osimertinib": 160.0,
    "olaparib": 600.0,
    "tamoxifen": 40.0,
    "capecitabine": 5000.0,
    "cisplatin": 120.0,
    "paclitaxel": 275.0,
    "temozolomide": 400.0,
    "letrozole": 2.5,
    "palbociclib": 125.0,
    "enzalutamide": 160.0,
    "venetoclax": 400.0,
}

# Drugs with known pediatric safety concerns
_PEDIATRIC_CONCERNS: set[str] = {
    "bleomycin", "cisplatin", "anthracycline",
    "doxorubicin", "epirubicin", "idarubicin",
    "cyclophosphamide", "ifosfamide",
    "vincristine", "tamoxifen",
}


# ---------------------------------------------------------------------------
# Variant format patterns
# ---------------------------------------------------------------------------

_VARIANT_FORMAT = re.compile(
    r"^[A-Z][a-z]{2}\d+[A-Z][a-z]{2}$"  # e.g. Val600Glu
    r"|^p\.[A-Z][a-z]{2}\d+[A-Z][a-z]{2}$"  # p.Val600Glu
    r"|^[A-Z]\d+[A-Z]$"  # V600E
    r"|^p\.[A-Z]\d+[A-Z]$"  # p.V600E
    r"|^c\.\d+[ACGT]>[ACGT]$"  # c.1799T>A
    r"|^rs\d+$"  # rs12345678
    r"|^COSM\d+$"  # COSM476
    r"|.*(?:del|ins|dup|fs|splice|trunc).*"
)

_PMID_PATTERN = re.compile(r"PMID[:\s]*(\d{6,9})", re.IGNORECASE)
_DOSAGE_PATTERN = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:mg|MG)(?:\s*/\s*(?:day|d|m2|kg))?",
)


# ---------------------------------------------------------------------------
# ClinicalGuardrails
# ---------------------------------------------------------------------------

class ClinicalGuardrails:
    """Run safety checks on LLM-generated clinical reasoning outputs."""

    def __init__(
        self,
        *,
        known_drugs: set[str] | None = None,
        known_genes: set[str] | None = None,
        strict: bool = False,
        check_pmids: bool = True,
        pediatric_mode: bool = False,
    ) -> None:
        self._drugs = known_drugs or _KNOWN_ONCOLOGY_DRUGS
        self._genes = known_genes or _KNOWN_CANCER_GENES
        self._strict = strict
        self._check_pmids = check_pmids
        self._pediatric = pediatric_mode

    # -- public API ----------------------------------------------------------

    def check(
        self,
        text: str,
        *,
        mentioned_drugs: list[str] | None = None,
        mentioned_genes: list[str] | None = None,
        mentioned_variants: list[str] | None = None,
        mentioned_pmids: list[str] | None = None,
    ) -> GuardrailResult:
        """Run all guardrail checks on the provided LLM output text."""
        alerts: list[GuardrailAlert] = []

        drugs = mentioned_drugs or self._extract_drugs(text)
        genes = mentioned_genes or self._extract_genes(text)
        variants = mentioned_variants or self._extract_variants(text)
        pmids = mentioned_pmids or _PMID_PATTERN.findall(text)

        alerts.extend(self._check_drugs(drugs))
        alerts.extend(self._check_contraindications(drugs, text))
        alerts.extend(self._check_dosages(text, drugs))
        alerts.extend(self._check_genes(genes))
        alerts.extend(self._check_variants(variants))
        if self._check_pmids:
            alerts.extend(self._check_citations(pmids))
        if self._pediatric:
            alerts.extend(self._check_pediatric_safety(drugs))

        has_critical = any(a.severity == AlertSeverity.CRITICAL for a in alerts)
        passed = not has_critical

        return GuardrailResult(
            passed=passed,
            alerts=alerts,
            checked_drugs=drugs,
            checked_genes=genes,
            checked_variants=variants,
            checked_pmids=pmids,
        )

    # -- drug checks ---------------------------------------------------------

    def _check_drugs(self, drugs: list[str]) -> list[GuardrailAlert]:
        alerts: list[GuardrailAlert] = []
        for drug in drugs:
            if drug.lower() not in self._drugs:
                alerts.append(GuardrailAlert(
                    severity=AlertSeverity.WARNING,
                    category=AlertCategory.UNKNOWN_DRUG,
                    message=f"Drug '{drug}' not found in known oncology drug list",
                    context={"drug": drug},
                ))
        return alerts

    def _check_contraindications(self, drugs: list[str], text: str) -> list[GuardrailAlert]:
        alerts: list[GuardrailAlert] = []
        text_lower = text.lower()
        for drug in drugs:
            contras = _KNOWN_CONTRAINDICATIONS.get(drug.lower(), [])
            for contra in contras:
                keywords = contra.lower().split()[:3]
                if any(kw in text_lower for kw in keywords):
                    alerts.append(GuardrailAlert(
                        severity=AlertSeverity.CRITICAL,
                        category=AlertCategory.CONTRAINDICATION,
                        message=f"Potential contraindication for {drug}: {contra}",
                        context={"drug": drug, "contraindication": contra},
                    ))
        return alerts

    def _check_dosages(self, text: str, drugs: list[str]) -> list[GuardrailAlert]:
        alerts: list[GuardrailAlert] = []
        for match in _DOSAGE_PATTERN.finditer(text):
            dose_mg = float(match.group(1))
            # Try to associate with a nearby drug
            start = max(0, match.start() - 100)
            snippet = text[start: match.end()].lower()
            for drug in drugs:
                if drug.lower() in snippet:
                    max_dose = _MAX_DAILY_DOSES_MG.get(drug.lower())
                    if max_dose and dose_mg > max_dose * 1.5:
                        alerts.append(GuardrailAlert(
                            severity=AlertSeverity.CRITICAL,
                            category=AlertCategory.DOSAGE_OUT_OF_RANGE,
                            message=(
                                f"Dosage {dose_mg} mg for {drug} exceeds plausible "
                                f"max ({max_dose} mg) by >50%"
                            ),
                            context={"drug": drug, "dose_mg": dose_mg, "max_mg": max_dose},
                        ))
                    break
        return alerts

    # -- gene / variant checks -----------------------------------------------

    def _check_genes(self, genes: list[str]) -> list[GuardrailAlert]:
        alerts: list[GuardrailAlert] = []
        for gene in genes:
            if gene.upper() not in self._genes:
                alerts.append(GuardrailAlert(
                    severity=AlertSeverity.INFO,
                    category=AlertCategory.INVALID_GENE,
                    message=f"Gene '{gene}' not in curated cancer gene list — may be valid but unrecognised",
                    context={"gene": gene},
                ))
        return alerts

    def _check_variants(self, variants: list[str]) -> list[GuardrailAlert]:
        alerts: list[GuardrailAlert] = []
        for v in variants:
            if not _VARIANT_FORMAT.match(v):
                alerts.append(GuardrailAlert(
                    severity=AlertSeverity.WARNING,
                    category=AlertCategory.INVALID_VARIANT,
                    message=f"Variant '{v}' does not match any known notation format",
                    context={"variant": v},
                ))
        return alerts

    # -- citation checks -----------------------------------------------------

    def _check_citations(self, pmids: list[str]) -> list[GuardrailAlert]:
        """Flag PMIDs that look implausible (too short, too long, or clearly fake)."""
        alerts: list[GuardrailAlert] = []
        for pmid in pmids:
            if not pmid.isdigit():
                alerts.append(GuardrailAlert(
                    severity=AlertSeverity.WARNING,
                    category=AlertCategory.HALLUCINATED_CITATION,
                    message=f"PMID '{pmid}' is not a valid numeric ID",
                    context={"pmid": pmid},
                ))
            elif len(pmid) < 6 or len(pmid) > 9:
                alerts.append(GuardrailAlert(
                    severity=AlertSeverity.WARNING,
                    category=AlertCategory.HALLUCINATED_CITATION,
                    message=f"PMID '{pmid}' has unusual length — may be hallucinated",
                    context={"pmid": pmid},
                ))
        return alerts

    # -- pediatric safety ----------------------------------------------------

    def _check_pediatric_safety(self, drugs: list[str]) -> list[GuardrailAlert]:
        alerts: list[GuardrailAlert] = []
        for drug in drugs:
            if drug.lower() in _PEDIATRIC_CONCERNS:
                alerts.append(GuardrailAlert(
                    severity=AlertSeverity.WARNING,
                    category=AlertCategory.PEDIATRIC_SAFETY,
                    message=f"Drug '{drug}' has known pediatric safety concerns — verify dosing and monitoring",
                    context={"drug": drug},
                ))
        return alerts

    # -- extraction helpers --------------------------------------------------

    def _extract_drugs(self, text: str) -> list[str]:
        """Extract drug mentions from text."""
        found: list[str] = []
        text_lower = text.lower()
        for drug in self._drugs:
            if drug in text_lower:
                found.append(drug)
        return found

    def _extract_genes(self, text: str) -> list[str]:
        """Extract gene mentions from text using word-boundary matching."""
        found: list[str] = []
        for gene in self._genes:
            if re.search(rf"\b{re.escape(gene)}\b", text):
                found.append(gene)
        return found

    @staticmethod
    def _extract_variants(text: str) -> list[str]:
        """Extract variant mentions from text."""
        patterns = [
            r"\bp\.[A-Z][a-z]{2}\d+[A-Z][a-z]{2}\b",
            r"\bp\.[A-Z]\d+[A-Z]\b",
            r"\b[A-Z]\d{2,4}[A-Z]\b",
            r"\bc\.\d+[ACGT]>[ACGT]\b",
        ]
        found: list[str] = []
        for pat in patterns:
            found.extend(re.findall(pat, text))
        return list(set(found))
