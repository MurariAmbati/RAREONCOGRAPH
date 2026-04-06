"""
BiomarkerExtractor — extract actionable biomarkers from a case's molecular data.

Covers MSI status, TMB, HRD score, PD-L1 expression, specific gene fusions
(ALK, ROS1, NTRK, RET), hotspot mutations (BRAF V600E, KRAS G12C, …), and
pathway-activation signatures.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from rareoncograph.constants import EvidenceDirection
from rareoncograph.exceptions import BiomarkerExtractionError
from rareoncograph.types import (
    CopyNumberEvent,
    FusionInfo,
    GeneSymbol,
    VariantInfo,
)
from rareoncograph.case_mapper.utils import (
    classify_variant_effect,
    is_actionable_fusion_gene,
    normalize_gene_symbol,
    protein_change_to_short,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Biomarker result types
# ---------------------------------------------------------------------------

@dataclass
class BiomarkerResult:
    """A single extracted biomarker call."""
    name: str                          # e.g. "BRAF V600E", "MSI-H", "TMB-High"
    category: str                      # mutation, fusion, cnv, msi, tmb, hrd, pdl1, signature
    gene: Optional[str] = None
    variant: Optional[str] = None
    value: Optional[float] = None      # numeric value (TMB, HRD score, PD-L1%)
    status: str = ""                   # e.g. "positive", "negative", "high", "low"
    actionability: str = "unknown"     # actionable, potentially_actionable, unknown
    evidence_direction: Optional[EvidenceDirection] = None
    drugs: list[str] = field(default_factory=list)
    notes: str = ""

    @property
    def label(self) -> str:
        if self.gene and self.variant:
            return f"{self.gene} {self.variant}"
        return self.name


# ---------------------------------------------------------------------------
# Reference data: hotspot mutations with actionability
# ---------------------------------------------------------------------------

_HOTSPOT_ACTIONABLE: dict[str, dict[str, dict[str, Any]]] = {
    "BRAF": {
        "V600E": {"drugs": ["vemurafenib", "dabrafenib", "encorafenib"], "direction": EvidenceDirection.SUPPORTS_SENSITIVITY},
        "V600K": {"drugs": ["dabrafenib"], "direction": EvidenceDirection.SUPPORTS_SENSITIVITY},
    },
    "KRAS": {
        "G12C": {"drugs": ["sotorasib", "adagrasib"], "direction": EvidenceDirection.SUPPORTS_SENSITIVITY},
    },
    "EGFR": {
        "L858R": {"drugs": ["osimertinib", "erlotinib", "gefitinib", "afatinib"], "direction": EvidenceDirection.SUPPORTS_SENSITIVITY},
        "T790M": {"drugs": ["osimertinib"], "direction": EvidenceDirection.SUPPORTS_RESISTANCE},
        "C797S": {"drugs": [], "direction": EvidenceDirection.SUPPORTS_RESISTANCE},
    },
    "PIK3CA": {
        "E545K": {"drugs": ["alpelisib"], "direction": EvidenceDirection.SUPPORTS_SENSITIVITY},
        "H1047R": {"drugs": ["alpelisib"], "direction": EvidenceDirection.SUPPORTS_SENSITIVITY},
    },
    "IDH1": {
        "R132H": {"drugs": ["ivosidenib"], "direction": EvidenceDirection.SUPPORTS_SENSITIVITY},
        "R132C": {"drugs": ["ivosidenib"], "direction": EvidenceDirection.SUPPORTS_SENSITIVITY},
    },
    "IDH2": {
        "R140Q": {"drugs": ["enasidenib"], "direction": EvidenceDirection.SUPPORTS_SENSITIVITY},
        "R172K": {"drugs": ["enasidenib"], "direction": EvidenceDirection.SUPPORTS_SENSITIVITY},
    },
    "KIT": {
        "D816V": {"drugs": ["avapritinib"], "direction": EvidenceDirection.SUPPORTS_SENSITIVITY},
    },
    "PDGFRA": {
        "D842V": {"drugs": ["avapritinib"], "direction": EvidenceDirection.SUPPORTS_SENSITIVITY},
    },
    "AKT1": {
        "E17K": {"drugs": ["capivasertib"], "direction": EvidenceDirection.SUPPORTS_SENSITIVITY},
    },
    "ERBB2": {
        "S310F": {"drugs": ["trastuzumab", "neratinib"], "direction": EvidenceDirection.SUPPORTS_SENSITIVITY},
        "L755S": {"drugs": ["neratinib"], "direction": EvidenceDirection.SUPPORTS_SENSITIVITY},
    },
    "MET": {
        "M1268T": {"drugs": ["capmatinib", "tepotinib"], "direction": EvidenceDirection.SUPPORTS_SENSITIVITY},
    },
}

# Actionable fusion partner → approved drugs
_FUSION_DRUGS: dict[str, list[str]] = {
    "ALK": ["crizotinib", "alectinib", "ceritinib", "brigatinib", "lorlatinib"],
    "ROS1": ["crizotinib", "entrectinib"],
    "RET": ["selpercatinib", "pralsetinib"],
    "NTRK1": ["larotrectinib", "entrectinib"],
    "NTRK2": ["larotrectinib", "entrectinib"],
    "NTRK3": ["larotrectinib", "entrectinib"],
    "FGFR1": ["erdafitinib", "pemigatinib"],
    "FGFR2": ["erdafitinib", "pemigatinib", "futibatinib"],
    "FGFR3": ["erdafitinib"],
    "BRAF": ["dabrafenib + trametinib"],
    "NRG1": [],
    "MET": ["capmatinib", "tepotinib"],
}

# Amplification-based actionable biomarkers
_AMP_DRUGS: dict[str, list[str]] = {
    "ERBB2": ["trastuzumab", "trastuzumab deruxtecan", "pertuzumab", "tucatinib"],
    "MET": ["capmatinib", "tepotinib"],
    "FGFR1": ["erdafitinib"],
    "FGFR2": ["pemigatinib", "futibatinib"],
    "CDK4": ["palbociclib", "ribociclib", "abemaciclib"],
    "CDK6": ["palbociclib", "ribociclib", "abemaciclib"],
    "MDM2": ["milademetan"],
}

# Deletion / LOF-based actionable biomarkers
_DEL_DRUGS: dict[str, list[str]] = {
    "BRCA1": ["olaparib", "rucaparib", "niraparib", "talazoparib"],
    "BRCA2": ["olaparib", "rucaparib", "niraparib", "talazoparib"],
    "CDKN2A": [],  # prognostic but limited therapy
    "BAP1": [],
    "PTEN": ["capivasertib"],
    "SMARCB1": ["tazemetostat"],
}

# Pathway-activation gene sets
_PATHWAY_SIGNATURES: dict[str, set[str]] = {
    "RAS/MAPK": {"KRAS", "NRAS", "HRAS", "BRAF", "MAP2K1", "MAP2K2", "NF1", "PTPN11", "SOS1", "RAF1"},
    "PI3K/AKT/mTOR": {"PIK3CA", "PIK3R1", "AKT1", "AKT2", "AKT3", "MTOR", "PTEN", "TSC1", "TSC2", "STK11"},
    "RTK signalling": {"EGFR", "ERBB2", "ERBB3", "MET", "FGFR1", "FGFR2", "FGFR3", "FGFR4", "KIT", "PDGFRA", "RET", "ALK", "ROS1"},
    "DNA damage repair": {"BRCA1", "BRCA2", "ATM", "ATR", "CHEK1", "CHEK2", "PALB2", "RAD51C", "RAD51D", "FANCA", "FANCC", "BARD1"},
    "Cell cycle": {"RB1", "CDKN2A", "CDKN2B", "CDK4", "CDK6", "CCND1", "CCNE1", "E2F3"},
    "Chromatin remodelling": {"ARID1A", "ARID1B", "ARID2", "SMARCA4", "SMARCB1", "PBRM1", "KDM6A", "KMT2D", "KMT2C", "EZH2", "SETD2"},
    "WNT/beta-catenin": {"APC", "CTNNB1", "AXIN1", "AXIN2", "RNF43", "ZNRF3", "TCF7L2"},
    "p53/apoptosis": {"TP53", "MDM2", "MDM4", "CDKN2A", "BAX", "BCL2"},
    "Hedgehog": {"PTCH1", "SMO", "SUFU", "GLI1", "GLI2"},
    "Notch": {"NOTCH1", "NOTCH2", "NOTCH3", "FBXW7", "MAML1", "MAML2"},
    "TGF-beta": {"SMAD2", "SMAD3", "SMAD4", "TGFBR1", "TGFBR2", "ACVR2A"},
    "Immune checkpoint": {"CD274", "PDCD1LG2", "CTLA4", "LAG3", "HAVCR2", "TIGIT"},
    "Epigenetic": {"DNMT3A", "TET2", "IDH1", "IDH2", "ASXL1", "EZH2"},
}


# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------

TMB_HIGH_THRESHOLD = 10.0       # mut/Mb (FDA pan-tumor pembrolizumab)
TMB_VERY_HIGH_THRESHOLD = 20.0
HRD_POSITIVE_THRESHOLD = 42.0   # Myriad myChoice cutoff
PDL1_HIGH_TPS = 50.0            # keytruda first-line threshold
PDL1_POSITIVE_TPS = 1.0
PDL1_HIGH_CPS = 10.0


# ---------------------------------------------------------------------------
# Main extractor
# ---------------------------------------------------------------------------

class BiomarkerExtractor:
    """Extract actionable biomarkers from a case's molecular profile.

    Call ``extract()`` with mutation/fusion/CNV/expression data and receive
    a list of ``BiomarkerResult`` objects categorised by type and actionability.
    """

    def __init__(
        self,
        *,
        tmb_high: float = TMB_HIGH_THRESHOLD,
        hrd_positive: float = HRD_POSITIVE_THRESHOLD,
        pdl1_high_tps: float = PDL1_HIGH_TPS,
    ) -> None:
        self._tmb_high = tmb_high
        self._hrd_positive = hrd_positive
        self._pdl1_high_tps = pdl1_high_tps

    def extract(
        self,
        mutations: Sequence[VariantInfo] | None = None,
        fusions: Sequence[FusionInfo] | None = None,
        copy_number_events: Sequence[CopyNumberEvent] | None = None,
        tmb: float | None = None,
        msi_status: str | None = None,
        hrd_score: float | None = None,
        pdl1_tps: float | None = None,
        pdl1_cps: float | None = None,
        expression_values: dict[str, float] | None = None,
    ) -> list[BiomarkerResult]:
        """Run the full biomarker extraction pipeline and return results."""
        results: list[BiomarkerResult] = []

        results.extend(self._extract_hotspot_mutations(mutations or []))
        results.extend(self._extract_fusions(fusions or []))
        results.extend(self._extract_cnv_biomarkers(copy_number_events or []))
        results.extend(self._extract_msi(msi_status))
        results.extend(self._extract_tmb(tmb))
        results.extend(self._extract_hrd(hrd_score))
        results.extend(self._extract_pdl1(pdl1_tps, pdl1_cps))
        results.extend(self._extract_pathway_signatures(mutations or [], copy_number_events or []))

        return results

    # ------------------------------------------------------------------
    # Hotspot mutations
    # ------------------------------------------------------------------

    def _extract_hotspot_mutations(self, mutations: Sequence[VariantInfo]) -> list[BiomarkerResult]:
        results: list[BiomarkerResult] = []
        for mut in mutations:
            gene = normalize_gene_symbol(mut.gene)
            short_change: Optional[str] = None
            if mut.hgvs_protein:
                short_change = protein_change_to_short(mut.hgvs_protein)
            elif mut.name and " " in mut.name:
                short_change = mut.name.split(" ", 1)[1]

            effect = classify_variant_effect(gene, mut.variant_type, mut.hgvs_protein)

            # Check hotspot table
            if gene in _HOTSPOT_ACTIONABLE and short_change in _HOTSPOT_ACTIONABLE[gene]:
                info = _HOTSPOT_ACTIONABLE[gene][short_change]
                results.append(BiomarkerResult(
                    name=f"{gene} {short_change}",
                    category="mutation",
                    gene=gene,
                    variant=short_change,
                    status="positive",
                    actionability="actionable",
                    evidence_direction=info["direction"],
                    drugs=info["drugs"],
                    notes=f"Known hotspot; effect={effect}",
                ))
            elif effect in ("gain_of_function", "loss_of_function"):
                actionability = "potentially_actionable" if gene in _HOTSPOT_ACTIONABLE else "unknown"
                results.append(BiomarkerResult(
                    name=f"{gene} {short_change or mut.variant_type}",
                    category="mutation",
                    gene=gene,
                    variant=short_change or mut.variant_type,
                    status="positive",
                    actionability=actionability,
                    notes=f"Predicted {effect}",
                ))
        return results

    # ------------------------------------------------------------------
    # Fusions
    # ------------------------------------------------------------------

    def _extract_fusions(self, fusions: Sequence[FusionInfo]) -> list[BiomarkerResult]:
        results: list[BiomarkerResult] = []
        for fus in fusions:
            gene5 = normalize_gene_symbol(fus.gene_5prime)
            gene3 = normalize_gene_symbol(fus.gene_3prime)
            actionable_partner: Optional[str] = None
            drugs: list[str] = []

            for partner in (gene5, gene3):
                if partner in _FUSION_DRUGS:
                    actionable_partner = partner
                    drugs = _FUSION_DRUGS[partner]
                    break

            if actionable_partner:
                results.append(BiomarkerResult(
                    name=f"{gene5}--{gene3} fusion",
                    category="fusion",
                    gene=actionable_partner,
                    variant=f"{gene5}--{gene3}",
                    status="positive",
                    actionability="actionable",
                    evidence_direction=EvidenceDirection.SUPPORTS_SENSITIVITY,
                    drugs=drugs,
                    notes=f"Actionable fusion involving {actionable_partner}; type={fus.fusion_type}",
                ))
            elif is_actionable_fusion_gene(gene5) or is_actionable_fusion_gene(gene3):
                results.append(BiomarkerResult(
                    name=f"{gene5}--{gene3} fusion",
                    category="fusion",
                    gene=gene5 if is_actionable_fusion_gene(gene5) else gene3,
                    variant=f"{gene5}--{gene3}",
                    status="positive",
                    actionability="potentially_actionable",
                ))
            else:
                results.append(BiomarkerResult(
                    name=f"{gene5}--{gene3} fusion",
                    category="fusion",
                    gene=gene5,
                    variant=f"{gene5}--{gene3}",
                    status="detected",
                    actionability="unknown",
                ))
        return results

    # ------------------------------------------------------------------
    # CNV biomarkers
    # ------------------------------------------------------------------

    def _extract_cnv_biomarkers(self, cnvs: Sequence[CopyNumberEvent]) -> list[BiomarkerResult]:
        results: list[BiomarkerResult] = []
        for cn in cnvs:
            gene = normalize_gene_symbol(cn.gene)

            if cn.event_type in ("amplification", "gain") and gene in _AMP_DRUGS:
                results.append(BiomarkerResult(
                    name=f"{gene} amplification",
                    category="cnv",
                    gene=gene,
                    value=cn.copy_number,
                    status="amplified",
                    actionability="actionable" if _AMP_DRUGS[gene] else "potentially_actionable",
                    evidence_direction=EvidenceDirection.SUPPORTS_SENSITIVITY,
                    drugs=_AMP_DRUGS[gene],
                ))
            elif cn.event_type in ("deletion", "loss") and gene in _DEL_DRUGS:
                results.append(BiomarkerResult(
                    name=f"{gene} deletion/loss",
                    category="cnv",
                    gene=gene,
                    value=cn.copy_number,
                    status="deleted",
                    actionability="actionable" if _DEL_DRUGS[gene] else "potentially_actionable",
                    drugs=_DEL_DRUGS[gene],
                ))
            elif cn.event_type in ("amplification", "gain"):
                results.append(BiomarkerResult(
                    name=f"{gene} amplification",
                    category="cnv",
                    gene=gene,
                    value=cn.copy_number,
                    status="amplified",
                    actionability="unknown",
                ))
        return results

    # ------------------------------------------------------------------
    # MSI / TMB / HRD / PD-L1
    # ------------------------------------------------------------------

    def _extract_msi(self, msi_status: Optional[str]) -> list[BiomarkerResult]:
        if msi_status is None:
            return []
        upper = msi_status.strip().upper()
        is_high = upper in ("MSI-H", "MSI-HIGH", "MSIH", "HIGH")
        return [BiomarkerResult(
            name="MSI-H" if is_high else "MSS",
            category="msi",
            value=1.0 if is_high else 0.0,
            status="high" if is_high else "stable",
            actionability="actionable" if is_high else "unknown",
            evidence_direction=EvidenceDirection.SUPPORTS_SENSITIVITY if is_high else None,
            drugs=["pembrolizumab", "nivolumab", "dostarlimab"] if is_high else [],
            notes="Pan-tumor FDA-approved indication" if is_high else "",
        )]

    def _extract_tmb(self, tmb: Optional[float]) -> list[BiomarkerResult]:
        if tmb is None:
            return []
        is_high = tmb >= self._tmb_high
        status = "high" if is_high else "low"
        if tmb >= TMB_VERY_HIGH_THRESHOLD:
            status = "very_high"
        return [BiomarkerResult(
            name=f"TMB-{status.replace('_', '-').title()}",
            category="tmb",
            value=tmb,
            status=status,
            actionability="actionable" if is_high else "unknown",
            evidence_direction=EvidenceDirection.SUPPORTS_SENSITIVITY if is_high else None,
            drugs=["pembrolizumab"] if is_high else [],
            notes=f"TMB={tmb:.1f} mut/Mb",
        )]

    def _extract_hrd(self, hrd_score: Optional[float]) -> list[BiomarkerResult]:
        if hrd_score is None:
            return []
        is_positive = hrd_score >= self._hrd_positive
        return [BiomarkerResult(
            name="HRD-Positive" if is_positive else "HRD-Negative",
            category="hrd",
            value=hrd_score,
            status="positive" if is_positive else "negative",
            actionability="actionable" if is_positive else "unknown",
            evidence_direction=EvidenceDirection.SUPPORTS_SENSITIVITY if is_positive else None,
            drugs=["olaparib", "niraparib", "rucaparib"] if is_positive else [],
            notes=f"HRD score={hrd_score:.1f}",
        )]

    def _extract_pdl1(self, tps: Optional[float], cps: Optional[float]) -> list[BiomarkerResult]:
        results: list[BiomarkerResult] = []
        if tps is not None:
            if tps >= self._pdl1_high_tps:
                status, act = "high", "actionable"
            elif tps >= PDL1_POSITIVE_TPS:
                status, act = "positive", "potentially_actionable"
            else:
                status, act = "negative", "unknown"
            results.append(BiomarkerResult(
                name=f"PD-L1 TPS {status}",
                category="pdl1",
                value=tps,
                status=status,
                actionability=act,
                evidence_direction=EvidenceDirection.SUPPORTS_SENSITIVITY if status != "negative" else None,
                drugs=["pembrolizumab", "atezolizumab"] if status != "negative" else [],
                notes=f"TPS={tps:.0f}%",
            ))
        if cps is not None:
            is_high = cps >= PDL1_HIGH_CPS
            results.append(BiomarkerResult(
                name=f"PD-L1 CPS {'high' if is_high else 'low'}",
                category="pdl1",
                value=cps,
                status="high" if is_high else "low",
                actionability="actionable" if is_high else "unknown",
                notes=f"CPS={cps:.0f}",
            ))
        return results

    # ------------------------------------------------------------------
    # Pathway activation signatures
    # ------------------------------------------------------------------

    def _extract_pathway_signatures(
        self,
        mutations: Sequence[VariantInfo],
        cnvs: Sequence[CopyNumberEvent],
    ) -> list[BiomarkerResult]:
        """Identify activated oncogenic pathways from the mutation + CNV profile."""
        altered_genes: set[str] = set()
        for m in mutations:
            altered_genes.add(normalize_gene_symbol(m.gene))
        for cn in cnvs:
            altered_genes.add(normalize_gene_symbol(cn.gene))

        results: list[BiomarkerResult] = []
        for pathway_name, pathway_genes in _PATHWAY_SIGNATURES.items():
            overlap = altered_genes & pathway_genes
            if len(overlap) >= 1:
                frac = len(overlap) / len(pathway_genes) if pathway_genes else 0.0
                status = "activated" if frac >= 0.05 else "single_hit"
                results.append(BiomarkerResult(
                    name=f"Pathway:{pathway_name}",
                    category="signature",
                    value=frac,
                    status=status,
                    actionability="potentially_actionable" if frac >= 0.1 else "unknown",
                    notes=f"Hits: {', '.join(sorted(overlap))} ({len(overlap)}/{len(pathway_genes)})",
                ))
        return results
