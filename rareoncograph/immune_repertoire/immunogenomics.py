"""
Immunogenomics integration for rare cancers.

Combines immune features (HLA typing, neoantigen burden, immune escape
mutations, gene-expression immune signatures) with genomic data to
produce a unified immuno-genomic profile suitable for predicting
immunotherapy response.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

import numpy as np
from scipy.stats import zscore, mannwhitneyu
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from rareoncograph.constants import NodeType
from rareoncograph.exceptions import RareOncoGraphError
from rareoncograph.types import ConfidenceScore, GeneSymbol, VariantInfo

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Gene sets for immune signatures
# ---------------------------------------------------------------------------

IMMUNE_ESCAPE_GENES: set[GeneSymbol] = {
    "B2M", "HLA-A", "HLA-B", "HLA-C", "TAP1", "TAP2",
    "JAK1", "JAK2", "STAT1", "IRF1", "IFNGR1", "IFNGR2",
    "PTEN", "BETA2M", "NLRC5", "CIITA",
}

CHECKPOINT_GENES: dict[str, GeneSymbol] = {
    "PD-L1": "CD274",
    "PD-1": "PDCD1",
    "CTLA-4": "CTLA4",
    "LAG-3": "LAG3",
    "TIM-3": "HAVCR2",
    "TIGIT": "TIGIT",
    "VISTA": "VSIR",
    "BTLA": "BTLA",
    "IDO1": "IDO1",
}

GEP_SIGNATURE_GENES: list[GeneSymbol] = [
    "CD274", "PDCD1LG2", "CXCL9", "CXCL10", "IDO1", "IFNG",
    "GZMA", "GZMB", "PRF1", "CD8A", "CD8B", "STAT1",
    "HLA-DRA", "HLA-DRB1", "HLA-E", "CMKLR1", "NKG7", "PSMB10",
]

CYTOLYTIC_GENES: list[GeneSymbol] = ["GZMA", "PRF1"]

TGFB_GENES: list[GeneSymbol] = [
    "TGFB1", "TGFB2", "TGFB3", "TGFBR1", "TGFBR2",
    "SMAD2", "SMAD3", "SMAD4",
]

ANGIOGENESIS_GENES: list[GeneSymbol] = [
    "VEGFA", "VEGFB", "VEGFC", "KDR", "FLT1", "PECAM1", "ANGPT1", "ANGPT2",
]

EFFECTOR_T_GENES: list[GeneSymbol] = [
    "CD8A", "CD8B", "IFNG", "GZMA", "GZMB", "PRF1", "CXCL9", "CXCL10",
]

TREG_GENES: list[GeneSymbol] = [
    "FOXP3", "IL2RA", "CTLA4", "IKZF2", "TNFRSF18",
]


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class HLAType:
    """HLA typing result."""
    allele: str
    locus: str = ""  # A, B, C
    confidence: float = 0.0
    method: str = ""  # WES, RNA-seq
    zygosity: str = ""  # het, hom


@dataclass
class ImmuneEscapeEvent:
    """A detected immune escape mechanism."""
    event_type: str  # B2M_loss, HLA_LOH, JAK_mutation, antigen_loss
    gene: GeneSymbol
    variant: str = ""
    description: str = ""
    functional_impact: str = ""
    confidence: float = 0.0


@dataclass
class ImmuneSignatureScores:
    """Gene expression-based immune signatures."""
    gep_score: float = 0.0
    cytolytic_activity: float = 0.0
    tgfb_score: float = 0.0
    angiogenesis_score: float = 0.0
    effector_t_score: float = 0.0
    treg_score: float = 0.0
    checkpoint_scores: dict[str, float] = field(default_factory=dict)
    interferon_gamma_score: float = 0.0


@dataclass
class ImmunophenoscoreResult:
    """Immunophenoscore (IPS) result."""
    ips_raw: float = 0.0
    ips_scaled: float = 0.0  # 0-10 scale
    effector_cells: float = 0.0
    suppressive_cells: float = 0.0
    mhc_molecules: float = 0.0
    checkpoints: float = 0.0


@dataclass
class ImmunotherapyPrediction:
    """Prediction of immunotherapy response."""
    predicted_response: str = "unknown"  # responder / non-responder / unknown
    probability_response: float = 0.0
    key_positive_features: list[str] = field(default_factory=list)
    key_negative_features: list[str] = field(default_factory=list)
    suggested_agents: list[str] = field(default_factory=list)
    confidence: ConfidenceScore = 0.0


# ---------------------------------------------------------------------------
# Immunogenomics
# ---------------------------------------------------------------------------

class Immunogenomics:
    """Integrate immune features with genomic data for rare cancers.

    Combines HLA typing, neoantigen burden, immune escape detection,
    and gene-expression profiling into a unified immuno-genomic
    assessment.
    """

    def __init__(
        self,
        gene_expression_index: dict[GeneSymbol, int] | None = None,
    ) -> None:
        self._gene_idx = gene_expression_index or {}
        self._scaler = StandardScaler()

    # ------------------------------------------------------------------
    # HLA typing
    # ------------------------------------------------------------------

    def estimate_hla_types(
        self,
        sequencing_data: dict[str, Any],
    ) -> list[HLAType]:
        """Estimate HLA types from WES or RNA-seq data.

        Uses a simplified allele-frequency lookup.  In production this
        wraps OptiType / arcasHLA.
        """
        read_counts: dict[str, int] = sequencing_data.get("hla_read_counts", {})
        method = sequencing_data.get("method", "WES")
        results: list[HLAType] = []

        common_alleles = {
            "HLA-A": ["HLA-A*02:01", "HLA-A*01:01", "HLA-A*03:01", "HLA-A*11:01", "HLA-A*24:02"],
            "HLA-B": ["HLA-B*07:02", "HLA-B*08:01", "HLA-B*44:02", "HLA-B*35:01", "HLA-B*15:01"],
            "HLA-C": ["HLA-C*07:01", "HLA-C*07:02", "HLA-C*04:01", "HLA-C*03:04", "HLA-C*06:02"],
        }

        for locus, alleles in common_alleles.items():
            locus_counts = {a: read_counts.get(a, 0) for a in alleles}
            sorted_alleles = sorted(locus_counts.items(), key=lambda x: x[1], reverse=True)

            # Pick top 2 (diploid)
            for allele, cnt in sorted_alleles[:2]:
                if cnt > 0 or not read_counts:
                    conf = min(1.0, cnt / 100.0) if cnt > 0 else 0.5
                    results.append(HLAType(
                        allele=allele,
                        locus=locus.split("-")[1],
                        confidence=conf,
                        method=method,
                        zygosity="het" if len(sorted_alleles) >= 2 and sorted_alleles[0][0] != sorted_alleles[1][0] else "hom",
                    ))

        logger.info("Estimated %d HLA alleles from %s data", len(results), method)
        return results

    # ------------------------------------------------------------------
    # Immune escape detection
    # ------------------------------------------------------------------

    def detect_immune_escape(
        self,
        mutations: Sequence[VariantInfo],
        hla_status: Sequence[HLAType] | None = None,
    ) -> list[ImmuneEscapeEvent]:
        """Detect immune escape mutations and HLA LOH."""
        events: list[ImmuneEscapeEvent] = []

        # Check for escape mutations
        for mut in mutations:
            if mut.gene in IMMUNE_ESCAPE_GENES:
                impact = "high" if mut.variant_type in ("nonsense", "frameshift") else "moderate"
                etype = "antigen_presentation_loss" if mut.gene in ("B2M", "TAP1", "TAP2") else "ifn_signaling_loss"
                if mut.gene in ("JAK1", "JAK2"):
                    etype = "jak_stat_loss"

                events.append(ImmuneEscapeEvent(
                    event_type=etype,
                    gene=mut.gene,
                    variant=mut.hgvs_protein or mut.name,
                    description=f"{mut.variant_type} mutation in {mut.gene} disrupting {etype.replace('_', ' ')}",
                    functional_impact=impact,
                    confidence=0.9 if impact == "high" else 0.6,
                ))

        # HLA loss of heterozygosity
        if hla_status:
            locus_counts: dict[str, int] = defaultdict(int)
            for hla in hla_status:
                locus_counts[hla.locus] += 1
            for locus, count in locus_counts.items():
                if count < 2:
                    events.append(ImmuneEscapeEvent(
                        event_type="HLA_LOH",
                        gene=f"HLA-{locus}",
                        description=f"Loss of heterozygosity at HLA-{locus}",
                        functional_impact="high",
                        confidence=0.7,
                    ))

        logger.info("Detected %d immune escape events", len(events))
        return events

    # ------------------------------------------------------------------
    # Immune signatures
    # ------------------------------------------------------------------

    def compute_immune_signatures(
        self,
        expression: np.ndarray | dict[GeneSymbol, float],
    ) -> ImmuneSignatureScores:
        """Compute gene-expression-based immune signature scores."""
        if isinstance(expression, dict):
            expr_dict = expression
        else:
            expr_arr = np.asarray(expression)
            expr_dict = {g: float(expr_arr[i]) for g, i in self._gene_idx.items() if i < len(expr_arr)}

        def sig_score(genes: Sequence[GeneSymbol]) -> float:
            vals = [expr_dict.get(g, 0.0) for g in genes]
            return float(np.mean(vals)) if vals else 0.0

        gep = sig_score(GEP_SIGNATURE_GENES)
        cyt = sig_score(CYTOLYTIC_GENES)
        tgfb = sig_score(TGFB_GENES)
        angio = sig_score(ANGIOGENESIS_GENES)
        eff_t = sig_score(EFFECTOR_T_GENES)
        treg = sig_score(TREG_GENES)
        ifng = expr_dict.get("IFNG", 0.0)

        cp_scores: dict[str, float] = {}
        for name, gene in CHECKPOINT_GENES.items():
            cp_scores[name] = expr_dict.get(gene, 0.0)

        return ImmuneSignatureScores(
            gep_score=gep,
            cytolytic_activity=cyt,
            tgfb_score=tgfb,
            angiogenesis_score=angio,
            effector_t_score=eff_t,
            treg_score=treg,
            checkpoint_scores=cp_scores,
            interferon_gamma_score=float(ifng),
        )

    # ------------------------------------------------------------------
    # Immunophenoscore
    # ------------------------------------------------------------------

    def immunophenoscore(
        self,
        expression: np.ndarray | dict[GeneSymbol, float],
        mutations: Sequence[VariantInfo] | None = None,
    ) -> ImmunophenoscoreResult:
        """Compute the Immunophenoscore (IPS) from Charoentong et al.

        IPS = Effector_cells + MHC − Checkpoints − Suppressors
        Scaled to 0–10.
        """
        sigs = self.compute_immune_signatures(expression)

        effector = sigs.effector_t_score + sigs.cytolytic_activity
        suppressor = sigs.treg_score + sigs.tgfb_score

        # MHC expression proxy
        if isinstance(expression, dict):
            mhc_genes = ["HLA-A", "HLA-B", "HLA-C", "B2M", "HLA-DRA"]
            mhc = float(np.mean([expression.get(g, 0.0) for g in mhc_genes]))
        else:
            mhc = 0.5

        # Checkpoint expression (higher = more suppressive)
        cp_vals = list(sigs.checkpoint_scores.values())
        checkpoints = float(np.mean(cp_vals)) if cp_vals else 0.0

        raw = effector + mhc - checkpoints - suppressor

        # Scale to 0–10
        scaled = float(np.clip((raw + 5) / 10.0 * 10, 0, 10))

        return ImmunophenoscoreResult(
            ips_raw=raw,
            ips_scaled=scaled,
            effector_cells=effector,
            suppressive_cells=suppressor,
            mhc_molecules=mhc,
            checkpoints=checkpoints,
        )

    # ------------------------------------------------------------------
    # Immunotherapy response prediction
    # ------------------------------------------------------------------

    def predict_immunotherapy_response(
        self,
        immune_features: dict[str, Any],
    ) -> ImmunotherapyPrediction:
        """Predict likelihood of immunotherapy response.

        Uses a rule-based scoring system integrating:
            - TMB (positive)
            - GEP / IFN-γ signature (positive)
            - PD-L1 expression (positive)
            - Immune escape events (negative)
            - TGF-β / stromal (negative)
            - MSI status (positive if MSI-H)
        """
        positives: list[str] = []
        negatives: list[str] = []
        score = 0.0

        # TMB
        tmb = immune_features.get("tmb", 0.0)
        if tmb > 10:
            score += 0.20
            positives.append(f"High TMB ({tmb:.1f})")
        elif tmb > 5:
            score += 0.10
            positives.append(f"Moderate TMB ({tmb:.1f})")

        # MSI
        msi = immune_features.get("msi_status", "").upper()
        if msi in ("MSI-H", "MSI_HIGH"):
            score += 0.25
            positives.append("MSI-High")

        # PD-L1
        pdl1 = immune_features.get("pdl1_tps", 0.0)
        if pdl1 >= 50:
            score += 0.20
            positives.append(f"PD-L1 TPS≥50% ({pdl1}%)")
        elif pdl1 >= 1:
            score += 0.10
            positives.append(f"PD-L1 TPS≥1% ({pdl1}%)")

        # GEP
        gep = immune_features.get("gep_score", 0.0)
        if gep > 0.5:
            score += 0.15
            positives.append(f"High GEP score ({gep:.2f})")

        # IFN-γ
        ifng = immune_features.get("ifng_score", 0.0)
        if ifng > 0.5:
            score += 0.10
            positives.append(f"IFN-γ active ({ifng:.2f})")

        # Negatives
        escape_count = immune_features.get("escape_events", 0)
        if escape_count > 0:
            penalty = min(0.20, escape_count * 0.07)
            score -= penalty
            negatives.append(f"{escape_count} immune escape event(s)")

        tgfb = immune_features.get("tgfb_score", 0.0)
        if tgfb > 0.5:
            score -= 0.10
            negatives.append(f"High TGF-β ({tgfb:.2f})")

        prob = float(np.clip(score, 0.0, 1.0))
        if prob >= 0.45:
            response = "responder"
        elif prob >= 0.25:
            response = "uncertain"
        else:
            response = "non_responder"

        agents: list[str] = []
        if pdl1 >= 1 or gep > 0.5:
            agents.append("anti-PD-1/PD-L1")
        if tmb > 10:
            agents.append("anti-PD-1 (TMB-high)")
        if msi in ("MSI-H", "MSI_HIGH"):
            agents.append("pembrolizumab (MSI-H agnostic)")
        if tgfb > 0.5:
            agents.append("anti-TGF-β combination")

        return ImmunotherapyPrediction(
            predicted_response=response,
            probability_response=prob,
            key_positive_features=positives,
            key_negative_features=negatives,
            suggested_agents=agents,
            confidence=min(0.95, 0.3 + 0.1 * (len(positives) + len(negatives))),
        )
