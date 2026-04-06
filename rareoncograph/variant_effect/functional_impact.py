"""
Ensemble functional impact predictor with ACMG/AMP evidence assignment.

Combines structural, evolutionary, domain, PTM, stability, and splice
signals into a unified pathogenicity prediction.  Outputs calibrated
probability and ACMG/AMP evidence codes suitable for clinical variant
interpretation in rare-cancer contexts.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
from scipy.special import expit  # logistic sigmoid
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression

from rareoncograph.constants import EvidenceTier, AMPTier
from rareoncograph.exceptions import RareOncoGraphError
from rareoncograph.types import (
    GeneSymbol,
    VariantInfo,
    ConfidenceScore,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ACMG_PATHOGENIC_THRESHOLD = 0.90
ACMG_LIKELY_PATHOGENIC_THRESHOLD = 0.70
ACMG_LIKELY_BENIGN_THRESHOLD = 0.30
ACMG_BENIGN_THRESHOLD = 0.10

# Known PTM types and their functional importance weights
PTM_WEIGHTS = {
    "phosphorylation": 0.8,
    "ubiquitination": 0.9,
    "acetylation": 0.6,
    "methylation": 0.5,
    "sumoylation": 0.7,
    "glycosylation": 0.6,
    "palmitoylation": 0.5,
    "myristoylation": 0.4,
}

# Splice motif patterns (simplified)
DONOR_MOTIF = "GT"
ACCEPTOR_MOTIF = "AG"
BRANCH_POINT_OFFSET = (-18, -44)  # relative to acceptor

# Amino acid properties for stability estimation
AA_VOLUME = {
    "A": 88.6, "C": 108.5, "D": 111.1, "E": 138.4, "F": 189.9,
    "G": 60.1, "H": 153.2, "I": 166.7, "K": 168.6, "L": 166.7,
    "M": 162.9, "N": 114.1, "P": 112.7, "Q": 143.8, "R": 173.4,
    "S": 89.0, "T": 116.1, "V": 140.0, "W": 227.8, "Y": 193.6,
}

AA_CHARGE = {
    "D": -1, "E": -1, "K": 1, "R": 1, "H": 0.5,
}


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class PTMSite:
    """Post-translational modification site."""
    position: int
    ptm_type: str
    residue: str
    source: str = ""
    confidence: float = 1.0


@dataclass
class DomainAnnotation:
    """Protein domain annotation."""
    name: str
    start: int
    end: int
    source: str = "pfam"
    accession: str = ""
    is_catalytic: bool = False
    is_binding: bool = False


@dataclass
class SpliceRegion:
    """Splice region annotation."""
    exon_start: int
    exon_end: int
    intron_start: int
    intron_end: int
    strand: str = "+"
    is_canonical: bool = True


@dataclass
class StabilityEstimate:
    """Estimated change in protein stability."""
    ddg: float  # kcal/mol, negative = destabilizing
    confidence: float
    method: str = "statistical"
    volume_change: float = 0.0
    charge_change: float = 0.0
    hydrophobicity_change: float = 0.0


@dataclass
class ACMGEvidence:
    """ACMG/AMP evidence code assignment."""
    code: str  # e.g. "PS3", "PM1", "PP3"
    strength: str  # "very_strong", "strong", "moderate", "supporting"
    description: str
    score_contribution: float
    met: bool


@dataclass
class FunctionalImpactResult:
    """Comprehensive functional impact prediction result."""
    gene: str
    variant: str
    pathogenicity_score: float  # 0–1
    classification: str  # pathogenic, likely_pathogenic, uncertain, likely_benign, benign
    structural_score: float
    evolutionary_score: float
    domain_score: float
    ptm_score: float
    stability_estimate: StabilityEstimate
    splice_score: float
    acmg_codes: list[ACMGEvidence] = field(default_factory=list)
    evidence_tier: EvidenceTier = EvidenceTier.COMPUTATIONAL
    confidence: ConfidenceScore = 0.0
    reasoning: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# FunctionalImpactPredictor
# ---------------------------------------------------------------------------

class FunctionalImpactPredictor:
    """Ensemble predictor combining multiple evidence streams for variant impact.

    Integrates structural disruption, evolutionary conservation, domain
    annotations, PTM sites, thermodynamic stability changes, and splice
    effects into a calibrated pathogenicity probability.
    """

    def __init__(
        self,
        domain_annotations: dict[str, list[DomainAnnotation]] | None = None,
        ptm_sites: dict[str, list[PTMSite]] | None = None,
        splice_regions: dict[str, list[SpliceRegion]] | None = None,
        ensemble_weights: dict[str, float] | None = None,
    ) -> None:
        self._domains = domain_annotations or {}
        self._ptm_sites = ptm_sites or {}
        self._splice_regions = splice_regions or {}
        self._weights = ensemble_weights or {
            "structural": 0.25,
            "evolutionary": 0.25,
            "domain": 0.15,
            "ptm": 0.10,
            "stability": 0.15,
            "splice": 0.10,
        }
        # Logistic calibrator trained on component scores
        self._calibrator = LogisticRegression(C=1.0)
        self._is_calibrated = False

    # ---- public API -------------------------------------------------------

    def predict_impact(
        self,
        gene: str,
        variant: str,
        structural_score: float = 0.5,
        evolutionary_score: float = 0.5,
        variant_info: VariantInfo | None = None,
    ) -> FunctionalImpactResult:
        """Predict functional impact by combining all evidence streams.

        Parameters
        ----------
        gene : str
            Gene symbol or UniProt ID.
        variant : str
            Mutation string (e.g. 'V600E') or HGVS notation.
        structural_score : float
            Pre-computed structural disruption score (0–1).
        evolutionary_score : float
            Pre-computed evolutionary conservation score (0–1).
        variant_info : VariantInfo, optional
            Rich variant metadata for domain/PTM/splice analysis.
        """
        wt, pos, mut = self._parse_mutation(variant)

        domain_score = self._domain_impact(gene, pos)
        ptm_score = self.ptm_site_impact(gene, pos, wt, mut)
        stability = self.estimate_stability_change(wt, mut, structural_score)
        splice = self.splice_impact(gene, pos, variant_info)

        stability_score = min(abs(stability.ddg) / 5.0, 1.0)

        # Weighted ensemble
        components = {
            "structural": structural_score,
            "evolutionary": evolutionary_score,
            "domain": domain_score,
            "ptm": ptm_score,
            "stability": stability_score,
            "splice": splice,
        }

        if self._is_calibrated:
            features = np.array([[components[k] for k in sorted(components)]]).astype(np.float64)
            pathogenicity = float(self._calibrator.predict_proba(features)[0, 1])
        else:
            pathogenicity = sum(
                self._weights.get(k, 0.1) * v for k, v in components.items()
            )
            pathogenicity = float(np.clip(pathogenicity, 0.0, 1.0))

        # Nonlinear boost for extreme structural + evolutionary agreement
        if structural_score > 0.8 and evolutionary_score > 0.8:
            pathogenicity = min(1.0, pathogenicity * 1.15)
        if structural_score < 0.2 and evolutionary_score < 0.2:
            pathogenicity = max(0.0, pathogenicity * 0.85)

        classification = self._classify(pathogenicity)
        acmg_codes = self.assign_acmg_codes(
            gene, variant, components, stability, pathogenicity
        )

        confidence = self._compute_confidence(components, stability)
        reasoning = self._build_reasoning(components, stability, classification, acmg_codes)

        return FunctionalImpactResult(
            gene=gene,
            variant=variant,
            pathogenicity_score=pathogenicity,
            classification=classification,
            structural_score=structural_score,
            evolutionary_score=evolutionary_score,
            domain_score=domain_score,
            ptm_score=ptm_score,
            stability_estimate=stability,
            splice_score=splice,
            acmg_codes=acmg_codes,
            confidence=confidence,
            reasoning=reasoning,
        )

    def estimate_stability_change(
        self,
        wt_aa: str,
        mut_aa: str,
        burial_score: float = 0.5,
    ) -> StabilityEstimate:
        """Estimate ΔΔG using statistical potentials.

        Uses volume change, charge change, and hydrophobicity shift scaled
        by burial to approximate thermodynamic destabilization.
        """
        vol_wt = AA_VOLUME.get(wt_aa, 120.0)
        vol_mut = AA_VOLUME.get(mut_aa, 120.0)
        vol_change = vol_mut - vol_wt

        charge_wt = AA_CHARGE.get(wt_aa, 0.0)
        charge_mut = AA_CHARGE.get(mut_aa, 0.0)
        charge_change = charge_mut - charge_wt

        from rareoncograph.variant_effect.structure_predictor import HYDROPHOBICITY
        hydro_wt = HYDROPHOBICITY.get(wt_aa, 0.0)
        hydro_mut = HYDROPHOBICITY.get(mut_aa, 0.0)
        hydro_change = hydro_mut - hydro_wt

        # Statistical potential for DDG (empirical fit)
        ddg = (
            -0.01 * abs(vol_change) * burial_score
            - 0.5 * abs(charge_change) * burial_score
            - 0.15 * abs(hydro_change) * burial_score
        )

        # Proline/glycine special penalties
        if mut_aa == "P":
            ddg -= 1.5 * burial_score
        if wt_aa == "G":
            ddg -= 0.8 * burial_score

        # Disulfide-breaking penalty
        if wt_aa == "C" and mut_aa != "C":
            ddg -= 2.0

        confidence = 0.6 if burial_score > 0.3 else 0.4

        return StabilityEstimate(
            ddg=float(ddg),
            confidence=confidence,
            volume_change=float(vol_change),
            charge_change=float(charge_change),
            hydrophobicity_change=float(hydro_change),
        )

    def ptm_site_impact(
        self,
        gene: str,
        position: int,
        wt_aa: str = "",
        mut_aa: str = "",
    ) -> float:
        """Score impact on post-translational modification sites (0–1)."""
        sites = self._ptm_sites.get(gene, [])
        if not sites:
            return self._infer_ptm_impact(position, wt_aa, mut_aa)

        max_impact = 0.0
        for site in sites:
            distance = abs(site.position - position)
            if distance == 0:
                # Direct PTM site disruption
                weight = PTM_WEIGHTS.get(site.ptm_type, 0.5)
                if wt_aa and site.residue == wt_aa and mut_aa != wt_aa:
                    impact = weight * site.confidence
                else:
                    impact = weight * 0.8 * site.confidence
                max_impact = max(max_impact, impact)
            elif distance <= 3:
                # Flanking region — affects recognition motif
                weight = PTM_WEIGHTS.get(site.ptm_type, 0.5)
                proximity = 1.0 - distance / 4.0
                max_impact = max(max_impact, weight * proximity * 0.6 * site.confidence)
            elif distance <= 7:
                weight = PTM_WEIGHTS.get(site.ptm_type, 0.5)
                proximity = 1.0 - distance / 8.0
                max_impact = max(max_impact, weight * proximity * 0.3)

        return float(np.clip(max_impact, 0.0, 1.0))

    def splice_impact(
        self,
        gene: str,
        position: int,
        variant_info: VariantInfo | None = None,
    ) -> float:
        """Score splice-site disruption potential (0–1)."""
        regions = self._splice_regions.get(gene, [])
        if not regions:
            # Use variant_info to infer splice impact
            if variant_info and variant_info.consequence:
                consequence = variant_info.consequence.lower()
                if "splice_donor" in consequence:
                    return 0.95
                if "splice_acceptor" in consequence:
                    return 0.90
                if "splice_region" in consequence:
                    return 0.50
            return 0.0

        max_impact = 0.0
        for region in regions:
            # Distance to donor (exon_end / intron_start boundary)
            donor_dist = abs(position - region.exon_end)
            if donor_dist <= 2:
                max_impact = max(max_impact, 0.95 if region.is_canonical else 0.70)
            elif donor_dist <= 6:
                max_impact = max(max_impact, 0.5 * (1.0 - donor_dist / 7.0))

            # Distance to acceptor (intron_end / exon_start boundary)
            acceptor_dist = abs(position - region.exon_start)
            if acceptor_dist <= 2:
                max_impact = max(max_impact, 0.90 if region.is_canonical else 0.65)
            elif acceptor_dist <= 6:
                max_impact = max(max_impact, 0.45 * (1.0 - acceptor_dist / 7.0))

            # Branch point region
            bp_start = region.exon_start + BRANCH_POINT_OFFSET[1]
            bp_end = region.exon_start + BRANCH_POINT_OFFSET[0]
            if bp_start <= position <= bp_end:
                max_impact = max(max_impact, 0.40)

        return float(np.clip(max_impact, 0.0, 1.0))

    def assign_acmg_codes(
        self,
        gene: str,
        variant: str,
        component_scores: dict[str, float],
        stability: StabilityEstimate,
        pathogenicity: float,
    ) -> list[ACMGEvidence]:
        """Assign ACMG/AMP evidence codes based on computational evidence.

        Returns applicable evidence codes: PP3 (computational), PM1 (hotspot/
        domain), PM5 (different missense at same position), PS3-proxy
        (functional data), BP4 (computational benign), BP7 (synonymous).
        """
        codes: list[ACMGEvidence] = []
        structural = component_scores.get("structural", 0.0)
        evolutionary = component_scores.get("evolutionary", 0.0)
        domain = component_scores.get("domain", 0.0)
        ptm = component_scores.get("ptm", 0.0)
        splice = component_scores.get("splice", 0.0)

        # PP3 — Computational evidence supports pathogenic
        pp3_met = pathogenicity > 0.6 and (structural > 0.5 or evolutionary > 0.5)
        codes.append(ACMGEvidence(
            code="PP3",
            strength="supporting",
            description="Multiple computational tools predict damaging effect",
            score_contribution=0.5 if pp3_met else 0.0,
            met=pp3_met,
        ))

        # PM1 — Located in critical domain without benign variation
        pm1_met = domain > 0.7
        codes.append(ACMGEvidence(
            code="PM1",
            strength="moderate",
            description="Located in critical functional domain",
            score_contribution=1.0 if pm1_met else 0.0,
            met=pm1_met,
        ))

        # PM5 — Novel missense at position with known pathogenic missense
        pm5_met = evolutionary > 0.8 and structural > 0.6
        codes.append(ACMGEvidence(
            code="PM5",
            strength="moderate",
            description="Novel missense at highly conserved position with structural impact",
            score_contribution=1.0 if pm5_met else 0.0,
            met=pm5_met,
        ))

        # PP2 — Missense in gene with low benign missense rate
        pp2_met = evolutionary > 0.7
        codes.append(ACMGEvidence(
            code="PP2",
            strength="supporting",
            description="Missense in gene with high evolutionary constraint",
            score_contribution=0.5 if pp2_met else 0.0,
            met=pp2_met,
        ))

        # PS3-proxy — Strong stability or functional impact
        ps3_met = abs(stability.ddg) > 3.0 or (structural > 0.85 and ptm > 0.7)
        codes.append(ACMGEvidence(
            code="PS3",
            strength="strong",
            description="Predicted severe stability/functional disruption (computational proxy)",
            score_contribution=2.0 if ps3_met else 0.0,
            met=ps3_met,
        ))

        # PVS1-proxy — Splice disruption
        pvs1_met = splice > 0.8
        codes.append(ACMGEvidence(
            code="PVS1",
            strength="very_strong",
            description="Predicted null variant (splice disruption)",
            score_contribution=4.0 if pvs1_met else 0.0,
            met=pvs1_met,
        ))

        # BP4 — Computational evidence supports benign
        bp4_met = pathogenicity < 0.3 and structural < 0.3 and evolutionary < 0.3
        codes.append(ACMGEvidence(
            code="BP4",
            strength="supporting",
            description="Computational tools predict tolerated effect",
            score_contribution=-0.5 if bp4_met else 0.0,
            met=bp4_met,
        ))

        # BP7 — Silent/synonymous without splice impact
        wt, pos, mut = self._parse_mutation(variant)
        bp7_met = wt == mut and splice < 0.2
        codes.append(ACMGEvidence(
            code="BP7",
            strength="supporting",
            description="Synonymous variant with no splice impact",
            score_contribution=-0.5 if bp7_met else 0.0,
            met=bp7_met,
        ))

        return codes

    def calibrate(
        self,
        training_features: np.ndarray,
        training_labels: np.ndarray,
    ) -> None:
        """Calibrate the ensemble using labeled variant data.

        Parameters
        ----------
        training_features : ndarray, shape (n, 6)
            Component scores [domain, evolutionary, ptm, splice, stability, structural].
        training_labels : ndarray, shape (n,)
            Binary labels (1 = pathogenic, 0 = benign).
        """
        self._calibrator.fit(training_features, training_labels)
        self._is_calibrated = True
        logger.info("Calibrated ensemble on %d labeled variants", len(training_labels))

    # ---- private helpers --------------------------------------------------

    def _domain_impact(self, gene: str, position: int) -> float:
        """Score domain overlap for a given position."""
        domains = self._domains.get(gene, [])
        if not domains:
            return 0.3  # prior: unknown domain

        max_score = 0.0
        for dom in domains:
            if dom.start <= position <= dom.end:
                base = 0.6
                if dom.is_catalytic:
                    base = 0.9
                elif dom.is_binding:
                    base = 0.8
                # Position within domain — center is more important
                domain_len = dom.end - dom.start + 1
                center_dist = abs(position - (dom.start + dom.end) / 2) / max(domain_len / 2, 1)
                center_bonus = 0.1 * (1.0 - center_dist)
                max_score = max(max_score, min(base + center_bonus, 1.0))

        return max_score

    def _infer_ptm_impact(self, position: int, wt_aa: str, mut_aa: str) -> float:
        """Infer PTM impact from amino acid properties when no annotation exists."""
        ptm_residues = {"S", "T", "Y", "K", "R", "C", "N", "D"}
        if wt_aa in ptm_residues and mut_aa not in ptm_residues:
            return 0.4
        if wt_aa in ptm_residues and mut_aa in ptm_residues:
            return 0.1
        return 0.0

    def _classify(self, score: float) -> str:
        if score >= ACMG_PATHOGENIC_THRESHOLD:
            return "pathogenic"
        if score >= ACMG_LIKELY_PATHOGENIC_THRESHOLD:
            return "likely_pathogenic"
        if score <= ACMG_BENIGN_THRESHOLD:
            return "benign"
        if score <= ACMG_LIKELY_BENIGN_THRESHOLD:
            return "likely_benign"
        return "uncertain"

    def _compute_confidence(self, components: dict[str, float], stability: StabilityEstimate) -> float:
        values = list(components.values())
        agreement = 1.0 - float(np.std(values))
        data_richness = sum(1 for v in values if v > 0.1) / len(values)
        return float(np.clip(0.5 * agreement + 0.3 * data_richness + 0.2 * stability.confidence, 0.0, 1.0))

    def _build_reasoning(
        self,
        components: dict[str, float],
        stability: StabilityEstimate,
        classification: str,
        acmg_codes: list[ACMGEvidence],
    ) -> list[str]:
        reasons: list[str] = []
        if components["structural"] > 0.6:
            reasons.append(f"Structurally disruptive (score={components['structural']:.2f})")
        if components["evolutionary"] > 0.6:
            reasons.append(f"Evolutionarily constrained (score={components['evolutionary']:.2f})")
        if components["domain"] > 0.7:
            reasons.append("Located in critical functional domain")
        if components["ptm"] > 0.5:
            reasons.append("Disrupts post-translational modification site")
        if stability.ddg < -2.0:
            reasons.append(f"Destabilizing (ΔΔG≈{stability.ddg:.1f} kcal/mol)")
        if components["splice"] > 0.5:
            reasons.append(f"Splice disruption risk (score={components['splice']:.2f})")
        met_codes = [c.code for c in acmg_codes if c.met]
        if met_codes:
            reasons.append(f"ACMG evidence: {', '.join(met_codes)}")
        reasons.append(f"Classification: {classification}")
        return reasons

    def _parse_mutation(self, mutation: str) -> tuple[str, int, str]:
        mutation = mutation.strip()
        if len(mutation) < 3:
            raise RareOncoGraphError(f"Invalid mutation format: {mutation}")
        wt = mutation[0]
        mut = mutation[-1]
        try:
            pos = int(mutation[1:-1])
        except ValueError:
            raise RareOncoGraphError(f"Cannot parse position from mutation: {mutation}")
        return wt, pos, mut
