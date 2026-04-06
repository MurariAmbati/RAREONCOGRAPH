"""
Bayesian VUS reclassification for rare cancers.

Implements a Bayesian scoring framework that integrates multiple
computational evidence streams to reclassify Variants of Uncertain
Significance (VUS). Uses prior probabilities derived from gene-level
pathogenicity rates, variant-type priors, and rare-cancer-specific
adjustments.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
from scipy.special import expit
from scipy.stats import beta as beta_dist
from sklearn.isotonic import IsotonicRegression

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

PATHOGENIC_POSTERIOR_THRESHOLD = 0.90
LIKELY_PATHOGENIC_THRESHOLD = 0.80
LIKELY_BENIGN_THRESHOLD = 0.10
BENIGN_THRESHOLD = 0.05

# Gene-level prior pathogenicity rates (fractions of known pathogenic variants)
DEFAULT_GENE_PRIORS = {
    "TP53": 0.45, "BRCA1": 0.35, "BRCA2": 0.30, "BRAF": 0.40,
    "KRAS": 0.50, "EGFR": 0.35, "PIK3CA": 0.30, "PTEN": 0.40,
    "RB1": 0.35, "APC": 0.30, "MLH1": 0.25, "MSH2": 0.25,
    "ALK": 0.20, "RET": 0.25, "NF1": 0.30, "NF2": 0.25,
    "VHL": 0.35, "KIT": 0.30, "MET": 0.20, "FGFR2": 0.20,
}

# Variant type prior adjustments (added to gene prior log-odds)
VARIANT_TYPE_LOR = {
    "nonsense": 2.5,
    "frameshift": 2.5,
    "splice_donor": 2.0,
    "splice_acceptor": 2.0,
    "missense": 0.0,
    "in_frame_deletion": 0.5,
    "in_frame_insertion": 0.5,
    "synonymous": -3.0,
    "intronic": -2.0,
    "utr": -2.5,
}

# Likelihood ratios for evidence categories (from Tavtigian et al. 2018)
EVIDENCE_LR = {
    "very_strong_pathogenic": 350.0,
    "strong_pathogenic": 18.7,
    "moderate_pathogenic": 4.3,
    "supporting_pathogenic": 2.08,
    "supporting_benign": 1.0 / 2.08,
    "strong_benign": 1.0 / 18.7,
}


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class ComputationalEvidence:
    """Aggregated computational evidence for a VUS."""
    structural_score: float = 0.5
    evolutionary_score: float = 0.5
    domain_score: float = 0.3
    ptm_score: float = 0.0
    stability_ddg: float = 0.0
    splice_score: float = 0.0
    population_frequency: float | None = None
    hotspot_score: float = 0.0
    functional_assay_score: float | None = None


@dataclass
class BayesianPosterior:
    """Bayesian posterior probability of pathogenicity."""
    prior_probability: float
    prior_log_odds: float
    likelihood_ratio: float
    posterior_probability: float
    posterior_log_odds: float
    evidence_strength: str
    credible_interval: tuple[float, float]  # 95% credible interval
    n_evidence_lines: int


@dataclass
class FunctionalStudySuggestion:
    """Suggested functional study to resolve VUS classification."""
    assay_type: str
    rationale: str
    expected_information_gain: float  # bits
    priority: int  # 1 = highest
    estimated_complexity: str  # "low", "medium", "high"


@dataclass
class VUSClassificationResult:
    """Complete VUS reclassification result."""
    gene: str
    variant: str
    original_class: str  # "VUS"
    reclassified_class: str
    posterior: BayesianPosterior
    computational_evidence: ComputationalEvidence
    acmg_evidence_codes: list[str] = field(default_factory=list)
    suggested_studies: list[FunctionalStudySuggestion] = field(default_factory=list)
    confidence: ConfidenceScore = 0.0
    rare_cancer_adjustment: float = 0.0
    reasoning: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# VUSReclassifier
# ---------------------------------------------------------------------------

class VUSReclassifier:
    """Bayesian VUS scoring for rare cancers.

    Combines gene-level priors, variant-type priors, and computational
    evidence likelihood ratios to compute a posterior probability of
    pathogenicity. Applies rare-cancer-specific adjustments where variants
    in known oncogenic pathways receive a modest prior boost.
    """

    def __init__(
        self,
        gene_priors: dict[str, float] | None = None,
        rare_cancer_boost: float = 0.05,
        calibrated: bool = False,
    ) -> None:
        self._gene_priors = gene_priors or DEFAULT_GENE_PRIORS
        self._rare_cancer_boost = rare_cancer_boost
        self._isotonic = IsotonicRegression(out_of_bounds="clip")
        self._is_calibrated = calibrated

    # ---- public API -------------------------------------------------------

    def classify_vus(
        self,
        gene: str,
        variant: str,
        evidence: ComputationalEvidence,
        variant_type: str = "missense",
        is_rare_cancer: bool = True,
        cancer_type: str = "",
    ) -> VUSClassificationResult:
        """Reclassify a VUS using Bayesian integration of evidence.

        Parameters
        ----------
        gene : str
            Gene symbol.
        variant : str
            Mutation string, e.g. 'V600E'.
        evidence : ComputationalEvidence
            Pre-aggregated computational scores.
        variant_type : str
            Variant consequence type (missense, nonsense, etc.).
        is_rare_cancer : bool
            Whether the patient has a rare cancer (applies prior boost).
        """
        posterior = self.bayesian_posterior(gene, variant_type, evidence, is_rare_cancer)
        reclassified = self._posterior_to_class(posterior.posterior_probability)

        acmg_codes = self._evidence_to_acmg(evidence, posterior)
        studies = self.suggest_functional_studies(gene, variant, evidence, posterior)

        rare_adj = self._rare_cancer_boost if is_rare_cancer else 0.0
        confidence = self._compute_confidence(evidence, posterior)

        reasoning = self._build_reasoning(
            gene, variant, evidence, posterior, reclassified, is_rare_cancer
        )

        return VUSClassificationResult(
            gene=gene,
            variant=variant,
            original_class="VUS",
            reclassified_class=reclassified,
            posterior=posterior,
            computational_evidence=evidence,
            acmg_evidence_codes=acmg_codes,
            suggested_studies=studies,
            confidence=confidence,
            rare_cancer_adjustment=rare_adj,
            reasoning=reasoning,
        )

    def bayesian_posterior(
        self,
        gene: str,
        variant_type: str,
        evidence: ComputationalEvidence,
        is_rare_cancer: bool = True,
    ) -> BayesianPosterior:
        """Compute Bayesian posterior probability of pathogenicity.

        Prior = gene prior × variant-type adjustment × rare-cancer boost.
        Likelihood ratio = product of evidence-category LRs.
        Posterior = prior_odds × LR / (1 + prior_odds × LR).
        """
        # Compute prior
        gene_prior = self._gene_priors.get(gene, 0.10)
        prior_log_odds = math.log(gene_prior / max(1.0 - gene_prior, 1e-6))

        # Variant type adjustment
        type_lor = VARIANT_TYPE_LOR.get(variant_type, 0.0)
        prior_log_odds += type_lor

        # Rare cancer boost
        if is_rare_cancer:
            prior_log_odds += math.log(1.0 + self._rare_cancer_boost)

        prior_prob = expit(prior_log_odds)

        # Compute composite likelihood ratio from evidence
        lr, n_lines = self.aggregate_computational_evidence(evidence)

        # Posterior
        prior_odds = prior_prob / max(1.0 - prior_prob, 1e-10)
        posterior_odds = prior_odds * lr
        posterior_prob = float(posterior_odds / (1.0 + posterior_odds))
        posterior_log_odds = math.log(max(posterior_odds, 1e-10))

        # Credible interval via Beta approximation
        alpha = max(posterior_prob * n_lines, 0.5)
        beta_param = max((1.0 - posterior_prob) * n_lines, 0.5)
        ci_low = float(beta_dist.ppf(0.025, alpha, beta_param))
        ci_high = float(beta_dist.ppf(0.975, alpha, beta_param))

        strength = self._evidence_strength(lr)

        return BayesianPosterior(
            prior_probability=float(prior_prob),
            prior_log_odds=float(prior_log_odds),
            likelihood_ratio=lr,
            posterior_probability=float(np.clip(posterior_prob, 0.0, 1.0)),
            posterior_log_odds=float(posterior_log_odds),
            evidence_strength=strength,
            credible_interval=(ci_low, ci_high),
            n_evidence_lines=n_lines,
        )

    def aggregate_computational_evidence(
        self,
        evidence: ComputationalEvidence,
    ) -> tuple[float, int]:
        """Convert component scores into a composite likelihood ratio.

        Maps each evidence stream to an ACMG strength category, then
        multiplies the corresponding likelihood ratios.

        Returns
        -------
        (composite_lr, n_evidence_lines)
        """
        lr = 1.0
        n_lines = 0

        # Structural evidence
        if evidence.structural_score > 0.8:
            lr *= EVIDENCE_LR["strong_pathogenic"]
            n_lines += 1
        elif evidence.structural_score > 0.6:
            lr *= EVIDENCE_LR["moderate_pathogenic"]
            n_lines += 1
        elif evidence.structural_score > 0.4:
            lr *= EVIDENCE_LR["supporting_pathogenic"]
            n_lines += 1
        elif evidence.structural_score < 0.2:
            lr *= EVIDENCE_LR["supporting_benign"]
            n_lines += 1

        # Evolutionary evidence
        if evidence.evolutionary_score > 0.8:
            lr *= EVIDENCE_LR["strong_pathogenic"]
            n_lines += 1
        elif evidence.evolutionary_score > 0.6:
            lr *= EVIDENCE_LR["moderate_pathogenic"]
            n_lines += 1
        elif evidence.evolutionary_score < 0.2:
            lr *= EVIDENCE_LR["supporting_benign"]
            n_lines += 1

        # Domain evidence
        if evidence.domain_score > 0.7:
            lr *= EVIDENCE_LR["moderate_pathogenic"]
            n_lines += 1

        # PTM evidence
        if evidence.ptm_score > 0.7:
            lr *= EVIDENCE_LR["supporting_pathogenic"]
            n_lines += 1

        # Stability
        if evidence.stability_ddg < -3.0:
            lr *= EVIDENCE_LR["strong_pathogenic"]
            n_lines += 1
        elif evidence.stability_ddg < -1.5:
            lr *= EVIDENCE_LR["moderate_pathogenic"]
            n_lines += 1

        # Splice
        if evidence.splice_score > 0.8:
            lr *= EVIDENCE_LR["very_strong_pathogenic"]
            n_lines += 1
        elif evidence.splice_score > 0.5:
            lr *= EVIDENCE_LR["moderate_pathogenic"]
            n_lines += 1

        # Population frequency (strong benign if common)
        if evidence.population_frequency is not None:
            if evidence.population_frequency > 0.01:
                lr *= EVIDENCE_LR["strong_benign"]
                n_lines += 1
            elif evidence.population_frequency > 0.001:
                lr *= EVIDENCE_LR["supporting_benign"]
                n_lines += 1

        # Hotspot
        if evidence.hotspot_score > 0.8:
            lr *= EVIDENCE_LR["moderate_pathogenic"]
            n_lines += 1

        # Functional assay
        if evidence.functional_assay_score is not None:
            if evidence.functional_assay_score > 0.8:
                lr *= EVIDENCE_LR["strong_pathogenic"]
                n_lines += 1
            elif evidence.functional_assay_score < 0.2:
                lr *= EVIDENCE_LR["strong_benign"]
                n_lines += 1

        return lr, max(n_lines, 1)

    def suggest_functional_studies(
        self,
        gene: str,
        variant: str,
        evidence: ComputationalEvidence,
        posterior: BayesianPosterior,
    ) -> list[FunctionalStudySuggestion]:
        """Suggest functional studies that would most resolve the VUS.

        Prioritizes studies that maximize expected information gain
        (reduction in classification entropy).
        """
        suggestions: list[FunctionalStudySuggestion] = []
        p = posterior.posterior_probability
        current_entropy = self._binary_entropy(p)

        # Structural — protein stability assay
        if 0.3 < evidence.structural_score < 0.7:
            ig = self._expected_info_gain(p, evidence.structural_score, "structural")
            suggestions.append(FunctionalStudySuggestion(
                assay_type="thermal_stability_assay",
                rationale=f"Structural score equivocal ({evidence.structural_score:.2f}); "
                          "thermal shift or DSF assay would clarify destabilization",
                expected_information_gain=ig,
                priority=0,
                estimated_complexity="medium",
            ))

        # Functional — cell-based assay
        if 0.3 < p < 0.8:
            ig = current_entropy * 0.6
            suggestions.append(FunctionalStudySuggestion(
                assay_type="cell_viability_assay",
                rationale="Posterior probability in uncertain range; "
                          "overexpression/knockin assay in relevant cell line",
                expected_information_gain=ig,
                priority=0,
                estimated_complexity="high",
            ))

        # Splicing — minigene assay
        if 0.2 < evidence.splice_score < 0.8:
            ig = self._expected_info_gain(p, evidence.splice_score, "splice")
            suggestions.append(FunctionalStudySuggestion(
                assay_type="minigene_splicing_assay",
                rationale=f"Splice score ({evidence.splice_score:.2f}) suggests possible "
                          "effect; minigene assay would confirm",
                expected_information_gain=ig,
                priority=0,
                estimated_complexity="medium",
            ))

        # Evolutionary — saturation mutagenesis
        if 0.3 < evidence.evolutionary_score < 0.7:
            ig = self._expected_info_gain(p, evidence.evolutionary_score, "evolutionary")
            suggestions.append(FunctionalStudySuggestion(
                assay_type="deep_mutational_scanning",
                rationale="Evolutionary evidence equivocal; DMS/MAVE data "
                          "for this gene would be highly informative",
                expected_information_gain=ig,
                priority=0,
                estimated_complexity="high",
            ))

        # Binding — co-IP or pulldown
        if evidence.domain_score > 0.5 and evidence.structural_score > 0.4:
            ig = current_entropy * 0.5
            suggestions.append(FunctionalStudySuggestion(
                assay_type="protein_interaction_assay",
                rationale="Variant in interaction domain; co-IP or y2h "
                          "assay would test binding disruption",
                expected_information_gain=ig,
                priority=0,
                estimated_complexity="medium",
            ))

        # PTM — phosphoproteomics or western
        if 0.3 < evidence.ptm_score < 0.8:
            ig = self._expected_info_gain(p, evidence.ptm_score, "ptm")
            suggestions.append(FunctionalStudySuggestion(
                assay_type="phosphoproteomics_or_western",
                rationale=f"PTM site potentially affected (score={evidence.ptm_score:.2f}); "
                          "verify modification status by western/mass-spec",
                expected_information_gain=ig,
                priority=0,
                estimated_complexity="low",
            ))

        # Sort by information gain and assign priorities
        suggestions.sort(key=lambda s: -s.expected_information_gain)
        for i, sug in enumerate(suggestions):
            sug.priority = i + 1

        return suggestions

    def batch_classify(
        self,
        variants: Sequence[tuple[str, str, ComputationalEvidence]],
        variant_type: str = "missense",
        is_rare_cancer: bool = True,
    ) -> list[VUSClassificationResult]:
        """Batch-classify multiple VUS."""
        return [
            self.classify_vus(gene, var, ev, variant_type, is_rare_cancer)
            for gene, var, ev in variants
        ]

    # ---- private helpers --------------------------------------------------

    def _posterior_to_class(self, p: float) -> str:
        if p >= PATHOGENIC_POSTERIOR_THRESHOLD:
            return "pathogenic"
        if p >= LIKELY_PATHOGENIC_THRESHOLD:
            return "likely_pathogenic"
        if p <= BENIGN_THRESHOLD:
            return "benign"
        if p <= LIKELY_BENIGN_THRESHOLD:
            return "likely_benign"
        return "VUS"

    def _evidence_strength(self, lr: float) -> str:
        if lr >= 350:
            return "very_strong"
        if lr >= 18:
            return "strong"
        if lr >= 4:
            return "moderate"
        if lr >= 2:
            return "supporting"
        if lr <= 1.0 / 18:
            return "strong_benign"
        if lr <= 1.0 / 2:
            return "supporting_benign"
        return "indeterminate"

    def _evidence_to_acmg(
        self,
        evidence: ComputationalEvidence,
        posterior: BayesianPosterior,
    ) -> list[str]:
        codes: list[str] = []
        if posterior.posterior_probability > 0.6 and (
            evidence.structural_score > 0.5 or evidence.evolutionary_score > 0.5
        ):
            codes.append("PP3")
        if evidence.domain_score > 0.7:
            codes.append("PM1")
        if evidence.stability_ddg < -3.0:
            codes.append("PS3_moderate")
        if evidence.splice_score > 0.8:
            codes.append("PVS1")
        if evidence.hotspot_score > 0.8:
            codes.append("PM5")
        if evidence.population_frequency is not None and evidence.population_frequency > 0.01:
            codes.append("BA1")
        if posterior.posterior_probability < 0.3:
            codes.append("BP4")
        return codes

    def _binary_entropy(self, p: float) -> float:
        p = float(np.clip(p, 1e-10, 1.0 - 1e-10))
        return -(p * math.log2(p) + (1 - p) * math.log2(1 - p))

    def _expected_info_gain(self, posterior_p: float, score: float, evidence_type: str) -> float:
        current_ent = self._binary_entropy(posterior_p)
        # Simulate what happens if this evidence resolves to high or low
        p_high = min(posterior_p + 0.2, 0.99) if score > 0.5 else min(posterior_p + 0.3, 0.99)
        p_low = max(posterior_p - 0.2, 0.01) if score < 0.5 else max(posterior_p - 0.3, 0.01)
        expected_ent = 0.5 * self._binary_entropy(p_high) + 0.5 * self._binary_entropy(p_low)
        return max(current_ent - expected_ent, 0.0)

    def _compute_confidence(self, evidence: ComputationalEvidence, posterior: BayesianPosterior) -> float:
        ci_width = posterior.credible_interval[1] - posterior.credible_interval[0]
        narrowness = 1.0 - min(ci_width, 1.0)
        n_evidence_factor = min(posterior.n_evidence_lines / 6.0, 1.0)
        return float(np.clip(0.5 * narrowness + 0.5 * n_evidence_factor, 0.0, 1.0))

    def _build_reasoning(
        self,
        gene: str,
        variant: str,
        evidence: ComputationalEvidence,
        posterior: BayesianPosterior,
        classification: str,
        is_rare_cancer: bool,
    ) -> list[str]:
        reasons: list[str] = []
        reasons.append(
            f"Prior P(pathogenic|{gene})={posterior.prior_probability:.3f}"
        )
        reasons.append(f"Composite LR={posterior.likelihood_ratio:.1f} ({posterior.evidence_strength})")
        reasons.append(
            f"Posterior P(pathogenic)={posterior.posterior_probability:.3f} "
            f"[{posterior.credible_interval[0]:.3f}–{posterior.credible_interval[1]:.3f}]"
        )
        if is_rare_cancer:
            reasons.append(f"Rare cancer prior boost applied (+{self._rare_cancer_boost})")
        if evidence.structural_score > 0.7:
            reasons.append("Strong structural evidence for damaging effect")
        if evidence.evolutionary_score > 0.7:
            reasons.append("Strongly conserved position")
        if evidence.population_frequency is not None and evidence.population_frequency > 0.001:
            reasons.append(f"Population frequency {evidence.population_frequency:.4f} argues against pathogenicity")
        reasons.append(f"Reclassification: VUS → {classification}")
        return reasons
