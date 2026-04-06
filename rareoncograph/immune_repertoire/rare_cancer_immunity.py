"""
Specialised immune profiling for rare cancers.

Handles the unique challenges of profiling rare cancers: low TMB, small
cohorts, atypical microenvironments, and limited immunotherapy data.
Transfers immune knowledge from common immunotherapy-responsive tumours
and provides rare-cancer-specific immune signature analysis.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

import numpy as np
from scipy.spatial.distance import cosine as cosine_dist
from scipy.stats import mannwhitneyu, percentileofscore, rankdata
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from rareoncograph.constants import NodeType
from rareoncograph.exceptions import RareOncoGraphError
from rareoncograph.types import ConfidenceScore, GeneSymbol

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Reference immune profiles of common IO-responsive cancers
# ---------------------------------------------------------------------------

_IO_RESPONSIVE_PROFILES: dict[str, dict[str, float]] = {
    "melanoma": {
        "tmb": 15.0, "cd8_infiltrate": 0.25, "pdl1_tps": 40.0,
        "gep_score": 0.65, "ifng_score": 0.7, "treg_fraction": 0.08,
        "cytolytic": 0.6, "tgfb": 0.3,
    },
    "nsclc": {
        "tmb": 10.0, "cd8_infiltrate": 0.18, "pdl1_tps": 30.0,
        "gep_score": 0.55, "ifng_score": 0.5, "treg_fraction": 0.10,
        "cytolytic": 0.45, "tgfb": 0.35,
    },
    "bladder": {
        "tmb": 8.0, "cd8_infiltrate": 0.15, "pdl1_tps": 25.0,
        "gep_score": 0.50, "ifng_score": 0.45, "treg_fraction": 0.09,
        "cytolytic": 0.40, "tgfb": 0.40,
    },
    "renal_cell": {
        "tmb": 4.0, "cd8_infiltrate": 0.20, "pdl1_tps": 20.0,
        "gep_score": 0.48, "ifng_score": 0.42, "treg_fraction": 0.12,
        "cytolytic": 0.38, "tgfb": 0.35,
    },
    "msi_high_crc": {
        "tmb": 40.0, "cd8_infiltrate": 0.30, "pdl1_tps": 35.0,
        "gep_score": 0.70, "ifng_score": 0.75, "treg_fraction": 0.07,
        "cytolytic": 0.65, "tgfb": 0.25,
    },
    "hnsc": {
        "tmb": 6.0, "cd8_infiltrate": 0.12, "pdl1_tps": 18.0,
        "gep_score": 0.42, "ifng_score": 0.40, "treg_fraction": 0.11,
        "cytolytic": 0.35, "tgfb": 0.38,
    },
}

CHECKPOINT_AGENTS: dict[str, dict[str, Any]] = {
    "nivolumab": {"target": "PD-1", "class": "anti-PD-1", "approved_indications": ["melanoma", "nsclc", "rcc", "bladder"]},
    "pembrolizumab": {"target": "PD-1", "class": "anti-PD-1", "approved_indications": ["melanoma", "nsclc", "hnsc", "msi_high"]},
    "atezolizumab": {"target": "PD-L1", "class": "anti-PD-L1", "approved_indications": ["nsclc", "bladder", "tnbc"]},
    "durvalumab": {"target": "PD-L1", "class": "anti-PD-L1", "approved_indications": ["nsclc", "bladder"]},
    "ipilimumab": {"target": "CTLA-4", "class": "anti-CTLA-4", "approved_indications": ["melanoma", "rcc"]},
    "relatlimab": {"target": "LAG-3", "class": "anti-LAG-3", "approved_indications": ["melanoma"]},
    "tiragolumab": {"target": "TIGIT", "class": "anti-TIGIT", "approved_indications": []},
}


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class RareCancerImmuneProfile:
    """Immune profile of a rare cancer case."""
    cancer_type: str
    tmb: float = 0.0
    msi_status: str = ""
    cd8_infiltrate: float = 0.0
    treg_fraction: float = 0.0
    pdl1_tps: float = 0.0
    gep_score: float = 0.0
    ifng_score: float = 0.0
    cytolytic_activity: float = 0.0
    tgfb_score: float = 0.0
    angiogenesis_score: float = 0.0
    neoantigen_burden: int = 0
    escape_events: list[str] = field(default_factory=list)
    hla_alleles: list[str] = field(default_factory=list)
    immune_phenotype: str = ""
    expression_dict: dict[GeneSymbol, float] = field(default_factory=dict)

    def to_vector(self) -> np.ndarray:
        """Convert numeric features to a vector."""
        return np.array([
            self.tmb, self.cd8_infiltrate, self.pdl1_tps,
            self.gep_score, self.ifng_score, self.treg_fraction,
            self.cytolytic_activity, self.tgfb_score,
            self.angiogenesis_score, float(self.neoantigen_burden),
        ], dtype=np.float64)


@dataclass
class IOResponderComparison:
    """Comparison of a rare cancer profile to IO-responsive references."""
    reference_cancer: str
    similarity: float
    matching_features: list[str] = field(default_factory=list)
    divergent_features: list[str] = field(default_factory=list)
    transferability_score: float = 0.0


@dataclass
class UniqueImmuneFeature:
    """A feature that distinguishes rare cancer from common cancers."""
    feature_name: str
    rare_value: float
    common_mean: float
    common_std: float
    direction: str = ""  # "higher" or "lower"
    z_score: float = 0.0
    clinical_implication: str = ""


@dataclass
class ImmunotherapyStrategy:
    """Recommended immunotherapy strategy for a rare cancer."""
    primary_recommendation: str
    agents: list[str] = field(default_factory=list)
    rationale: list[str] = field(default_factory=list)
    combination_suggestions: list[str] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)
    confidence: ConfidenceScore = 0.0
    evidence_level: str = "extrapolated"


@dataclass
class CheckpointCandidate:
    """A candidate checkpoint inhibitor with scoring."""
    agent_name: str
    target: str
    score: float = 0.0
    rationale: str = ""
    rank: int = 0


# ---------------------------------------------------------------------------
# RareCancerImmunityProfiler
# ---------------------------------------------------------------------------

class RareCancerImmunityProfiler:
    """Specialised immune profiling for rare cancers.

    Addresses:
        - Low TMB tumours (many rare cancers have TMB < 5)
        - Unique microenvironments not seen in common cancers
        - Transfer of IO knowledge from responsive common cancers
        - Ranking checkpoint candidates for rare indications
    """

    def __init__(
        self,
        reference_profiles: dict[str, dict[str, float]] | None = None,
        checkpoint_agents: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self._ref_profiles = reference_profiles or _IO_RESPONSIVE_PROFILES
        self._agents = checkpoint_agents or CHECKPOINT_AGENTS
        self._scaler = StandardScaler()

    # ------------------------------------------------------------------
    # Full profiling
    # ------------------------------------------------------------------

    def profile_rare_cancer_immunity(
        self,
        case_model: dict[str, Any],
    ) -> RareCancerImmuneProfile:
        """Build a comprehensive immune profile from a case model dict.

        Expected keys mirror CaseInput / CaseNode fields.
        """
        profile = RareCancerImmuneProfile(
            cancer_type=case_model.get("cancer_type", "unknown"),
            tmb=float(case_model.get("tmb", 0.0)),
            msi_status=case_model.get("msi_status", ""),
            neoantigen_burden=int(case_model.get("neoantigen_burden", 0)),
            hla_alleles=case_model.get("hla_alleles", []),
        )

        # Expression-derived scores
        expr: dict[str, float] = case_model.get("expression", {})
        profile.expression_dict = expr

        if expr:
            effector_genes = ["CD8A", "CD8B", "IFNG", "GZMA", "GZMB", "PRF1"]
            profile.cd8_infiltrate = float(np.mean([expr.get(g, 0.0) for g in ["CD8A", "CD8B"]])) / 10.0
            profile.cytolytic_activity = float(np.mean([expr.get(g, 0.0) for g in ["GZMA", "PRF1"]]))
            profile.ifng_score = expr.get("IFNG", 0.0)
            profile.treg_fraction = float(np.mean([expr.get(g, 0.0) for g in ["FOXP3", "IL2RA"]])) / 10.0
            profile.pdl1_tps = expr.get("CD274", 0.0) * 10
            profile.tgfb_score = float(np.mean([expr.get(g, 0.0) for g in ["TGFB1", "TGFB2"]]))
            profile.angiogenesis_score = float(np.mean([expr.get(g, 0.0) for g in ["VEGFA", "KDR"]]))

            gep_genes = ["CD274", "CXCL9", "CXCL10", "IDO1", "IFNG", "GZMA", "GZMB", "PRF1", "CD8A", "STAT1"]
            profile.gep_score = float(np.mean([expr.get(g, 0.0) for g in gep_genes]))

        # Escape events
        escape_mutations = case_model.get("escape_mutations", [])
        profile.escape_events = escape_mutations

        # Phenotype
        if profile.cd8_infiltrate > 0.15 and profile.gep_score > 0.4:
            profile.immune_phenotype = "inflamed"
        elif profile.tgfb_score > 0.5:
            profile.immune_phenotype = "excluded"
        elif profile.cd8_infiltrate < 0.05:
            profile.immune_phenotype = "desert"
        else:
            profile.immune_phenotype = "mixed"

        logger.info(
            "Profiled %s: TMB=%.1f, phenotype=%s, GEP=%.2f",
            profile.cancer_type, profile.tmb, profile.immune_phenotype, profile.gep_score,
        )
        return profile

    # ------------------------------------------------------------------
    # Compare to IO responders
    # ------------------------------------------------------------------

    def compare_to_immunotherapy_responders(
        self,
        immune_profile: RareCancerImmuneProfile,
    ) -> list[IOResponderComparison]:
        """Compare a rare cancer's immune profile to IO-responsive references."""
        rare_vec = immune_profile.to_vector()
        results: list[IOResponderComparison] = []

        feature_names = [
            "tmb", "cd8_infiltrate", "pdl1_tps", "gep_score",
            "ifng_score", "treg_fraction", "cytolytic_activity", "tgfb_score",
            "angiogenesis_score", "neoantigen_burden",
        ]

        for ref_name, ref_dict in self._ref_profiles.items():
            ref_vec = np.array([
                ref_dict.get("tmb", 0), ref_dict.get("cd8_infiltrate", 0),
                ref_dict.get("pdl1_tps", 0), ref_dict.get("gep_score", 0),
                ref_dict.get("ifng_score", 0), ref_dict.get("treg_fraction", 0),
                ref_dict.get("cytolytic", 0), ref_dict.get("tgfb", 0),
                0.0, 0.0,
            ], dtype=np.float64)

            # Cosine similarity
            norm_r = np.linalg.norm(rare_vec)
            norm_ref = np.linalg.norm(ref_vec)
            if norm_r > 0 and norm_ref > 0:
                sim = float(1.0 - cosine_dist(rare_vec, ref_vec))
            else:
                sim = 0.0

            # Matching / divergent features
            matching: list[str] = []
            divergent: list[str] = []
            for i, fname in enumerate(feature_names):
                if ref_vec[i] > 0:
                    ratio = rare_vec[i] / max(ref_vec[i], 1e-6)
                    if 0.5 <= ratio <= 2.0:
                        matching.append(fname)
                    else:
                        divergent.append(fname)

            transfer_score = sim * len(matching) / max(len(feature_names), 1)

            results.append(IOResponderComparison(
                reference_cancer=ref_name,
                similarity=sim,
                matching_features=matching,
                divergent_features=divergent,
                transferability_score=transfer_score,
            ))

        results.sort(key=lambda c: c.similarity, reverse=True)
        return results

    # ------------------------------------------------------------------
    # Unique immune features
    # ------------------------------------------------------------------

    def identify_unique_immune_features(
        self,
        rare_cohort: Sequence[RareCancerImmuneProfile],
        common_cohort: Sequence[RareCancerImmuneProfile],
    ) -> list[UniqueImmuneFeature]:
        """Identify immune features that distinguish rare from common cancers."""
        feature_names = [
            "tmb", "cd8_infiltrate", "pdl1_tps", "gep_score",
            "ifng_score", "treg_fraction", "cytolytic_activity",
            "tgfb_score", "angiogenesis_score",
        ]

        rare_matrix = np.array([p.to_vector()[:len(feature_names)] for p in rare_cohort])
        common_matrix = np.array([p.to_vector()[:len(feature_names)] for p in common_cohort])

        if rare_matrix.shape[0] < 2 or common_matrix.shape[0] < 2:
            return []

        results: list[UniqueImmuneFeature] = []
        for i, fname in enumerate(feature_names):
            rare_vals = rare_matrix[:, i]
            common_vals = common_matrix[:, i]
            rare_mean = float(np.mean(rare_vals))
            common_mean = float(np.mean(common_vals))
            common_std = float(np.std(common_vals))

            z = (rare_mean - common_mean) / max(common_std, 1e-6)

            # Mann-Whitney test
            try:
                _, pval = mannwhitneyu(rare_vals, common_vals, alternative="two-sided")
            except ValueError:
                pval = 1.0

            if abs(z) > 1.5 or pval < 0.05:
                direction = "higher" if rare_mean > common_mean else "lower"
                implication = self._clinical_implication(fname, direction)
                results.append(UniqueImmuneFeature(
                    feature_name=fname,
                    rare_value=rare_mean,
                    common_mean=common_mean,
                    common_std=common_std,
                    direction=direction,
                    z_score=z,
                    clinical_implication=implication,
                ))

        results.sort(key=lambda f: abs(f.z_score), reverse=True)
        return results

    @staticmethod
    def _clinical_implication(feature: str, direction: str) -> str:
        implications = {
            ("tmb", "lower"): "Low TMB limits neoantigen availability; consider combination IO or vaccines.",
            ("tmb", "higher"): "Higher TMB may predict IO response despite rarity.",
            ("cd8_infiltrate", "lower"): "Immune desert phenotype; consider priming strategies.",
            ("cd8_infiltrate", "higher"): "Inflamed TME may be amenable to checkpoint blockade.",
            ("tgfb_score", "higher"): "TGF-β-driven exclusion; consider anti-TGF-β combination.",
            ("treg_fraction", "higher"): "Treg-enriched TME; consider CTLA-4 or Treg-depleting strategies.",
            ("gep_score", "lower"): "Low GEP suggests limited adaptive immunity; consider oncolytic virus or STING agonists.",
        }
        return implications.get((feature, direction), f"{feature} is {direction} compared to common cancers.")

    # ------------------------------------------------------------------
    # Immunotherapy strategy
    # ------------------------------------------------------------------

    def suggest_immunotherapy_strategy(
        self,
        immune_profile: RareCancerImmuneProfile,
    ) -> ImmunotherapyStrategy:
        """Suggest an immunotherapy strategy tailored to the rare cancer."""
        comparisons = self.compare_to_immunotherapy_responders(immune_profile)
        top_match = comparisons[0] if comparisons else None

        agents: list[str] = []
        rationale: list[str] = []
        combos: list[str] = []
        caveats: list[str] = []
        confidence = 0.3

        # Low TMB handling
        if immune_profile.tmb < 5:
            caveats.append(f"Low TMB ({immune_profile.tmb:.1f}) reduces neoantigen-driven IO efficacy.")
            if immune_profile.msi_status.upper() in ("MSI-H", "MSI_HIGH"):
                agents.append("pembrolizumab")
                rationale.append("MSI-H is an agnostic predictor of IO response, independent of TMB.")
                confidence += 0.15
        else:
            agents.append("pembrolizumab or nivolumab")
            rationale.append(f"TMB={immune_profile.tmb:.1f} supports checkpoint blockade.")
            confidence += 0.10

        # Phenotype-based recommendations
        pheno = immune_profile.immune_phenotype
        if pheno == "inflamed":
            agents.append("anti-PD-1/PD-L1 monotherapy")
            rationale.append("Inflamed phenotype is most responsive to PD-1/PD-L1.")
            confidence += 0.15
        elif pheno == "excluded":
            combos.append("anti-PD-1 + anti-TGF-β (e.g., bintrafusp alfa)")
            rationale.append("Excluded phenotype may need TGF-β blockade for T-cell infiltration.")
            confidence += 0.05
        elif pheno == "desert":
            combos.append("anti-CTLA-4 + anti-PD-1 (priming strategy)")
            combos.append("Oncolytic virus or STING agonist + anti-PD-1")
            rationale.append("Desert phenotype requires immune priming before checkpoint blockade.")
            caveats.append("Immune desert has lowest IO response rates.")
            confidence += 0.02

        # Reference-based transfer
        if top_match and top_match.similarity > 0.6:
            rationale.append(
                f"Immune profile resembles {top_match.reference_cancer} "
                f"(similarity={top_match.similarity:.2f}), which is IO-responsive."
            )
            confidence += 0.10

        primary = "checkpoint blockade" if pheno == "inflamed" else "combination immunotherapy"

        return ImmunotherapyStrategy(
            primary_recommendation=primary,
            agents=agents,
            rationale=rationale,
            combination_suggestions=combos,
            caveats=caveats,
            confidence=min(confidence, 0.90),
            evidence_level="transferred" if top_match and top_match.similarity > 0.5 else "extrapolated",
        )

    # ------------------------------------------------------------------
    # Checkpoint candidate ranking
    # ------------------------------------------------------------------

    def rank_checkpoint_candidates(
        self,
        immune_profile: RareCancerImmuneProfile,
    ) -> list[CheckpointCandidate]:
        """Rank checkpoint inhibitors by predicted suitability."""
        candidates: list[CheckpointCandidate] = []
        expr = immune_profile.expression_dict

        target_gene_map = {
            "PD-1": "PDCD1", "PD-L1": "CD274", "CTLA-4": "CTLA4",
            "LAG-3": "LAG3", "TIM-3": "HAVCR2", "TIGIT": "TIGIT",
        }

        for agent_name, info in self._agents.items():
            target = info["target"]
            gene = target_gene_map.get(target, "")
            target_expr = expr.get(gene, 0.0)

            score = 0.0
            reasons: list[str] = []

            # Target expression
            if target_expr > 0.5:
                score += 0.3
                reasons.append(f"Target {target} expressed ({gene}={target_expr:.2f})")

            # CD8 infiltrate (all agents benefit)
            if immune_profile.cd8_infiltrate > 0.10:
                score += 0.2
                reasons.append("Adequate CD8 infiltrate")

            # IFN-γ activity
            if immune_profile.ifng_score > 0.3:
                score += 0.15
                reasons.append("Active IFN-γ signalling")

            # CTLA-4 special: better for priming (desert/excluded)
            if target == "CTLA-4" and immune_profile.immune_phenotype in ("desert", "excluded"):
                score += 0.15
                reasons.append("CTLA-4 for immune priming in non-inflamed TME")

            # Penalise if escape events would invalidate
            if immune_profile.escape_events:
                for ev in immune_profile.escape_events:
                    if "JAK" in ev or "B2M" in ev:
                        score -= 0.15
                        reasons.append(f"Escape event: {ev}")

            candidates.append(CheckpointCandidate(
                agent_name=agent_name,
                target=target,
                score=max(0.0, score),
                rationale="; ".join(reasons),
            ))

        candidates.sort(key=lambda c: c.score, reverse=True)
        for rank, c in enumerate(candidates, 1):
            c.rank = rank

        logger.info(
            "Ranked %d checkpoint candidates. Top: %s (score=%.2f)",
            len(candidates),
            candidates[0].agent_name if candidates else "none",
            candidates[0].score if candidates else 0.0,
        )
        return candidates
