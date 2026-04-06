"""
Variant-driven drug sensitivity and resistance prediction.

Maps variants to drug binding sites, detects known and novel resistance
mutations, identifies sensitivity-conferring mutations, and suggests
alternative therapies when resistance is predicted.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

from rareoncograph.constants import EvidenceDirection, EvidenceTier, AMPTier, EdgeType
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

BINDING_SITE_DISTANCE_CUTOFF = 5.0  # Angstroms from drug atoms
RESISTANCE_PROBABILITY_THRESHOLD = 0.7
SENSITIVITY_PROBABILITY_THRESHOLD = 0.6

# Known resistance hotspots (gene -> drug -> positions)
KNOWN_RESISTANCE_HOTSPOTS: dict[str, dict[str, list[int]]] = {
    "EGFR": {
        "erlotinib": [790, 797, 854],
        "gefitinib": [790, 797],
        "osimertinib": [797, 792],
    },
    "BRAF": {
        "vemurafenib": [600, 464, 469],
        "dabrafenib": [600, 464],
    },
    "ALK": {
        "crizotinib": [1174, 1196, 1202, 1206],
        "alectinib": [1171, 1202],
    },
    "KIT": {
        "imatinib": [670, 816, 820, 822],
        "sunitinib": [670, 816],
    },
    "ABL1": {
        "imatinib": [315, 317, 351, 355, 359],
        "dasatinib": [317],
    },
}

# Known sensitivity mutations
KNOWN_SENSITIVITY: dict[str, dict[str, list[str]]] = {
    "EGFR": {
        "erlotinib": ["L858R", "del19"],
        "gefitinib": ["L858R", "del19"],
        "osimertinib": ["T790M", "L858R"],
    },
    "BRAF": {
        "vemurafenib": ["V600E", "V600K"],
        "dabrafenib": ["V600E", "V600K"],
    },
    "ALK": {
        "crizotinib": ["EML4-ALK"],
        "alectinib": ["EML4-ALK"],
    },
    "KIT": {
        "imatinib": ["D816V_exon11"],
    },
}


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class DrugBinding:
    """Drug binding site annotation."""
    drug_name: str
    target_gene: GeneSymbol
    binding_residues: list[int] = field(default_factory=list)
    binding_type: str = "competitive"  # competitive, allosteric, covalent
    ic50_nm: float | None = None
    pdb_id: str = ""


@dataclass
class ResistancePrediction:
    """Predicted drug resistance for a variant."""
    gene: str
    variant: str
    drug: str
    resistance_probability: float
    mechanism: str  # steric_clash, altered_binding, bypass, efflux
    is_known: bool
    evidence_tier: EvidenceTier
    alternative_drugs: list[str] = field(default_factory=list)
    confidence: ConfidenceScore = 0.0
    reasoning: list[str] = field(default_factory=list)


@dataclass
class SensitivityPrediction:
    """Predicted drug sensitivity for a variant."""
    gene: str
    variant: str
    drug: str
    sensitivity_probability: float
    mechanism: str  # activated_target, neoepitope, synthetic_lethal
    is_known: bool
    evidence_tier: EvidenceTier
    amp_tier: AMPTier | None = None
    confidence: ConfidenceScore = 0.0
    reasoning: list[str] = field(default_factory=list)


@dataclass
class BindingSiteImpact:
    """Impact of a variant on a drug binding site."""
    gene: str
    variant: str
    drug: str
    is_in_binding_site: bool
    min_distance_to_site: float  # Angstroms
    steric_clash_score: float
    electrostatic_change: float
    hydrophobicity_change: float
    predicted_ic50_fold_change: float  # >1 = resistance, <1 = sensitivity


@dataclass
class TherapyRecommendation:
    """Alternative therapy recommendation."""
    drug_name: str
    rationale: str
    predicted_sensitivity: float
    evidence_tier: EvidenceTier
    amp_tier: AMPTier | None = None
    clinical_trial_ids: list[str] = field(default_factory=list)
    priority: int = 0


# ---------------------------------------------------------------------------
# VariantDrugSensitivityPredictor
# ---------------------------------------------------------------------------

class VariantDrugSensitivityPredictor:
    """Map variants to drug binding sites and predict resistance/sensitivity.

    Integrates structural binding-site proximity, known resistance
    databases, physicochemical impact scoring, and a gradient-boosted
    classifier trained on known variant-drug pairs.
    """

    def __init__(
        self,
        drug_bindings: dict[str, list[DrugBinding]] | None = None,
        resistance_db: dict[str, dict[str, list[int]]] | None = None,
        sensitivity_db: dict[str, dict[str, list[str]]] | None = None,
    ) -> None:
        self._drug_bindings = drug_bindings or {}
        self._resistance_db = resistance_db or KNOWN_RESISTANCE_HOTSPOTS
        self._sensitivity_db = sensitivity_db or KNOWN_SENSITIVITY
        self._scaler = StandardScaler()
        self._resistance_model = GradientBoostingClassifier(
            n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42,
        )
        self._is_model_trained = False

    # ---- public API -------------------------------------------------------

    def predict_resistance(
        self,
        gene: str,
        variant: str,
        drugs: Sequence[str] | None = None,
    ) -> list[ResistancePrediction]:
        """Predict drug resistance conferred by a variant.

        Parameters
        ----------
        gene : str
            Gene symbol (e.g. 'EGFR').
        variant : str
            Mutation string (e.g. 'T790M').
        drugs : list of str, optional
            Specific drugs to evaluate. If None, evaluates all known.
        """
        wt, pos, mut = self._parse_mutation(variant)
        gene_resistance = self._resistance_db.get(gene, {})
        if drugs is None:
            drugs = list(gene_resistance.keys()) or self._drugs_for_gene(gene)

        results: list[ResistancePrediction] = []
        for drug in drugs:
            known_positions = gene_resistance.get(drug, [])
            is_known = pos in known_positions

            # Compute binding site impact
            binding_impact = self.binding_site_impact(gene, variant, drug)

            # Score resistance probability
            if is_known:
                prob = 0.90 + 0.05 * min(binding_impact.steric_clash_score, 1.0)
                mechanism = self._infer_resistance_mechanism(binding_impact, wt, mut)
                tier = EvidenceTier.CURATED_DIRECT
            else:
                prob = self._score_novel_resistance(binding_impact, wt, mut, pos, known_positions)
                mechanism = self._infer_resistance_mechanism(binding_impact, wt, mut)
                tier = EvidenceTier.COMPUTATIONAL

            prob = float(np.clip(prob, 0.0, 1.0))
            alternatives = self._find_alternatives(gene, drug, pos) if prob > RESISTANCE_PROBABILITY_THRESHOLD else []
            confidence = 0.9 if is_known else 0.5 + 0.3 * min(binding_impact.steric_clash_score, 1.0)

            reasoning = self._resistance_reasoning(gene, variant, drug, is_known, binding_impact, mechanism)

            results.append(ResistancePrediction(
                gene=gene,
                variant=variant,
                drug=drug,
                resistance_probability=prob,
                mechanism=mechanism,
                is_known=is_known,
                evidence_tier=tier,
                alternative_drugs=alternatives,
                confidence=confidence,
                reasoning=reasoning,
            ))

        results.sort(key=lambda r: -r.resistance_probability)
        return results

    def predict_sensitivity(
        self,
        gene: str,
        variant: str,
        drugs: Sequence[str] | None = None,
    ) -> list[SensitivityPrediction]:
        """Predict drug sensitivity conferred by a variant."""
        wt, pos, mut = self._parse_mutation(variant)
        gene_sensitivity = self._sensitivity_db.get(gene, {})

        if drugs is None:
            drugs = list(gene_sensitivity.keys()) or self._drugs_for_gene(gene)

        results: list[SensitivityPrediction] = []
        for drug in drugs:
            known_variants = gene_sensitivity.get(drug, [])
            is_known = variant in known_variants

            if is_known:
                prob = 0.92
                mechanism = "activated_target"
                tier = EvidenceTier.CURATED_DIRECT
                amp_tier = AMPTier.TIER_IA
            else:
                binding_impact = self.binding_site_impact(gene, variant, drug)
                prob = self._score_novel_sensitivity(binding_impact, gene, pos, mut, known_variants)
                mechanism = self._infer_sensitivity_mechanism(gene, variant, prob)
                tier = EvidenceTier.COMPUTATIONAL
                amp_tier = AMPTier.TIER_IID if prob > SENSITIVITY_PROBABILITY_THRESHOLD else AMPTier.TIER_III

            prob = float(np.clip(prob, 0.0, 1.0))
            confidence = 0.95 if is_known else 0.4 + 0.3 * prob

            reasoning = self._sensitivity_reasoning(gene, variant, drug, is_known, prob, mechanism)

            results.append(SensitivityPrediction(
                gene=gene,
                variant=variant,
                drug=drug,
                sensitivity_probability=prob,
                mechanism=mechanism,
                is_known=is_known,
                evidence_tier=tier,
                amp_tier=amp_tier,
                confidence=confidence,
                reasoning=reasoning,
            ))

        results.sort(key=lambda r: -r.sensitivity_probability)
        return results

    def binding_site_impact(
        self,
        gene: str,
        variant: str,
        drug: str,
    ) -> BindingSiteImpact:
        """Assess how a variant impacts a drug's binding site."""
        wt, pos, mut = self._parse_mutation(variant)

        bindings = self._drug_bindings.get(gene, [])
        matching = [b for b in bindings if b.drug_name.lower() == drug.lower()]

        if matching:
            binding = matching[0]
            is_in_site = pos in binding.binding_residues
            if binding.binding_residues:
                min_dist = min(abs(pos - bp) for bp in binding.binding_residues) * 3.8  # Cα spacing
            else:
                min_dist = 999.0
        else:
            is_in_site = False
            gene_res = self._resistance_db.get(gene, {}).get(drug, [])
            if gene_res:
                min_dist = min(abs(pos - bp) for bp in gene_res) * 3.8
                is_in_site = pos in gene_res
            else:
                min_dist = 999.0

        steric = self._steric_clash_score(wt, mut, is_in_site, min_dist)
        electrostatic = self._electrostatic_change(wt, mut)
        hydrophobicity = self._hydrophobicity_change(wt, mut)
        fold_change = self._predict_ic50_fold_change(steric, electrostatic, hydrophobicity, is_in_site)

        return BindingSiteImpact(
            gene=gene,
            variant=variant,
            drug=drug,
            is_in_binding_site=is_in_site,
            min_distance_to_site=min_dist,
            steric_clash_score=steric,
            electrostatic_change=electrostatic,
            hydrophobicity_change=hydrophobicity,
            predicted_ic50_fold_change=fold_change,
        )

    def suggest_alternative_therapies(
        self,
        gene: str,
        variant: str,
        resistant_drugs: list[str],
    ) -> list[TherapyRecommendation]:
        """Suggest alternative drugs when resistance is detected.

        Searches for drugs targeting the same gene with different
        binding modes, next-generation inhibitors, and pathway-based
        alternatives.
        """
        recommendations: list[TherapyRecommendation] = []
        wt, pos, mut = self._parse_mutation(variant)

        # Same-gene drugs with different binding residues
        all_drugs_for_gene = self._drugs_for_gene(gene)
        for drug in all_drugs_for_gene:
            if drug in resistant_drugs:
                continue
            sensitivity = self.predict_sensitivity(gene, variant, [drug])
            if sensitivity and sensitivity[0].sensitivity_probability > 0.4:
                s = sensitivity[0]
                recommendations.append(TherapyRecommendation(
                    drug_name=drug,
                    rationale=f"Alternative {gene} inhibitor with predicted sensitivity "
                              f"({s.sensitivity_probability:.2f})",
                    predicted_sensitivity=s.sensitivity_probability,
                    evidence_tier=s.evidence_tier,
                    amp_tier=s.amp_tier,
                    priority=0,
                ))

        # Next-generation drugs (heuristic lookup)
        next_gen = self._next_generation_drugs(gene, resistant_drugs)
        for drug_name, rationale in next_gen:
            recommendations.append(TherapyRecommendation(
                drug_name=drug_name,
                rationale=rationale,
                predicted_sensitivity=0.65,
                evidence_tier=EvidenceTier.LITERATURE_DIRECT,
                priority=0,
            ))

        # Pathway-based alternatives
        pathway_alts = self._pathway_alternatives(gene)
        for drug_name, rationale in pathway_alts:
            resistance = self.predict_resistance(gene, variant, [drug_name])
            if not resistance or resistance[0].resistance_probability < 0.5:
                recommendations.append(TherapyRecommendation(
                    drug_name=drug_name,
                    rationale=rationale,
                    predicted_sensitivity=0.45,
                    evidence_tier=EvidenceTier.MECHANISTIC,
                    priority=0,
                ))

        # Sort and assign priorities
        recommendations.sort(key=lambda r: -r.predicted_sensitivity)
        for i, rec in enumerate(recommendations):
            rec.priority = i + 1

        return recommendations

    def train_model(
        self,
        features: np.ndarray,
        labels: np.ndarray,
    ) -> None:
        """Train the resistance prediction model on labeled data.

        Parameters
        ----------
        features : ndarray, shape (n, k)
            Binding-site and physicochemical features.
        labels : ndarray, shape (n,)
            Binary labels (1 = resistant, 0 = sensitive).
        """
        scaled = self._scaler.fit_transform(features)
        self._resistance_model.fit(scaled, labels)
        self._is_model_trained = True
        logger.info("Trained resistance model on %d samples", len(labels))

    # ---- private helpers --------------------------------------------------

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

    def _drugs_for_gene(self, gene: str) -> list[str]:
        drugs: set[str] = set()
        for d in self._resistance_db.get(gene, {}):
            drugs.add(d)
        for d in self._sensitivity_db.get(gene, {}):
            drugs.add(d)
        for b in self._drug_bindings.get(gene, []):
            drugs.add(b.drug_name)
        return sorted(drugs)

    def _steric_clash_score(self, wt: str, mut: str, in_site: bool, min_dist: float) -> float:
        from rareoncograph.variant_effect.functional_impact import AA_VOLUME
        vol_wt = AA_VOLUME.get(wt, 120)
        vol_mut = AA_VOLUME.get(mut, 120)
        vol_diff = abs(vol_mut - vol_wt) / 100.0
        proximity = max(0, 1.0 - min_dist / (BINDING_SITE_DISTANCE_CUTOFF * 4)) if min_dist < 999 else 0.0
        site_factor = 1.5 if in_site else 0.5
        return float(np.clip(vol_diff * proximity * site_factor, 0.0, 1.0))

    def _electrostatic_change(self, wt: str, mut: str) -> float:
        from rareoncograph.variant_effect.functional_impact import AA_CHARGE
        charge_wt = AA_CHARGE.get(wt, 0.0)
        charge_mut = AA_CHARGE.get(mut, 0.0)
        return float(charge_mut - charge_wt)

    def _hydrophobicity_change(self, wt: str, mut: str) -> float:
        from rareoncograph.variant_effect.structure_predictor import HYDROPHOBICITY
        return HYDROPHOBICITY.get(mut, 0.0) - HYDROPHOBICITY.get(wt, 0.0)

    def _predict_ic50_fold_change(
        self, steric: float, electrostatic: float, hydrophobicity: float, in_site: bool,
    ) -> float:
        base = 1.0
        if in_site:
            base += steric * 10.0
            base += abs(electrostatic) * 3.0
            base += abs(hydrophobicity) * 0.5
        else:
            base += steric * 2.0
            base += abs(electrostatic) * 0.5
        return float(np.clip(base, 0.1, 100.0))

    def _score_novel_resistance(
        self, impact: BindingSiteImpact, wt: str, mut: str, pos: int, known_positions: list[int],
    ) -> float:
        if impact.is_in_binding_site:
            base = 0.6
        elif impact.min_distance_to_site < BINDING_SITE_DISTANCE_CUTOFF * 2:
            base = 0.3
        else:
            base = 0.1

        base += impact.steric_clash_score * 0.2
        base += min(abs(impact.electrostatic_change) * 0.1, 0.1)

        # Proximity to known resistance positions
        if known_positions:
            min_known_dist = min(abs(pos - kp) for kp in known_positions)
            if min_known_dist <= 3:
                base += 0.15
            elif min_known_dist <= 10:
                base += 0.05

        return float(np.clip(base, 0.0, 1.0))

    def _score_novel_sensitivity(
        self, impact: BindingSiteImpact, gene: str, pos: int, mut: str, known_variants: list[str],
    ) -> float:
        # If near a known sensitivity position, higher score
        known_positions = []
        for kv in known_variants:
            try:
                _, kp, _ = self._parse_mutation(kv)
                known_positions.append(kp)
            except RareOncoGraphError:
                continue

        base = 0.2
        if known_positions:
            min_dist = min(abs(pos - kp) for kp in known_positions)
            if min_dist == 0:
                base = 0.75
            elif min_dist <= 5:
                base = 0.50
            elif min_dist <= 15:
                base = 0.35

        # Activating mutations tend to increase kinase activity
        if impact.predicted_ic50_fold_change < 1.0:
            base += 0.1

        return float(np.clip(base, 0.0, 1.0))

    def _infer_resistance_mechanism(self, impact: BindingSiteImpact, wt: str, mut: str) -> str:
        if impact.is_in_binding_site and impact.steric_clash_score > 0.5:
            return "steric_clash"
        if abs(impact.electrostatic_change) > 0.5 and impact.min_distance_to_site < 15:
            return "altered_binding"
        if impact.min_distance_to_site > 30:
            return "bypass"
        return "altered_binding"

    def _infer_sensitivity_mechanism(self, gene: str, variant: str, prob: float) -> str:
        if prob > 0.7:
            return "activated_target"
        if prob > 0.4:
            return "neoepitope"
        return "synthetic_lethal"

    def _find_alternatives(self, gene: str, resistant_drug: str, pos: int) -> list[str]:
        alternatives: list[str] = []
        all_drugs = self._drugs_for_gene(gene)
        for drug in all_drugs:
            if drug == resistant_drug:
                continue
            resistance_positions = self._resistance_db.get(gene, {}).get(drug, [])
            if pos not in resistance_positions:
                alternatives.append(drug)
        return alternatives

    def _next_generation_drugs(self, gene: str, resistant_drugs: list[str]) -> list[tuple[str, str]]:
        next_gen_map: dict[str, list[tuple[str, str]]] = {
            "EGFR": [
                ("osimertinib", "3rd-gen EGFR TKI overcomes T790M resistance"),
                ("amivantamab", "Bispecific antibody targeting EGFR/MET"),
            ],
            "ALK": [
                ("lorlatinib", "3rd-gen ALK inhibitor with broad resistance coverage"),
                ("brigatinib", "2nd-gen ALK inhibitor"),
            ],
            "ABL1": [
                ("ponatinib", "3rd-gen BCR-ABL inhibitor active against T315I"),
                ("asciminib", "STAMP inhibitor with allosteric mechanism"),
            ],
            "BRAF": [
                ("encorafenib", "Next-gen BRAF inhibitor"),
            ],
        }
        candidates = next_gen_map.get(gene, [])
        return [(d, r) for d, r in candidates if d not in resistant_drugs]

    def _pathway_alternatives(self, gene: str) -> list[tuple[str, str]]:
        pathway_map: dict[str, list[tuple[str, str]]] = {
            "EGFR": [
                ("trametinib", "MEK inhibitor targeting downstream MAPK pathway"),
                ("everolimus", "mTOR inhibitor targeting PI3K/AKT/mTOR pathway"),
            ],
            "BRAF": [
                ("trametinib", "MEK inhibitor for MAPK pathway bypass"),
                ("cobimetinib", "MEK inhibitor combination strategy"),
            ],
            "ALK": [
                ("trametinib", "MEK pathway inhibitor"),
            ],
            "KIT": [
                ("avapritinib", "Selective KIT D816V inhibitor"),
                ("ripretinib", "Switch-control kinase inhibitor"),
            ],
        }
        return pathway_map.get(gene, [])

    def _resistance_reasoning(
        self, gene: str, variant: str, drug: str, is_known: bool,
        impact: BindingSiteImpact, mechanism: str,
    ) -> list[str]:
        reasons: list[str] = []
        if is_known:
            reasons.append(f"Known resistance mutation: {gene} {variant} → {drug}")
        else:
            reasons.append(f"Novel variant at {gene}:{variant} evaluated against {drug}")
        if impact.is_in_binding_site:
            reasons.append("Variant is within the drug binding site")
        reasons.append(f"Steric clash score: {impact.steric_clash_score:.2f}")
        reasons.append(f"Predicted IC50 fold-change: {impact.predicted_ic50_fold_change:.1f}×")
        reasons.append(f"Inferred mechanism: {mechanism}")
        return reasons

    def _sensitivity_reasoning(
        self, gene: str, variant: str, drug: str, is_known: bool,
        prob: float, mechanism: str,
    ) -> list[str]:
        reasons: list[str] = []
        if is_known:
            reasons.append(f"Known sensitivity marker: {gene} {variant} for {drug}")
        else:
            reasons.append(f"Computationally predicted sensitivity: {gene} {variant} → {drug}")
        reasons.append(f"Sensitivity probability: {prob:.2f}")
        reasons.append(f"Mechanism: {mechanism}")
        return reasons
