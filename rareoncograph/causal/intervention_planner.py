"""
Intervention planning using causal models.

Given a causal model of a rare cancer, plan optimal interventions (drugs,
combinations) that maximize expected causal effect on a target outcome.
Handles uncertainty in causal estimates and supports multi-objective
optimization (efficacy vs toxicity).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Optional

import networkx as nx
import numpy as np
from scipy import optimize, stats

from rareoncograph.causal.structural_model import (
    CausalEffect,
    CausalModelError,
    StructuralCausalModel,
    VariableKind,
)
from rareoncograph.exceptions import RareOncoGraphError

logger = logging.getLogger(__name__)


@dataclass
class InterventionCandidate:
    """A candidate intervention and its estimated effects."""
    name: str
    variable: str
    dose: float
    expected_benefit: float
    confidence_interval: tuple[float, float]
    probability_benefit: float
    toxicity_score: float
    net_benefit: float  # benefit - toxicity penalty
    rank: int = 0


@dataclass
class CombinationPlan:
    """An optimal drug combination plan."""
    drugs: list[str]
    doses: list[float]
    expected_joint_effect: float
    synergy_score: float
    confidence_interval: tuple[float, float]
    individual_contributions: dict[str, float]
    interaction_effects: dict[tuple[str, str], float]
    toxicity_score: float
    net_benefit: float


@dataclass
class RobustRecommendation:
    """A recommendation robust to model uncertainty."""
    recommended_intervention: str
    expected_benefit_range: tuple[float, float]
    worst_case_benefit: float
    best_case_benefit: float
    regret_bound: float
    confidence_level: float
    alternative_interventions: list[InterventionCandidate]
    rationale: str


class InterventionPlanner:
    """Plan optimal interventions using causal reasoning."""

    def __init__(
        self,
        n_monte_carlo: int = 3000,
        toxicity_weight: float = 0.3,
        efficacy_weight: float = 0.7,
        seed: int = 42,
    ) -> None:
        self.n_monte_carlo = n_monte_carlo
        self.toxicity_weight = toxicity_weight
        self.efficacy_weight = efficacy_weight
        self.rng = np.random.RandomState(seed)

    # -- Expected benefit estimation ----------------------------------------

    def expected_benefit(
        self,
        intervention: dict[str, float],
        model: StructuralCausalModel,
        patient: dict[str, float],
        target_outcome: str,
        toxicity_targets: Optional[list[str]] = None,
    ) -> InterventionCandidate:
        """Estimate expected benefit of a single intervention for a patient."""
        # Monte Carlo estimation of counterfactual outcomes
        benefit_samples: list[float] = []
        toxicity_samples: list[float] = []
        order = model.topological_order()

        for _ in range(self.n_monte_carlo):
            # Abduct noise from patient data
            noise = self._sample_noise(model, patient, order)

            # Factual outcome (no intervention)
            factual = self._forward_pass(model, noise, order, {})
            # Counterfactual outcome (with intervention)
            cf = self._forward_pass(model, noise, order, intervention)

            factual_y = factual.get(target_outcome, 0.0)
            cf_y = cf.get(target_outcome, 0.0)
            benefit_samples.append(cf_y - factual_y)

            # Toxicity from off-target effects
            if toxicity_targets:
                tox = sum(
                    abs(cf.get(t, 0.0) - factual.get(t, 0.0))
                    for t in toxicity_targets
                )
                toxicity_samples.append(tox)

        benefits = np.array(benefit_samples)
        mean_benefit = float(np.mean(benefits))
        ci = (float(np.percentile(benefits, 2.5)), float(np.percentile(benefits, 97.5)))
        p_benefit = float(np.mean(benefits > 0))

        toxicity = float(np.mean(toxicity_samples)) if toxicity_samples else 0.0
        net = self.efficacy_weight * mean_benefit - self.toxicity_weight * toxicity

        int_name = ", ".join(f"{k}={v:.2f}" for k, v in intervention.items())

        return InterventionCandidate(
            name=int_name,
            variable=list(intervention.keys())[0],
            dose=list(intervention.values())[0],
            expected_benefit=mean_benefit,
            confidence_interval=ci,
            probability_benefit=p_benefit,
            toxicity_score=toxicity,
            net_benefit=net,
        )

    def _sample_noise(
        self,
        model: StructuralCausalModel,
        patient: dict[str, float],
        order: list[str],
    ) -> dict[str, float]:
        """Sample exogenous noise consistent with patient data."""
        noise: dict[str, float] = {}
        computed: dict[str, float] = {}

        for var in order:
            parents = model.parents(var)
            parent_contribution = sum(
                computed.get(p, patient.get(p, 0.0))
                * model.edges.get((p, var), type("E", (), {"weight": 1.0})).weight
                for p in parents
            )
            if var in patient:
                base_noise = patient[var] - parent_contribution
                noise[var] = base_noise + float(self.rng.normal(0, 0.05))
                computed[var] = patient[var]
            else:
                dist = model._noise_dists.get(var, stats.norm(0, 1))
                n = float(dist.rvs(random_state=self.rng))
                noise[var] = n
                computed[var] = parent_contribution + n

        return noise

    def _forward_pass(
        self,
        model: StructuralCausalModel,
        noise: dict[str, float],
        order: list[str],
        intervention: dict[str, float],
    ) -> dict[str, float]:
        """Forward pass through SCM with given noise and interventions."""
        vals: dict[str, float] = {}
        for var in order:
            if var in intervention:
                vals[var] = intervention[var]
            else:
                parents = model.parents(var)
                ps = sum(
                    vals.get(p, 0.0)
                    * model.edges.get((p, var), type("E", (), {"weight": 1.0})).weight
                    for p in parents
                )
                vals[var] = ps + noise.get(var, 0.0)
        return vals

    # -- Ranking interventions ----------------------------------------------

    def rank_interventions(
        self,
        model: StructuralCausalModel,
        target_outcome: str,
        candidate_drugs: Optional[list[str]] = None,
        patient: Optional[dict[str, float]] = None,
        dose_levels: Optional[list[float]] = None,
        toxicity_targets: Optional[list[str]] = None,
    ) -> list[InterventionCandidate]:
        """Rank interventions by expected causal benefit."""
        if candidate_drugs is None:
            candidate_drugs = [
                name for name, var in model.variables.items()
                if var.kind == VariableKind.DRUG
            ]

        if not candidate_drugs:
            raise CausalModelError("No drug variables found in model")

        patient_data = patient or {v: 0.0 for v in model.variables}
        doses = dose_levels or [0.5, 1.0, 2.0]

        candidates: list[InterventionCandidate] = []
        for drug in candidate_drugs:
            if drug not in model.variables:
                logger.warning("Drug '%s' not in causal model, skipping", drug)
                continue

            best_candidate: Optional[InterventionCandidate] = None
            for dose in doses:
                cand = self.expected_benefit(
                    {drug: dose}, model, patient_data, target_outcome, toxicity_targets
                )
                if best_candidate is None or cand.net_benefit > best_candidate.net_benefit:
                    best_candidate = cand

            if best_candidate is not None:
                candidates.append(best_candidate)

        # Sort by net benefit
        candidates.sort(key=lambda c: c.net_benefit, reverse=True)
        for i, c in enumerate(candidates):
            c.rank = i + 1

        return candidates

    # -- Optimal combination ------------------------------------------------

    def optimal_combination(
        self,
        model: StructuralCausalModel,
        drug_set: list[str],
        target_outcome: str,
        max_drugs: int = 3,
        patient: Optional[dict[str, float]] = None,
        toxicity_targets: Optional[list[str]] = None,
        constraints: Optional[dict[str, Any]] = None,
    ) -> list[CombinationPlan]:
        """Find optimal drug combinations using causal reasoning."""
        patient_data = patient or {v: 0.0 for v in model.variables}
        constraints = constraints or {}
        max_toxicity = constraints.get("max_toxicity", float("inf"))

        plans: list[CombinationPlan] = []

        for size in range(2, min(max_drugs, len(drug_set)) + 1):
            for combo in combinations(drug_set, size):
                combo_list = list(combo)
                # Check all drugs exist
                if not all(d in model.variables for d in combo_list):
                    continue

                # Optimize doses jointly
                plan = self._evaluate_combination(
                    model, combo_list, target_outcome, patient_data,
                    toxicity_targets, max_toxicity,
                )
                if plan is not None:
                    plans.append(plan)

        plans.sort(key=lambda p: p.net_benefit, reverse=True)
        return plans

    def _evaluate_combination(
        self,
        model: StructuralCausalModel,
        drugs: list[str],
        target: str,
        patient: dict[str, float],
        toxicity_targets: Optional[list[str]],
        max_toxicity: float,
    ) -> Optional[CombinationPlan]:
        """Evaluate a specific drug combination."""
        order = model.topological_order()
        n_drugs = len(drugs)

        # Grid search over dose combinations (coarse)
        best_net = -float("inf")
        best_doses = [1.0] * n_drugs
        best_joint_samples: Optional[np.ndarray] = None
        best_tox = 0.0

        dose_grid = [0.5, 1.0, 1.5]
        for dose_combo in np.array(np.meshgrid(*[dose_grid] * n_drugs)).T.reshape(-1, n_drugs):
            intervention = {drugs[i]: dose_combo[i] for i in range(n_drugs)}
            joint_samples, tox_samples = self._mc_combination(
                model, intervention, patient, target, toxicity_targets, order
            )
            mean_benefit = float(np.mean(joint_samples))
            mean_tox = float(np.mean(tox_samples)) if tox_samples.size > 0 else 0.0

            if mean_tox > max_toxicity:
                continue

            net = self.efficacy_weight * mean_benefit - self.toxicity_weight * mean_tox
            if net > best_net:
                best_net = net
                best_doses = list(dose_combo)
                best_joint_samples = joint_samples
                best_tox = mean_tox

        if best_joint_samples is None:
            return None

        # Compute individual contributions and synergy
        individual_contribs: dict[str, float] = {}
        for i, drug in enumerate(drugs):
            single_int = {drug: best_doses[i]}
            single_samples, _ = self._mc_combination(
                model, single_int, patient, target, None, order
            )
            individual_contribs[drug] = float(np.mean(single_samples))

        sum_individual = sum(individual_contribs.values())
        joint_mean = float(np.mean(best_joint_samples))
        synergy = joint_mean - sum_individual  # Positive = synergistic

        # Interaction effects between pairs
        interactions: dict[tuple[str, str], float] = {}
        for i, j in combinations(range(n_drugs), 2):
            pair_int = {drugs[i]: best_doses[i], drugs[j]: best_doses[j]}
            pair_samp, _ = self._mc_combination(
                model, pair_int, patient, target, None, order
            )
            pair_effect = float(np.mean(pair_samp))
            interactions[(drugs[i], drugs[j])] = (
                pair_effect - individual_contribs[drugs[i]] - individual_contribs[drugs[j]]
            )

        ci = (
            float(np.percentile(best_joint_samples, 2.5)),
            float(np.percentile(best_joint_samples, 97.5)),
        )

        return CombinationPlan(
            drugs=drugs,
            doses=best_doses,
            expected_joint_effect=joint_mean,
            synergy_score=synergy,
            confidence_interval=ci,
            individual_contributions=individual_contribs,
            interaction_effects=interactions,
            toxicity_score=best_tox,
            net_benefit=best_net,
        )

    def _mc_combination(
        self,
        model: StructuralCausalModel,
        intervention: dict[str, float],
        patient: dict[str, float],
        target: str,
        toxicity_targets: Optional[list[str]],
        order: list[str],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Monte Carlo estimation of combination effect."""
        benefit_samples: list[float] = []
        tox_samples: list[float] = []

        for _ in range(self.n_monte_carlo // 3):  # Fewer samples for grid search
            noise = self._sample_noise(model, patient, order)
            factual = self._forward_pass(model, noise, order, {})
            cf = self._forward_pass(model, noise, order, intervention)
            benefit_samples.append(cf.get(target, 0) - factual.get(target, 0))

            if toxicity_targets:
                tox = sum(abs(cf.get(t, 0) - factual.get(t, 0)) for t in toxicity_targets)
                tox_samples.append(tox)

        return np.array(benefit_samples), np.array(tox_samples)

    # -- Robust recommendations under uncertainty ---------------------------

    def robust_recommendation(
        self,
        model: StructuralCausalModel,
        target_outcome: str,
        uncertainty_set: Optional[dict[str, tuple[float, float]]] = None,
        candidate_drugs: Optional[list[str]] = None,
        patient: Optional[dict[str, float]] = None,
        toxicity_targets: Optional[list[str]] = None,
        confidence_level: float = 0.9,
    ) -> RobustRecommendation:
        """Recommend intervention robust to uncertainty in causal model parameters."""
        if candidate_drugs is None:
            candidate_drugs = [
                name for name, var in model.variables.items()
                if var.kind == VariableKind.DRUG
            ]

        patient_data = patient or {v: 0.0 for v in model.variables}
        uncertainty = uncertainty_set or {}

        # For each candidate, evaluate under perturbed models
        results: dict[str, list[float]] = {d: [] for d in candidate_drugs}

        n_perturbations = 50
        for _ in range(n_perturbations):
            perturbed = self._perturb_model(model, uncertainty)
            for drug in candidate_drugs:
                if drug not in perturbed.variables:
                    continue
                cand = self.expected_benefit(
                    {drug: 1.0}, perturbed, patient_data,
                    target_outcome, toxicity_targets,
                )
                results[drug].append(cand.net_benefit)

        # Minimax regret analysis
        best_drug = None
        best_worst = -float("inf")
        alternatives: list[InterventionCandidate] = []

        for drug, benefits in results.items():
            if not benefits:
                continue
            arr = np.array(benefits)
            worst = float(np.percentile(arr, (1 - confidence_level) * 100))
            best = float(np.percentile(arr, confidence_level * 100))
            mean = float(np.mean(arr))

            if worst > best_worst:
                best_worst = worst
                best_drug = drug

            alternatives.append(InterventionCandidate(
                name=drug,
                variable=drug,
                dose=1.0,
                expected_benefit=mean,
                confidence_interval=(float(np.percentile(arr, 5)), float(np.percentile(arr, 95))),
                probability_benefit=float(np.mean(arr > 0)),
                toxicity_score=0.0,
                net_benefit=mean,
            ))

        alternatives.sort(key=lambda c: c.net_benefit, reverse=True)
        for i, c in enumerate(alternatives):
            c.rank = i + 1

        if best_drug is None:
            raise CausalModelError("No valid interventions found")

        best_arr = np.array(results[best_drug])
        worst_case = float(np.min(best_arr))
        best_case = float(np.max(best_arr))
        mean_benefit = float(np.mean(best_arr))

        # Regret bound: how much could we lose vs. optimal in any scenario
        max_per_scenario = np.array([
            max(results[d][i] for d in results if len(results[d]) > i)
            for i in range(n_perturbations)
        ])
        regret = float(np.max(max_per_scenario - best_arr))

        rationale = (
            f"Recommended '{best_drug}' based on robust analysis across "
            f"{n_perturbations} model perturbations. "
            f"Expected benefit: {mean_benefit:.3f} "
            f"(worst-case: {worst_case:.3f}, best-case: {best_case:.3f}). "
            f"Maximum regret vs. optimal: {regret:.3f}. "
            f"Probability of positive benefit: {float(np.mean(best_arr > 0)):.1%}."
        )

        return RobustRecommendation(
            recommended_intervention=best_drug,
            expected_benefit_range=(float(np.percentile(best_arr, 5)), float(np.percentile(best_arr, 95))),
            worst_case_benefit=worst_case,
            best_case_benefit=best_case,
            regret_bound=regret,
            confidence_level=confidence_level,
            alternative_interventions=alternatives,
            rationale=rationale,
        )

    def _perturb_model(
        self,
        model: StructuralCausalModel,
        uncertainty: dict[str, tuple[float, float]],
    ) -> StructuralCausalModel:
        """Create a perturbed copy of the model reflecting parameter uncertainty."""
        perturbed = StructuralCausalModel(name=f"{model.name}_perturbed")

        for name, var in model.variables.items():
            perturbed.add_variable(
                name=name,
                kind=var.kind,
                domain=var.domain,
                observed=var.observed,
            )

        for (src, tgt), edge in model.edges.items():
            # Perturb weight within uncertainty bounds
            if f"{src}->{tgt}" in uncertainty:
                lo, hi = uncertainty[f"{src}->{tgt}"]
                new_weight = float(self.rng.uniform(lo, hi))
            else:
                # Default: ±20% perturbation
                new_weight = edge.weight * float(self.rng.uniform(0.8, 1.2))

            try:
                perturbed.add_edge(
                    src, tgt, weight=new_weight, confidence=edge.confidence
                )
            except CausalModelError:
                pass

        return perturbed
