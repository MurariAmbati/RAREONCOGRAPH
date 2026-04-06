"""
Counterfactual reasoning for rare cancers.

Implements the three-step abduction-action-prediction framework for
generating counterfactual outcomes: given a rare cancer patient, what
would happen under alternative molecular profiles or treatment regimens?
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import networkx as nx
import numpy as np
from scipy import stats

from rareoncograph.causal.structural_model import (
    CausalModelError,
    StructuralCausalModel,
    VariableKind,
)
from rareoncograph.exceptions import RareOncoGraphError

logger = logging.getLogger(__name__)


@dataclass
class AbductionResult:
    """Result of noise abduction given observed evidence."""
    inferred_noise: dict[str, float]
    observed_values: dict[str, float]
    imputed_values: dict[str, float]
    log_likelihood: float
    warnings: list[str] = field(default_factory=list)


@dataclass
class CounterfactualOutcome:
    """A single counterfactual prediction."""
    target: str
    factual_value: float
    counterfactual_value: float
    individual_effect: float
    confidence_interval: tuple[float, float]
    probability_benefit: float
    explanation: str


@dataclass
class CounterfactualExplanation:
    """Structured explanation of a counterfactual comparison."""
    factual_world: dict[str, float]
    counterfactual_world: dict[str, float]
    changed_variables: list[str]
    key_mediators: list[str]
    effect_decomposition: dict[str, float]
    natural_language: str


class CounterfactualReasoner:
    """Generate counterfactual outcomes for rare cancer patients."""

    def __init__(
        self,
        n_monte_carlo: int = 2000,
        noise_model: str = "gaussian",
        seed: int = 42,
    ) -> None:
        self.n_monte_carlo = n_monte_carlo
        self.noise_model = noise_model
        self.rng = np.random.RandomState(seed)

    # -- Abduction ----------------------------------------------------------

    def abduct(
        self, model: StructuralCausalModel, evidence: dict[str, float]
    ) -> AbductionResult:
        """Step 1: Infer exogenous noise variables from observed evidence."""
        order = model.topological_order()
        inferred_noise: dict[str, float] = {}
        computed_vals: dict[str, float] = {}
        imputed_vals: dict[str, float] = {}
        warnings: list[str] = []
        log_like = 0.0

        for var in order:
            parents = model.parents(var)
            parent_contribution = 0.0
            for p in parents:
                val = computed_vals.get(p, evidence.get(p, 0.0))
                edge = model.edges.get((p, var))
                weight = edge.weight if edge else 1.0
                parent_contribution += val * weight

            if var in evidence:
                observed = evidence[var]
                computed_vals[var] = observed
                noise = observed - parent_contribution
                inferred_noise[var] = noise
                # Log-likelihood under assumed noise model
                noise_dist = model._noise_dists.get(var, stats.norm(0, 1))
                log_like += float(noise_dist.logpdf(noise))
            else:
                # Variable not observed: sample noise from prior
                noise_dist = model._noise_dists.get(var, stats.norm(0, 1))
                noise = float(noise_dist.rvs(random_state=self.rng))
                inferred_noise[var] = noise
                val = parent_contribution + noise
                computed_vals[var] = val
                imputed_vals[var] = val
                warnings.append(f"Variable '{var}' not observed; imputed = {val:.4f}")

        return AbductionResult(
            inferred_noise=inferred_noise,
            observed_values={k: v for k, v in computed_vals.items() if k in evidence},
            imputed_values=imputed_vals,
            log_likelihood=log_like,
            warnings=warnings,
        )

    # -- Prediction under intervention --------------------------------------

    def predict_counterfactual(
        self,
        model: StructuralCausalModel,
        evidence: dict[str, float],
        intervention: dict[str, float],
        targets: Optional[list[str]] = None,
    ) -> list[CounterfactualOutcome]:
        """Full three-step counterfactual: abduct, act, predict."""
        if targets is None:
            targets = list(model.variables.keys())

        # Collect Monte Carlo samples for uncertainty quantification
        factual_samples: dict[str, list[float]] = {t: [] for t in targets}
        cf_samples: dict[str, list[float]] = {t: [] for t in targets}

        for _ in range(self.n_monte_carlo):
            # Step 1: Abduction with noise
            abduction = self._stochastic_abduct(model, evidence)

            # Step 2 & 3: Factual and counterfactual forward pass
            factual_vals = self._forward_pass(model, abduction, {})
            cf_vals = self._forward_pass(model, abduction, intervention)

            for t in targets:
                factual_samples[t].append(factual_vals.get(t, 0.0))
                cf_samples[t].append(cf_vals.get(t, 0.0))

        results: list[CounterfactualOutcome] = []
        for t in targets:
            f_arr = np.array(factual_samples[t])
            cf_arr = np.array(cf_samples[t])
            effects = cf_arr - f_arr

            factual_mean = float(np.mean(f_arr))
            cf_mean = float(np.mean(cf_arr))
            effect_mean = float(np.mean(effects))
            ci = (float(np.percentile(effects, 2.5)), float(np.percentile(effects, 97.5)))
            prob_benefit = float(np.mean(effects > 0))

            # Generate explanation
            direction = "increase" if effect_mean > 0 else "decrease"
            magnitude = abs(effect_mean)
            explanation = (
                f"Intervention would {direction} {t} by {magnitude:.3f} "
                f"(95% CI: [{ci[0]:.3f}, {ci[1]:.3f}]). "
                f"P(benefit) = {prob_benefit:.2%}."
            )

            results.append(CounterfactualOutcome(
                target=t,
                factual_value=factual_mean,
                counterfactual_value=cf_mean,
                individual_effect=effect_mean,
                confidence_interval=ci,
                probability_benefit=prob_benefit,
                explanation=explanation,
            ))

        return results

    def _stochastic_abduct(
        self, model: StructuralCausalModel, evidence: dict[str, float]
    ) -> dict[str, float]:
        """Abduction with stochastic perturbation for Monte Carlo sampling."""
        order = model.topological_order()
        inferred: dict[str, float] = {}
        computed: dict[str, float] = {}

        for var in order:
            parents = model.parents(var)
            parent_contribution = 0.0
            for p in parents:
                val = computed.get(p, evidence.get(p, 0.0))
                edge = model.edges.get((p, var))
                weight = edge.weight if edge else 1.0
                parent_contribution += val * weight

            if var in evidence:
                noise = evidence[var] - parent_contribution
                # Add small perturbation for MC sampling
                noise += float(self.rng.normal(0, 0.01))
                inferred[var] = noise
                computed[var] = evidence[var]
            else:
                noise_dist = model._noise_dists.get(var, stats.norm(0, 1))
                noise = float(noise_dist.rvs(random_state=self.rng))
                inferred[var] = noise
                computed[var] = parent_contribution + noise

        return inferred

    def _forward_pass(
        self,
        model: StructuralCausalModel,
        noise: dict[str, float],
        intervention: dict[str, float],
    ) -> dict[str, float]:
        """Forward pass through the SCM with given noise and interventions."""
        order = model.topological_order()
        values: dict[str, float] = {}

        for var in order:
            if var in intervention:
                values[var] = intervention[var]
            else:
                parents = model.parents(var)
                parent_contribution = 0.0
                for p in parents:
                    val = values.get(p, 0.0)
                    edge = model.edges.get((p, var))
                    weight = edge.weight if edge else 1.0
                    parent_contribution += val * weight
                values[var] = parent_contribution + noise.get(var, 0.0)

        return values

    # -- Explanation generation ---------------------------------------------

    def generate_explanations(
        self,
        model: StructuralCausalModel,
        evidence: dict[str, float],
        intervention: dict[str, float],
        target: str,
    ) -> CounterfactualExplanation:
        """Generate a structured explanation of a counterfactual comparison."""
        abduction = self.abduct(model, evidence)

        # Factual world
        factual = self._forward_pass(model, abduction.inferred_noise, {})
        # Counterfactual world
        counterfactual = self._forward_pass(model, abduction.inferred_noise, intervention)

        changed = [v for v in model.variables if abs(factual.get(v, 0) - counterfactual.get(v, 0)) > 1e-6]

        # Find key mediators: variables on directed paths from intervention to target
        key_mediators: list[str] = []
        graph = model.graph
        for int_var in intervention:
            if int_var in graph and target in graph:
                try:
                    for path in nx.all_simple_paths(graph, int_var, target):
                        for node in path[1:-1]:
                            if node not in key_mediators:
                                key_mediators.append(node)
                except nx.NetworkXError:
                    pass

        # Effect decomposition: contribution of each mediator
        decomposition: dict[str, float] = {}
        total_effect = counterfactual.get(target, 0) - factual.get(target, 0)

        for mediator in key_mediators:
            # Partial intervention: only fix the mediator to its factual value
            partial_intervention = dict(intervention)
            partial_intervention[mediator] = factual.get(mediator, 0.0)
            partial_cf = self._forward_pass(model, abduction.inferred_noise, partial_intervention)
            mediated_effect = counterfactual.get(target, 0) - partial_cf.get(target, 0)
            decomposition[mediator] = mediated_effect

        # Direct effect = total - sum(mediated)
        indirect_sum = sum(decomposition.values())
        decomposition["direct"] = total_effect - indirect_sum

        # Natural language explanation
        int_desc = ", ".join(f"{k}={v:.2f}" for k, v in intervention.items())
        direction = "increase" if total_effect > 0 else "decrease"
        nl = (
            f"If we intervene to set {int_desc}, the target '{target}' would "
            f"{direction} by {abs(total_effect):.3f} "
            f"(from {factual.get(target, 0):.3f} to {counterfactual.get(target, 0):.3f}). "
        )
        if key_mediators:
            top_mediator = max(decomposition, key=lambda k: abs(decomposition[k]))
            if top_mediator != "direct":
                nl += (
                    f"The largest indirect pathway goes through '{top_mediator}' "
                    f"(contributing {decomposition[top_mediator]:.3f}). "
                )

        return CounterfactualExplanation(
            factual_world=factual,
            counterfactual_world=counterfactual,
            changed_variables=changed,
            key_mediators=key_mediators,
            effect_decomposition=decomposition,
            natural_language=nl,
        )

    # -- Utility methods ----------------------------------------------------

    def what_if_mutation(
        self,
        model: StructuralCausalModel,
        patient_data: dict[str, float],
        gene: str,
        mutation_value: float = 1.0,
        targets: Optional[list[str]] = None,
    ) -> list[CounterfactualOutcome]:
        """Convenience: what if this patient had mutation in the given gene?"""
        if gene not in model.variables:
            raise CausalModelError(f"Gene '{gene}' not in the causal model")
        return self.predict_counterfactual(
            model, patient_data, {gene: mutation_value}, targets
        )

    def what_if_drug(
        self,
        model: StructuralCausalModel,
        patient_data: dict[str, float],
        drug: str,
        dose: float = 1.0,
        targets: Optional[list[str]] = None,
    ) -> list[CounterfactualOutcome]:
        """Convenience: what if this patient received a given drug?"""
        if drug not in model.variables:
            raise CausalModelError(f"Drug '{drug}' not in the causal model")
        return self.predict_counterfactual(
            model, patient_data, {drug: dose}, targets
        )

    def probability_of_necessity(
        self,
        model: StructuralCausalModel,
        evidence: dict[str, float],
        treatment: str,
        outcome: str,
        threshold: float = 0.0,
    ) -> float:
        """P(Y_0 < threshold | T=1, Y=y): would removing treatment reverse outcome?"""
        if treatment not in evidence:
            raise CausalModelError(f"Treatment '{treatment}' not in evidence")
        cf_results = self.predict_counterfactual(
            model, evidence, {treatment: 0.0}, [outcome]
        )
        if not cf_results:
            return 0.0
        return float(1.0 - cf_results[0].probability_benefit)

    def probability_of_sufficiency(
        self,
        model: StructuralCausalModel,
        evidence: dict[str, float],
        treatment: str,
        outcome: str,
        threshold: float = 0.0,
    ) -> float:
        """P(Y_1 > threshold | T=0, Y=y): would adding treatment produce outcome?"""
        if treatment in evidence and evidence[treatment] != 0.0:
            logger.warning("PoS is defined for untreated individuals; evidence has T!=0")
        cf_results = self.predict_counterfactual(
            model, evidence, {treatment: 1.0}, [outcome]
        )
        if not cf_results:
            return 0.0
        return cf_results[0].probability_benefit
