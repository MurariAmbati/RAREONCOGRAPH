"""
Mediation analysis for cancer biology.

Decompose total causal effects into direct and indirect (mediated) effects.
Identify mediating pathways between mutations and clinical outcomes,
estimate natural direct/indirect effects, and compute pathway-specific
effect decompositions (e.g., what fraction of BRAF→outcome goes through MAPK?).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import networkx as nx
import numpy as np
from scipy import stats

from rareoncograph.causal.structural_model import (
    CausalEffect,
    CausalModelError,
    StructuralCausalModel,
)
from rareoncograph.exceptions import RareOncoGraphError

logger = logging.getLogger(__name__)


@dataclass
class MediationEffect:
    """Decomposed causal effect through a mediator."""
    treatment: str
    outcome: str
    mediator: str
    total_effect: float
    natural_direct_effect: float
    natural_indirect_effect: float
    proportion_mediated: float
    nde_ci: tuple[float, float]
    nie_ci: tuple[float, float]
    p_value_nde: float
    p_value_nie: float


@dataclass
class PathwayEffect:
    """Effect decomposition along a biological pathway."""
    treatment: str
    outcome: str
    pathway_nodes: list[str]
    pathway_specific_effect: float
    fraction_of_total: float
    confidence_interval: tuple[float, float]
    edge_contributions: dict[tuple[str, str], float]


@dataclass
class MediationSummary:
    """Summary of a full mediation analysis."""
    treatment: str
    outcome: str
    total_effect: float
    direct_effect: float
    total_indirect: float
    mediator_effects: list[MediationEffect]
    pathway_effects: list[PathwayEffect]
    top_mediators: list[str]


class MediationAnalyzer:
    """Decompose causal effects into direct and mediated pathways."""

    def __init__(
        self,
        n_bootstrap: int = 500,
        n_monte_carlo: int = 2000,
        seed: int = 42,
    ) -> None:
        self.n_bootstrap = n_bootstrap
        self.n_monte_carlo = n_monte_carlo
        self.rng = np.random.RandomState(seed)

    # -- Regression-based mediation (Baron-Kenny + product method) ----------

    def _fit_regression(
        self, y: np.ndarray, X: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """OLS fit returning coefficients and standard errors."""
        n, p = X.shape
        XtX = X.T @ X
        try:
            XtX_inv = np.linalg.inv(XtX)
        except np.linalg.LinAlgError:
            XtX_inv = np.linalg.pinv(XtX)
        beta = XtX_inv @ X.T @ y
        residuals = y - X @ beta
        sigma2 = np.sum(residuals ** 2) / max(n - p, 1)
        se = np.sqrt(np.diag(sigma2 * XtX_inv).clip(min=1e-15))
        return beta, se

    def _regression_mediation(
        self,
        outcome: np.ndarray,
        treatment: np.ndarray,
        mediator: np.ndarray,
        confounders: Optional[np.ndarray] = None,
    ) -> tuple[float, float, float, float, float, float]:
        """Product-of-coefficients mediation with delta-method SE."""
        n = len(outcome)

        if confounders is not None:
            X_m = np.column_stack([np.ones(n), treatment, confounders])
            X_y = np.column_stack([np.ones(n), treatment, mediator, confounders])
        else:
            X_m = np.column_stack([np.ones(n), treatment])
            X_y = np.column_stack([np.ones(n), treatment, mediator])

        # Mediator model: M = alpha0 + alpha1*T + alpha_c*C + eps_m
        alpha, alpha_se = self._fit_regression(mediator, X_m)
        a = alpha[1]  # effect of T on M
        sa = alpha_se[1]

        # Outcome model: Y = beta0 + beta1*T + beta2*M + beta_c*C + eps_y
        beta, beta_se = self._fit_regression(outcome, X_y)
        c_prime = beta[1]  # direct effect (NDE)
        b = beta[2]  # effect of M on Y controlling for T
        sb = beta_se[2]
        sc = beta_se[1]

        # Indirect (NIE) = a * b
        nie = a * b
        # Sobel SE
        nie_se = np.sqrt(a ** 2 * sb ** 2 + b ** 2 * sa ** 2)

        # Total effect = NDE + NIE
        total = c_prime + nie

        return total, c_prime, nie, sc, nie_se, a

    # -- SCM-based natural effects ------------------------------------------

    def _scm_nde(
        self,
        model: StructuralCausalModel,
        treatment: str,
        outcome: str,
        mediator: str,
        t0: float = 0.0,
        t1: float = 1.0,
    ) -> tuple[float, float]:
        """Natural direct effect via structural model simulation."""
        effects: list[float] = []
        order = model.topological_order()

        for _ in range(self.n_monte_carlo):
            # Draw noise
            noise = {}
            for var in order:
                dist = model._noise_dists.get(var, stats.norm(0, 1))
                noise[var] = float(dist.rvs(random_state=self.rng))

            # Y(t1, M(t0)): treat=t1 but mediator as if treat=t0
            # Step 1: compute M under T=t0
            vals_t0: dict[str, float] = {}
            for var in order:
                if var == treatment:
                    vals_t0[var] = t0
                else:
                    parent_sum = sum(
                        vals_t0.get(p, 0.0) * model.edges.get((p, var), type("E", (), {"weight": 1.0})).weight
                        for p in model.parents(var)
                    )
                    vals_t0[var] = parent_sum + noise[var]

            m_under_t0 = vals_t0.get(mediator, 0.0)

            # Step 2: compute Y under T=t1 but fixing M = M(t0)
            vals_nde: dict[str, float] = {}
            for var in order:
                if var == treatment:
                    vals_nde[var] = t1
                elif var == mediator:
                    vals_nde[var] = m_under_t0
                else:
                    parent_sum = sum(
                        vals_nde.get(p, 0.0) * model.edges.get((p, var), type("E", (), {"weight": 1.0})).weight
                        for p in model.parents(var)
                    )
                    vals_nde[var] = parent_sum + noise[var]

            # Step 3: compute Y under T=t0
            y_t0 = vals_t0.get(outcome, 0.0)
            y_nde = vals_nde.get(outcome, 0.0)
            effects.append(y_nde - y_t0)

        return float(np.mean(effects)), float(np.std(effects))

    def _scm_nie(
        self,
        model: StructuralCausalModel,
        treatment: str,
        outcome: str,
        mediator: str,
        t0: float = 0.0,
        t1: float = 1.0,
    ) -> tuple[float, float]:
        """Natural indirect effect via structural model simulation."""
        effects: list[float] = []
        order = model.topological_order()

        for _ in range(self.n_monte_carlo):
            noise = {}
            for var in order:
                dist = model._noise_dists.get(var, stats.norm(0, 1))
                noise[var] = float(dist.rvs(random_state=self.rng))

            # Compute M(t0) and M(t1)
            vals_t0: dict[str, float] = {}
            vals_t1: dict[str, float] = {}
            for var in order:
                if var == treatment:
                    vals_t0[var] = t0
                    vals_t1[var] = t1
                else:
                    ps0 = sum(
                        vals_t0.get(p, 0.0) * model.edges.get((p, var), type("E", (), {"weight": 1.0})).weight
                        for p in model.parents(var)
                    )
                    ps1 = sum(
                        vals_t1.get(p, 0.0) * model.edges.get((p, var), type("E", (), {"weight": 1.0})).weight
                        for p in model.parents(var)
                    )
                    vals_t0[var] = ps0 + noise[var]
                    vals_t1[var] = ps1 + noise[var]

            # Y(t0, M(t1)) - Y(t0, M(t0))
            m_t1 = vals_t1.get(mediator, 0.0)
            vals_nie: dict[str, float] = {}
            for var in order:
                if var == treatment:
                    vals_nie[var] = t0
                elif var == mediator:
                    vals_nie[var] = m_t1
                else:
                    ps = sum(
                        vals_nie.get(p, 0.0) * model.edges.get((p, var), type("E", (), {"weight": 1.0})).weight
                        for p in model.parents(var)
                    )
                    vals_nie[var] = ps + noise[var]

            y_t0_mt0 = vals_t0.get(outcome, 0.0)
            y_t0_mt1 = vals_nie.get(outcome, 0.0)
            effects.append(y_t0_mt1 - y_t0_mt0)

        return float(np.mean(effects)), float(np.std(effects))

    # -- Public API ---------------------------------------------------------

    def estimate_natural_direct(
        self,
        treatment: str,
        outcome: str,
        mediator: str,
        model: Optional[StructuralCausalModel] = None,
        data: Optional[dict[str, np.ndarray]] = None,
    ) -> MediationEffect:
        """Estimate natural direct effect (NDE)."""
        if model is not None:
            nde_mean, nde_std = self._scm_nde(model, treatment, outcome, mediator)
            nie_mean, nie_std = self._scm_nie(model, treatment, outcome, mediator)
            total = nde_mean + nie_mean
            prop_med = abs(nie_mean) / max(abs(total), 1e-15)

            nde_ci = (nde_mean - 1.96 * nde_std, nde_mean + 1.96 * nde_std)
            nie_ci = (nie_mean - 1.96 * nie_std, nie_mean + 1.96 * nie_std)
            p_nde = float(2 * (1 - stats.norm.cdf(abs(nde_mean / max(nde_std, 1e-15)))))
            p_nie = float(2 * (1 - stats.norm.cdf(abs(nie_mean / max(nie_std, 1e-15)))))

        elif data is not None:
            t_arr = data[treatment]
            y_arr = data[outcome]
            m_arr = data[mediator]
            conf_keys = [k for k in data if k not in {treatment, outcome, mediator}]
            conf = np.column_stack([data[k] for k in conf_keys]) if conf_keys else None

            total, nde_mean, nie_mean, se_nde, se_nie, _ = self._regression_mediation(
                y_arr, t_arr, m_arr, conf
            )
            prop_med = abs(nie_mean) / max(abs(total), 1e-15)
            nde_ci = (nde_mean - 1.96 * se_nde, nde_mean + 1.96 * se_nde)
            nie_ci = (nie_mean - 1.96 * se_nie, nie_mean + 1.96 * se_nie)
            p_nde = float(2 * (1 - stats.norm.cdf(abs(nde_mean / max(se_nde, 1e-15)))))
            p_nie = float(2 * (1 - stats.norm.cdf(abs(nie_mean / max(se_nie, 1e-15)))))
        else:
            raise CausalModelError("Either 'model' or 'data' must be provided")

        return MediationEffect(
            treatment=treatment,
            outcome=outcome,
            mediator=mediator,
            total_effect=total,
            natural_direct_effect=nde_mean,
            natural_indirect_effect=nie_mean,
            proportion_mediated=prop_med,
            nde_ci=nde_ci,
            nie_ci=nie_ci,
            p_value_nde=p_nde,
            p_value_nie=p_nie,
        )

    def estimate_natural_indirect(
        self,
        treatment: str,
        outcome: str,
        mediator: str,
        model: Optional[StructuralCausalModel] = None,
        data: Optional[dict[str, np.ndarray]] = None,
    ) -> MediationEffect:
        """Estimate natural indirect effect (NIE). Same computation; convenience wrapper."""
        return self.estimate_natural_direct(treatment, outcome, mediator, model, data)

    def pathway_decomposition(
        self,
        model: StructuralCausalModel,
        treatment: str,
        outcome: str,
        pathway_nodes: list[str],
    ) -> PathwayEffect:
        """Decompose effect along a specific biological pathway."""
        graph = model.graph
        # Verify pathway connectivity
        for i in range(len(pathway_nodes) - 1):
            if not graph.has_edge(pathway_nodes[i], pathway_nodes[i + 1]):
                raise CausalModelError(
                    f"No edge {pathway_nodes[i]} -> {pathway_nodes[i+1]} in model"
                )

        # Total effect via simulation
        order = model.topological_order()
        total_effects: list[float] = []
        pathway_effects: list[float] = []

        for _ in range(self.n_monte_carlo):
            noise = {}
            for var in order:
                dist = model._noise_dists.get(var, stats.norm(0, 1))
                noise[var] = float(dist.rvs(random_state=self.rng))

            # Y under T=1
            vals_1: dict[str, float] = {}
            for var in order:
                if var == treatment:
                    vals_1[var] = 1.0
                else:
                    ps = sum(
                        vals_1.get(p, 0.0) * model.edges.get((p, var), type("E", (), {"weight": 1.0})).weight
                        for p in model.parents(var)
                    )
                    vals_1[var] = ps + noise[var]

            # Y under T=0
            vals_0: dict[str, float] = {}
            for var in order:
                if var == treatment:
                    vals_0[var] = 0.0
                else:
                    ps = sum(
                        vals_0.get(p, 0.0) * model.edges.get((p, var), type("E", (), {"weight": 1.0})).weight
                        for p in model.parents(var)
                    )
                    vals_0[var] = ps + noise[var]

            total_effects.append(vals_1.get(outcome, 0) - vals_0.get(outcome, 0))

            # Pathway-specific: block all mediators NOT on the pathway
            all_mediators = set()
            for path in nx.all_simple_paths(graph, treatment, outcome):
                all_mediators |= set(path[1:-1])
            off_pathway = all_mediators - set(pathway_nodes)

            vals_ps: dict[str, float] = {}
            for var in order:
                if var == treatment:
                    vals_ps[var] = 1.0
                elif var in off_pathway:
                    vals_ps[var] = vals_0.get(var, 0.0)  # Fix at T=0 level
                else:
                    ps = sum(
                        vals_ps.get(p, 0.0) * model.edges.get((p, var), type("E", (), {"weight": 1.0})).weight
                        for p in model.parents(var)
                    )
                    vals_ps[var] = ps + noise[var]

            pathway_effects.append(vals_ps.get(outcome, 0) - vals_0.get(outcome, 0))

        total_arr = np.array(total_effects)
        pw_arr = np.array(pathway_effects)

        total_mean = float(np.mean(total_arr))
        pw_mean = float(np.mean(pw_arr))
        fraction = abs(pw_mean) / max(abs(total_mean), 1e-15)

        pw_ci = (float(np.percentile(pw_arr, 2.5)), float(np.percentile(pw_arr, 97.5)))

        # Edge contributions along the pathway
        edge_contribs: dict[tuple[str, str], float] = {}
        for i in range(len(pathway_nodes) - 1):
            src, tgt = pathway_nodes[i], pathway_nodes[i + 1]
            edge = model.edges.get((src, tgt))
            edge_contribs[(src, tgt)] = edge.weight if edge else 0.0

        return PathwayEffect(
            treatment=treatment,
            outcome=outcome,
            pathway_nodes=pathway_nodes,
            pathway_specific_effect=pw_mean,
            fraction_of_total=fraction,
            confidence_interval=pw_ci,
            edge_contributions=edge_contribs,
        )

    def full_mediation_analysis(
        self,
        model: StructuralCausalModel,
        treatment: str,
        outcome: str,
    ) -> MediationSummary:
        """Run full mediation analysis over all mediators between treatment and outcome."""
        graph = model.graph
        if treatment not in graph or outcome not in graph:
            raise CausalModelError(f"Treatment or outcome not in model graph")

        # Find all mediators (nodes on directed paths T -> Y)
        all_mediators: list[str] = []
        try:
            for path in nx.all_simple_paths(graph, treatment, outcome):
                for node in path[1:-1]:
                    if node not in all_mediators:
                        all_mediators.append(node)
        except nx.NetworkXError:
            pass

        # Estimate NDE/NIE for each mediator
        mediator_effects: list[MediationEffect] = []
        for med in all_mediators:
            try:
                effect = self.estimate_natural_direct(treatment, outcome, med, model=model)
                mediator_effects.append(effect)
            except Exception as exc:
                logger.warning("Mediation analysis failed for mediator %s: %s", med, exc)

        # Total effect
        if mediator_effects:
            total = mediator_effects[0].total_effect
            direct = mediator_effects[0].natural_direct_effect
        else:
            total, direct = 0.0, 0.0

        total_indirect = total - direct

        # Rank mediators by |NIE|
        top_mediators = sorted(
            all_mediators,
            key=lambda m: abs(
                next((e.natural_indirect_effect for e in mediator_effects if e.mediator == m), 0.0)
            ),
            reverse=True,
        )

        # Pathway effects for simple chains
        pathway_effects: list[PathwayEffect] = []
        for path in nx.all_simple_paths(graph, treatment, outcome):
            if len(path) > 2:  # Has at least one mediator
                try:
                    pe = self.pathway_decomposition(model, treatment, outcome, path)
                    pathway_effects.append(pe)
                except CausalModelError:
                    pass

        return MediationSummary(
            treatment=treatment,
            outcome=outcome,
            total_effect=total,
            direct_effect=direct,
            total_indirect=total_indirect,
            mediator_effects=mediator_effects,
            pathway_effects=pathway_effects,
            top_mediators=top_mediators[:5],
        )
