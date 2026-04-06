"""
Causal structure discovery from genomic data.

Implements constraint-based (PC algorithm), score-based (GES), and hybrid
approaches for learning causal graphs from mixed continuous/categorical
cancer data. Supports domain-constrained structure learning that enforces
known biological relationships.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Optional

import networkx as nx
import numpy as np
from scipy import stats

from rareoncograph.causal.structural_model import (
    CausalEdge,
    CausalModelError,
    CausalVariable,
    StructuralCausalModel,
    VariableKind,
)
from rareoncograph.exceptions import RareOncoGraphError

logger = logging.getLogger(__name__)


@dataclass
class DomainConstraint:
    """A domain knowledge constraint on causal structure."""
    source: str
    target: str
    constraint_type: str  # "required", "forbidden", "tier"
    confidence: float = 1.0
    evidence: str = ""


@dataclass
class DiscoveryResult:
    """Result of a causal discovery run."""
    dag: nx.DiGraph
    skeleton: nx.Graph
    separating_sets: dict[tuple[str, str], set[str]]
    score: float
    method: str
    n_edges: int
    n_oriented: int
    applied_constraints: list[DomainConstraint]
    metadata: dict[str, Any] = field(default_factory=dict)


class CausalDiscovery:
    """Learn causal structure from observational cancer genomics data."""

    def __init__(
        self,
        alpha: float = 0.05,
        max_cond_set_size: int = 4,
        score_function: str = "bic",
        n_bootstrap: int = 100,
        domain_constraints: Optional[list[DomainConstraint]] = None,
    ) -> None:
        self.alpha = alpha
        self.max_cond_set_size = max_cond_set_size
        self.score_function = score_function
        self.n_bootstrap = n_bootstrap
        self.domain_constraints = domain_constraints or []
        self._ci_cache: dict[tuple, float] = {}

    # -- Conditional independence tests -------------------------------------

    def _ci_test_continuous(
        self, data: np.ndarray, x: int, y: int, z: list[int]
    ) -> float:
        """Partial correlation test for continuous data."""
        n = data.shape[0]
        if not z:
            r, _ = stats.pearsonr(data[:, x], data[:, y])
        else:
            # Partial correlation via regression residuals
            cond_data = data[:, z]
            from numpy.linalg import lstsq

            coef_x, _, _, _ = lstsq(cond_data, data[:, x], rcond=None)
            coef_y, _, _, _ = lstsq(cond_data, data[:, y], rcond=None)
            res_x = data[:, x] - cond_data @ coef_x
            res_y = data[:, y] - cond_data @ coef_y
            if np.std(res_x) < 1e-12 or np.std(res_y) < 1e-12:
                return 1.0
            r, _ = stats.pearsonr(res_x, res_y)

        # Fisher's z-transform for p-value
        z_val = 0.5 * np.log((1 + r + 1e-15) / (1 - r + 1e-15))
        se = 1.0 / np.sqrt(max(n - len(z) - 3, 1))
        p_value = 2 * (1 - stats.norm.cdf(abs(z_val) / se))
        return float(p_value)

    def _ci_test_categorical(
        self, data: np.ndarray, x: int, y: int, z: list[int]
    ) -> float:
        """G-test of conditional independence for categorical variables."""
        if not z:
            contingency = self._contingency_table(data[:, x], data[:, y])
            if contingency.size == 0 or contingency.min() < 0:
                return 1.0
            try:
                g, p, _, _ = stats.chi2_contingency(contingency, lambda_="log-likelihood")
                return float(p)
            except ValueError:
                return 1.0
        else:
            # Stratified test
            z_data = data[:, z]
            if z_data.ndim == 1:
                z_data = z_data.reshape(-1, 1)
            # Create strata from conditioning set
            strata_keys = np.unique(z_data, axis=0)
            g_total, df_total = 0.0, 0
            for key in strata_keys[:50]:  # Limit strata for efficiency
                mask = np.all(z_data == key, axis=1)
                if mask.sum() < 5:
                    continue
                ct = self._contingency_table(data[mask, x], data[mask, y])
                if ct.size == 0 or ct.shape[0] < 2 or ct.shape[1] < 2:
                    continue
                try:
                    g, _, dof, _ = stats.chi2_contingency(ct, lambda_="log-likelihood")
                    g_total += g
                    df_total += dof
                except ValueError:
                    continue
            if df_total == 0:
                return 1.0
            return float(1 - stats.chi2.cdf(g_total, df_total))

    @staticmethod
    def _contingency_table(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x_vals = np.unique(x)
        y_vals = np.unique(y)
        table = np.zeros((len(x_vals), len(y_vals)), dtype=int)
        x_map = {v: i for i, v in enumerate(x_vals)}
        y_map = {v: i for i, v in enumerate(y_vals)}
        for xi, yi in zip(x, y):
            table[x_map[xi], y_map[yi]] += 1
        return table

    def _ci_test_mixed(
        self, data: np.ndarray, x: int, y: int, z: list[int],
        var_types: list[str],
    ) -> float:
        """Conditional independence test for mixed continuous/categorical data."""
        x_cat = var_types[x] == "categorical"
        y_cat = var_types[y] == "categorical"

        if x_cat and y_cat:
            return self._ci_test_categorical(data, x, y, z)
        elif not x_cat and not y_cat:
            return self._ci_test_continuous(data, x, y, z)
        else:
            # Mixed: use rank-based partial correlation
            ranked = data.copy()
            for col in [x, y] + z:
                ranked[:, col] = stats.rankdata(data[:, col])
            return self._ci_test_continuous(ranked, x, y, z)

    # -- PC Algorithm -------------------------------------------------------

    def _pc_skeleton(
        self, data: np.ndarray, var_names: list[str], var_types: list[str],
    ) -> tuple[nx.Graph, dict[tuple[str, str], set[str]]]:
        """Phase 1 of PC: learn the skeleton."""
        n_vars = len(var_names)
        skeleton = nx.complete_graph(n_vars)
        nx.relabel_nodes(skeleton, {i: var_names[i] for i in range(n_vars)}, copy=False)
        sep_sets: dict[tuple[str, str], set[str]] = {}
        name_to_idx = {name: i for i, name in enumerate(var_names)}

        for cond_size in range(self.max_cond_set_size + 1):
            edges_to_remove: list[tuple[str, str]] = []
            for x_name, y_name in list(skeleton.edges()):
                x, y = name_to_idx[x_name], name_to_idx[y_name]
                adj_x = [name_to_idx[n] for n in skeleton.neighbors(x_name) if n != y_name]
                if len(adj_x) < cond_size:
                    continue
                for z_set in combinations(adj_x, cond_size):
                    z_list = list(z_set)
                    cache_key = (x, y, tuple(sorted(z_list)))
                    if cache_key in self._ci_cache:
                        p_val = self._ci_cache[cache_key]
                    else:
                        p_val = self._ci_test_mixed(data, x, y, z_list, var_types)
                        self._ci_cache[cache_key] = p_val

                    if p_val > self.alpha:
                        edges_to_remove.append((x_name, y_name))
                        sep_sets[(x_name, y_name)] = {var_names[i] for i in z_list}
                        sep_sets[(y_name, x_name)] = {var_names[i] for i in z_list}
                        break

            skeleton.remove_edges_from(edges_to_remove)
        return skeleton, sep_sets

    def orient_edges(
        self, skeleton: nx.Graph, sep_sets: dict[tuple[str, str], set[str]],
    ) -> nx.DiGraph:
        """Orient edges using Meek's rules after v-structure identification."""
        dag = nx.DiGraph()
        dag.add_nodes_from(skeleton.nodes())
        oriented: set[tuple[str, str]] = set()

        # Step 1: Orient v-structures (colliders)
        for y in skeleton.nodes():
            neighbors = list(skeleton.neighbors(y))
            for x, z in combinations(neighbors, 2):
                if skeleton.has_edge(x, z):
                    continue
                sep = sep_sets.get((x, z), set()) | sep_sets.get((z, x), set())
                if y not in sep:
                    dag.add_edge(x, y)
                    dag.add_edge(z, y)
                    oriented.add((x, y))
                    oriented.add((z, y))

        # Step 2: Apply Meek's rules iteratively until no changes
        changed = True
        while changed:
            changed = False
            for x, y in skeleton.edges():
                if (x, y) in oriented or (y, x) in oriented:
                    continue
                # Rule 1: x -> y - z  and x-z not adjacent => orient y -> z
                if dag.has_edge(x, y) and not dag.has_edge(y, x):
                    for z in skeleton.neighbors(y):
                        if z != x and not skeleton.has_edge(x, z):
                            if (y, z) not in oriented and (z, y) not in oriented:
                                dag.add_edge(y, z)
                                oriented.add((y, z))
                                changed = True
                # Rule 2: x -> z -> y  => orient x -> y
                for z in skeleton.nodes():
                    if z == x or z == y:
                        continue
                    if dag.has_edge(x, z) and dag.has_edge(z, y):
                        if (x, y) not in oriented and (y, x) not in oriented:
                            dag.add_edge(x, y)
                            oriented.add((x, y))
                            changed = True
                # Rule 3: two chains x-z->y and x-w->y, z not adj w => orient x->y
                for z, w in combinations(skeleton.neighbors(x), 2):
                    if (z, y) in oriented and (w, y) in oriented:
                        if not skeleton.has_edge(z, w):
                            if (x, y) not in oriented and (y, x) not in oriented:
                                dag.add_edge(x, y)
                                oriented.add((x, y))
                                changed = True

        # Add remaining unoriented edges in both directions (CPDAG)
        for x, y in skeleton.edges():
            if (x, y) not in oriented and (y, x) not in oriented:
                dag.add_edge(x, y)

        return dag

    # -- Score-based: GES ---------------------------------------------------

    def _bic_score(self, data: np.ndarray, dag: nx.DiGraph, var_names: list[str]) -> float:
        """Bayesian Information Criterion for a DAG given data."""
        n = data.shape[0]
        name_to_idx = {name: i for i, name in enumerate(var_names)}
        total_score = 0.0

        for node in dag.nodes():
            node_idx = name_to_idx[node]
            parent_indices = [name_to_idx[p] for p in dag.predecessors(node)]
            k = len(parent_indices) + 1  # intercept

            if not parent_indices:
                residuals = data[:, node_idx] - np.mean(data[:, node_idx])
            else:
                X = np.column_stack([data[:, pi] for pi in parent_indices])
                X = np.column_stack([np.ones(n), X])
                try:
                    beta, _, _, _ = np.linalg.lstsq(X, data[:, node_idx], rcond=None)
                    residuals = data[:, node_idx] - X @ beta
                except np.linalg.LinAlgError:
                    residuals = data[:, node_idx]

            rss = float(np.sum(residuals ** 2))
            sigma2 = max(rss / n, 1e-15)
            ll = -0.5 * n * (np.log(2 * np.pi * sigma2) + 1)
            total_score += ll - 0.5 * k * np.log(n)

        return total_score

    def _ges_forward(
        self, data: np.ndarray, dag: nx.DiGraph, var_names: list[str],
    ) -> nx.DiGraph:
        """GES forward phase: add edges that improve BIC."""
        improved = True
        best_score = self._bic_score(data, dag, var_names)

        while improved:
            improved = False
            best_edge = None
            for x, y in combinations(var_names, 2):
                if dag.has_edge(x, y) or dag.has_edge(y, x):
                    continue
                for src, tgt in [(x, y), (y, x)]:
                    dag.add_edge(src, tgt)
                    if nx.is_directed_acyclic_graph(dag):
                        score = self._bic_score(data, dag, var_names)
                        if score > best_score:
                            best_score = score
                            best_edge = (src, tgt)
                    dag.remove_edge(src, tgt)

            if best_edge is not None:
                dag.add_edge(*best_edge)
                improved = True
                logger.debug("GES forward: added %s -> %s (BIC=%.2f)", *best_edge, best_score)

        return dag

    def _ges_backward(
        self, data: np.ndarray, dag: nx.DiGraph, var_names: list[str],
    ) -> nx.DiGraph:
        """GES backward phase: remove edges that improve BIC."""
        improved = True
        best_score = self._bic_score(data, dag, var_names)

        while improved:
            improved = False
            best_edge = None
            for src, tgt in list(dag.edges()):
                dag.remove_edge(src, tgt)
                score = self._bic_score(data, dag, var_names)
                if score > best_score:
                    best_score = score
                    best_edge = (src, tgt)
                dag.add_edge(src, tgt)

            if best_edge is not None:
                dag.remove_edge(*best_edge)
                improved = True
                logger.debug("GES backward: removed %s -> %s (BIC=%.2f)", *best_edge, best_score)

        return dag

    def score_dag(self, dag: nx.DiGraph, data: np.ndarray, var_names: list[str]) -> float:
        """Public interface to score a DAG against data."""
        return self._bic_score(data, dag, var_names)

    # -- Domain constraints -------------------------------------------------

    def apply_domain_constraints(
        self, dag: nx.DiGraph, constraints: Optional[list[DomainConstraint]] = None,
    ) -> nx.DiGraph:
        """Enforce domain constraints on a learned DAG."""
        constraints = constraints or self.domain_constraints
        applied: list[DomainConstraint] = []

        for c in constraints:
            if c.constraint_type == "required":
                if not dag.has_edge(c.source, c.target):
                    dag.add_edge(c.source, c.target)
                    if not nx.is_directed_acyclic_graph(dag):
                        dag.remove_edge(c.source, c.target)
                        logger.warning(
                            "Cannot enforce required edge %s->%s without creating cycle",
                            c.source, c.target,
                        )
                    else:
                        applied.append(c)
            elif c.constraint_type == "forbidden":
                if dag.has_edge(c.source, c.target):
                    dag.remove_edge(c.source, c.target)
                    applied.append(c)
            elif c.constraint_type == "tier":
                # Remove edges that violate tier ordering
                if dag.has_edge(c.target, c.source):
                    dag.remove_edge(c.target, c.source)
                    applied.append(c)

        return dag

    # -- Bootstrap stability ------------------------------------------------

    def _bootstrap_stability(
        self, data: np.ndarray, var_names: list[str], var_types: list[str],
        method: str,
    ) -> dict[tuple[str, str], float]:
        """Bootstrap edge stability for robustness assessment."""
        n = data.shape[0]
        edge_counts: dict[tuple[str, str], int] = {}

        for b in range(self.n_bootstrap):
            idx = np.random.choice(n, size=n, replace=True)
            boot_data = data[idx]
            if method == "pc":
                skeleton, sep_sets = self._pc_skeleton(boot_data, var_names, var_types)
                boot_dag = self.orient_edges(skeleton, sep_sets)
            else:
                boot_dag = nx.DiGraph()
                boot_dag.add_nodes_from(var_names)
                boot_dag = self._ges_forward(boot_data, boot_dag, var_names)
                boot_dag = self._ges_backward(boot_data, boot_dag, var_names)

            for edge in boot_dag.edges():
                edge_counts[edge] = edge_counts.get(edge, 0) + 1

        return {e: c / self.n_bootstrap for e, c in edge_counts.items()}

    # -- Main API -----------------------------------------------------------

    def learn_structure(
        self,
        data: np.ndarray,
        var_names: list[str],
        var_types: Optional[list[str]] = None,
        method: str = "pc",
        bootstrap: bool = False,
    ) -> DiscoveryResult:
        """Learn causal structure from data."""
        if var_types is None:
            var_types = ["continuous"] * data.shape[1]

        if len(var_names) != data.shape[1]:
            raise CausalModelError(
                f"var_names length ({len(var_names)}) != data columns ({data.shape[1]})"
            )

        self._ci_cache.clear()

        if method == "pc":
            skeleton, sep_sets = self._pc_skeleton(data, var_names, var_types)
            dag = self.orient_edges(skeleton, sep_sets)
        elif method == "ges":
            skeleton = nx.Graph()
            skeleton.add_nodes_from(var_names)
            sep_sets = {}
            dag = nx.DiGraph()
            dag.add_nodes_from(var_names)
            dag = self._ges_forward(data, dag, var_names)
            dag = self._ges_backward(data, dag, var_names)
        elif method == "hybrid":
            skeleton, sep_sets = self._pc_skeleton(data, var_names, var_types)
            dag = self.orient_edges(skeleton, sep_sets)
            dag = self._ges_backward(data, dag, var_names)
        else:
            raise CausalModelError(f"Unknown method: {method}")

        dag = self.apply_domain_constraints(dag)
        score = self._bic_score(data, dag, var_names)

        n_oriented = sum(
            1 for u, v in dag.edges() if not dag.has_edge(v, u)
        )

        stability = {}
        if bootstrap:
            stability = self._bootstrap_stability(data, var_names, var_types, method)

        return DiscoveryResult(
            dag=dag,
            skeleton=skeleton if method != "ges" else nx.Graph(dag.to_undirected()),
            separating_sets=sep_sets,
            score=score,
            method=method,
            n_edges=dag.number_of_edges(),
            n_oriented=n_oriented,
            applied_constraints=[c for c in self.domain_constraints],
            metadata={"bootstrap_stability": stability} if bootstrap else {},
        )

    def to_scm(self, result: DiscoveryResult, var_names: list[str]) -> StructuralCausalModel:
        """Convert a discovery result to a StructuralCausalModel."""
        scm = StructuralCausalModel(name="discovered_scm")
        for name in var_names:
            scm.add_variable(name)
        for src, tgt in result.dag.edges():
            try:
                scm.add_edge(src, tgt)
            except CausalModelError:
                logger.warning("Skipping edge %s->%s (cycle or duplicate)", src, tgt)
        return scm
