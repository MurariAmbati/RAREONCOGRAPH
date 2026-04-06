"""
Structural Causal Model for cancer biology.

Implements a DAG-based causal model where nodes represent genes, pathways,
phenotypes, and drugs, and edges represent causal effects. Supports
do-calculus interventions, backdoor/frontdoor adjustments, and
counterfactual reasoning via structural equations.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from enum import Enum, unique
from typing import Any, Callable, Optional

import networkx as nx
import numpy as np
from scipy import stats

from rareoncograph.constants import NodeType
from rareoncograph.exceptions import RareOncoGraphError

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Domain types
# ---------------------------------------------------------------------------

@unique
class VariableKind(str, Enum):
    GENE = "gene"
    PATHWAY = "pathway"
    PHENOTYPE = "phenotype"
    DRUG = "drug"
    CONFOUNDER = "confounder"
    MEDIATOR = "mediator"
    OUTCOME = "outcome"
    INSTRUMENT = "instrument"


@dataclass
class CausalVariable:
    name: str
    kind: VariableKind
    domain: str = "continuous"  # continuous | binary | categorical
    categories: list[str] = field(default_factory=list)
    description: str = ""
    observed: bool = True


@dataclass
class CausalEdge:
    source: str
    target: str
    weight: float = 1.0
    mechanism: Optional[Callable[..., np.ndarray]] = None
    confidence: float = 1.0
    evidence_ids: list[str] = field(default_factory=list)


@dataclass
class CausalEffect:
    treatment: str
    outcome: str
    estimand: str
    estimate: float
    ci_lower: float
    ci_upper: float
    p_value: float
    method: str
    adjustment_set: list[str] = field(default_factory=list)


class CausalModelError(RareOncoGraphError):
    """Errors specific to the structural causal model."""


# ---------------------------------------------------------------------------
# Structural Causal Model
# ---------------------------------------------------------------------------

class StructuralCausalModel:
    """DAG-based structural causal model for cancer biology."""

    def __init__(self, name: str = "cancer_scm") -> None:
        self.name = name
        self._graph = nx.DiGraph()
        self._variables: dict[str, CausalVariable] = {}
        self._edges: dict[tuple[str, str], CausalEdge] = {}
        self._mechanisms: dict[str, Callable[..., np.ndarray]] = {}
        self._noise_dists: dict[str, stats.rv_continuous] = {}
        self._observed_data: Optional[np.ndarray] = None
        self._variable_order: list[str] = []

    # -- Variable / edge management -----------------------------------------

    def add_variable(
        self,
        name: str,
        kind: VariableKind = VariableKind.GENE,
        domain: str = "continuous",
        categories: Optional[list[str]] = None,
        description: str = "",
        observed: bool = True,
        noise_dist: Optional[stats.rv_continuous] = None,
    ) -> None:
        if name in self._variables:
            raise CausalModelError(f"Variable '{name}' already exists")
        var = CausalVariable(
            name=name,
            kind=kind,
            domain=domain,
            categories=categories or [],
            description=description,
            observed=observed,
        )
        self._variables[name] = var
        self._graph.add_node(name, **{"kind": kind.value, "domain": domain})
        self._noise_dists[name] = noise_dist or stats.norm(loc=0, scale=1)
        self._variable_order.append(name)

    def add_edge(
        self,
        source: str,
        target: str,
        weight: float = 1.0,
        confidence: float = 1.0,
        mechanism: Optional[Callable[..., np.ndarray]] = None,
        evidence_ids: Optional[list[str]] = None,
    ) -> None:
        for v in (source, target):
            if v not in self._variables:
                raise CausalModelError(f"Variable '{v}' not in model")
        if not nx.is_directed_acyclic_graph(self._graph):
            raise CausalModelError("Adding this edge would create a cycle")
        edge = CausalEdge(
            source=source,
            target=target,
            weight=weight,
            mechanism=mechanism,
            confidence=confidence,
            evidence_ids=evidence_ids or [],
        )
        self._graph.add_edge(source, target, weight=weight, confidence=confidence)
        self._edges[(source, target)] = edge
        if mechanism is not None:
            self._mechanisms[target] = mechanism
        # Re-validate acyclicity after insertion
        if not nx.is_directed_acyclic_graph(self._graph):
            self._graph.remove_edge(source, target)
            del self._edges[(source, target)]
            raise CausalModelError(
                f"Edge {source} -> {target} creates a cycle"
            )

    def set_mechanism(
        self, variable: str, mechanism: Callable[..., np.ndarray]
    ) -> None:
        if variable not in self._variables:
            raise CausalModelError(f"Variable '{variable}' not in model")
        self._mechanisms[variable] = mechanism

    # -- Topological helpers ------------------------------------------------

    def topological_order(self) -> list[str]:
        return list(nx.topological_sort(self._graph))

    def parents(self, node: str) -> list[str]:
        return list(self._graph.predecessors(node))

    def children(self, node: str) -> list[str]:
        return list(self._graph.successors(node))

    def ancestors(self, node: str) -> set[str]:
        return nx.ancestors(self._graph, node)

    def descendants(self, node: str) -> set[str]:
        return nx.descendants(self._graph, node)

    # -- Identification (backdoor / frontdoor) ------------------------------

    def _find_backdoor_sets(
        self, treatment: str, outcome: str
    ) -> list[set[str]]:
        """Enumerate minimal sufficient adjustment sets via the backdoor criterion."""
        all_nodes = set(self._graph.nodes()) - {treatment, outcome}
        descendants_t = self.descendants(treatment)
        candidates = all_nodes - descendants_t

        valid_sets: list[set[str]] = []
        for size in range(len(candidates) + 1):
            from itertools import combinations

            for subset in combinations(sorted(candidates), size):
                adj = set(subset)
                if self._satisfies_backdoor(treatment, outcome, adj):
                    # Minimality: no proper subset already found
                    if not any(s < adj for s in valid_sets):
                        valid_sets.append(adj)
            if valid_sets:
                break  # Return smallest valid sets
        return valid_sets

    def _satisfies_backdoor(
        self, treatment: str, outcome: str, adjustment: set[str]
    ) -> bool:
        """Check if adjustment set satisfies the backdoor criterion."""
        # 1. No descendant of treatment in adjustment
        desc_t = self.descendants(treatment)
        if adjustment & desc_t:
            return False
        # 2. Adjustment blocks all backdoor paths
        mutilated = self._graph.copy()
        mutilated.remove_edges_from(
            [(treatment, c) for c in self.children(treatment)]
        )
        # Check d-separation in the mutilated graph
        return self._d_separated(mutilated, treatment, outcome, adjustment)

    def _find_frontdoor_set(
        self, treatment: str, outcome: str
    ) -> Optional[set[str]]:
        """Find a set satisfying the frontdoor criterion."""
        desc_t = self.descendants(treatment)
        anc_o = self.ancestors(outcome)
        mediators = desc_t & anc_o
        if not mediators:
            return None
        # Check: (i) intercepts all directed paths T->Y
        paths = list(nx.all_simple_paths(self._graph, treatment, outcome))
        for path in paths:
            internal = set(path[1:-1])
            if not (internal & mediators):
                return None
        # Check: (ii) no backdoor T->M and (iii) T blocks backdoor M->Y
        for m in mediators:
            if not self._satisfies_backdoor(treatment, m, set()):
                return None
        return mediators

    def _d_separated(
        self,
        graph: nx.DiGraph,
        x: str,
        y: str,
        z: set[str],
    ) -> bool:
        """Test d-separation using the Bayes-ball algorithm."""
        # Ancestors of Z (for v-structure activation)
        z_ancestors: set[str] = set()
        for node in z:
            z_ancestors |= nx.ancestors(graph, node)
        z_ancestors |= z

        # BFS phase
        visited_up: set[str] = set()
        visited_down: set[str] = set()
        queue: list[tuple[str, str]] = [(x, "up")]

        while queue:
            current, direction = queue.pop(0)
            if current == y:
                return False

            if direction == "up" and current not in visited_up:
                visited_up.add(current)
                if current not in z:
                    for parent in graph.predecessors(current):
                        queue.append((parent, "up"))
                    for child in graph.successors(current):
                        queue.append((child, "down"))
            elif direction == "down" and current not in visited_down:
                visited_down.add(current)
                if current not in z:
                    for child in graph.successors(current):
                        queue.append((child, "down"))
                if current in z_ancestors:
                    for parent in graph.predecessors(current):
                        queue.append((parent, "up"))
        return True

    def identify_effect(
        self, treatment: str, outcome: str
    ) -> dict[str, Any]:
        """Identify P(outcome | do(treatment)) using backdoor/frontdoor criteria."""
        for v in (treatment, outcome):
            if v not in self._variables:
                raise CausalModelError(f"Variable '{v}' not in model")

        result: dict[str, Any] = {
            "treatment": treatment,
            "outcome": outcome,
            "identified": False,
            "method": None,
            "adjustment_set": None,
            "frontdoor_set": None,
        }

        # Try backdoor first
        backdoor_sets = self._find_backdoor_sets(treatment, outcome)
        if backdoor_sets:
            best = min(backdoor_sets, key=len)
            result["identified"] = True
            result["method"] = "backdoor"
            result["adjustment_set"] = sorted(best)
            return result

        # Try frontdoor
        fd_set = self._find_frontdoor_set(treatment, outcome)
        if fd_set is not None:
            result["identified"] = True
            result["method"] = "frontdoor"
            result["frontdoor_set"] = sorted(fd_set)
            return result

        logger.warning(
            "Effect %s -> %s not identifiable by backdoor/frontdoor",
            treatment,
            outcome,
        )
        return result

    # -- Intervention (do-calculus) -----------------------------------------

    def intervene(
        self,
        do_variable: str,
        value: float | np.ndarray,
        n_samples: int = 1000,
        seed: int = 42,
    ) -> dict[str, np.ndarray]:
        """Simulate an intervention do(variable = value) and return samples."""
        if do_variable not in self._variables:
            raise CausalModelError(f"Variable '{do_variable}' not in model")

        rng = np.random.RandomState(seed)
        samples: dict[str, np.ndarray] = {}
        order = self.topological_order()

        for var in order:
            if var == do_variable:
                if isinstance(value, np.ndarray):
                    samples[var] = value
                else:
                    samples[var] = np.full(n_samples, value)
            elif var in self._mechanisms:
                parent_vals = {p: samples[p] for p in self.parents(var) if p in samples}
                noise = self._noise_dists[var].rvs(size=n_samples, random_state=rng)
                samples[var] = self._mechanisms[var](**parent_vals, noise=noise)
            else:
                # Default linear mechanism
                parent_vals = [
                    samples[p] * self._edges[(p, var)].weight
                    for p in self.parents(var)
                    if p in samples and (p, var) in self._edges
                ]
                noise = self._noise_dists[var].rvs(size=n_samples, random_state=rng)
                if parent_vals:
                    samples[var] = sum(parent_vals) + noise
                else:
                    samples[var] = noise
        return samples

    # -- Counterfactual reasoning -------------------------------------------

    def counterfactual(
        self,
        observation: dict[str, float],
        intervention: dict[str, float],
        target: str,
        n_samples: int = 5000,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Three-step counterfactual: abduction, action, prediction."""
        rng = np.random.RandomState(seed)
        # Step 1: Abduction – infer exogenous noise from observation
        inferred_noise: dict[str, float] = {}
        order = self.topological_order()
        current_vals: dict[str, float] = {}

        for var in order:
            if var in observation:
                current_vals[var] = observation[var]
                parent_contrib = sum(
                    current_vals.get(p, 0.0) * self._edges.get((p, var), CausalEdge(p, var)).weight
                    for p in self.parents(var)
                )
                inferred_noise[var] = observation[var] - parent_contrib
            else:
                parent_contrib = sum(
                    current_vals.get(p, 0.0) * self._edges.get((p, var), CausalEdge(p, var)).weight
                    for p in self.parents(var)
                )
                noise_val = float(self._noise_dists[var].rvs(random_state=rng))
                inferred_noise[var] = noise_val
                current_vals[var] = parent_contrib + noise_val

        # Step 2: Action – apply intervention
        # Step 3: Prediction – forward-pass with inferred noise
        cf_vals: dict[str, float] = {}
        for var in order:
            if var in intervention:
                cf_vals[var] = intervention[var]
            else:
                parent_contrib = sum(
                    cf_vals.get(p, 0.0) * self._edges.get((p, var), CausalEdge(p, var)).weight
                    for p in self.parents(var)
                )
                cf_vals[var] = parent_contrib + inferred_noise.get(var, 0.0)

        factual_value = current_vals.get(target, 0.0)
        cf_value = cf_vals.get(target, 0.0)

        return {
            "target": target,
            "factual": factual_value,
            "counterfactual": cf_value,
            "effect": cf_value - factual_value,
            "observation": observation,
            "intervention": intervention,
            "inferred_noise": inferred_noise,
        }

    # -- Serialization ------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "variables": {
                k: {"kind": v.kind.value, "domain": v.domain, "observed": v.observed}
                for k, v in self._variables.items()
            },
            "edges": [
                {
                    "source": e.source,
                    "target": e.target,
                    "weight": e.weight,
                    "confidence": e.confidence,
                }
                for e in self._edges.values()
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StructuralCausalModel:
        model = cls(name=data.get("name", "loaded_scm"))
        for vname, vdata in data.get("variables", {}).items():
            model.add_variable(
                name=vname,
                kind=VariableKind(vdata["kind"]),
                domain=vdata.get("domain", "continuous"),
                observed=vdata.get("observed", True),
            )
        for edata in data.get("edges", []):
            model.add_edge(
                source=edata["source"],
                target=edata["target"],
                weight=edata.get("weight", 1.0),
                confidence=edata.get("confidence", 1.0),
            )
        return model

    @property
    def variables(self) -> dict[str, CausalVariable]:
        return dict(self._variables)

    @property
    def edges(self) -> dict[tuple[str, str], CausalEdge]:
        return dict(self._edges)

    @property
    def graph(self) -> nx.DiGraph:
        return self._graph.copy()

    def __repr__(self) -> str:
        return (
            f"StructuralCausalModel(name={self.name!r}, "
            f"variables={len(self._variables)}, edges={len(self._edges)})"
        )
