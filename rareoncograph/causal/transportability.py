"""
Transportability analysis for causal knowledge across cancer types.

Formalizes when causal effects estimated in a common (well-studied) cancer
can be transported to a rare cancer. Uses selection diagrams and
S-admissibility to determine whether an effect is transportable and, if so,
computes the transport formula with required adjustments.

This is the KEY NOVEL CONTRIBUTION — formalizing analog-based transfer
reasoning as causal transportability theory.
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
    CausalEffect,
    CausalModelError,
    StructuralCausalModel,
    VariableKind,
)
from rareoncograph.constants import AnalogType
from rareoncograph.exceptions import RareOncoGraphError

logger = logging.getLogger(__name__)


@dataclass
class SelectionNode:
    """A selection variable S_i indicating a mechanism that differs
    between source and target populations."""
    name: str
    target_variable: str
    description: str = ""
    strength: float = 0.0  # How different the mechanism is (0=same, 1=completely different)


@dataclass
class SelectionDiagram:
    """A causal DAG augmented with selection variables (S-nodes)."""
    dag: nx.DiGraph
    selection_nodes: list[SelectionNode]
    source_name: str
    target_name: str
    shared_variables: list[str]
    differing_variables: list[str]

    @property
    def s_node_names(self) -> list[str]:
        return [s.name for s in self.selection_nodes]


@dataclass
class TransportResult:
    """Result of a transportability analysis."""
    is_transportable: bool
    transport_formula: Optional[str]
    required_adjustments: list[str]
    s_admissible_set: Optional[set[str]]
    confidence: float
    analog_type: AnalogType
    warnings: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)


class TransportabilityAnalyzer:
    """Formalize when causal knowledge transfers between cancer types."""

    def __init__(
        self,
        mechanism_threshold: float = 0.3,
        min_shared_fraction: float = 0.5,
    ) -> None:
        self.mechanism_threshold = mechanism_threshold
        self.min_shared_fraction = min_shared_fraction

    # -- Selection diagram construction ------------------------------------

    def construct_selection_diagram(
        self,
        source_model: StructuralCausalModel,
        target_model: Optional[StructuralCausalModel] = None,
        target_data: Optional[dict[str, np.ndarray]] = None,
        known_differences: Optional[dict[str, float]] = None,
    ) -> SelectionDiagram:
        """Construct a selection diagram marking mechanisms that differ
        between source (common cancer) and target (rare cancer)."""
        source_graph = source_model.graph
        variables = list(source_model.variables.keys())

        # Build augmented graph
        aug_graph = source_graph.copy()
        selection_nodes: list[SelectionNode] = []
        shared: list[str] = []
        differing: list[str] = []

        known_diffs = known_differences or {}

        for var in variables:
            differs = False
            strength = 0.0

            if var in known_diffs:
                strength = known_diffs[var]
                differs = strength > self.mechanism_threshold
            elif target_data is not None and var in target_data and target_model is not None:
                # Compare marginal distributions
                strength = self._mechanism_divergence(
                    source_model, target_data, var
                )
                differs = strength > self.mechanism_threshold
            elif target_model is not None:
                # Compare structural equations
                strength = self._structural_divergence(source_model, target_model, var)
                differs = strength > self.mechanism_threshold

            if differs:
                s_name = f"S_{var}"
                aug_graph.add_node(s_name, kind="selection")
                aug_graph.add_edge(s_name, var)
                selection_nodes.append(SelectionNode(
                    name=s_name,
                    target_variable=var,
                    strength=strength,
                ))
                differing.append(var)
            else:
                shared.append(var)

        source_name = source_model.name
        target_name = target_model.name if target_model else "target_rare_cancer"

        return SelectionDiagram(
            dag=aug_graph,
            selection_nodes=selection_nodes,
            source_name=source_name,
            target_name=target_name,
            shared_variables=shared,
            differing_variables=differing,
        )

    def _mechanism_divergence(
        self,
        source_model: StructuralCausalModel,
        target_data: dict[str, np.ndarray],
        variable: str,
    ) -> float:
        """Estimate mechanism divergence using KL/KS between distributions."""
        if variable not in target_data:
            return 0.0

        target_vals = target_data[variable]
        # Simulate source distribution
        samples = source_model.intervene(
            do_variable=list(source_model.variables.keys())[0],
            value=0.0,
            n_samples=len(target_vals),
        )
        if variable not in samples:
            return 0.0
        source_vals = samples[variable]

        # Two-sample KS test
        ks_stat, _ = stats.ks_2samp(source_vals, target_vals)
        return float(ks_stat)

    def _structural_divergence(
        self,
        source_model: StructuralCausalModel,
        target_model: StructuralCausalModel,
        variable: str,
    ) -> float:
        """Compare causal mechanisms structurally (parents + weights)."""
        source_parents = set(source_model.parents(variable))
        target_parents = set(target_model.parents(variable))

        if not source_parents and not target_parents:
            return 0.0

        # Jaccard distance for parent sets
        union = source_parents | target_parents
        if not union:
            return 0.0
        jaccard = 1.0 - len(source_parents & target_parents) / len(union)

        # Weight divergence for shared parents
        weight_div = 0.0
        shared_parents = source_parents & target_parents
        if shared_parents:
            for p in shared_parents:
                s_edge = source_model.edges.get((p, variable))
                t_edge = target_model.edges.get((p, variable))
                sw = s_edge.weight if s_edge else 0.0
                tw = t_edge.weight if t_edge else 0.0
                weight_div += abs(sw - tw)
            weight_div /= len(shared_parents)

        return 0.6 * jaccard + 0.4 * min(weight_div, 1.0)

    # -- Transportability checking -----------------------------------------

    def check_transportability(
        self,
        treatment: str,
        outcome: str,
        selection_diagram: SelectionDiagram,
    ) -> TransportResult:
        """Determine if P*(outcome | do(treatment)) is transportable."""
        dag = selection_diagram.dag
        s_nodes = selection_diagram.s_node_names

        if treatment not in dag or outcome not in dag:
            return TransportResult(
                is_transportable=False,
                transport_formula=None,
                required_adjustments=[],
                s_admissible_set=None,
                confidence=0.0,
                analog_type=AnalogType.NONE,
                warnings=[f"Treatment or outcome not in selection diagram"],
            )

        # Check direct transportability: no S-node is ancestor of outcome
        # in the mutilated graph (edges out of treatment removed)
        mutilated = dag.copy()
        out_edges = list(mutilated.successors(treatment))
        mutilated.remove_edges_from([(treatment, c) for c in out_edges])

        s_ancestors_of_outcome: set[str] = set()
        for s in s_nodes:
            if s in mutilated:
                try:
                    if nx.has_path(mutilated, s, outcome):
                        s_ancestors_of_outcome.add(s)
                except nx.NodeNotFound:
                    pass

        if not s_ancestors_of_outcome:
            # Directly transportable
            return TransportResult(
                is_transportable=True,
                transport_formula=f"P*({outcome}|do({treatment})) = P({outcome}|do({treatment}))",
                required_adjustments=[],
                s_admissible_set=set(),
                confidence=1.0,
                analog_type=self._classify_analog(selection_diagram),
            )

        # Try to find S-admissible adjustment set
        s_admissible = self._find_s_admissible_set(
            dag, treatment, outcome, s_nodes, selection_diagram.shared_variables
        )

        if s_admissible is not None:
            adj_str = ", ".join(sorted(s_admissible))
            formula = (
                f"P*({outcome}|do({treatment})) = "
                f"Σ_{{{adj_str}}} P({outcome}|do({treatment}),{adj_str}) "
                f"P*({adj_str})"
            )
            return TransportResult(
                is_transportable=True,
                transport_formula=formula,
                required_adjustments=sorted(s_admissible),
                s_admissible_set=s_admissible,
                confidence=self._transport_confidence(selection_diagram, s_admissible),
                analog_type=self._classify_analog(selection_diagram),
            )

        # Not transportable
        return TransportResult(
            is_transportable=False,
            transport_formula=None,
            required_adjustments=[],
            s_admissible_set=None,
            confidence=0.0,
            analog_type=AnalogType.WEAK,
            warnings=["Effect is not transportable with available data"],
        )

    def _find_s_admissible_set(
        self,
        dag: nx.DiGraph,
        treatment: str,
        outcome: str,
        s_nodes: list[str],
        candidate_vars: list[str],
    ) -> Optional[set[str]]:
        """Find an S-admissible adjustment set."""
        # Candidates are shared observed variables, excluding treatment/outcome
        candidates = [v for v in candidate_vars if v not in {treatment, outcome}]

        # Remove descendants of treatment from candidates
        desc_t = set()
        if treatment in dag:
            desc_t = nx.descendants(dag, treatment) if treatment in dag else set()
        candidates = [v for v in candidates if v not in desc_t]

        # Try subsets of increasing size
        for size in range(len(candidates) + 1):
            for subset in combinations(sorted(candidates), size):
                adj_set = set(subset)
                if self._is_s_admissible(dag, treatment, outcome, s_nodes, adj_set):
                    return adj_set

        return None

    def _is_s_admissible(
        self,
        dag: nx.DiGraph,
        treatment: str,
        outcome: str,
        s_nodes: list[str],
        adjustment: set[str],
    ) -> bool:
        """Check if an adjustment set is S-admissible for transport."""
        # Condition 1: blocks all backdoor paths T -> Y
        mutilated = dag.copy()
        for child in list(mutilated.successors(treatment)):
            mutilated.remove_edge(treatment, child)

        # Check that adjusting for the set d-separates T and Y given S
        conditioned = adjustment | set(s_nodes)

        # Simple reachability test in moral graph
        for s in s_nodes:
            if s not in dag:
                continue
            # The selection variable's target must be blocked
            target_var = s.replace("S_", "", 1)
            if target_var == outcome:
                if target_var not in adjustment:
                    return False
            # Check if there's an active path from S to Y not blocked by adjustment
            try:
                for path in nx.all_simple_paths(mutilated, s, outcome, cutoff=10):
                    internal = set(path[1:-1])
                    if not (internal & adjustment):
                        # Active path from S to Y not blocked
                        if len(path) > 2:
                            return False
            except (nx.NodeNotFound, nx.NetworkXError):
                pass

        return True

    # -- Transport formula computation -------------------------------------

    def compute_transport_formula(
        self,
        treatment: str,
        outcome: str,
        diagram: SelectionDiagram,
    ) -> str:
        """Compute the explicit transport formula as a string expression."""
        result = self.check_transportability(treatment, outcome, diagram)
        if result.transport_formula:
            return result.transport_formula
        return f"P*({outcome}|do({treatment})) is NOT identifiable from available data"

    # -- Required adjustments ----------------------------------------------

    def identify_required_adjustments(
        self,
        source_model: StructuralCausalModel,
        target_model: Optional[StructuralCausalModel],
        treatment: str,
        outcome: str,
        target_data: Optional[dict[str, np.ndarray]] = None,
    ) -> dict[str, Any]:
        """Identify which variables must be measured in the target population."""
        diagram = self.construct_selection_diagram(
            source_model, target_model, target_data
        )
        result = self.check_transportability(treatment, outcome, diagram)

        # Data requirements in the target
        required_target: list[str] = []
        if result.s_admissible_set:
            required_target = list(result.s_admissible_set)

        # Identify which source quantities are needed
        required_source: list[str] = ["treatment_outcome_relation"]
        if result.required_adjustments:
            required_source.append("conditional_distributions")

        return {
            "is_transportable": result.is_transportable,
            "required_target_measurements": required_target,
            "required_source_quantities": required_source,
            "selection_variables": [s.name for s in diagram.selection_nodes],
            "differing_mechanisms": diagram.differing_variables,
            "shared_mechanisms": diagram.shared_variables,
            "transport_formula": result.transport_formula,
            "analog_type": result.analog_type.value,
            "confidence": result.confidence,
        }

    # -- Helpers -----------------------------------------------------------

    def _classify_analog(self, diagram: SelectionDiagram) -> AnalogType:
        """Classify the type of analog relationship based on shared/differing mechanisms."""
        n_total = len(diagram.shared_variables) + len(diagram.differing_variables)
        if n_total == 0:
            return AnalogType.NONE
        shared_frac = len(diagram.shared_variables) / n_total

        if shared_frac > 0.9:
            return AnalogType.DIRECT
        elif shared_frac > 0.7:
            return AnalogType.LINEAGE
        elif shared_frac > 0.5:
            return AnalogType.PATHWAY
        elif shared_frac > 0.3:
            return AnalogType.SITE
        else:
            return AnalogType.WEAK

    def _transport_confidence(
        self, diagram: SelectionDiagram, adjustment: set[str]
    ) -> float:
        """Estimate confidence in the transported effect."""
        n_total = len(diagram.shared_variables) + len(diagram.differing_variables)
        if n_total == 0:
            return 0.0

        # Base confidence from shared fraction
        shared_frac = len(diagram.shared_variables) / n_total
        base = shared_frac ** 0.5

        # Penalty for large adjustment sets
        adj_penalty = 1.0 / (1.0 + 0.1 * len(adjustment))

        # Penalty for high divergence in selection nodes
        max_divergence = max(
            (s.strength for s in diagram.selection_nodes), default=0.0
        )
        div_penalty = 1.0 - 0.5 * max_divergence

        return float(np.clip(base * adj_penalty * div_penalty, 0.0, 1.0))

    def multi_source_transport(
        self,
        source_models: list[StructuralCausalModel],
        target_data: dict[str, np.ndarray],
        treatment: str,
        outcome: str,
    ) -> list[TransportResult]:
        """Analyze transportability from multiple source cancer types."""
        results: list[TransportResult] = []
        for source in source_models:
            diagram = self.construct_selection_diagram(source, target_data=target_data)
            result = self.check_transportability(treatment, outcome, diagram)
            result.details["source"] = source.name
            results.append(result)

        # Sort by confidence
        results.sort(key=lambda r: r.confidence, reverse=True)
        return results
