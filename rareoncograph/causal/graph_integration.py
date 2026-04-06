"""
Integrate causal models with the RareOncoGraph knowledge graph.

Provides bidirectional conversion between causal DAGs and Neo4j subgraphs,
causal strength annotation of existing graph edges, and causal path
discovery over molecular interaction networks.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import networkx as nx
import numpy as np

from rareoncograph.causal.structural_model import (
    CausalEdge,
    CausalModelError,
    CausalVariable,
    StructuralCausalModel,
    VariableKind,
)
from rareoncograph.constants import EdgeType, NodeType
from rareoncograph.exceptions import RareOncoGraphError
from rareoncograph.types import ConfidenceScore

logger = logging.getLogger(__name__)


# Mapping from knowledge graph NodeTypes to causal VariableKinds
_NODE_TYPE_TO_VAR_KIND: dict[str, VariableKind] = {
    NodeType.GENE.value: VariableKind.GENE,
    NodeType.PATHWAY.value: VariableKind.PATHWAY,
    NodeType.DRUG.value: VariableKind.DRUG,
    NodeType.DISEASE.value: VariableKind.PHENOTYPE,
    NodeType.VARIANT.value: VariableKind.GENE,
    NodeType.PROTEIN.value: VariableKind.GENE,
    NodeType.EXPRESSION_PROGRAM.value: VariableKind.PATHWAY,
    NodeType.CELL_STATE_PROGRAM.value: VariableKind.PATHWAY,
}

# Edge types that imply potential causal relationships
_CAUSAL_EDGE_TYPES: set[str] = {
    EdgeType.ACTIVATES.value,
    EdgeType.SUPPRESSES.value,
    EdgeType.REGULATES.value,
    EdgeType.SENSITIVE_TO.value,
    EdgeType.RESISTANT_TO.value,
    EdgeType.DEPENDENT_ON.value,
    EdgeType.VULNERABLE_TO.value,
}


@dataclass
class CausalAnnotation:
    """Causal strength annotation for a knowledge graph edge."""
    source: str
    target: str
    edge_type: str
    causal_strength: float
    confidence: float
    is_direct_cause: bool
    confounders: list[str]
    mediators: list[str]
    evidence_summary: str


@dataclass
class CausalPath:
    """A causal path through the knowledge graph."""
    nodes: list[str]
    edges: list[tuple[str, str]]
    total_effect: float
    path_confidence: float
    edge_types: list[str]
    bottleneck_edge: Optional[tuple[str, str]]
    is_front_door: bool


@dataclass
class Neo4jNodeRecord:
    """Represents a node record from Neo4j query results."""
    node_id: str
    labels: list[str]
    properties: dict[str, Any]


@dataclass
class Neo4jEdgeRecord:
    """Represents an edge record from Neo4j query results."""
    source_id: str
    target_id: str
    edge_type: str
    properties: dict[str, Any]


@dataclass
class Neo4jQueryResult:
    """Represents a Neo4j query result with nodes and edges."""
    nodes: list[Neo4jNodeRecord]
    edges: list[Neo4jEdgeRecord]


class CausalGraphIntegrator:
    """Bridge causal models and the RareOncoGraph knowledge graph."""

    def __init__(
        self,
        min_causal_confidence: float = 0.3,
        max_path_length: int = 6,
    ) -> None:
        self.min_causal_confidence = min_causal_confidence
        self.max_path_length = max_path_length

    # -- DAG  →  Neo4j Cypher ----------------------------------------------

    def dag_to_neo4j(
        self,
        dag: StructuralCausalModel,
        namespace: str = "causal",
    ) -> list[str]:
        """Convert a causal DAG to Neo4j Cypher CREATE statements."""
        statements: list[str] = []

        # Create nodes
        for name, var in dag.variables.items():
            label = var.kind.value.capitalize()
            safe_name = name.replace("'", "\\'")
            props = {
                "name": safe_name,
                "kind": var.kind.value,
                "domain": var.domain,
                "observed": var.observed,
                "namespace": namespace,
            }
            prop_str = ", ".join(f"{k}: ${k}" for k in props)
            # Return parameterized Cypher to prevent injection
            statements.append(
                f"MERGE (n:CausalVariable:{label} {{name: $name, namespace: $namespace}}) "
                f"SET n.kind = $kind, n.domain = $domain, n.observed = $observed"
            )

        # Create edges
        for (src, tgt), edge in dag.edges.items():
            statements.append(
                f"MATCH (a:CausalVariable {{name: $source, namespace: $namespace}}) "
                f"MATCH (b:CausalVariable {{name: $target, namespace: $namespace}}) "
                f"MERGE (a)-[r:CAUSES]->(b) "
                f"SET r.weight = $weight, r.confidence = $confidence"
            )

        logger.info(
            "Generated %d Cypher statements for DAG '%s'",
            len(statements), dag.name,
        )
        return statements

    def dag_to_neo4j_params(
        self,
        dag: StructuralCausalModel,
        namespace: str = "causal",
    ) -> list[dict[str, Any]]:
        """Generate parameterized dicts for safe Neo4j execution."""
        params: list[dict[str, Any]] = []

        for name, var in dag.variables.items():
            params.append({
                "query_type": "node",
                "name": name,
                "kind": var.kind.value,
                "domain": var.domain,
                "observed": var.observed,
                "namespace": namespace,
            })

        for (src, tgt), edge in dag.edges.items():
            params.append({
                "query_type": "edge",
                "source": src,
                "target": tgt,
                "weight": edge.weight,
                "confidence": edge.confidence,
                "namespace": namespace,
            })

        return params

    # -- Neo4j  →  DAG -----------------------------------------------------

    def neo4j_to_dag(
        self,
        query_result: Neo4jQueryResult,
        model_name: str = "kg_derived_scm",
    ) -> StructuralCausalModel:
        """Reconstruct a causal DAG from Neo4j query results."""
        scm = StructuralCausalModel(name=model_name)

        # Add variables
        for node in query_result.nodes:
            node_type = node.labels[0].lower() if node.labels else "gene"
            var_kind = _NODE_TYPE_TO_VAR_KIND.get(node_type, VariableKind.GENE)
            name = node.properties.get("name", node.node_id)

            if name not in scm.variables:
                scm.add_variable(
                    name=name,
                    kind=var_kind,
                    domain=node.properties.get("domain", "continuous"),
                    observed=node.properties.get("observed", True),
                )

        # Add edges (only those that form a DAG)
        added_edges: list[tuple[str, str]] = []
        for edge in query_result.edges:
            src_name = self._resolve_node_name(edge.source_id, query_result.nodes)
            tgt_name = self._resolve_node_name(edge.target_id, query_result.nodes)

            if src_name not in scm.variables or tgt_name not in scm.variables:
                continue

            weight = float(edge.properties.get("weight", 1.0))
            confidence = float(edge.properties.get("confidence", 1.0))

            try:
                scm.add_edge(src_name, tgt_name, weight=weight, confidence=confidence)
                added_edges.append((src_name, tgt_name))
            except CausalModelError:
                logger.debug(
                    "Skipping edge %s -> %s (would create cycle)", src_name, tgt_name
                )

        logger.info(
            "Built SCM from Neo4j: %d variables, %d edges",
            len(scm.variables), len(added_edges),
        )
        return scm

    def _resolve_node_name(
        self, node_id: str, nodes: list[Neo4jNodeRecord]
    ) -> str:
        for n in nodes:
            if n.node_id == node_id:
                return n.properties.get("name", node_id)
        return node_id

    # -- Causal annotation of existing edges --------------------------------

    def annotate_causal_edges(
        self,
        graph: nx.DiGraph,
        causal_model: StructuralCausalModel,
    ) -> list[CausalAnnotation]:
        """Annotate knowledge graph edges with causal strength estimates."""
        annotations: list[CausalAnnotation] = []

        for src, tgt, data in graph.edges(data=True):
            edge_type = data.get("edge_type", data.get("type", "unknown"))

            # Check if this edge exists in the causal model
            causal_edge = causal_model.edges.get((src, tgt))

            if causal_edge is not None:
                # Direct causal edge
                # Find confounders: common causes of src and tgt
                confounders = self._find_confounders(causal_model, src, tgt)
                # Find mediators: nodes on directed paths src -> tgt
                mediators = self._find_mediators(causal_model, src, tgt)

                is_direct = len(mediators) == 0
                evidence = (
                    f"Direct causal edge with weight {causal_edge.weight:.3f}, "
                    f"confidence {causal_edge.confidence:.3f}"
                )

                annotations.append(CausalAnnotation(
                    source=src,
                    target=tgt,
                    edge_type=edge_type,
                    causal_strength=causal_edge.weight,
                    confidence=causal_edge.confidence,
                    is_direct_cause=is_direct,
                    confounders=confounders,
                    mediators=mediators,
                    evidence_summary=evidence,
                ))
            elif edge_type in _CAUSAL_EDGE_TYPES:
                # Edge type suggests causality but not in the causal model
                annotations.append(CausalAnnotation(
                    source=src,
                    target=tgt,
                    edge_type=edge_type,
                    causal_strength=0.0,
                    confidence=0.0,
                    is_direct_cause=False,
                    confounders=[],
                    mediators=[],
                    evidence_summary="Edge type suggests causality; not validated by causal model",
                ))

        return annotations

    def _find_confounders(
        self, model: StructuralCausalModel, src: str, tgt: str
    ) -> list[str]:
        """Find common causes of src and tgt in the causal model."""
        graph = model.graph
        if src not in graph or tgt not in graph:
            return []
        anc_src = nx.ancestors(graph, src) if src in graph else set()
        anc_tgt = nx.ancestors(graph, tgt) if tgt in graph else set()
        common = anc_src & anc_tgt
        return sorted(common)

    def _find_mediators(
        self, model: StructuralCausalModel, src: str, tgt: str
    ) -> list[str]:
        """Find nodes on directed paths from src to tgt."""
        graph = model.graph
        mediators: set[str] = set()
        try:
            for path in nx.all_simple_paths(graph, src, tgt, cutoff=self.max_path_length):
                mediators |= set(path[1:-1])
        except (nx.NetworkXError, nx.NodeNotFound):
            pass
        return sorted(mediators)

    # -- Causal path discovery ---------------------------------------------

    def find_causal_paths(
        self,
        source: str,
        target: str,
        graph: nx.DiGraph,
        causal_model: Optional[StructuralCausalModel] = None,
        min_confidence: Optional[float] = None,
    ) -> list[CausalPath]:
        """Find and score causal paths between two nodes."""
        if source not in graph or target not in graph:
            return []

        min_conf = min_confidence or self.min_causal_confidence
        paths: list[CausalPath] = []

        try:
            all_paths = list(nx.all_simple_paths(
                graph, source, target, cutoff=self.max_path_length
            ))
        except nx.NetworkXError:
            return []

        for path in all_paths:
            edges = [(path[i], path[i + 1]) for i in range(len(path) - 1)]
            edge_types: list[str] = []
            total_effect = 1.0
            min_edge_confidence = 1.0
            bottleneck = None
            bottleneck_val = float("inf")

            for src_node, tgt_node in edges:
                edge_data = graph.get_edge_data(src_node, tgt_node, default={})
                et = edge_data.get("edge_type", edge_data.get("type", "unknown"))
                edge_types.append(et)

                # Get causal weight/confidence
                weight = float(edge_data.get("weight", 1.0))
                conf = float(edge_data.get("confidence", 1.0))

                # Also check causal model
                if causal_model is not None:
                    causal_edge = causal_model.edges.get((src_node, tgt_node))
                    if causal_edge:
                        weight = causal_edge.weight
                        conf = causal_edge.confidence

                total_effect *= weight
                if conf < min_edge_confidence:
                    min_edge_confidence = conf

                if abs(weight) < bottleneck_val:
                    bottleneck_val = abs(weight)
                    bottleneck = (src_node, tgt_node)

            if min_edge_confidence < min_conf:
                continue

            # Check front-door eligibility
            is_front_door = False
            if causal_model is not None and len(path) > 2:
                mediators = set(path[1:-1])
                fd_set = causal_model._find_frontdoor_set(source, target)
                if fd_set is not None and mediators <= fd_set:
                    is_front_door = True

            paths.append(CausalPath(
                nodes=path,
                edges=edges,
                total_effect=total_effect,
                path_confidence=min_edge_confidence,
                edge_types=edge_types,
                bottleneck_edge=bottleneck,
                is_front_door=is_front_door,
            ))

        # Sort by |total_effect| * confidence
        paths.sort(
            key=lambda p: abs(p.total_effect) * p.path_confidence,
            reverse=True,
        )
        return paths

    # -- Overlay causal structure on molecular network ---------------------

    def overlay_causal_structure(
        self,
        molecular_graph: nx.DiGraph,
        causal_model: StructuralCausalModel,
    ) -> nx.DiGraph:
        """Annotate a molecular interaction network with causal information."""
        enriched = molecular_graph.copy()

        for src, tgt, data in enriched.edges(data=True):
            causal_edge = causal_model.edges.get((src, tgt))
            if causal_edge:
                data["causal_weight"] = causal_edge.weight
                data["causal_confidence"] = causal_edge.confidence
                data["is_causal"] = True
            else:
                data["causal_weight"] = 0.0
                data["causal_confidence"] = 0.0
                data["is_causal"] = False

        for node in enriched.nodes():
            var = causal_model.variables.get(node)
            if var:
                enriched.nodes[node]["causal_kind"] = var.kind.value
                enriched.nodes[node]["in_causal_model"] = True
            else:
                enriched.nodes[node]["in_causal_model"] = False

        return enriched

    def identify_interventionable_nodes(
        self,
        graph: nx.DiGraph,
        causal_model: StructuralCausalModel,
        target: str,
    ) -> list[dict[str, Any]]:
        """Identify nodes that, if intervened upon, could affect the target."""
        if target not in causal_model.graph:
            return []

        ancestors = causal_model.ancestors(target)
        results: list[dict[str, Any]] = []

        for node in ancestors:
            var = causal_model.variables.get(node)
            if var is None:
                continue

            # Compute estimated effect on target
            paths = self.find_causal_paths(node, target, causal_model.graph, causal_model)
            if not paths:
                continue

            max_effect = max(abs(p.total_effect) for p in paths)
            max_confidence = max(p.path_confidence for p in paths)

            results.append({
                "node": node,
                "kind": var.kind.value,
                "estimated_effect": max_effect,
                "confidence": max_confidence,
                "n_paths": len(paths),
                "druggable": var.kind == VariableKind.DRUG or var.kind == VariableKind.GENE,
            })

        results.sort(key=lambda r: abs(r["estimated_effect"]) * r["confidence"], reverse=True)
        return results
