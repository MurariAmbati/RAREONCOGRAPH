"""
Graph validation for the RareOncoGraph knowledge graph.

Validates schema conformance, orphan nodes, cycle detection in hierarchies,
property type checking, edge constraint validation, and missing required properties.
"""

from __future__ import annotations

import logging
from collections import defaultdict, deque
from dataclasses import dataclass, field
from enum import Enum, unique
from typing import Any

from rareoncograph.constants import EdgeType, NodeType
from rareoncograph.types import GraphEdge, GraphNode
from rareoncograph.graph_builder.schema import GraphSchema

logger = logging.getLogger(__name__)


@unique
class ValidationSeverity(str, Enum):
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


@dataclass
class ValidationIssue:
    """A single validation issue found in the graph."""
    severity: ValidationSeverity
    category: str
    message: str
    node_id: str = ""
    edge_id: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        loc = self.node_id or self.edge_id or "graph"
        return f"[{self.severity.value}] {self.category} ({loc}): {self.message}"


# Hierarchical edge types that should not contain cycles
_HIERARCHY_EDGES = frozenset({EdgeType.IS_A, EdgeType.SUBTYPE_OF, EdgeType.PART_OF})


class GraphValidator:
    """
    Comprehensive graph validator that checks schema conformance, referential
    integrity, hierarchy acyclicity, and completeness.
    """

    def __init__(self, schema: GraphSchema) -> None:
        self._schema = schema

    def validate_graph(
        self,
        nodes: list[GraphNode],
        edges: list[GraphEdge],
    ) -> list[str]:
        """Run all validations, returning a list of human-readable error strings."""
        issues = self.full_validation(nodes, edges)
        return [str(issue) for issue in issues if issue.severity == ValidationSeverity.ERROR]

    def full_validation(
        self,
        nodes: list[GraphNode],
        edges: list[GraphEdge],
    ) -> list[ValidationIssue]:
        """Run all validations, returning full list of issues including warnings."""
        issues: list[ValidationIssue] = []
        node_map = {n.node_id: n for n in nodes}

        issues.extend(self._validate_node_schemas(nodes))
        issues.extend(self._validate_edge_schemas(edges, node_map))
        issues.extend(self._detect_orphan_nodes(nodes, edges))
        issues.extend(self._detect_hierarchy_cycles(edges, node_map))
        issues.extend(self._validate_edge_constraints(edges, node_map))
        issues.extend(self._check_missing_required_properties(nodes))
        issues.extend(self._check_graph_connectivity(nodes, edges))

        error_count = sum(1 for i in issues if i.severity == ValidationSeverity.ERROR)
        warn_count = sum(1 for i in issues if i.severity == ValidationSeverity.WARNING)
        logger.info(
            "Validation complete: %d errors, %d warnings, %d info",
            error_count, warn_count, len(issues) - error_count - warn_count,
        )
        return issues

    # -- Schema conformance --------------------------------------------------

    def _validate_node_schemas(self, nodes: list[GraphNode]) -> list[ValidationIssue]:
        issues = []
        for node in nodes:
            try:
                errors = self._schema.validate_node_properties(node.node_type, node.properties)
                for err in errors:
                    issues.append(ValidationIssue(
                        severity=ValidationSeverity.ERROR,
                        category="schema_conformance",
                        message=err,
                        node_id=node.node_id,
                    ))
            except Exception as exc:
                issues.append(ValidationIssue(
                    severity=ValidationSeverity.ERROR,
                    category="schema_conformance",
                    message=f"Schema validation error: {exc}",
                    node_id=node.node_id,
                ))
        return issues

    def _validate_edge_schemas(
        self,
        edges: list[GraphEdge],
        node_map: dict[str, GraphNode],
    ) -> list[ValidationIssue]:
        issues = []
        for edge in edges:
            src_node = node_map.get(edge.source_id)
            tgt_node = node_map.get(edge.target_id)

            if src_node is None:
                issues.append(ValidationIssue(
                    severity=ValidationSeverity.ERROR,
                    category="referential_integrity",
                    message=f"Edge source node '{edge.source_id}' not found",
                    edge_id=edge.edge_id or "",
                ))
                continue
            if tgt_node is None:
                issues.append(ValidationIssue(
                    severity=ValidationSeverity.ERROR,
                    category="referential_integrity",
                    message=f"Edge target node '{edge.target_id}' not found",
                    edge_id=edge.edge_id or "",
                ))
                continue

            errors = self._schema.validate_edge(
                edge.edge_type, src_node.node_type, tgt_node.node_type, edge.properties,
            )
            for err in errors:
                issues.append(ValidationIssue(
                    severity=ValidationSeverity.ERROR,
                    category="edge_schema",
                    message=err,
                    edge_id=edge.edge_id or "",
                ))
        return issues

    # -- Orphan detection ----------------------------------------------------

    def _detect_orphan_nodes(
        self,
        nodes: list[GraphNode],
        edges: list[GraphEdge],
    ) -> list[ValidationIssue]:
        """Detect nodes that are not connected to any edge."""
        connected: set[str] = set()
        for edge in edges:
            connected.add(edge.source_id)
            connected.add(edge.target_id)

        issues = []
        for node in nodes:
            if node.node_id not in connected:
                issues.append(ValidationIssue(
                    severity=ValidationSeverity.WARNING,
                    category="orphan_node",
                    message=f"Orphan node: {node.node_type.value} '{node.label}' has no edges",
                    node_id=node.node_id,
                ))
        return issues

    # -- Cycle detection in hierarchies --------------------------------------

    def _detect_hierarchy_cycles(
        self,
        edges: list[GraphEdge],
        node_map: dict[str, GraphNode],
    ) -> list[ValidationIssue]:
        """Detect cycles in hierarchical (IS_A, SUBTYPE_OF, PART_OF) edges."""
        adj: dict[str, list[str]] = defaultdict(list)
        hierarchy_nodes: set[str] = set()
        for edge in edges:
            if edge.edge_type in _HIERARCHY_EDGES:
                adj[edge.source_id].append(edge.target_id)
                hierarchy_nodes.add(edge.source_id)
                hierarchy_nodes.add(edge.target_id)

        if not hierarchy_nodes:
            return []

        # DFS-based cycle detection
        WHITE, GRAY, BLACK = 0, 1, 2
        color: dict[str, int] = {n: WHITE for n in hierarchy_nodes}
        cycles_found: list[list[str]] = []

        def dfs(u: str, path: list[str]) -> None:
            color[u] = GRAY
            path.append(u)
            for v in adj.get(u, []):
                if v not in color:
                    continue
                if color[v] == GRAY:
                    cycle_start = path.index(v)
                    cycles_found.append(list(path[cycle_start:]))
                elif color[v] == WHITE:
                    dfs(v, path)
            path.pop()
            color[u] = BLACK

        for n in hierarchy_nodes:
            if color.get(n) == WHITE:
                dfs(n, [])

        issues = []
        for cycle in cycles_found:
            labels = []
            for nid in cycle:
                node = node_map.get(nid)
                labels.append(node.label if node else nid)
            issues.append(ValidationIssue(
                severity=ValidationSeverity.ERROR,
                category="hierarchy_cycle",
                message=f"Cycle detected in hierarchy: {' -> '.join(labels)}",
                details={"cycle_node_ids": cycle},
            ))
        return issues

    # -- Edge constraint validation ------------------------------------------

    def _validate_edge_constraints(
        self,
        edges: list[GraphEdge],
        node_map: dict[str, GraphNode],
    ) -> list[ValidationIssue]:
        """Validate additional edge constraints beyond schema type pairs."""
        issues = []
        for edge in edges:
            # Self-loop check
            if edge.source_id == edge.target_id:
                issues.append(ValidationIssue(
                    severity=ValidationSeverity.WARNING,
                    category="self_loop",
                    message=f"Self-loop detected on {edge.edge_type.value}",
                    edge_id=edge.edge_id or "",
                    node_id=edge.source_id,
                ))

            # Weight bounds
            if edge.weight < 0.0 or edge.weight > 1.0:
                issues.append(ValidationIssue(
                    severity=ValidationSeverity.ERROR,
                    category="weight_bounds",
                    message=f"Edge weight {edge.weight:.3f} outside [0, 1]",
                    edge_id=edge.edge_id or "",
                ))

            # Evidence requirement
            try:
                es = self._schema.get_edge_schema(edge.edge_type)
                if es.requires_evidence and edge.evidence_count == 0:
                    issues.append(ValidationIssue(
                        severity=ValidationSeverity.WARNING,
                        category="missing_evidence",
                        message=(
                            f"Edge {edge.edge_type.value} requires evidence "
                            f"but evidence_count=0"
                        ),
                        edge_id=edge.edge_id or "",
                    ))
            except Exception:
                pass

        return issues

    # -- Missing required properties -----------------------------------------

    def _check_missing_required_properties(
        self, nodes: list[GraphNode],
    ) -> list[ValidationIssue]:
        """Check each node for missing required properties per schema."""
        issues = []
        for node in nodes:
            try:
                ns = self._schema.get_node_schema(node.node_type)
            except Exception:
                issues.append(ValidationIssue(
                    severity=ValidationSeverity.ERROR,
                    category="unknown_type",
                    message=f"Unknown node type: {node.node_type}",
                    node_id=node.node_id,
                ))
                continue

            for prop_name in ns.required_properties:
                val = node.properties.get(prop_name)
                if val is None or (isinstance(val, str) and not val.strip()):
                    issues.append(ValidationIssue(
                        severity=ValidationSeverity.ERROR,
                        category="missing_required",
                        message=f"Missing required property '{prop_name}'",
                        node_id=node.node_id,
                    ))
        return issues

    # -- Connectivity --------------------------------------------------------

    def _check_graph_connectivity(
        self,
        nodes: list[GraphNode],
        edges: list[GraphEdge],
    ) -> list[ValidationIssue]:
        """Report on graph connectivity statistics."""
        if not nodes:
            return []

        adj: dict[str, set[str]] = defaultdict(set)
        for edge in edges:
            adj[edge.source_id].add(edge.target_id)
            adj[edge.target_id].add(edge.source_id)

        all_ids = {n.node_id for n in nodes}
        visited: set[str] = set()
        component_count = 0

        for start in all_ids:
            if start in visited:
                continue
            component_count += 1
            queue = deque([start])
            while queue:
                current = queue.popleft()
                if current in visited:
                    continue
                visited.add(current)
                for neighbor in adj.get(current, set()):
                    if neighbor not in visited and neighbor in all_ids:
                        queue.append(neighbor)

        issues = []
        if component_count > 1:
            issues.append(ValidationIssue(
                severity=ValidationSeverity.WARNING,
                category="connectivity",
                message=f"Graph has {component_count} connected components",
                details={"component_count": component_count},
            ))
        elif component_count == 1:
            issues.append(ValidationIssue(
                severity=ValidationSeverity.INFO,
                category="connectivity",
                message="Graph is fully connected (1 component)",
            ))
        return issues

    # -- Convenience ---------------------------------------------------------

    def validate_single_node(self, node: GraphNode) -> list[ValidationIssue]:
        """Validate a single node against schema."""
        return self._validate_node_schemas([node]) + self._check_missing_required_properties([node])

    def validate_single_edge(
        self, edge: GraphEdge, node_map: dict[str, GraphNode],
    ) -> list[ValidationIssue]:
        """Validate a single edge against schema."""
        return self._validate_edge_schemas([edge], node_map) + self._validate_edge_constraints([edge], node_map)
