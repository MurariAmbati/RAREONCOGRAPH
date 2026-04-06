"""
Edge type registry with allowed source→target pairs, properties,
directionality, weight computation rules, and evidence requirements.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from rareoncograph.constants import DataSource, EdgeType, EvidenceTier, NodeType
from rareoncograph.exceptions import EdgeCreationError, GraphSchemaError
from rareoncograph.graph_builder.schema import EdgeSchema, GraphSchema, PropertyDefinition, PropertyType

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Weight computation helpers
# ---------------------------------------------------------------------------

def _evidence_count_weight(properties: dict[str, Any]) -> float:
    """Weight based on the number of supporting evidence items (log-scaled)."""
    count = properties.get("evidence_count", 0)
    if count <= 0:
        return 0.1
    return min(1.0, 0.1 + 0.9 * math.log1p(count) / math.log1p(50))


def _similarity_weight(properties: dict[str, Any]) -> float:
    """Weight is the raw similarity score clamped to [0, 1]."""
    score = properties.get("weight", 0.0)
    return max(0.0, min(1.0, float(score)))


def _tier_weight(properties: dict[str, Any]) -> float:
    """Weight derived from the evidence tier ranking."""
    tier_weights = {
        EvidenceTier.CURATED_DIRECT.value: 1.0,
        EvidenceTier.CURATED_TRANSFERRED.value: 0.85,
        EvidenceTier.LITERATURE_DIRECT.value: 0.7,
        EvidenceTier.LITERATURE_DONOR.value: 0.55,
        EvidenceTier.MECHANISTIC.value: 0.4,
        EvidenceTier.PRECLINICAL_DIRECT.value: 0.35,
        EvidenceTier.PRECLINICAL_ANALOG.value: 0.25,
        EvidenceTier.COMPUTATIONAL.value: 0.15,
        EvidenceTier.INSUFFICIENT.value: 0.05,
    }
    tier = properties.get("evidence_tier", "")
    return tier_weights.get(tier, 0.1)


def _constant_weight(properties: dict[str, Any]) -> float:
    return 1.0


def _binary_weight(properties: dict[str, Any]) -> float:
    """Returns 1.0 if edge exists, useful for structural edges."""
    return 1.0


WeightFunction = Callable[[dict[str, Any]], float]


# ---------------------------------------------------------------------------
# Edge type definition
# ---------------------------------------------------------------------------

@dataclass
class EdgeTypeDefinition:
    """Complete definition of an edge type with validation and weight logic."""
    edge_type: EdgeType
    schema: EdgeSchema
    weight_fn: WeightFunction = _constant_weight
    min_evidence_count: int = 0
    description: str = ""

    @property
    def allowed_pairs(self) -> list[tuple[NodeType, NodeType]]:
        return self.schema.allowed_pairs

    @property
    def directed(self) -> bool:
        return self.schema.directed

    @property
    def requires_evidence(self) -> bool:
        return self.schema.requires_evidence

    def is_valid_pair(self, source_type: NodeType, target_type: NodeType) -> bool:
        return (source_type, target_type) in self.schema.allowed_pairs

    def compute_weight(self, properties: dict[str, Any]) -> float:
        return self.weight_fn(properties)

    def validate_edge(self, source_type: NodeType, target_type: NodeType,
                      properties: dict[str, Any] | None = None) -> list[str]:
        errors: list[str] = []
        if not self.is_valid_pair(source_type, target_type):
            allowed = ", ".join(f"{s.value}->{t.value}" for s, t in self.allowed_pairs)
            errors.append(
                f"{self.edge_type.value}: {source_type.value}->{target_type.value} "
                f"not in allowed pairs [{allowed}]"
            )
        if self.requires_evidence and properties:
            ev_count = properties.get("evidence_count", 0)
            if ev_count < self.min_evidence_count:
                errors.append(
                    f"{self.edge_type.value}: requires at least {self.min_evidence_count} "
                    f"evidence items, got {ev_count}"
                )
        if properties:
            for key, val in properties.items():
                if key in self.schema.properties:
                    prop_def = self.schema.properties[key]
                    if not prop_def.validate_value(val):
                        errors.append(
                            f"Invalid property '{key}' on edge {self.edge_type.value}: "
                            f"expected {prop_def.prop_type.value}"
                        )
        return errors


# ---------------------------------------------------------------------------
# Edge merge rules
# ---------------------------------------------------------------------------

@dataclass
class EdgeMergeRule:
    """How to merge duplicate edges."""
    weight_strategy: str = "max"  # max, min, average, sum
    evidence_strategy: str = "sum"  # sum, max
    source_strategy: str = "union"  # union, keep_first
    property_strategy: str = "update"  # update, keep_first

    def merge_weights(self, existing: float, incoming: float) -> float:
        if self.weight_strategy == "max":
            return max(existing, incoming)
        if self.weight_strategy == "min":
            return min(existing, incoming)
        if self.weight_strategy == "average":
            return (existing + incoming) / 2.0
        if self.weight_strategy == "sum":
            return min(1.0, existing + incoming)
        return incoming

    def merge_evidence_counts(self, existing: int, incoming: int) -> int:
        if self.evidence_strategy == "sum":
            return existing + incoming
        return max(existing, incoming)

    def merge_sources(self, existing: list[str], incoming: list[str]) -> list[str]:
        if self.source_strategy == "union":
            seen = set(existing)
            result = list(existing)
            for s in incoming:
                if s not in seen:
                    seen.add(s)
                    result.append(s)
            return result
        return existing

    def merge_properties(self, existing: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
        if self.property_strategy == "keep_first":
            merged = dict(existing)
            for k, v in incoming.items():
                if k not in merged:
                    merged[k] = v
            return merged
        # update strategy
        merged = dict(existing)
        merged.update(incoming)
        return merged


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

# Mapping from edge type to weight function
_WEIGHT_FN_MAP: dict[EdgeType, WeightFunction] = {
    # Ontology edges: structural, constant weight
    EdgeType.IS_A: _binary_weight,
    EdgeType.PART_OF: _binary_weight,
    EdgeType.SAME_FAMILY_AS: _binary_weight,
    EdgeType.SUBTYPE_OF: _binary_weight,
    EdgeType.MAPS_TO: _binary_weight,
    EdgeType.HAS_ALIAS: _binary_weight,
    # Molecular: evidence-based
    EdgeType.HARBORS: _evidence_count_weight,
    EdgeType.ACTIVATES: _evidence_count_weight,
    EdgeType.SUPPRESSES: _evidence_count_weight,
    EdgeType.AMPLIFIES: _evidence_count_weight,
    EdgeType.DELETES: _evidence_count_weight,
    EdgeType.FUSES_WITH: _evidence_count_weight,
    EdgeType.CO_OCCURS_WITH: _evidence_count_weight,
    EdgeType.MUTUALLY_EXCLUSIVE_WITH: _evidence_count_weight,
    EdgeType.MEMBER_OF: _binary_weight,
    EdgeType.INTERACTS_WITH: _evidence_count_weight,
    EdgeType.REGULATES: _evidence_count_weight,
    EdgeType.EXPRESSED_IN: _evidence_count_weight,
    # Evidence
    EdgeType.SUPPORTS: _tier_weight,
    EdgeType.CONTRADICTS: _tier_weight,
    EdgeType.REPORTED_IN: _binary_weight,
    EdgeType.STUDIED_IN: _binary_weight,
    EdgeType.CURATED_BY: _binary_weight,
    # Clinical
    EdgeType.SENSITIVE_TO: _tier_weight,
    EdgeType.RESISTANT_TO: _tier_weight,
    EdgeType.PROGNOSTIC_IN: _tier_weight,
    EdgeType.DIAGNOSTIC_FOR: _tier_weight,
    EdgeType.TREATED_WITH: _evidence_count_weight,
    EdgeType.ENROLLED_IN: _binary_weight,
    # Preclinical
    EdgeType.MODELED_BY: _evidence_count_weight,
    EdgeType.DEPENDENT_ON: _evidence_count_weight,
    EdgeType.VULNERABLE_TO: _evidence_count_weight,
    # Similarity
    EdgeType.SIMILAR_TO: _similarity_weight,
    EdgeType.HISTOLOGY_SIMILAR: _similarity_weight,
    EdgeType.PATHWAY_SIMILAR: _similarity_weight,
    EdgeType.LINEAGE_SIMILAR: _similarity_weight,
    EdgeType.BIOMARKER_SIMILAR: _similarity_weight,
    EdgeType.CELL_STATE_SIMILAR: _similarity_weight,
    EdgeType.EVIDENCE_TOPOLOGY_SIMILAR: _similarity_weight,
    # Case relations
    EdgeType.DIAGNOSED_AS: _binary_weight,
    EdgeType.LOCATED_AT: _binary_weight,
    EdgeType.IN_AGE_GROUP: _binary_weight,
    EdgeType.HAS_BIOMARKER: _binary_weight,
    EdgeType.HAS_EXPRESSION: _binary_weight,
    EdgeType.HAS_TREATMENT: _binary_weight,
    EdgeType.MISSING_DATA: _binary_weight,
    # Transfer
    EdgeType.DONOR_FOR: _similarity_weight,
    EdgeType.TRANSFERS_TO: _similarity_weight,
}

_DEFAULT_EDGE_MERGE = EdgeMergeRule()

_EVIDENCE_EDGE_TYPES = frozenset({
    EdgeType.SUPPORTS, EdgeType.CONTRADICTS,
    EdgeType.SENSITIVE_TO, EdgeType.RESISTANT_TO,
    EdgeType.PROGNOSTIC_IN, EdgeType.DIAGNOSTIC_FOR,
})


class EdgeTypeRegistry:
    """
    Registry of all edge types with allowed source/target pairs,
    weight computation, merge rules, and validation.
    """

    def __init__(self, schema: GraphSchema | None = None) -> None:
        self._schema = schema or GraphSchema()
        self._definitions: dict[EdgeType, EdgeTypeDefinition] = {}
        self._merge_rules: dict[EdgeType, EdgeMergeRule] = {}
        self._register_defaults()

    def _register_defaults(self) -> None:
        for et in self._schema.edge_types:
            edge_schema = self._schema.get_edge_schema(et)
            weight_fn = _WEIGHT_FN_MAP.get(et, _constant_weight)
            min_ev = 1 if et in _EVIDENCE_EDGE_TYPES else 0
            self._definitions[et] = EdgeTypeDefinition(
                edge_type=et,
                schema=edge_schema,
                weight_fn=weight_fn,
                min_evidence_count=min_ev,
                description=edge_schema.description,
            )
            if et in _EVIDENCE_EDGE_TYPES:
                self._merge_rules[et] = EdgeMergeRule(
                    weight_strategy="max",
                    evidence_strategy="sum",
                    source_strategy="union",
                    property_strategy="update",
                )
            else:
                self._merge_rules[et] = _DEFAULT_EDGE_MERGE

    # -- Public API ----------------------------------------------------------

    def get_definition(self, edge_type: EdgeType) -> EdgeTypeDefinition:
        if edge_type not in self._definitions:
            raise GraphSchemaError(f"No definition for edge type: {edge_type}")
        return self._definitions[edge_type]

    def get_merge_rule(self, edge_type: EdgeType) -> EdgeMergeRule:
        return self._merge_rules.get(edge_type, _DEFAULT_EDGE_MERGE)

    def register(self, definition: EdgeTypeDefinition,
                 merge_rule: EdgeMergeRule | None = None) -> None:
        self._definitions[definition.edge_type] = definition
        if merge_rule:
            self._merge_rules[definition.edge_type] = merge_rule
        logger.info("Registered edge type: %s", definition.edge_type.value)

    def validate_edge(self, edge_type: EdgeType, source_type: NodeType,
                      target_type: NodeType, properties: dict[str, Any] | None = None) -> list[str]:
        defn = self.get_definition(edge_type)
        return defn.validate_edge(source_type, target_type, properties)

    def compute_weight(self, edge_type: EdgeType, properties: dict[str, Any]) -> float:
        defn = self.get_definition(edge_type)
        return defn.compute_weight(properties)

    def is_valid_pair(self, edge_type: EdgeType, source_type: NodeType,
                      target_type: NodeType) -> bool:
        defn = self.get_definition(edge_type)
        return defn.is_valid_pair(source_type, target_type)

    def allowed_pairs_for(self, edge_type: EdgeType) -> list[tuple[NodeType, NodeType]]:
        return self.get_definition(edge_type).allowed_pairs

    def edges_from_type(self, node_type: NodeType) -> list[EdgeType]:
        """Get all edge types that can originate from the given node type."""
        result = []
        for et, defn in self._definitions.items():
            for src, _ in defn.allowed_pairs:
                if src == node_type:
                    result.append(et)
                    break
        return result

    def edges_to_type(self, node_type: NodeType) -> list[EdgeType]:
        """Get all edge types that can target the given node type."""
        result = []
        for et, defn in self._definitions.items():
            for _, tgt in defn.allowed_pairs:
                if tgt == node_type:
                    result.append(et)
                    break
        return result

    def merge_edge_properties(self, edge_type: EdgeType,
                              existing: dict[str, Any],
                              incoming: dict[str, Any]) -> dict[str, Any]:
        """Merge two edge property dicts."""
        rule = self.get_merge_rule(edge_type)
        merged = rule.merge_properties(
            {k: v for k, v in existing.items() if k not in ("weight", "evidence_count", "sources")},
            {k: v for k, v in incoming.items() if k not in ("weight", "evidence_count", "sources")},
        )
        merged["weight"] = rule.merge_weights(
            existing.get("weight", 0.0), incoming.get("weight", 0.0),
        )
        merged["evidence_count"] = rule.merge_evidence_counts(
            existing.get("evidence_count", 0), incoming.get("evidence_count", 0),
        )
        merged["sources"] = rule.merge_sources(
            existing.get("sources", []), incoming.get("sources", []),
        )
        return merged

    @property
    def all_types(self) -> list[EdgeType]:
        return list(self._definitions.keys())

    def summary(self) -> dict[str, Any]:
        return {
            et.value: {
                "directed": defn.directed,
                "requires_evidence": defn.requires_evidence,
                "pairs_count": len(defn.allowed_pairs),
                "min_evidence_count": defn.min_evidence_count,
            }
            for et, defn in self._definitions.items()
        }
