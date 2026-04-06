"""
Node type registry with property definitions, validation, ID generation,
and merge rules for the RareOncoGraph knowledge graph.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Optional

from rareoncograph.constants import DataSource, NodeType
from rareoncograph.exceptions import GraphSchemaError
from rareoncograph.graph_builder.schema import GraphSchema, NodeSchema, PropertyType

logger = logging.getLogger(__name__)


@dataclass
class MergeRule:
    """Defines how to merge two values for the same property during deduplication."""
    strategy: str = "keep_latest"  # keep_first, keep_latest, union, max, min, average, concatenate
    priority_sources: tuple[str, ...] = ()  # Ordered by priority (highest first)
    separator: str = "; "  # For concatenate strategy

    def merge(self, existing: Any, incoming: Any,
              existing_source: str = "", incoming_source: str = "") -> Any:
        """Merge two values according to this rule's strategy."""
        if existing is None:
            return incoming
        if incoming is None:
            return existing

        if self.priority_sources:
            existing_rank = self._source_rank(existing_source)
            incoming_rank = self._source_rank(incoming_source)
            if incoming_rank < existing_rank:
                return incoming
            if existing_rank < incoming_rank:
                return existing

        if self.strategy == "keep_first":
            return existing
        if self.strategy == "keep_latest":
            return incoming
        if self.strategy == "union":
            return self._union(existing, incoming)
        if self.strategy == "max":
            return max(existing, incoming)
        if self.strategy == "min":
            return min(existing, incoming)
        if self.strategy == "average":
            return (existing + incoming) / 2.0
        if self.strategy == "concatenate":
            return f"{existing}{self.separator}{incoming}"
        return incoming

    def _source_rank(self, source: str) -> int:
        try:
            return self.priority_sources.index(source)
        except ValueError:
            return len(self.priority_sources)

    @staticmethod
    def _union(a: Any, b: Any) -> Any:
        if isinstance(a, list) and isinstance(b, list):
            seen = set()
            result = []
            for item in a + b:
                key = str(item)
                if key not in seen:
                    seen.add(key)
                    result.append(item)
            return result
        if isinstance(a, set) and isinstance(b, set):
            return a | b
        return b


@dataclass
class NodeTypeDefinition:
    """Complete definition of a node type including merge rules."""
    node_type: NodeType
    schema: NodeSchema
    merge_rules: dict[str, MergeRule] = field(default_factory=dict)
    id_prefix: str = ""
    normalize_label: bool = True

    def generate_node_id(self, properties: dict[str, Any]) -> str:
        """Generate a deterministic node ID from the schema's id_fields."""
        parts = [self.node_type.value]
        for f in self.schema.id_fields:
            val = properties.get(f, "")
            if val is None:
                val = ""
            parts.append(str(val))
        raw = "|".join(parts)
        if self.normalize_label:
            raw = self._normalize(raw)
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
        prefix = self.id_prefix or self.node_type.value[:3].upper()
        return f"{prefix}_{digest}"

    @staticmethod
    def _normalize(text: str) -> str:
        text = text.lower().strip()
        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"[^\w\s|]", "", text)
        return text

    def get_merge_rule(self, property_name: str) -> MergeRule:
        return self.merge_rules.get(property_name, MergeRule(strategy="keep_latest"))


# ---------------------------------------------------------------------------
# Default merge rules per node type
# ---------------------------------------------------------------------------

_CURATED_SOURCES = (
    DataSource.CIVIC.value, DataSource.CLINGEN.value,
    DataSource.CLINVAR.value, DataSource.NCIT.value,
    DataSource.ONCOTREE.value,
)

_LIST_UNION = MergeRule(strategy="union")
_KEEP_CURATED = MergeRule(strategy="keep_latest", priority_sources=_CURATED_SOURCES)
_MAX_RULE = MergeRule(strategy="max")
_AVG_RULE = MergeRule(strategy="average")

_DISEASE_MERGE: dict[str, MergeRule] = {
    "label": _KEEP_CURATED,
    "aliases": _LIST_UNION,
    "sources": _LIST_UNION,
    "is_rare": MergeRule(strategy="keep_first"),
    "incidence_per_100k": _AVG_RULE,
    "description": MergeRule(strategy="concatenate"),
    "embedding": MergeRule(strategy="keep_latest"),
}

_GENE_MERGE: dict[str, MergeRule] = {
    "aliases": _LIST_UNION,
    "sources": _LIST_UNION,
    "is_oncogene": _MAX_RULE,
    "is_tumor_suppressor": _MAX_RULE,
    "embedding": MergeRule(strategy="keep_latest"),
}

_VARIANT_MERGE: dict[str, MergeRule] = {
    "sources": _LIST_UNION,
    "allele_frequency": _AVG_RULE,
    "embedding": MergeRule(strategy="keep_latest"),
}

_PAPER_MERGE: dict[str, MergeRule] = {
    "sources": _LIST_UNION,
    "mesh_terms": _LIST_UNION,
    "citation_count": _MAX_RULE,
    "relevance_score": _MAX_RULE,
}

_EVIDENCE_MERGE: dict[str, MergeRule] = {
    "sources": _LIST_UNION,
    "drugs": _LIST_UNION,
    "pubmed_ids": _LIST_UNION,
    "rating": _MAX_RULE,
}


class NodeTypeRegistry:
    """
    Registry of all node types with their definitions, validation logic,
    ID generation strategies, and merge behaviour for deduplication.
    """

    def __init__(self, schema: GraphSchema | None = None) -> None:
        self._schema = schema or GraphSchema()
        self._definitions: dict[NodeType, NodeTypeDefinition] = {}
        self._id_cache: dict[str, str] = {}
        self._register_defaults()

    def _register_defaults(self) -> None:
        """Register built-in node type definitions."""
        type_configs: list[tuple[NodeType, str, dict[str, MergeRule]]] = [
            (NodeType.DISEASE, "DIS", _DISEASE_MERGE),
            (NodeType.GENE, "GEN", _GENE_MERGE),
            (NodeType.VARIANT, "VAR", _VARIANT_MERGE),
            (NodeType.FUSION, "FUS", {}),
            (NodeType.COPY_NUMBER_EVENT, "CNV", {}),
            (NodeType.EXPRESSION_PROGRAM, "EXP", {}),
            (NodeType.PATHWAY, "PTH", {}),
            (NodeType.DRUG, "DRG", {"aliases": _LIST_UNION, "sources": _LIST_UNION, "targets": _LIST_UNION}),
            (NodeType.CELL_LINE, "CLN", {"sources": _LIST_UNION}),
            (NodeType.CASE, "CAS", {}),
            (NodeType.CLINICAL_TRIAL, "TRL", {"conditions": _LIST_UNION, "interventions": _LIST_UNION, "sources": _LIST_UNION}),
            (NodeType.PAPER, "PUB", _PAPER_MERGE),
            (NodeType.EVIDENCE_STATEMENT, "EVD", _EVIDENCE_MERGE),
            (NodeType.HISTOLOGY, "HIS", {}),
            (NodeType.ANATOMICAL_SITE, "SIT", {}),
            (NodeType.AGE_GROUP, "AGE", {}),
            (NodeType.DEPENDENCY, "DEP", {}),
            (NodeType.ONTOLOGY_TERM, "ONT", {"synonyms": _LIST_UNION, "children_codes": _LIST_UNION}),
            (NodeType.ALIAS, "ALS", {}),
            (NodeType.PROTEIN, "PRO", {}),
            (NodeType.COHORT, "COH", {"sources": _LIST_UNION}),
            (NodeType.SAMPLE, "SMP", {}),
            (NodeType.CELL_STATE_PROGRAM, "CSP", {"genes": _LIST_UNION}),
            (NodeType.TREATMENT_CONTEXT, "TXC", {"drugs": _LIST_UNION}),
        ]
        for nt, prefix, merge_rules in type_configs:
            node_schema = self._schema.get_node_schema(nt)
            self._definitions[nt] = NodeTypeDefinition(
                node_type=nt,
                schema=node_schema,
                merge_rules=merge_rules,
                id_prefix=prefix,
            )

    # -- Public API ----------------------------------------------------------

    def get_definition(self, node_type: NodeType) -> NodeTypeDefinition:
        if node_type not in self._definitions:
            raise GraphSchemaError(f"No definition for node type: {node_type}")
        return self._definitions[node_type]

    def register(self, definition: NodeTypeDefinition) -> None:
        self._definitions[definition.node_type] = definition
        logger.info("Registered node type: %s", definition.node_type.value)

    def generate_id(self, node_type: NodeType, properties: dict[str, Any]) -> str:
        """Generate a deterministic node ID. Results are cached for performance."""
        defn = self.get_definition(node_type)
        cache_key = f"{node_type.value}|{'|'.join(str(properties.get(f, '')) for f in defn.schema.id_fields)}"
        if cache_key in self._id_cache:
            return self._id_cache[cache_key]
        node_id = defn.generate_node_id(properties)
        self._id_cache[cache_key] = node_id
        return node_id

    def validate_properties(self, node_type: NodeType, properties: dict[str, Any]) -> list[str]:
        """Validate properties against the node type schema."""
        return self._schema.validate_node_properties(node_type, properties)

    def required_fields(self, node_type: NodeType) -> list[str]:
        defn = self.get_definition(node_type)
        return defn.schema.required_properties

    def optional_fields(self, node_type: NodeType) -> list[str]:
        defn = self.get_definition(node_type)
        return [n for n, p in defn.schema.properties.items() if not p.required]

    def merge_properties(self, node_type: NodeType,
                         existing: dict[str, Any], incoming: dict[str, Any],
                         existing_source: str = "", incoming_source: str = "") -> dict[str, Any]:
        """Merge two property dicts for the same node following merge rules."""
        defn = self.get_definition(node_type)
        merged = dict(existing)
        for key, value in incoming.items():
            rule = defn.get_merge_rule(key)
            merged[key] = rule.merge(
                existing.get(key), value,
                existing_source=existing_source,
                incoming_source=incoming_source,
            )
        return merged

    def compute_content_hash(self, node_type: NodeType, properties: dict[str, Any]) -> str:
        """Compute a content hash over all properties for duplicate detection."""
        defn = self.get_definition(node_type)
        parts = []
        for f in sorted(defn.schema.id_fields):
            val = properties.get(f, "")
            parts.append(f"{f}={val}")
        raw = "|".join(parts)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]

    @property
    def all_types(self) -> list[NodeType]:
        return list(self._definitions.keys())

    def summary(self) -> dict[str, Any]:
        return {
            nt.value: {
                "id_prefix": defn.id_prefix,
                "required": defn.schema.required_properties,
                "total_properties": len(defn.schema.properties),
                "merge_rules": list(defn.merge_rules.keys()),
            }
            for nt, defn in self._definitions.items()
        }

    def clear_id_cache(self) -> None:
        self._id_cache.clear()
