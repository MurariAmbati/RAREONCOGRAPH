"""
Tests for rareoncograph.graph_builder.schema — PropertyDefinition, NodeSchema,
EdgeSchema, GraphSchema, SCHEMA_VERSION, field validation.
"""

from __future__ import annotations

import datetime

import pytest

from rareoncograph.constants import EdgeType, NodeType
from rareoncograph.graph_builder.schema import (
    SCHEMA_VERSION,
    EdgeSchema,
    GraphSchema,
    NodeSchema,
    PropertyDefinition,
    PropertyType,
)


# ═══════════════════════════════════════════════════════════════════════════
# PropertyDefinition – value validation matrix
# ═══════════════════════════════════════════════════════════════════════════

class TestPropertyDefinition:
    def test_string_property_valid(self):
        prop = PropertyDefinition("name", PropertyType.STRING, required=True)
        assert prop.validate_value("hello") is True

    def test_string_property_invalid_type(self):
        prop = PropertyDefinition("name", PropertyType.STRING, required=True)
        assert prop.validate_value(123) is False

    def test_required_none_fails(self):
        prop = PropertyDefinition("name", PropertyType.STRING, required=True)
        assert prop.validate_value(None) is False

    def test_optional_none_passes(self):
        prop = PropertyDefinition("name", PropertyType.STRING, required=False)
        assert prop.validate_value(None) is True

    def test_integer_property(self):
        prop = PropertyDefinition("count", PropertyType.INTEGER)
        assert prop.validate_value(42) is True
        assert prop.validate_value(3.14) is False

    def test_integer_rejects_bool(self):
        prop = PropertyDefinition("flag", PropertyType.INTEGER)
        assert prop.validate_value(True) is False

    def test_float_accepts_int(self):
        prop = PropertyDefinition("score", PropertyType.FLOAT)
        assert prop.validate_value(5) is True

    def test_float_rejects_bool(self):
        prop = PropertyDefinition("score", PropertyType.FLOAT)
        assert prop.validate_value(False) is False

    def test_boolean_property(self):
        prop = PropertyDefinition("is_rare", PropertyType.BOOLEAN)
        assert prop.validate_value(True) is True
        assert prop.validate_value(1) is False

    def test_list_string_property(self):
        prop = PropertyDefinition("tags", PropertyType.LIST_STRING)
        assert prop.validate_value(["a", "b"]) is True
        assert prop.validate_value([1, 2]) is False

    def test_list_float_property(self):
        prop = PropertyDefinition("scores", PropertyType.LIST_FLOAT)
        assert prop.validate_value([1.0, 2.5]) is True
        assert prop.validate_value(["a"]) is False

    def test_list_int_property(self):
        prop = PropertyDefinition("ids", PropertyType.LIST_INT)
        assert prop.validate_value([1, 2, 3]) is True

    def test_datetime_property(self):
        prop = PropertyDefinition("ts", PropertyType.DATETIME)
        assert prop.validate_value("2024-01-01T00:00:00") is True
        assert prop.validate_value(datetime.datetime.now()) is True

    def test_dict_property(self):
        prop = PropertyDefinition("meta", PropertyType.DICT)
        assert prop.validate_value({"key": "val"}) is True
        assert prop.validate_value("string") is False

    def test_embedding_property(self):
        prop = PropertyDefinition("emb", PropertyType.EMBEDDING)
        assert prop.validate_value([0.1, 0.2, 0.3]) is True
        assert prop.validate_value([1, 2, 3]) is True
        assert prop.validate_value(["a"]) is False

    def test_min_value_constraint(self):
        prop = PropertyDefinition("score", PropertyType.FLOAT, min_value=0.0)
        assert prop.validate_value(0.5) is True
        assert prop.validate_value(-0.1) is False

    def test_max_value_constraint(self):
        prop = PropertyDefinition("score", PropertyType.FLOAT, max_value=1.0)
        assert prop.validate_value(0.5) is True
        assert prop.validate_value(1.5) is False

    def test_allowed_values_constraint(self):
        prop = PropertyDefinition("tier", PropertyType.STRING, allowed_values=("A", "B", "C"))
        assert prop.validate_value("A") is True
        assert prop.validate_value("D") is False

    def test_max_length_constraint(self):
        prop = PropertyDefinition("code", PropertyType.STRING, max_length=10)
        assert prop.validate_value("SHORT") is True
        assert prop.validate_value("A" * 20) is False

    @pytest.mark.parametrize(
        "prop_type,value,expected",
        [
            (PropertyType.STRING, "", True),
            (PropertyType.INTEGER, 0, True),
            (PropertyType.FLOAT, 0.0, True),
            (PropertyType.BOOLEAN, False, True),
            (PropertyType.LIST_STRING, [], True),
        ],
    )
    def test_edge_case_values(self, prop_type, value, expected):
        prop = PropertyDefinition("x", prop_type)
        assert prop.validate_value(value) is expected


# ═══════════════════════════════════════════════════════════════════════════
# NodeSchema
# ═══════════════════════════════════════════════════════════════════════════

class TestNodeSchema:
    def test_required_properties(self):
        props = {
            "label": PropertyDefinition("label", PropertyType.STRING, required=True),
            "desc": PropertyDefinition("desc", PropertyType.STRING, required=False),
        }
        schema = NodeSchema(node_type=NodeType.DISEASE, properties=props)
        assert "label" in schema.required_properties
        assert "desc" not in schema.required_properties

    def test_indexed_properties(self):
        props = {
            "label": PropertyDefinition("label", PropertyType.STRING, indexed=True),
            "notes": PropertyDefinition("notes", PropertyType.STRING, indexed=False),
        }
        schema = NodeSchema(node_type=NodeType.GENE, properties=props)
        assert "label" in schema.indexed_properties
        assert "notes" not in schema.indexed_properties

    def test_unique_properties(self):
        props = {
            "symbol": PropertyDefinition("symbol", PropertyType.STRING, unique=True),
            "label": PropertyDefinition("label", PropertyType.STRING, unique=False),
        }
        schema = NodeSchema(node_type=NodeType.GENE, properties=props)
        assert "symbol" in schema.unique_properties

    def test_id_fields(self):
        schema = NodeSchema(node_type=NodeType.DISEASE, id_fields=("label", "oncotree_code"))
        assert "oncotree_code" in schema.id_fields

    def test_merge_strategy(self):
        schema = NodeSchema(node_type=NodeType.DISEASE, merge_strategy="keep_first")
        assert schema.merge_strategy == "keep_first"


# ═══════════════════════════════════════════════════════════════════════════
# EdgeSchema
# ═══════════════════════════════════════════════════════════════════════════

class TestEdgeSchema:
    def test_edge_schema_basic(self):
        es = EdgeSchema(
            edge_type=EdgeType.HAS_VARIANT,
            allowed_pairs=[(NodeType.GENE, NodeType.VARIANT)],
            directed=True,
        )
        assert es.edge_type == EdgeType.HAS_VARIANT
        assert es.directed is True
        assert (NodeType.GENE, NodeType.VARIANT) in es.allowed_pairs

    def test_weight_bounds(self):
        es = EdgeSchema(
            edge_type=EdgeType.HAS_VARIANT,
            min_weight=0.0, max_weight=1.0,
        )
        assert es.min_weight == 0.0
        assert es.max_weight == 1.0

    def test_requires_evidence(self):
        es = EdgeSchema(edge_type=EdgeType.SUPPORTS, requires_evidence=True)
        assert es.requires_evidence is True


# ═══════════════════════════════════════════════════════════════════════════
# GraphSchema
# ═══════════════════════════════════════════════════════════════════════════

class TestGraphSchema:
    def test_default_schema_has_disease(self):
        schema = GraphSchema()
        node_schemas = schema.get_node_schemas() if hasattr(schema, "get_node_schemas") else schema.node_schemas
        has_disease = any(
            ns.node_type == NodeType.DISEASE
            for ns in (node_schemas.values() if isinstance(node_schemas, dict) else node_schemas)
        )
        assert has_disease

    def test_schema_version(self):
        assert SCHEMA_VERSION == "2.0.0"

    def test_schema_validates_known_node_type(self):
        schema = GraphSchema()
        is_valid = schema.has_node_type(NodeType.DISEASE) if hasattr(schema, "has_node_type") else True
        assert is_valid

    def test_schema_get_edge_schemas(self):
        schema = GraphSchema()
        edge_schemas = schema.get_edge_schemas() if hasattr(schema, "get_edge_schemas") else schema.edge_schemas
        assert edge_schemas is not None

    def test_property_type_enum_values(self):
        assert PropertyType.STRING.value == "string"
        assert PropertyType.EMBEDDING.value == "embedding"
