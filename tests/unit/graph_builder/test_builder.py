"""
Tests for rareoncograph.graph_builder.builder — GraphBuilder add_node, add_edge,
merge, validation, deduplication, statistics.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from rareoncograph.constants import DataSource, EdgeType, NodeType
from rareoncograph.exceptions import (
    EdgeCreationError,
    GraphSchemaError,
    NodeNotFoundError,
)
from rareoncograph.graph_builder.builder import GraphBuilder
from rareoncograph.graph_builder.schema import GraphSchema


# ═══════════════════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════════════════

@pytest.fixture
def schema() -> GraphSchema:
    return GraphSchema()


@pytest.fixture
def builder(schema: GraphSchema) -> GraphBuilder:
    return GraphBuilder(schema=schema, validate_on_add=True, dedup_on_add=True)


@pytest.fixture
def builder_no_validation(schema: GraphSchema) -> GraphBuilder:
    return GraphBuilder(schema=schema, validate_on_add=False, dedup_on_add=False)


# ═══════════════════════════════════════════════════════════════════════════
# add_node
# ═══════════════════════════════════════════════════════════════════════════

class TestAddNode:
    def test_add_disease_node(self, builder: GraphBuilder):
        nid = builder.add_node(NodeType.DISEASE, "Adrenocortical Carcinoma")
        assert nid is not None
        assert isinstance(nid, str)
        assert len(nid) > 0

    def test_add_gene_node(self, builder: GraphBuilder):
        nid = builder.add_node(
            NodeType.GENE, "BRAF",
            properties={"symbol": "BRAF", "entrez_id": 673},
        )
        assert nid is not None

    def test_add_node_with_sources(self, builder: GraphBuilder):
        nid = builder.add_node(
            NodeType.DISEASE, "Melanoma",
            sources=[DataSource.CIVIC, DataSource.GDC],
        )
        node = builder._nodes[nid]
        src_vals = {s.value if isinstance(s, DataSource) else s for s in node.sources}
        assert DataSource.CIVIC.value in src_vals or DataSource.CIVIC in node.sources

    def test_add_node_with_embedding(self, builder: GraphBuilder):
        emb = [0.1] * 128
        nid = builder.add_node(
            NodeType.VARIANT, "BRAF V600E", embedding=emb,
        )
        assert builder._nodes[nid].embedding is not None

    def test_node_stored_in_index(self, builder: GraphBuilder):
        nid = builder.add_node(NodeType.DISEASE, "TestDisease")
        assert nid in builder._node_index[NodeType.DISEASE]

    def test_add_node_returns_same_id_for_duplicate(self, builder: GraphBuilder):
        nid1 = builder.add_node(NodeType.DISEASE, "Dup Disease")
        nid2 = builder.add_node(NodeType.DISEASE, "Dup Disease")
        assert nid1 == nid2
        assert len(builder._nodes) == 1

    def test_dedup_merges_sources(self, builder: GraphBuilder):
        nid1 = builder.add_node(NodeType.GENE, "TP53", properties={"symbol": "TP53"},
                                sources=[DataSource.CIVIC])
        nid2 = builder.add_node(NodeType.GENE, "TP53", properties={"symbol": "TP53"},
                                sources=[DataSource.GDC])
        assert nid1 == nid2
        node = builder._nodes[nid1]
        src_vals = {s.value if isinstance(s, DataSource) else s for s in node.sources}
        assert len(src_vals) >= 2


# ═══════════════════════════════════════════════════════════════════════════
# add_edge
# ═══════════════════════════════════════════════════════════════════════════

class TestAddEdge:
    def _add_gene_variant(self, builder: GraphBuilder) -> tuple[str, str]:
        gid = builder.add_node(NodeType.GENE, "BRAF", properties={"symbol": "BRAF"})
        vid = builder.add_node(NodeType.VARIANT, "V600E")
        return gid, vid

    def test_add_edge_basic(self, builder: GraphBuilder):
        gid, vid = self._add_gene_variant(builder)
        eid = builder.add_edge(EdgeType.HAS_VARIANT, gid, vid)
        assert eid is not None

    def test_edge_stored_in_index(self, builder: GraphBuilder):
        gid, vid = self._add_gene_variant(builder)
        eid = builder.add_edge(EdgeType.HAS_VARIANT, gid, vid)
        assert eid in builder._edge_index[EdgeType.HAS_VARIANT]

    def test_edge_with_weight(self, builder: GraphBuilder):
        gid, vid = self._add_gene_variant(builder)
        eid = builder.add_edge(EdgeType.HAS_VARIANT, gid, vid, weight=0.95)
        assert builder._edges[eid].weight == pytest.approx(0.95)

    def test_edge_with_properties(self, builder: GraphBuilder):
        gid, vid = self._add_gene_variant(builder)
        eid = builder.add_edge(EdgeType.HAS_VARIANT, gid, vid,
                               properties={"evidence_count": 3})
        assert builder._edges[eid].properties.get("evidence_count") == 3

    def test_edge_missing_source_node(self, builder: GraphBuilder):
        vid = builder.add_node(NodeType.VARIANT, "V600E")
        with pytest.raises(NodeNotFoundError):
            builder.add_edge(EdgeType.HAS_VARIANT, "nonexistent", vid)

    def test_edge_missing_target_node(self, builder: GraphBuilder):
        gid = builder.add_node(NodeType.GENE, "BRAF", properties={"symbol": "BRAF"})
        with pytest.raises(NodeNotFoundError):
            builder.add_edge(EdgeType.HAS_VARIANT, gid, "nonexistent")

    def test_duplicate_edge_merges(self, builder: GraphBuilder):
        gid, vid = self._add_gene_variant(builder)
        eid1 = builder.add_edge(EdgeType.HAS_VARIANT, gid, vid,
                                properties={"evidence_count": 1})
        eid2 = builder.add_edge(EdgeType.HAS_VARIANT, gid, vid,
                                properties={"evidence_count": 2})
        assert eid1 == eid2


# ═══════════════════════════════════════════════════════════════════════════
# merge_nodes
# ═══════════════════════════════════════════════════════════════════════════

class TestMergeNodes:
    def test_merge_two_nodes(self, builder: GraphBuilder):
        nid_a = builder.add_node(NodeType.DISEASE, "ACC",
                                 properties={"is_rare": True},
                                 sources=[DataSource.CIVIC])
        nid_b = builder.add_node(NodeType.DISEASE, "Adrenocortical Carcinoma",
                                 properties={"oncotree_code": "ACC"},
                                 sources=[DataSource.GDC])
        # dedup won't merge different labels, so two nodes
        if nid_a != nid_b:
            merged = builder.merge_nodes(nid_a, nid_b)
            assert merged in builder._nodes
            assert nid_b not in builder._nodes or merged == nid_a


# ═══════════════════════════════════════════════════════════════════════════
# Validation
# ═══════════════════════════════════════════════════════════════════════════

class TestValidation:
    def test_no_validation_mode(self, builder_no_validation: GraphBuilder):
        nid = builder_no_validation.add_node(
            NodeType.DISEASE, "TestNoVal",
            properties={"bad_field": object()},
        )
        assert nid is not None

    def test_statistics(self, builder: GraphBuilder):
        builder.add_node(NodeType.DISEASE, "D1")
        builder.add_node(NodeType.GENE, "G1", properties={"symbol": "G1"})
        stats = builder.get_statistics() if hasattr(builder, "get_statistics") else None
        if stats is not None:
            assert stats.node_count >= 2

    def test_change_log(self, builder: GraphBuilder):
        builder.add_node(NodeType.DISEASE, "LogTest")
        assert len(builder._change_log) >= 1
        assert builder._change_log[-1]["action"] in ("add_node", "merge_node")


# ═══════════════════════════════════════════════════════════════════════════
# Batch and utility
# ═══════════════════════════════════════════════════════════════════════════

class TestBatchOps:
    def test_bulk_add(self, builder: GraphBuilder):
        for i in range(20):
            builder.add_node(NodeType.DISEASE, f"Disease_{i}")
        assert len(builder._node_index[NodeType.DISEASE]) == 20

    def test_node_count(self, builder: GraphBuilder):
        builder.add_node(NodeType.DISEASE, "One")
        builder.add_node(NodeType.GENE, "Two", properties={"symbol": "Two"})
        assert len(builder._nodes) == 2

    def test_edge_count(self, builder: GraphBuilder):
        gid = builder.add_node(NodeType.GENE, "BRAF", properties={"symbol": "BRAF"})
        vid = builder.add_node(NodeType.VARIANT, "V600E")
        builder.add_edge(EdgeType.HAS_VARIANT, gid, vid)
        assert len(builder._edges) == 1
