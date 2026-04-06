"""
Tests for rareoncograph.graph_builder.networkx.builder — NetworkXGraphBuilder typed
nodes/edges, subgraph extraction, neighbor queries, export.
"""

from __future__ import annotations

import pytest

from rareoncograph.constants import DataSource, EdgeType, NodeType
from rareoncograph.graph_builder.networkx.builder import NetworkXGraphBuilder
from rareoncograph.types import GraphEdge, GraphNode


# ═══════════════════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════════════════

def _make_node(nid: str, nt: NodeType, label: str, **props) -> GraphNode:
    return GraphNode(
        node_id=nid, node_type=nt, label=label,
        properties=props, sources=[], embedding=None,
    )


def _make_edge(eid: str, src: str, tgt: str, et: EdgeType,
               weight: float = 1.0) -> GraphEdge:
    return GraphEdge(
        edge_id=eid, source_id=src, target_id=tgt, edge_type=et,
        weight=weight, properties={}, sources=[], evidence_count=0,
    )


@pytest.fixture
def nx_builder() -> NetworkXGraphBuilder:
    return NetworkXGraphBuilder()


@pytest.fixture
def populated_builder() -> NetworkXGraphBuilder:
    b = NetworkXGraphBuilder()
    b.add_node(_make_node("d1", NodeType.DISEASE, "ACC", is_rare=True))
    b.add_node(_make_node("g1", NodeType.GENE, "BRAF", symbol="BRAF"))
    b.add_node(_make_node("g2", NodeType.GENE, "TP53", symbol="TP53"))
    b.add_node(_make_node("v1", NodeType.VARIANT, "V600E"))
    b.add_edge(_make_edge("e1", "g1", "v1", EdgeType.HAS_VARIANT))
    b.add_edge(_make_edge("e2", "g1", "d1", EdgeType.ASSOCIATED_WITH, weight=0.8))
    return b


# ═══════════════════════════════════════════════════════════════════════════
# Node operations
# ═══════════════════════════════════════════════════════════════════════════

class TestNetworkXNodes:
    def test_add_node(self, nx_builder: NetworkXGraphBuilder):
        nid = nx_builder.add_node(_make_node("n1", NodeType.DISEASE, "Test"))
        assert nid == "n1"
        assert "n1" in nx_builder.graph

    def test_add_node_raw(self, nx_builder: NetworkXGraphBuilder):
        nid = nx_builder.add_node_raw("raw1", NodeType.GENE, "KRAS", properties={"symbol": "KRAS"})
        assert nid == "raw1"
        data = nx_builder.get_node_data("raw1")
        assert data["label"] == "KRAS"

    def test_node_type_in_attrs(self, nx_builder: NetworkXGraphBuilder):
        nx_builder.add_node(_make_node("n1", NodeType.DISEASE, "X"))
        data = nx_builder.get_node_data("n1")
        assert data["node_type"] == NodeType.DISEASE.value

    def test_node_type_index(self, populated_builder: NetworkXGraphBuilder):
        genes = populated_builder.get_nodes_by_type(NodeType.GENE)
        assert "g1" in genes
        assert "g2" in genes
        assert len(genes) == 2

    def test_update_node(self, nx_builder: NetworkXGraphBuilder):
        nx_builder.add_node(_make_node("n1", NodeType.DISEASE, "X"))
        nx_builder.update_node("n1", {"is_rare": True})
        data = nx_builder.get_node_data("n1")
        assert data["is_rare"] is True

    def test_update_node_nonexistent(self, nx_builder: NetworkXGraphBuilder):
        with pytest.raises(KeyError):
            nx_builder.update_node("missing", {"a": 1})

    def test_remove_node(self, nx_builder: NetworkXGraphBuilder):
        nx_builder.add_node(_make_node("n1", NodeType.DISEASE, "X"))
        nx_builder.remove_node("n1")
        assert "n1" not in nx_builder.graph

    def test_get_node_data_nonexistent(self, nx_builder: NetworkXGraphBuilder):
        with pytest.raises(KeyError):
            nx_builder.get_node_data("nope")


# ═══════════════════════════════════════════════════════════════════════════
# Edge operations
# ═══════════════════════════════════════════════════════════════════════════

class TestNetworkXEdges:
    def test_add_edge(self, populated_builder: NetworkXGraphBuilder):
        edges = populated_builder.get_edges_by_type(EdgeType.HAS_VARIANT)
        assert len(edges) >= 1

    def test_add_edge_raw(self, nx_builder: NetworkXGraphBuilder):
        nx_builder.add_node_raw("a", NodeType.GENE, "A")
        nx_builder.add_node_raw("b", NodeType.VARIANT, "B")
        src, tgt, key = nx_builder.add_edge_raw("a", "b", EdgeType.HAS_VARIANT, weight=0.9)
        assert src == "a"
        assert tgt == "b"

    def test_edge_weight_stored(self, populated_builder: NetworkXGraphBuilder):
        edges = populated_builder.get_edges_by_type(EdgeType.ASSOCIATED_WITH)
        for src, tgt, key in edges:
            data = populated_builder.graph.edges[src, tgt, key]
            assert data["weight"] == pytest.approx(0.8)


# ═══════════════════════════════════════════════════════════════════════════
# Batch operations
# ═══════════════════════════════════════════════════════════════════════════

class TestNetworkXBatch:
    def test_add_nodes_batch(self, nx_builder: NetworkXGraphBuilder):
        nodes = [_make_node(f"b{i}", NodeType.DISEASE, f"D{i}") for i in range(10)]
        ids = nx_builder.add_nodes_batch(nodes)
        assert len(ids) == 10

    def test_add_edges_batch(self, nx_builder: NetworkXGraphBuilder):
        nx_builder.add_node_raw("s", NodeType.GENE, "S")
        nx_builder.add_node_raw("t", NodeType.VARIANT, "T")
        edges = [_make_edge(f"e{i}", "s", "t", EdgeType.HAS_VARIANT) for i in range(5)]
        keys = nx_builder.add_edges_batch(edges)
        assert len(keys) == 5


# ═══════════════════════════════════════════════════════════════════════════
# Query / Neighbors
# ═══════════════════════════════════════════════════════════════════════════

class TestNetworkXQueries:
    def test_get_neighbors_out(self, populated_builder: NetworkXGraphBuilder):
        neighbors = populated_builder.get_neighbors("g1", direction="out")
        ids = [nid for nid, _ in neighbors]
        assert "v1" in ids

    def test_get_neighbors_in(self, populated_builder: NetworkXGraphBuilder):
        neighbors = populated_builder.get_neighbors("v1", direction="in")
        ids = [nid for nid, _ in neighbors]
        assert "g1" in ids

    def test_get_neighbors_by_edge_type(self, populated_builder: NetworkXGraphBuilder):
        neighbors = populated_builder.get_neighbors(
            "g1", edge_type=EdgeType.HAS_VARIANT, direction="out",
        )
        ids = [nid for nid, _ in neighbors]
        assert "v1" in ids

    def test_find_nodes_by_type(self, populated_builder: NetworkXGraphBuilder):
        diseases = populated_builder.find_nodes(NodeType.DISEASE)
        assert "d1" in diseases

    def test_find_nodes_by_property(self, populated_builder: NetworkXGraphBuilder):
        genes = populated_builder.find_nodes(NodeType.GENE, symbol="BRAF")
        assert "g1" in genes


# ═══════════════════════════════════════════════════════════════════════════
# Subgraph extraction
# ═══════════════════════════════════════════════════════════════════════════

class TestNetworkXSubgraph:
    def test_extract_by_node_types(self, populated_builder: NetworkXGraphBuilder):
        sub = populated_builder.extract_subgraph_by_types({NodeType.GENE, NodeType.VARIANT})
        assert "g1" in sub.nodes
        assert "v1" in sub.nodes
        assert "d1" not in sub.nodes

    def test_extract_by_edge_types(self, populated_builder: NetworkXGraphBuilder):
        sub = populated_builder.extract_subgraph_by_edge_types({EdgeType.HAS_VARIANT})
        assert "g1" in sub.nodes
        assert "v1" in sub.nodes

    def test_graph_node_count(self, populated_builder: NetworkXGraphBuilder):
        assert populated_builder.graph.number_of_nodes() == 4

    def test_graph_edge_count(self, populated_builder: NetworkXGraphBuilder):
        assert populated_builder.graph.number_of_edges() == 2
