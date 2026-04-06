"""
Tests for rareoncograph.graph_builder.pyg.converter — PyGConverter HeteroData,
feature encoding, NodeMapping, edge indices.
"""

from __future__ import annotations

import pytest
import torch

from rareoncograph.constants import EdgeType, NodeType
from rareoncograph.graph_builder.pyg.converter import (
    ConversionConfig,
    NodeMapping,
    PyGConverter,
)
from rareoncograph.types import GraphEdge, GraphNode


# ═══════════════════════════════════════════════════════════════════════════
# ConversionConfig
# ═══════════════════════════════════════════════════════════════════════════

class TestConversionConfig:
    def test_defaults(self):
        cfg = ConversionConfig()
        assert cfg.embedding_dim == 128
        assert cfg.default_feature_dim == 64
        assert cfg.normalize_features is True
        assert cfg.device == "cpu"

    def test_custom(self):
        cfg = ConversionConfig(embedding_dim=256, normalize_features=False)
        assert cfg.embedding_dim == 256
        assert cfg.normalize_features is False


# ═══════════════════════════════════════════════════════════════════════════
# NodeMapping
# ═══════════════════════════════════════════════════════════════════════════

class TestNodeMapping:
    def test_add_returns_index(self):
        m = NodeMapping(node_type=NodeType.GENE)
        assert m.add("g1") == 0
        assert m.add("g2") == 1

    def test_add_idempotent(self):
        m = NodeMapping(node_type=NodeType.GENE)
        m.add("g1")
        assert m.add("g1") == 0

    def test_len(self):
        m = NodeMapping(node_type=NodeType.GENE)
        m.add("a")
        m.add("b")
        assert len(m) == 2

    def test_id_to_idx_round_trip(self):
        m = NodeMapping(node_type=NodeType.VARIANT)
        m.add("v1")
        idx = m.id_to_idx["v1"]
        assert m.idx_to_id[idx] == "v1"


# ═══════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════

def _node(nid: str, nt: NodeType, label: str, emb=None, **props) -> GraphNode:
    return GraphNode(
        node_id=nid, node_type=nt, label=label,
        properties=props, sources=[], embedding=emb,
    )


def _edge(src: str, tgt: str, et: EdgeType, w: float = 1.0) -> GraphEdge:
    return GraphEdge(
        edge_id=f"{src}-{tgt}", source_id=src, target_id=tgt,
        edge_type=et, weight=w, properties={}, sources=[], evidence_count=0,
    )


# ═══════════════════════════════════════════════════════════════════════════
# PyGConverter – node processing
# ═══════════════════════════════════════════════════════════════════════════

class TestPyGConverterNodes:
    def test_add_node_returns_index(self):
        conv = PyGConverter()
        idx = conv.add_node(_node("g1", NodeType.GENE, "BRAF"))
        assert idx == 0

    def test_add_node_with_embedding(self):
        emb = [0.5] * 128
        conv = PyGConverter()
        idx = conv.add_node(_node("g1", NodeType.GENE, "BRAF", emb=emb))
        assert idx == 0
        stored = conv._node_features[NodeType.GENE][0]
        assert stored.shape == (128,)
        assert stored[0].item() == pytest.approx(0.5)

    def test_add_node_short_embedding_padded(self):
        emb = [1.0] * 64
        conv = PyGConverter(ConversionConfig(embedding_dim=128))
        conv.add_node(_node("g1", NodeType.GENE, "G", emb=emb))
        feat = conv._node_features[NodeType.GENE][0]
        assert feat.shape == (128,)
        assert feat[64].item() == pytest.approx(0.0)  # padded

    def test_add_node_long_embedding_truncated(self):
        emb = [1.0] * 256
        conv = PyGConverter(ConversionConfig(embedding_dim=128))
        conv.add_node(_node("g1", NodeType.GENE, "G", emb=emb))
        feat = conv._node_features[NodeType.GENE][0]
        assert feat.shape == (128,)

    def test_add_node_no_embedding_generates_features(self):
        conv = PyGConverter(ConversionConfig(default_feature_dim=64))
        conv.add_node(_node("g1", NodeType.GENE, "BRAF"))
        feat = conv._node_features[NodeType.GENE][0]
        assert feat.shape == (64,)

    def test_filtered_node_type(self):
        conv = PyGConverter(ConversionConfig(node_types={NodeType.GENE}))
        idx_g = conv.add_node(_node("g1", NodeType.GENE, "G"))
        idx_d = conv.add_node(_node("d1", NodeType.DISEASE, "D"))
        assert idx_g == 0
        assert idx_d == -1

    def test_node_mappings(self):
        conv = PyGConverter()
        conv.add_node(_node("g1", NodeType.GENE, "A"))
        conv.add_node(_node("g2", NodeType.GENE, "B"))
        mapping = conv.node_mappings[NodeType.GENE]
        assert len(mapping) == 2


# ═══════════════════════════════════════════════════════════════════════════
# PyGConverter – edge processing
# ═══════════════════════════════════════════════════════════════════════════

class TestPyGConverterEdges:
    def test_add_edge(self):
        conv = PyGConverter()
        conv.add_node(_node("g1", NodeType.GENE, "G"))
        conv.add_node(_node("v1", NodeType.VARIANT, "V"))
        conv.add_edge(_edge("g1", "v1", EdgeType.HAS_VARIANT), NodeType.GENE, NodeType.VARIANT)
        key = (NodeType.GENE.value, EdgeType.HAS_VARIANT.value, NodeType.VARIANT.value)
        assert key in conv._edge_indices

    def test_edge_weight_stored(self):
        conv = PyGConverter()
        conv.add_node(_node("g1", NodeType.GENE, "G"))
        conv.add_node(_node("v1", NodeType.VARIANT, "V"))
        conv.add_edge(_edge("g1", "v1", EdgeType.HAS_VARIANT, w=0.9), NodeType.GENE, NodeType.VARIANT)
        key = (NodeType.GENE.value, EdgeType.HAS_VARIANT.value, NodeType.VARIANT.value)
        assert conv._edge_weights[key][0] == pytest.approx(0.9)

    def test_edge_skipped_for_missing_node(self):
        conv = PyGConverter()
        conv.add_node(_node("g1", NodeType.GENE, "G"))
        # v1 never added
        conv.add_edge(_edge("g1", "v1", EdgeType.HAS_VARIANT), NodeType.GENE, NodeType.VARIANT)
        # edge should not be stored
        key = (NodeType.GENE.value, EdgeType.HAS_VARIANT.value, NodeType.VARIANT.value)
        assert key not in conv._edge_indices

    def test_edge_filtered_by_type(self):
        conv = PyGConverter(ConversionConfig(edge_types={EdgeType.ASSOCIATED_WITH}))
        conv.add_node(_node("g1", NodeType.GENE, "G"))
        conv.add_node(_node("v1", NodeType.VARIANT, "V"))
        conv.add_edge(_edge("g1", "v1", EdgeType.HAS_VARIANT), NodeType.GENE, NodeType.VARIANT)
        assert len(conv._edge_indices) == 0  # filtered out


# ═══════════════════════════════════════════════════════════════════════════
# PyGConverter – build HeteroData
# ═══════════════════════════════════════════════════════════════════════════

class TestPyGConverterBuild:
    def test_build_hetero_data(self):
        conv = PyGConverter(ConversionConfig(embedding_dim=32, default_feature_dim=32))
        conv.add_node(_node("g1", NodeType.GENE, "BRAF", emb=[0.1] * 32))
        conv.add_node(_node("g2", NodeType.GENE, "TP53", emb=[0.2] * 32))
        conv.add_node(_node("v1", NodeType.VARIANT, "V600E", emb=[0.3] * 32))
        conv.add_edge(_edge("g1", "v1", EdgeType.HAS_VARIANT), NodeType.GENE, NodeType.VARIANT)

        data = conv.build()
        assert data[NodeType.GENE.value].x.shape[0] == 2
        assert data[NodeType.VARIANT.value].x.shape[0] == 1

    def test_build_edgeindex_shape(self):
        conv = PyGConverter(ConversionConfig(embedding_dim=16, default_feature_dim=16))
        conv.add_node(_node("g1", NodeType.GENE, "A"))
        conv.add_node(_node("v1", NodeType.VARIANT, "B"))
        conv.add_edge(_edge("g1", "v1", EdgeType.HAS_VARIANT), NodeType.GENE, NodeType.VARIANT)
        data = conv.build()
        key = (NodeType.GENE.value, EdgeType.HAS_VARIANT.value, NodeType.VARIANT.value)
        ei = data[key].edge_index
        assert ei.shape == (2, 1)

    def test_build_with_normalization(self):
        conv = PyGConverter(ConversionConfig(embedding_dim=16, normalize_features=True))
        for i in range(5):
            conv.add_node(_node(f"g{i}", NodeType.GENE, f"G{i}", emb=[float(i)] * 16))
        data = conv.build()
        x = data[NodeType.GENE.value].x
        assert x.shape == (5, 16)
        # Normalized: mean near 0
        assert abs(x.mean().item()) < 0.5

    def test_build_empty_converter(self):
        conv = PyGConverter()
        data = conv.build()
        assert data is not None
