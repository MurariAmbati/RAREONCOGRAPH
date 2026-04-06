"""
Integration test — graph lifecycle: build → query → export → reimport.
All backends are mocked.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Set
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from rareoncograph.constants import NodeType, EdgeType, DataSource


# ═══════════════════════════════════════════════════════════════════════════
# Helpers: in-memory graph for lifecycle testing
# ═══════════════════════════════════════════════════════════════════════════

class InMemoryGraph:
    """Lightweight in-memory graph for integration testing."""

    def __init__(self) -> None:
        self.nodes: Dict[str, Dict[str, Any]] = {}
        self.edges: List[Dict[str, Any]] = []

    def add_node(self, node_id: str, node_type: str, props: Dict[str, Any]) -> str:
        self.nodes[node_id] = {"type": node_type, **props}
        return node_id

    def add_edge(self, edge_type: str, source: str, target: str, props: Dict[str, Any] | None = None) -> None:
        self.edges.append({
            "type": edge_type,
            "source": source,
            "target": target,
            **(props or {}),
        })

    def get_node(self, node_id: str) -> Dict[str, Any] | None:
        return self.nodes.get(node_id)

    def get_neighbors(self, node_id: str) -> List[str]:
        neighbors = []
        for e in self.edges:
            if e["source"] == node_id:
                neighbors.append(e["target"])
            elif e["target"] == node_id:
                neighbors.append(e["source"])
        return neighbors

    def subgraph(self, node_ids: Set[str]) -> "InMemoryGraph":
        sg = InMemoryGraph()
        for nid in node_ids:
            if nid in self.nodes:
                sg.nodes[nid] = dict(self.nodes[nid])
        for e in self.edges:
            if e["source"] in node_ids and e["target"] in node_ids:
                sg.edges.append(dict(e))
        return sg

    def to_dict(self) -> Dict[str, Any]:
        return {"nodes": dict(self.nodes), "edges": list(self.edges)}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "InMemoryGraph":
        g = cls()
        g.nodes = dict(data.get("nodes", {}))
        g.edges = list(data.get("edges", []))
        return g

    @property
    def node_count(self) -> int:
        return len(self.nodes)

    @property
    def edge_count(self) -> int:
        return len(self.edges)

    def nodes_of_type(self, node_type: str) -> List[str]:
        return [nid for nid, props in self.nodes.items() if props.get("type") == node_type]


# ═══════════════════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════════════════

@pytest.fixture
def empty_graph():
    return InMemoryGraph()


@pytest.fixture
def populated_graph():
    g = InMemoryGraph()
    g.add_node("disease:ACC", NodeType.DISEASE, {"name": "Adrenocortical Carcinoma"})
    g.add_node("disease:MEL", NodeType.DISEASE, {"name": "Melanoma"})
    g.add_node("gene:BRAF", NodeType.GENE, {"symbol": "BRAF", "chromosome": "7"})
    g.add_node("gene:TP53", NodeType.GENE, {"symbol": "TP53", "chromosome": "17"})
    g.add_node("variant:BRAF_V600E", NodeType.VARIANT, {"gene": "BRAF", "hgvsp": "p.V600E"})
    g.add_node("variant:TP53_R175H", NodeType.VARIANT, {"gene": "TP53", "hgvsp": "p.R175H"})
    g.add_node("drug:vemurafenib", NodeType.DRUG, {"name": "Vemurafenib"})
    g.add_node("pathway:MAPK", NodeType.PATHWAY, {"name": "MAPK Signaling"})
    g.add_node("case:001", NodeType.CASE, {"project": "TCGA-ACC"})
    g.add_node("case:002", NodeType.CASE, {"project": "TCGA-ACC"})

    g.add_edge(EdgeType.HAS_DISEASE, "case:001", "disease:ACC")
    g.add_edge(EdgeType.HAS_DISEASE, "case:002", "disease:ACC")
    g.add_edge(EdgeType.HAS_VARIANT, "case:001", "variant:BRAF_V600E")
    g.add_edge(EdgeType.HAS_VARIANT, "case:002", "variant:TP53_R175H")
    g.add_edge(EdgeType.VARIANT_IN_GENE, "variant:BRAF_V600E", "gene:BRAF")
    g.add_edge(EdgeType.VARIANT_IN_GENE, "variant:TP53_R175H", "gene:TP53")
    g.add_edge(EdgeType.GENE_IN_PATHWAY, "gene:BRAF", "pathway:MAPK")
    g.add_edge(EdgeType.RESPONDS_TO, "variant:BRAF_V600E", "drug:vemurafenib")
    g.add_edge(EdgeType.ANALOG_TO, "disease:ACC", "disease:MEL", {"analog_type": "molecular"})
    return g


# ═══════════════════════════════════════════════════════════════════════════
# Build phase
# ═══════════════════════════════════════════════════════════════════════════

class TestGraphBuild:
    def test_empty_graph(self, empty_graph):
        assert empty_graph.node_count == 0
        assert empty_graph.edge_count == 0

    def test_add_nodes(self, empty_graph):
        g = empty_graph
        g.add_node("d1", NodeType.DISEASE, {"name": "Test"})
        g.add_node("g1", NodeType.GENE, {"symbol": "TP53"})
        assert g.node_count == 2

    def test_add_edges(self, empty_graph):
        g = empty_graph
        g.add_node("a", NodeType.CASE, {})
        g.add_node("b", NodeType.DISEASE, {})
        g.add_edge(EdgeType.HAS_DISEASE, "a", "b")
        assert g.edge_count == 1

    def test_populated_counts(self, populated_graph):
        assert populated_graph.node_count == 10
        assert populated_graph.edge_count == 9

    def test_node_types(self, populated_graph):
        g = populated_graph
        genes = g.nodes_of_type(NodeType.GENE)
        assert len(genes) == 2
        diseases = g.nodes_of_type(NodeType.DISEASE)
        assert len(diseases) == 2


# ═══════════════════════════════════════════════════════════════════════════
# Query phase
# ═══════════════════════════════════════════════════════════════════════════

class TestGraphQuery:
    def test_get_node(self, populated_graph):
        node = populated_graph.get_node("gene:BRAF")
        assert node is not None
        assert node["symbol"] == "BRAF"

    def test_node_not_found(self, populated_graph):
        assert populated_graph.get_node("nonexistent") is None

    def test_neighbors(self, populated_graph):
        neighbors = populated_graph.get_neighbors("gene:BRAF")
        assert "variant:BRAF_V600E" in neighbors
        assert "pathway:MAPK" in neighbors

    def test_case_neighbors(self, populated_graph):
        neighbors = populated_graph.get_neighbors("case:001")
        assert "disease:ACC" in neighbors
        assert "variant:BRAF_V600E" in neighbors

    def test_pathway_traversal(self, populated_graph):
        g = populated_graph
        braf_neighbors = g.get_neighbors("gene:BRAF")
        pathways = [n for n in braf_neighbors if n.startswith("pathway:")]
        assert "pathway:MAPK" in pathways

    def test_drug_connections(self, populated_graph):
        g = populated_graph
        drug_neighbors = g.get_neighbors("drug:vemurafenib")
        assert "variant:BRAF_V600E" in drug_neighbors


# ═══════════════════════════════════════════════════════════════════════════
# Subgraph extraction
# ═══════════════════════════════════════════════════════════════════════════

class TestSubgraphExtraction:
    def test_extract_subgraph(self, populated_graph):
        sg = populated_graph.subgraph({"gene:BRAF", "variant:BRAF_V600E", "pathway:MAPK"})
        assert sg.node_count == 3
        assert sg.edge_count == 2  # variant→gene, gene→pathway

    def test_subgraph_preserves_properties(self, populated_graph):
        sg = populated_graph.subgraph({"gene:BRAF"})
        node = sg.get_node("gene:BRAF")
        assert node["symbol"] == "BRAF"
        assert node["chromosome"] == "7"

    def test_empty_subgraph(self, populated_graph):
        sg = populated_graph.subgraph(set())
        assert sg.node_count == 0
        assert sg.edge_count == 0

    def test_single_node_subgraph(self, populated_graph):
        sg = populated_graph.subgraph({"drug:vemurafenib"})
        assert sg.node_count == 1
        assert sg.edge_count == 0  # no edges within single node


# ═══════════════════════════════════════════════════════════════════════════
# Export / reimport
# ═══════════════════════════════════════════════════════════════════════════

class TestExportReimport:
    def test_roundtrip(self, populated_graph):
        exported = populated_graph.to_dict()
        reimported = InMemoryGraph.from_dict(exported)
        assert reimported.node_count == populated_graph.node_count
        assert reimported.edge_count == populated_graph.edge_count

    def test_roundtrip_preserves_node_data(self, populated_graph):
        exported = populated_graph.to_dict()
        reimported = InMemoryGraph.from_dict(exported)
        node = reimported.get_node("gene:BRAF")
        assert node["symbol"] == "BRAF"

    def test_roundtrip_preserves_edge_data(self, populated_graph):
        exported = populated_graph.to_dict()
        reimported = InMemoryGraph.from_dict(exported)
        analog_edges = [e for e in reimported.edges if e["type"] == EdgeType.ANALOG_TO]
        assert len(analog_edges) == 1
        assert analog_edges[0]["analog_type"] == "molecular"

    def test_export_empty_graph(self, empty_graph):
        exported = empty_graph.to_dict()
        assert exported["nodes"] == {}
        assert exported["edges"] == []

    def test_reimport_empty(self):
        g = InMemoryGraph.from_dict({"nodes": {}, "edges": []})
        assert g.node_count == 0

    def test_mutation_after_export(self, populated_graph):
        """Modifying reimported graph does not affect original."""
        exported = populated_graph.to_dict()
        reimported = InMemoryGraph.from_dict(exported)
        reimported.add_node("new_node", NodeType.GENE, {"symbol": "KRAS"})
        assert populated_graph.node_count == 10
        assert reimported.node_count == 11


# ═══════════════════════════════════════════════════════════════════════════
# Graph statistics
# ═══════════════════════════════════════════════════════════════════════════

class TestGraphStatistics:
    def test_node_type_distribution(self, populated_graph):
        g = populated_graph
        type_counts: dict[str, int] = {}
        for props in g.nodes.values():
            t = props["type"]
            type_counts[t] = type_counts.get(t, 0) + 1
        assert type_counts[NodeType.GENE] == 2
        assert type_counts[NodeType.CASE] == 2

    def test_edge_type_distribution(self, populated_graph):
        g = populated_graph
        type_counts: dict[str, int] = {}
        for e in g.edges:
            t = e["type"]
            type_counts[t] = type_counts.get(t, 0) + 1
        assert type_counts[EdgeType.HAS_DISEASE] == 2
        assert type_counts[EdgeType.VARIANT_IN_GENE] == 2

    def test_degree_distribution(self, populated_graph):
        g = populated_graph
        degrees: dict[str, int] = {}
        for nid in g.nodes:
            degrees[nid] = len(g.get_neighbors(nid))
        # gene:BRAF connects to variant and pathway
        assert degrees["gene:BRAF"] == 2
        # disease:ACC connects to 2 cases + 1 analog
        assert degrees["disease:ACC"] == 3

    def test_connected_components(self, empty_graph):
        g = empty_graph
        g.add_node("a", NodeType.GENE, {})
        g.add_node("b", NodeType.GENE, {})
        # Two isolated nodes → 2 components
        # Simple BFS check
        visited: set[str] = set()
        components = 0
        for nid in g.nodes:
            if nid not in visited:
                components += 1
                stack = [nid]
                while stack:
                    cur = stack.pop()
                    if cur not in visited:
                        visited.add(cur)
                        stack.extend(g.get_neighbors(cur))
        assert components == 2
