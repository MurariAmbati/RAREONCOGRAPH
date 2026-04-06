"""
Export a NetworkX graph to various formats: GraphML, GEXF, JSON (node-link),
adjacency CSV, edge list, and Cytoscape-compatible JSON.
"""

from __future__ import annotations

import csv
import io
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import networkx as nx
from networkx.readwrite import json_graph

from rareoncograph.constants import EdgeType, NodeType

logger = logging.getLogger(__name__)


@dataclass
class ExportConfig:
    """Configuration for graph export operations."""
    include_embeddings: bool = False
    include_properties: bool = True
    pretty_json: bool = True
    node_types: set[str] | None = None
    edge_types: set[str] | None = None
    max_nodes: int | None = None


class NetworkXExporter:
    """
    Export a NetworkX MultiDiGraph to various file formats for
    visualization, downstream analysis, or interchange.
    """

    def __init__(self, graph: nx.MultiDiGraph) -> None:
        self._graph = graph

    def _filter_graph(self, config: ExportConfig) -> nx.MultiDiGraph:
        """Apply optional type/size filters before export."""
        g = self._graph

        if config.node_types:
            keep = {
                nid for nid, data in g.nodes(data=True)
                if data.get("node_type") in config.node_types
            }
            g = g.subgraph(keep).copy()

        if config.edge_types:
            filtered = nx.MultiDiGraph()
            for nid, data in g.nodes(data=True):
                filtered.add_node(nid, **data)
            for u, v, k, data in g.edges(keys=True, data=True):
                if data.get("edge_type") in config.edge_types:
                    filtered.add_edge(u, v, key=k, **data)
            g = filtered

        if config.max_nodes and g.number_of_nodes() > config.max_nodes:
            nodes = sorted(g.nodes(), key=lambda n: g.degree(n), reverse=True)
            keep_set = set(nodes[: config.max_nodes])
            g = g.subgraph(keep_set).copy()

        return g

    @staticmethod
    def _sanitize_attrs(data: dict[str, Any], include_embeddings: bool) -> dict[str, Any]:
        """Make all node/edge attributes JSON- and XML-serializable."""
        clean: dict[str, Any] = {}
        for k, v in data.items():
            if k == "embedding" and not include_embeddings:
                continue
            if isinstance(v, (str, int, float, bool)):
                clean[k] = v
            elif isinstance(v, list):
                clean[k] = json.dumps(v)
            elif v is None:
                clean[k] = ""
            else:
                clean[k] = str(v)
        return clean

    # -- GraphML export ---------------------------------------------------

    def to_graphml(self, path: str | Path, config: ExportConfig | None = None) -> None:
        """Export to GraphML (XML-based format)."""
        config = config or ExportConfig()
        g = self._filter_graph(config)

        simple = nx.DiGraph()
        for nid, data in g.nodes(data=True):
            simple.add_node(nid, **self._sanitize_attrs(data, config.include_embeddings))
        for u, v, data in g.edges(data=True):
            simple.add_edge(u, v, **self._sanitize_attrs(data, config.include_embeddings))

        nx.write_graphml(simple, str(path))
        logger.info("Exported GraphML to %s (%d nodes, %d edges)",
                     path, simple.number_of_nodes(), simple.number_of_edges())

    # -- GEXF export ------------------------------------------------------

    def to_gexf(self, path: str | Path, config: ExportConfig | None = None) -> None:
        """Export to GEXF format (Gephi-compatible)."""
        config = config or ExportConfig()
        g = self._filter_graph(config)

        simple = nx.DiGraph()
        for nid, data in g.nodes(data=True):
            attrs = self._sanitize_attrs(data, config.include_embeddings)
            label = attrs.pop("label", nid)
            simple.add_node(nid, label=label, **attrs)
        for u, v, data in g.edges(data=True):
            attrs = self._sanitize_attrs(data, config.include_embeddings)
            simple.add_edge(u, v, **attrs)

        nx.write_gexf(simple, str(path))
        logger.info("Exported GEXF to %s", path)

    # -- Node-link JSON ---------------------------------------------------

    def to_json(self, path: str | Path | None = None,
                config: ExportConfig | None = None) -> str:
        """Export to node-link JSON. Returns JSON string and optionally writes to file."""
        config = config or ExportConfig()
        g = self._filter_graph(config)

        # Build serializable node-link data
        nodes = []
        for nid, data in g.nodes(data=True):
            entry = {"id": nid}
            if config.include_properties:
                entry.update(self._sanitize_attrs(data, config.include_embeddings))
            else:
                entry["node_type"] = data.get("node_type", "")
                entry["label"] = data.get("label", "")
            nodes.append(entry)

        edges = []
        for u, v, data in g.edges(data=True):
            entry = {"source": u, "target": v}
            if config.include_properties:
                entry.update(self._sanitize_attrs(data, config.include_embeddings))
            else:
                entry["edge_type"] = data.get("edge_type", "")
                entry["weight"] = data.get("weight", 1.0)
            edges.append(entry)

        payload = {
            "directed": True,
            "multigraph": True,
            "nodes": nodes,
            "edges": edges,
            "metadata": {
                "node_count": len(nodes),
                "edge_count": len(edges),
            },
        }

        indent = 2 if config.pretty_json else None
        json_str = json.dumps(payload, indent=indent, default=str)

        if path:
            Path(path).write_text(json_str, encoding="utf-8")
            logger.info("Exported JSON to %s", path)

        return json_str

    # -- Cytoscape JSON ---------------------------------------------------

    def to_cytoscape_json(self, path: str | Path | None = None,
                          config: ExportConfig | None = None) -> str:
        """Export to Cytoscape.js compatible JSON."""
        config = config or ExportConfig()
        g = self._filter_graph(config)

        elements: list[dict[str, Any]] = []

        for nid, data in g.nodes(data=True):
            el = {
                "group": "nodes",
                "data": {
                    "id": nid,
                    "label": data.get("label", nid),
                    "node_type": data.get("node_type", ""),
                },
            }
            if config.include_properties:
                for k, v in data.items():
                    if k not in ("label", "node_type", "embedding"):
                        el["data"][k] = str(v) if not isinstance(v, (str, int, float, bool)) else v
            elements.append(el)

        edge_id = 0
        for u, v, data in g.edges(data=True):
            el = {
                "group": "edges",
                "data": {
                    "id": f"e{edge_id}",
                    "source": u,
                    "target": v,
                    "edge_type": data.get("edge_type", ""),
                    "weight": data.get("weight", 1.0),
                },
            }
            edge_id += 1
            elements.append(el)

        payload = {"elements": elements}
        indent = 2 if config.pretty_json else None
        json_str = json.dumps(payload, indent=indent, default=str)

        if path:
            Path(path).write_text(json_str, encoding="utf-8")
            logger.info("Exported Cytoscape JSON to %s", path)

        return json_str

    # -- Edge list CSV ----------------------------------------------------

    def to_edge_csv(self, path: str | Path,
                    config: ExportConfig | None = None) -> None:
        """Export edge list as CSV."""
        config = config or ExportConfig()
        g = self._filter_graph(config)

        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            header = ["source", "target", "edge_type", "weight"]
            if config.include_properties:
                header.extend(["evidence_count", "sources"])
            writer.writerow(header)

            for u, v, data in g.edges(data=True):
                row = [
                    u, v,
                    data.get("edge_type", ""),
                    data.get("weight", 1.0),
                ]
                if config.include_properties:
                    row.append(data.get("evidence_count", 0))
                    row.append(data.get("sources", ""))
                writer.writerow(row)

        logger.info("Exported edge CSV to %s", path)

    def to_node_csv(self, path: str | Path,
                    config: ExportConfig | None = None) -> None:
        """Export node list as CSV."""
        config = config or ExportConfig()
        g = self._filter_graph(config)

        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["node_id", "node_type", "label", "sources"])

            for nid, data in g.nodes(data=True):
                writer.writerow([
                    nid,
                    data.get("node_type", ""),
                    data.get("label", ""),
                    data.get("sources", ""),
                ])

        logger.info("Exported node CSV to %s", path)

    # -- Adjacency matrix -------------------------------------------------

    def to_adjacency_csv(self, path: str | Path,
                         node_type: NodeType | None = None,
                         edge_type: EdgeType | None = None) -> None:
        """Export adjacency matrix as CSV (for smaller graphs)."""
        g = self._graph
        if node_type:
            keep = {nid for nid, d in g.nodes(data=True)
                    if d.get("node_type") == node_type.value}
            g = g.subgraph(keep)

        nodes = sorted(g.nodes())
        if len(nodes) > 5000:
            raise ValueError(f"Adjacency matrix too large: {len(nodes)} nodes")

        matrix: dict[str, dict[str, float]] = {n: {m: 0.0 for m in nodes} for n in nodes}
        for u, v, data in g.edges(data=True):
            if edge_type and data.get("edge_type") != edge_type.value:
                continue
            w = data.get("weight", 1.0)
            matrix[u][v] = max(matrix[u][v], w)

        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([""] + nodes)
            for n in nodes:
                writer.writerow([n] + [matrix[n][m] for m in nodes])

        logger.info("Exported adjacency CSV to %s (%d x %d)", path, len(nodes), len(nodes))

    # -- Summary export ---------------------------------------------------

    def export_summary(self, path: str | Path) -> None:
        """Export a high-level graph summary as JSON."""
        g = self._graph
        node_types = {}
        for _, data in g.nodes(data=True):
            nt = data.get("node_type", "unknown")
            node_types[nt] = node_types.get(nt, 0) + 1

        edge_types = {}
        for _, _, data in g.edges(data=True):
            et = data.get("edge_type", "unknown")
            edge_types[et] = edge_types.get(et, 0) + 1

        summary = {
            "total_nodes": g.number_of_nodes(),
            "total_edges": g.number_of_edges(),
            "node_type_counts": dict(sorted(node_types.items())),
            "edge_type_counts": dict(sorted(edge_types.items())),
            "density": round(nx.density(g), 6) if g.number_of_nodes() > 1 else 0.0,
        }

        Path(path).write_text(
            json.dumps(summary, indent=2, default=str), encoding="utf-8",
        )
        logger.info("Exported graph summary to %s", path)
