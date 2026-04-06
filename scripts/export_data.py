#!/usr/bin/env python3
"""
CLI script to export graph data or analysis results from RareOncoGraph.

Supports multiple output formats: JSON, CSV, GraphML, and Neo4j-compatible
CSV for bulk loading. Allows selective export by node types and edge types.

Usage:
    python -m scripts.export_data --format json --output exports/full_graph.json
    python -m scripts.export_data --format csv --node-types disease gene variant
    python -m scripts.export_data --format neo4j-csv --output exports/neo4j/
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import logging
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="export_data",
        description="Export RareOncoGraph data to various formats.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Formats:\n"
            "  json       – Full JSON export (nodes + edges)\n"
            "  csv        – Separate CSV files per node/edge type\n"
            "  graphml    – GraphML format for Cytoscape/Gephi\n"
            "  neo4j-csv  – Neo4j admin import CSV format\n"
        ),
    )
    parser.add_argument(
        "--format", required=True,
        choices=["json", "csv", "graphml", "neo4j-csv"],
        help="Export format.",
    )
    parser.add_argument(
        "--output", type=Path, required=True,
        help="Output file (json/graphml) or directory (csv/neo4j-csv).",
    )
    parser.add_argument(
        "--node-types", nargs="+", metavar="TYPE",
        help="Filter to specific node types (default: all).",
    )
    parser.add_argument(
        "--edge-types", nargs="+", metavar="TYPE",
        help="Filter to specific edge types (default: all).",
    )
    parser.add_argument(
        "--diseases", nargs="+", metavar="CODE",
        help="Export subgraph for specific diseases only.",
    )
    parser.add_argument(
        "--max-nodes", type=int, default=None,
        help="Maximum number of nodes to export (for testing).",
    )
    parser.add_argument(
        "--include-embeddings", action="store_true",
        help="Include embedding vectors in export (can be very large).",
    )
    parser.add_argument(
        "--compress", action="store_true",
        help="Compress output with gzip.",
    )
    parser.add_argument(
        "--backend", default="neo4j",
        choices=["neo4j", "networkx"],
        help="Graph backend to read from (default: neo4j).",
    )
    parser.add_argument(
        "--batch-size", type=int, default=5000,
        help="Batch size for reading from the graph (default: 5000).",
    )
    parser.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _configure_logging(level: str) -> None:
    from config.logging_config import setup_logging
    setup_logging(level=level, module="export_data")


async def _fetch_graph_data(args: argparse.Namespace) -> dict:
    """Fetch nodes and edges from the graph backend."""
    from rareoncograph.graph_builder.builder import GraphBuilder

    builder = GraphBuilder(backend=args.backend)
    nodes = await builder.export_nodes(
        node_types=args.node_types,
        diseases=args.diseases,
        max_nodes=args.max_nodes,
        include_embeddings=args.include_embeddings,
        batch_size=args.batch_size,
    )
    edges = await builder.export_edges(
        edge_types=args.edge_types,
        diseases=args.diseases,
        batch_size=args.batch_size,
    )
    return {"nodes": nodes, "edges": edges}


def _export_json(data: dict, output: Path, compress: bool) -> None:
    """Export data as JSON."""
    output.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(data, indent=2, default=str).encode("utf-8")

    if compress:
        import gzip
        out_path = output.with_suffix(output.suffix + ".gz")
        with gzip.open(out_path, "wb") as fh:
            fh.write(content)
    else:
        with open(output, "wb") as fh:
            fh.write(content)


def _export_csv(data: dict, output_dir: Path, compress: bool) -> None:
    """Export as separate CSV files per type."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Group nodes by type
    nodes_by_type: dict[str, list] = {}
    for node in data["nodes"]:
        ntype = node.get("type", "unknown")
        nodes_by_type.setdefault(ntype, []).append(node)

    for ntype, nodes in nodes_by_type.items():
        path = output_dir / f"nodes_{ntype}.csv"
        if not nodes:
            continue
        fieldnames = sorted({k for n in nodes for k in n.keys()})
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(nodes)

    # Group edges by type
    edges_by_type: dict[str, list] = {}
    for edge in data["edges"]:
        etype = edge.get("type", "unknown")
        edges_by_type.setdefault(etype, []).append(edge)

    for etype, edges in edges_by_type.items():
        path = output_dir / f"edges_{etype}.csv"
        if not edges:
            continue
        fieldnames = sorted({k for e in edges for k in e.keys()})
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(edges)


def _export_graphml(data: dict, output: Path) -> None:
    """Export as GraphML for visualization tools."""
    import networkx as nx

    G = nx.DiGraph()

    for node in data["nodes"]:
        node_id = node.get("id", "")
        attrs = {k: str(v) for k, v in node.items()
                 if k != "id" and not isinstance(v, (list, dict))}
        G.add_node(node_id, **attrs)

    for edge in data["edges"]:
        src = edge.get("source", "")
        tgt = edge.get("target", "")
        attrs = {k: str(v) for k, v in edge.items()
                 if k not in ("source", "target") and not isinstance(v, (list, dict))}
        G.add_edge(src, tgt, **attrs)

    output.parent.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(G, str(output))


def _export_neo4j_csv(data: dict, output_dir: Path) -> None:
    """Export as Neo4j admin import CSV format with headers."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Nodes: group by type, Neo4j header format
    nodes_by_type: dict[str, list] = {}
    for node in data["nodes"]:
        ntype = node.get("type", "unknown")
        nodes_by_type.setdefault(ntype, []).append(node)

    for ntype, nodes in nodes_by_type.items():
        if not nodes:
            continue
        # Build header with Neo4j types
        fields = sorted({k for n in nodes for k in n.keys()} - {"type"})
        header_row = [f"{f}:ID" if f == "id" else f for f in fields]
        header_row.append(":LABEL")

        path = output_dir / f"nodes_{ntype}.csv"
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(header_row)
            for node in nodes:
                row = [_neo4j_val(node.get(f, "")) for f in fields]
                row.append(ntype.title().replace("_", ""))
                writer.writerow(row)

    # Edges
    edges_by_type: dict[str, list] = {}
    for edge in data["edges"]:
        etype = edge.get("type", "unknown")
        edges_by_type.setdefault(etype, []).append(edge)

    for etype, edges in edges_by_type.items():
        if not edges:
            continue
        fields = sorted({k for e in edges for k in e.keys()} - {"type", "source", "target"})
        header_row = [":START_ID"] + [":END_ID"] + fields + [":TYPE"]

        path = output_dir / f"edges_{etype}.csv"
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(header_row)
            for edge in edges:
                row = [edge.get("source", ""), edge.get("target", "")]
                row.extend(_neo4j_val(edge.get(f, "")) for f in fields)
                row.append(etype.upper())
                writer.writerow(row)


def _neo4j_val(value) -> str:
    """Convert a Python value to Neo4j CSV representation."""
    if isinstance(value, list):
        return ";".join(str(v) for v in value)
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value) if value is not None else ""


async def _run(args: argparse.Namespace) -> int:
    logger = logging.getLogger("export_data")
    logger.info("Export: format=%s, output=%s", args.format, args.output)

    if args.dry_run:
        print(f"  [dry-run] Format: {args.format}")
        print(f"  [dry-run] Output: {args.output}")
        print(f"  [dry-run] Node types: {args.node_types or 'all'}")
        print(f"  [dry-run] Edge types: {args.edge_types or 'all'}")
        return 0

    # Fetch data
    print("Fetching graph data…")
    data = await _fetch_graph_data(args)
    n_nodes = len(data["nodes"])
    n_edges = len(data["edges"])
    logger.info("Fetched %d nodes, %d edges", n_nodes, n_edges)

    # Export
    print(f"Exporting {n_nodes:,} nodes and {n_edges:,} edges…")
    if args.format == "json":
        _export_json(data, args.output, args.compress)
    elif args.format == "csv":
        _export_csv(data, args.output, args.compress)
    elif args.format == "graphml":
        _export_graphml(data, args.output)
    elif args.format == "neo4j-csv":
        _export_neo4j_csv(data, args.output)

    print(f"\nExport complete → {args.output}")
    print(f"  Nodes: {n_nodes:,}")
    print(f"  Edges: {n_edges:,}")
    return 0


def main() -> None:
    args = _parse_args()
    _configure_logging(args.log_level)
    start = time.perf_counter()
    exit_code = asyncio.run(_run(args))
    elapsed = time.perf_counter() - start
    logging.getLogger("export_data").info("Export done in %.1fs", elapsed)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
