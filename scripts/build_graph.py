#!/usr/bin/env python3
"""
CLI script to build or refresh the RareOncoGraph knowledge graph.

Orchestrates assembly of all ingested data (genomic, evidence,
literature, ontology, preclinical) into a unified heterogeneous
knowledge graph, computing edge weights, indexes, and statistics.

Usage:
    python -m scripts.build_graph --mode full --validate --statistics
    python -m scripts.build_graph --mode incremental --since 2026-01-01
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time
from pathlib import Path

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="build_graph",
        description="Build or refresh the RareOncoGraph knowledge graph.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Modes:\n"
            "  full        – Drop and rebuild the entire graph from all sources\n"
            "  incremental – Add/update only data changed since --since date\n"
            "  similarity  – Recompute only the similarity edges\n"
            "  indexes     – Rebuild indexes and constraints only\n"
        ),
    )
    parser.add_argument(
        "--mode", default="full",
        choices=["full", "incremental", "similarity", "indexes"],
        help="Build mode (default: full).",
    )
    parser.add_argument(
        "--since", metavar="DATE",
        help="For incremental mode: only process data updated after this date (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--validate", action="store_true",
        help="Run schema validation after build.",
    )
    parser.add_argument(
        "--statistics", action="store_true",
        help="Print graph statistics after build.",
    )
    parser.add_argument(
        "--export-schema", type=Path, metavar="PATH",
        help="Export final schema definition to a JSON file.",
    )
    parser.add_argument(
        "--neo4j-uri", default=None,
        help="Neo4j Bolt URI override.",
    )
    parser.add_argument(
        "--backend", default="neo4j",
        choices=["neo4j", "networkx", "pyg"],
        help="Graph backend to target (default: neo4j).",
    )
    parser.add_argument(
        "--batch-size", type=int, default=1000,
        help="Batch size for node/edge creation (default: 1000).",
    )
    parser.add_argument(
        "--skip-ontologies", action="store_true",
        help="Skip ontology layer (useful in incremental mode).",
    )
    parser.add_argument(
        "--skip-similarity", action="store_true",
        help="Skip similarity edge computation (expensive step).",
    )
    parser.add_argument(
        "--similarity-threshold", type=float, default=0.4,
        help="Minimum similarity score for edge creation (default: 0.4).",
    )
    parser.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _configure_logging(level: str) -> None:
    from config.logging_config import setup_logging
    setup_logging(level=level, module="build_graph")


BUILD_PHASES = [
    ("ontologies",   "Loading ontology hierarchies (OncoTree, NCIt, Orphanet)"),
    ("diseases",     "Resolving unified disease identities"),
    ("genomic",      "Merging genomic nodes (genes, variants, fusions, CNVs)"),
    ("evidence",     "Linking evidence statements"),
    ("literature",   "Attaching literature (Paper) nodes"),
    ("preclinical",  "Merging preclinical data (cell lines, dependencies, drugs)"),
    ("trials",       "Linking clinical trial nodes"),
    ("similarity",   "Computing multi-view similarity edges"),
    ("indexes",      "Creating indexes and constraints"),
    ("weights",      "Computing final edge weights"),
]


async def _run_full_build(args: argparse.Namespace, pbar: tqdm) -> dict:
    """Full graph build from scratch."""
    from rareoncograph.graph_builder.builder import GraphBuilder

    logger = logging.getLogger("build_graph")
    builder = GraphBuilder(backend=args.backend, neo4j_uri=args.neo4j_uri,
                           batch_size=args.batch_size)
    stats: dict = {
        "nodes_created": 0, "edges_created": 0,
        "phases_completed": 0, "errors": [],
    }

    for phase_key, description in BUILD_PHASES:
        if phase_key == "ontologies" and args.skip_ontologies:
            pbar.update(1)
            continue
        if phase_key == "similarity" and args.skip_similarity:
            pbar.update(1)
            continue

        pbar.set_postfix_str(description[:40])
        try:
            result = await builder.run_phase(
                phase=phase_key,
                similarity_threshold=args.similarity_threshold,
            )
            stats["nodes_created"] += result.get("nodes", 0)
            stats["edges_created"] += result.get("edges", 0)
            stats["phases_completed"] += 1
            logger.info("Phase '%s' complete: +%d nodes, +%d edges",
                        phase_key, result.get("nodes", 0), result.get("edges", 0))
        except Exception as exc:
            stats["errors"].append(f"{phase_key}: {exc}")
            logger.error("Phase '%s' failed: %s", phase_key, exc)
        pbar.update(1)

    return stats


async def _run_incremental(args: argparse.Namespace, pbar: tqdm) -> dict:
    """Incremental update for changed data only."""
    from rareoncograph.graph_builder.builder import GraphBuilder
    from rareoncograph.graph_builder.merger import IncrementalMerger

    logger = logging.getLogger("build_graph")
    builder = GraphBuilder(backend=args.backend, neo4j_uri=args.neo4j_uri,
                           batch_size=args.batch_size)
    merger = IncrementalMerger(builder=builder)
    stats = {"nodes_updated": 0, "edges_updated": 0, "errors": []}

    pbar.set_postfix_str("detecting changes")
    try:
        changeset = await merger.detect_changes(since=args.since)
        logger.info("Detected %d changed entities", len(changeset))
    except Exception as exc:
        stats["errors"].append(f"detection: {exc}")
        return stats
    pbar.update(3)

    pbar.set_postfix_str("merging changes")
    try:
        result = await merger.apply_changes(changeset)
        stats["nodes_updated"] = result.get("nodes", 0)
        stats["edges_updated"] = result.get("edges", 0)
    except Exception as exc:
        stats["errors"].append(f"merge: {exc}")
    pbar.update(5)

    if not args.skip_similarity:
        pbar.set_postfix_str("re-computing affected similarities")
        try:
            await builder.run_phase(
                phase="similarity",
                similarity_threshold=args.similarity_threshold,
                affected_nodes=changeset,
            )
        except Exception as exc:
            stats["errors"].append(f"similarity: {exc}")
    pbar.update(2)

    return stats


async def _validate_graph(backend: str, neo4j_uri: str | None) -> dict:
    """Validate graph against schema."""
    from rareoncograph.graph_builder.validator import GraphValidator

    validator = GraphValidator(backend=backend, neo4j_uri=neo4j_uri)
    return await validator.validate_full()


async def _compute_statistics(backend: str, neo4j_uri: str | None) -> dict:
    """Compute and return graph statistics."""
    from rareoncograph.graph_builder.statistics import GraphStatistics

    gs = GraphStatistics(backend=backend, neo4j_uri=neo4j_uri)
    return await gs.compute()


async def _run(args: argparse.Namespace) -> int:
    logger = logging.getLogger("build_graph")
    logger.info("Graph build: mode=%s, backend=%s", args.mode, args.backend)

    if args.dry_run:
        print(f"  [dry-run] Mode: {args.mode}, Backend: {args.backend}")
        for key, desc in BUILD_PHASES:
            skip = (key == "ontologies" and args.skip_ontologies) or \
                   (key == "similarity" and args.skip_similarity)
            marker = "SKIP" if skip else "RUN"
            print(f"    [{marker}] {desc}")
        return 0

    total = len(BUILD_PHASES)
    pbar = tqdm(total=total, desc="Graph Build", unit="phase",
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]")

    if args.mode == "full":
        stats = await _run_full_build(args, pbar)
    elif args.mode == "incremental":
        stats = await _run_incremental(args, pbar)
    elif args.mode == "similarity":
        from rareoncograph.graph_builder.builder import GraphBuilder
        builder = GraphBuilder(backend=args.backend, neo4j_uri=args.neo4j_uri,
                               batch_size=args.batch_size)
        pbar.set_postfix_str("similarity edges")
        result = await builder.run_phase("similarity",
                                         similarity_threshold=args.similarity_threshold)
        stats = {"edges_created": result.get("edges", 0), "errors": []}
        pbar.update(total)
    elif args.mode == "indexes":
        from rareoncograph.graph_builder.indexer import GraphIndexer
        indexer = GraphIndexer(backend=args.backend, neo4j_uri=args.neo4j_uri)
        pbar.set_postfix_str("indexes + constraints")
        await indexer.create_all()
        stats = {"indexes_created": True, "errors": []}
        pbar.update(total)
    else:
        stats = {"errors": [f"Unknown mode: {args.mode}"]}

    pbar.close()

    # Validation
    if args.validate:
        print("\nRunning schema validation…")
        validation = await _validate_graph(args.backend, args.neo4j_uri)
        n_issues = validation.get("issues", 0)
        print(f"  Validation: {n_issues} issue(s)")
        if validation.get("details"):
            for issue in validation["details"][:20]:
                print(f"    • {issue}")

    # Statistics
    if args.statistics:
        print("\nGraph statistics:")
        graph_stats = await _compute_statistics(args.backend, args.neo4j_uri)
        print(f"  Total nodes      : {graph_stats.get('total_nodes', 0):>10,}")
        print(f"  Total edges      : {graph_stats.get('total_edges', 0):>10,}")
        print(f"  Node types       : {graph_stats.get('node_type_count', 0):>10}")
        print(f"  Edge types       : {graph_stats.get('edge_type_count', 0):>10}")
        if "node_counts" in graph_stats:
            print("\n  Nodes by type:")
            for ntype, count in sorted(graph_stats["node_counts"].items(),
                                       key=lambda x: -x[1]):
                print(f"    {ntype:30s} {count:>8,}")
        if "edge_counts" in graph_stats:
            print("\n  Edges by type (top 20):")
            for etype, count in sorted(graph_stats["edge_counts"].items(),
                                       key=lambda x: -x[1])[:20]:
                print(f"    {etype:30s} {count:>8,}")

    # Schema export
    if args.export_schema:
        from rareoncograph.graph_builder.schema import GraphSchema
        schema = GraphSchema.current()
        args.export_schema.parent.mkdir(parents=True, exist_ok=True)
        with open(args.export_schema, "w", encoding="utf-8") as fh:
            import json
            json.dump(schema.to_dict(), fh, indent=2)
        print(f"\nSchema exported to {args.export_schema}")

    # Final summary
    errors = stats.get("errors", [])
    print("\n" + "=" * 60)
    print("Graph Build Summary")
    print("=" * 60)
    print(f"  Mode          : {args.mode}")
    print(f"  Backend       : {args.backend}")
    for key, val in stats.items():
        if key != "errors":
            print(f"  {key:14s} : {val}")
    print(f"  Errors        : {len(errors)}")
    if errors:
        for err in errors:
            print(f"    • {err}")
    print("=" * 60)

    return 1 if errors else 0


def main() -> None:
    args = _parse_args()
    _configure_logging(args.log_level)
    start = time.perf_counter()
    exit_code = asyncio.run(_run(args))
    elapsed = time.perf_counter() - start
    logging.getLogger("build_graph").info("Completed in %.1fs", elapsed)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
