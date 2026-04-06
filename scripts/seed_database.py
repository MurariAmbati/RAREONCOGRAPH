#!/usr/bin/env python3
"""
Seed the RareOncoGraph database with initial reference data.

Loads ontology hierarchies, reference gene lists, disease packs,
pathway definitions, and curated seed data into the knowledge graph
so the system is ready for patient-case analysis.

Usage:
    python -m scripts.seed_database
    python -m scripts.seed_database --reset --skip-ontologies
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


SEED_PHASES = [
    ("oncotree",     "OncoTree disease hierarchy"),
    ("ncit",         "NCI Thesaurus cancer terms"),
    ("orphanet",     "Orphanet rare-disease identifiers"),
    ("seer",         "SEER rare-cancer tier classifications"),
    ("unify",        "Cross-ontology disease unification"),
    ("genes",        "Reference gene set (HUGO + cancer gene census)"),
    ("pathways",     "Pathway definitions (Reactome hallmarks)"),
    ("disease_packs","Built-in disease pack data"),
    ("drug_vocab",   "Drug vocabulary (NCI drug dictionary)"),
    ("cell_lines",   "Reference cell-line annotations (CCLE)"),
]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="seed_database",
        description="Seed the RareOncoGraph database with reference data.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Phases:\n" +
            "\n".join(f"  {k:16s}  {v}" for k, v in SEED_PHASES) +
            "\n\nExamples:\n"
            "  %(prog)s                       # seed everything\n"
            "  %(prog)s --reset               # clear graph first, then seed\n"
            "  %(prog)s --phases oncotree genes pathways\n"
        ),
    )
    parser.add_argument(
        "--reset", action="store_true",
        help="⚠ Clear ALL existing data before seeding. Destructive!",
    )
    parser.add_argument(
        "--phases", nargs="+", metavar="PHASE",
        choices=[p[0] for p in SEED_PHASES],
        help="Only run specific seed phases (default: all).",
    )
    parser.add_argument(
        "--skip-ontologies", action="store_true",
        help="Skip ontology loading (oncotree, ncit, orphanet, seer, unify).",
    )
    parser.add_argument(
        "--neo4j-uri", default=None,
        help="Neo4j Bolt URI override.",
    )
    parser.add_argument(
        "--batch-size", type=int, default=500,
        help="Batch size for graph writes (default: 500).",
    )
    parser.add_argument(
        "--data-dir", type=Path, default=Path("data/seed"),
        help="Directory containing seed data files (default: data/seed).",
    )
    parser.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--force", action="store_true",
        help="Skip confirmation prompt for --reset.",
    )
    return parser.parse_args()


def _configure_logging(level: str) -> None:
    from config.logging_config import setup_logging
    setup_logging(level=level, module="seed_database")


ONTOLOGY_PHASES = {"oncotree", "ncit", "orphanet", "seer", "unify"}


def _get_phases(args: argparse.Namespace) -> list[tuple[str, str]]:
    """Determine which seed phases to run."""
    if args.phases:
        phase_keys = set(args.phases)
    else:
        phase_keys = {p[0] for p in SEED_PHASES}

    if args.skip_ontologies:
        phase_keys -= ONTOLOGY_PHASES

    return [(k, v) for k, v in SEED_PHASES if k in phase_keys]


async def _clear_database(neo4j_uri: str | None) -> None:
    """Drop all nodes and edges from the graph."""
    from rareoncograph.graph_builder.builder import GraphBuilder
    builder = GraphBuilder(backend="neo4j", neo4j_uri=neo4j_uri)
    await builder.clear_all()


async def _run_seed_phase(
    phase_key: str,
    data_dir: Path,
    neo4j_uri: str | None,
    batch_size: int,
) -> dict:
    """Run a single seed phase and return statistics."""
    logger = logging.getLogger("seed_database")
    stats: dict = {"nodes": 0, "edges": 0, "errors": []}

    if phase_key == "oncotree":
        from rareoncograph.ontologies.oncotree import OncoTreeLoader
        loader = OncoTreeLoader(neo4j_uri=neo4j_uri, batch_size=batch_size)
        result = await loader.load()
        stats["nodes"] = result.get("terms_loaded", 0)
        stats["edges"] = result.get("hierarchy_edges", 0)

    elif phase_key == "ncit":
        from rareoncograph.ontologies.ncit import NCItLoader
        loader = NCItLoader(neo4j_uri=neo4j_uri, batch_size=batch_size)
        result = await loader.load()
        stats["nodes"] = result.get("terms_loaded", 0)
        stats["edges"] = result.get("edges", 0)

    elif phase_key == "orphanet":
        from rareoncograph.ontologies.orphanet import OrphanetLoader
        loader = OrphanetLoader(neo4j_uri=neo4j_uri, batch_size=batch_size)
        result = await loader.load()
        stats["nodes"] = result.get("disorders_loaded", 0)
        stats["edges"] = result.get("edges", 0)

    elif phase_key == "seer":
        from rareoncograph.ontologies.seer import SEERLoader
        loader = SEERLoader(neo4j_uri=neo4j_uri, batch_size=batch_size)
        result = await loader.load()
        stats["nodes"] = result.get("classifications", 0)

    elif phase_key == "unify":
        from rareoncograph.ontologies.unifier import OntologyUnifier
        unifier = OntologyUnifier(neo4j_uri=neo4j_uri)
        result = await unifier.unify()
        stats["edges"] = result.get("mappings_created", 0)

    elif phase_key == "genes":
        from rareoncograph.pipelines.ingestion import GeneReferenceLoader
        loader = GeneReferenceLoader(neo4j_uri=neo4j_uri, batch_size=batch_size,
                                     data_dir=data_dir)
        result = await loader.load()
        stats["nodes"] = result.get("genes_loaded", 0)

    elif phase_key == "pathways":
        from rareoncograph.pipelines.ingestion import PathwayLoader
        loader = PathwayLoader(neo4j_uri=neo4j_uri, batch_size=batch_size,
                               data_dir=data_dir)
        result = await loader.load()
        stats["nodes"] = result.get("pathways_loaded", 0)
        stats["edges"] = result.get("membership_edges", 0)

    elif phase_key == "disease_packs":
        from rareoncograph.disease_packs.pack_loader import PackLoader
        loader = PackLoader(neo4j_uri=neo4j_uri)
        result = await loader.load_all_builtin()
        stats["nodes"] = result.get("packs_loaded", 0)

    elif phase_key == "drug_vocab":
        from rareoncograph.pipelines.ingestion import DrugVocabLoader
        loader = DrugVocabLoader(neo4j_uri=neo4j_uri, batch_size=batch_size,
                                 data_dir=data_dir)
        result = await loader.load()
        stats["nodes"] = result.get("drugs_loaded", 0)

    elif phase_key == "cell_lines":
        from rareoncograph.pipelines.ingestion import CellLineLoader
        loader = CellLineLoader(neo4j_uri=neo4j_uri, batch_size=batch_size,
                                data_dir=data_dir)
        result = await loader.load()
        stats["nodes"] = result.get("cell_lines_loaded", 0)

    else:
        stats["errors"].append(f"Unknown phase: {phase_key}")

    return stats


async def _run(args: argparse.Namespace) -> int:
    logger = logging.getLogger("seed_database")
    phases = _get_phases(args)

    logger.info("Database seeding: %d phases, reset=%s", len(phases), args.reset)

    if args.dry_run:
        if args.reset:
            print("  [dry-run] Would CLEAR all graph data")
        for key, desc in phases:
            print(f"  [dry-run] Would seed: {key} – {desc}")
        return 0

    # Reset confirmation
    if args.reset:
        if not args.force:
            answer = input(
                f"\n  {'\033[91m'}⚠ This will DELETE ALL DATA in the graph. "
                f"Type 'yes' to confirm: {'\033[0m'}"
            )
            if answer.strip().lower() != "yes":
                print("  Aborted.")
                return 1
        print("  Clearing database…")
        await _clear_database(args.neo4j_uri)
        logger.info("Database cleared")

    all_stats: list[dict] = []
    pbar = tqdm(total=len(phases), desc="Seeding", unit="phase",
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]")

    for phase_key, description in phases:
        pbar.set_postfix_str(description[:35])
        try:
            stats = await _run_seed_phase(
                phase_key, args.data_dir, args.neo4j_uri, args.batch_size,
            )
            stats["phase"] = phase_key
            all_stats.append(stats)
            logger.info("Phase '%s' done: +%d nodes, +%d edges",
                        phase_key, stats.get("nodes", 0), stats.get("edges", 0))
        except Exception as exc:
            all_stats.append({
                "phase": phase_key, "nodes": 0, "edges": 0,
                "errors": [str(exc)],
            })
            logger.error("Phase '%s' failed: %s", phase_key, exc)
        pbar.update(1)

    pbar.close()

    # Summary
    total_nodes = sum(s.get("nodes", 0) for s in all_stats)
    total_edges = sum(s.get("edges", 0) for s in all_stats)
    total_errors = sum(len(s.get("errors", [])) for s in all_stats)

    print("\n" + "=" * 60)
    print("Database Seeding Summary")
    print("=" * 60)
    for s in all_stats:
        errs = s.get("errors", [])
        status = "OK" if not errs else "FAIL"
        print(f"  {s['phase']:16s}  nodes={s.get('nodes', 0):>6,}  "
              f"edges={s.get('edges', 0):>6,}  [{status}]")
    print("-" * 60)
    print(f"  Total nodes  : {total_nodes:,}")
    print(f"  Total edges  : {total_edges:,}")
    print(f"  Errors       : {total_errors}")
    if total_errors:
        for s in all_stats:
            for err in s.get("errors", []):
                print(f"    • {s['phase']}: {err}")
    print("=" * 60)

    return 1 if total_errors > 0 else 0


def main() -> None:
    args = _parse_args()
    _configure_logging(args.log_level)
    start = time.perf_counter()
    exit_code = asyncio.run(_run(args))
    elapsed = time.perf_counter() - start
    logging.getLogger("seed_database").info("Seeding done in %.1fs", elapsed)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
