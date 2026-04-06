#!/usr/bin/env python3
"""
CLI script to ingest TCGA data through the RareOncoGraph pipeline.

Downloads mutation, clinical, expression, and copy-number data from
the NCI Genomic Data Commons (GDC) for the specified TCGA projects
and loads them into the knowledge graph.

Usage:
    python -m scripts.ingest_tcga --projects ACC CHOL MESO --data-types mutations clinical
    python -m scripts.ingest_tcga --all-rare --neo4j-uri bolt://localhost:7687
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time
from pathlib import Path

from tqdm import tqdm

# ---------------------------------------------------------------------------
# Project imports (deferred to allow --help without full import chain)
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="ingest_tcga",
        description="Ingest TCGA rare-cancer data from the GDC into RareOncoGraph.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  %(prog)s --projects ACC CHOL MESO\n"
            "  %(prog)s --all-rare --data-types mutations clinical\n"
            "  %(prog)s --all-rare --include-donors --output-dir data/tcga\n"
        ),
    )
    proj_group = parser.add_mutually_exclusive_group(required=True)
    proj_group.add_argument(
        "--projects", nargs="+", metavar="CODE",
        help="TCGA study codes to ingest (e.g. ACC CHOL MESO).",
    )
    proj_group.add_argument(
        "--all-rare", action="store_true",
        help="Ingest all TCGA rare-cancer studies defined in constants.",
    )
    parser.add_argument(
        "--include-donors", action="store_true",
        help="Also ingest common-cancer donor studies for transfer learning.",
    )
    parser.add_argument(
        "--data-types", nargs="+", default=["mutations", "clinical", "cnv", "expression"],
        choices=["mutations", "clinical", "cnv", "expression", "methylation", "fusions"],
        help="Data types to download (default: mutations clinical cnv expression).",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/tcga"),
        help="Directory to store raw downloads (default: data/tcga).",
    )
    parser.add_argument(
        "--neo4j-uri", default=None,
        help="Neo4j Bolt URI override (default: from settings).",
    )
    parser.add_argument(
        "--skip-download", action="store_true",
        help="Skip GDC download; only load previously-downloaded files.",
    )
    parser.add_argument(
        "--page-size", type=int, default=500,
        help="GDC API page size (default: 500).",
    )
    parser.add_argument(
        "--workers", type=int, default=4,
        help="Number of concurrent download workers (default: 4).",
    )
    parser.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Show what would be ingested but don't execute.",
    )
    return parser.parse_args()


def _configure_logging(level: str) -> None:
    from config.logging_config import setup_logging
    setup_logging(level=level, module="ingest_tcga")


def _resolve_projects(args: argparse.Namespace) -> list[str]:
    from rareoncograph.constants import TCGA_COMMON_DONOR_STUDIES, TCGA_RARE_STUDIES

    if args.all_rare:
        projects = list(TCGA_RARE_STUDIES.keys())
    else:
        projects = [p.upper() for p in args.projects]

    if args.include_donors:
        projects.extend(TCGA_COMMON_DONOR_STUDIES.keys())

    # Deduplicate while preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for p in projects:
        if p not in seen:
            seen.add(p)
            unique.append(p)
    return unique


async def _download_project(
    project_code: str,
    data_types: list[str],
    output_dir: Path,
    page_size: int,
    pbar: tqdm,
) -> dict:
    """Download one TCGA project from GDC."""
    from rareoncograph.adapters.genomic import GDCAdapter

    logger = logging.getLogger("ingest_tcga")
    adapter = GDCAdapter()
    results: dict = {"project": project_code, "files": 0, "records": 0, "errors": []}
    project_dir = output_dir / project_code
    project_dir.mkdir(parents=True, exist_ok=True)

    for dtype in data_types:
        pbar.set_postfix_str(f"{project_code}/{dtype}")
        try:
            records = await adapter.fetch_project_data(
                project_id=f"TCGA-{project_code}",
                data_type=dtype,
                output_dir=project_dir,
                page_size=page_size,
            )
            results["files"] += 1
            results["records"] += len(records) if records else 0
            logger.info("Downloaded %s/%s: %d records", project_code, dtype,
                        len(records) if records else 0)
        except Exception as exc:
            results["errors"].append(f"{dtype}: {exc}")
            logger.error("Failed %s/%s: %s", project_code, dtype, exc)
        pbar.update(1)

    return results


async def _load_to_graph(
    project_code: str,
    data_types: list[str],
    output_dir: Path,
    neo4j_uri: str | None,
    pbar: tqdm,
) -> dict:
    """Parse downloaded files and load into the knowledge graph."""
    from rareoncograph.pipelines.ingestion import TCGAIngestionPipeline

    logger = logging.getLogger("ingest_tcga")
    pipeline = TCGAIngestionPipeline(neo4j_uri_override=neo4j_uri)
    project_dir = output_dir / project_code
    stats: dict = {"nodes_created": 0, "edges_created": 0, "errors": []}

    for dtype in data_types:
        pbar.set_postfix_str(f"loading {project_code}/{dtype}")
        try:
            result = await pipeline.load_data_type(
                project_code=project_code,
                data_type=dtype,
                source_dir=project_dir,
            )
            stats["nodes_created"] += result.get("nodes_created", 0)
            stats["edges_created"] += result.get("edges_created", 0)
            logger.info("Loaded %s/%s → %d nodes, %d edges", project_code, dtype,
                        result.get("nodes_created", 0), result.get("edges_created", 0))
        except Exception as exc:
            stats["errors"].append(f"{dtype}: {exc}")
            logger.error("Load failed %s/%s: %s", project_code, dtype, exc)
        pbar.update(1)

    return stats


async def _run(args: argparse.Namespace) -> int:
    logger = logging.getLogger("ingest_tcga")
    projects = _resolve_projects(args)
    data_types = args.data_types
    total_steps = len(projects) * len(data_types) * 2  # download + load

    logger.info("Starting TCGA ingestion for %d projects, %d data types",
                len(projects), len(data_types))
    logger.info("Projects: %s", ", ".join(projects))
    logger.info("Data types: %s", ", ".join(data_types))

    if args.dry_run:
        for p in projects:
            for dt in data_types:
                print(f"  [dry-run] Would ingest TCGA-{p}/{dt}")
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_download_results: list[dict] = []
    all_load_results: list[dict] = []

    pbar = tqdm(total=total_steps, desc="TCGA Ingestion", unit="step",
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]")

    # Phase 1: Download
    if not args.skip_download:
        sem = asyncio.Semaphore(args.workers)

        async def _bounded_download(proj: str) -> dict:
            async with sem:
                return await _download_project(proj, data_types, args.output_dir,
                                               args.page_size, pbar)

        all_download_results = await asyncio.gather(
            *[_bounded_download(p) for p in projects]
        )
    else:
        logger.info("Skipping download phase (--skip-download)")
        pbar.update(len(projects) * len(data_types))

    # Phase 2: Load to graph
    for project in projects:
        result = await _load_to_graph(project, data_types, args.output_dir,
                                      args.neo4j_uri, pbar)
        all_load_results.append(result)

    pbar.close()

    # Summary
    total_nodes = sum(r.get("nodes_created", 0) for r in all_load_results)
    total_edges = sum(r.get("edges_created", 0) for r in all_load_results)
    total_errors = sum(len(r.get("errors", [])) for r in all_download_results + all_load_results)

    print("\n" + "=" * 60)
    print("TCGA Ingestion Summary")
    print("=" * 60)
    print(f"  Projects processed : {len(projects)}")
    print(f"  Data types         : {', '.join(data_types)}")
    print(f"  Nodes created      : {total_nodes:,}")
    print(f"  Edges created      : {total_edges:,}")
    print(f"  Errors             : {total_errors}")
    if total_errors:
        for r in all_download_results + all_load_results:
            for err in r.get("errors", []):
                print(f"    • {r.get('project', '?')}: {err}")
    print("=" * 60)

    return 1 if total_errors > 0 else 0


def main() -> None:
    args = _parse_args()
    _configure_logging(args.log_level)
    start = time.perf_counter()
    exit_code = asyncio.run(_run(args))
    elapsed = time.perf_counter() - start
    logging.getLogger("ingest_tcga").info("Completed in %.1fs (exit=%d)", elapsed, exit_code)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
