#!/usr/bin/env python3
"""
CLI script to ingest clinical evidence from curated databases.

Fetches evidence statements, variant interpretations, and clinical
annotations from CIViC, ClinVar, ClinGen, and MetaKB. Transforms
records into graph-compatible evidence nodes/edges.

Usage:
    python -m scripts.ingest_evidence --sources civic clinvar metakb
    python -m scripts.ingest_evidence --genes BRAF TP53 --diseases ACC CHOL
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
        prog="ingest_evidence",
        description="Ingest clinical evidence from curated databases into RareOncoGraph.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  %(prog)s --sources civic clinvar\n"
            "  %(prog)s --sources civic --genes BRAF KRAS --update-existing\n"
            "  %(prog)s --all-sources --diseases ACC CHOL MESO\n"
        ),
    )
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument(
        "--sources", nargs="+", metavar="SRC",
        choices=["civic", "clinvar", "clingen", "metakb", "oncokb"],
        help="Evidence sources to ingest.",
    )
    src_group.add_argument(
        "--all-sources", action="store_true",
        help="Ingest from all supported evidence sources.",
    )
    parser.add_argument(
        "--genes", nargs="+", metavar="GENE",
        help="Filter to specific gene symbols (e.g. BRAF TP53).",
    )
    parser.add_argument(
        "--diseases", nargs="+", metavar="CODE",
        help="Filter to specific disease codes (OncoTree or TCGA codes).",
    )
    parser.add_argument(
        "--update-existing", action="store_true",
        help="Update evidence statements that already exist in the graph.",
    )
    parser.add_argument(
        "--since", metavar="DATE",
        help="Only fetch evidence updated after this date (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--batch-size", type=int, default=100,
        help="Records per batch for graph loading (default: 100).",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/evidence"),
        help="Directory to cache raw evidence data (default: data/evidence).",
    )
    parser.add_argument(
        "--export-tsv", action="store_true",
        help="Also export normalized evidence to TSV for review.",
    )
    parser.add_argument(
        "--skip-graph-load", action="store_true",
        help="Download and normalize only; do not load into graph.",
    )
    parser.add_argument(
        "--workers", type=int, default=3,
        help="Concurrent fetch workers per source (default: 3).",
    )
    parser.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _configure_logging(level: str) -> None:
    from config.logging_config import setup_logging
    setup_logging(level=level, module="ingest_evidence")


ALL_SOURCES = ["civic", "clinvar", "clingen", "metakb"]


def _get_sources(args: argparse.Namespace) -> list[str]:
    return ALL_SOURCES if args.all_sources else args.sources


def _get_adapter(source: str):
    """Return the appropriate evidence adapter for the given source."""
    from rareoncograph.adapters.evidence import (
        CIViCAdapter,
        ClinGenAdapter,
        ClinVarAdapter,
        MetaKBAdapter,
    )

    adapters = {
        "civic": CIViCAdapter,
        "clinvar": ClinVarAdapter,
        "clingen": ClinGenAdapter,
        "metakb": MetaKBAdapter,
    }
    cls = adapters.get(source)
    if cls is None:
        raise ValueError(f"Unknown evidence source: {source}")
    return cls()


async def _ingest_source(
    source: str,
    args: argparse.Namespace,
    pbar: tqdm,
) -> dict:
    """Fetch, normalise, and load evidence from a single source."""
    logger = logging.getLogger("ingest_evidence")
    adapter = _get_adapter(source)
    stats = {
        "source": source,
        "fetched": 0, "normalized": 0, "loaded": 0,
        "skipped": 0, "errors": [],
    }

    # Phase 1: Fetch raw evidence
    pbar.set_postfix_str(f"fetching {source}")
    try:
        raw_records = await adapter.fetch_all(
            genes=args.genes,
            diseases=args.diseases,
            since=args.since,
        )
        stats["fetched"] = len(raw_records)
        logger.info("[%s] Fetched %d raw records", source, len(raw_records))
    except Exception as exc:
        stats["errors"].append(f"fetch: {exc}")
        logger.error("[%s] Fetch failed: %s", source, exc)
        pbar.update(3)
        return stats
    pbar.update(1)

    # Phase 2: Normalize to graph-compatible format
    pbar.set_postfix_str(f"normalizing {source}")
    try:
        from rareoncograph.evidence.scoring import EvidenceNormalizer
        normalizer = EvidenceNormalizer()
        normalized = normalizer.normalize_batch(raw_records, source=source)
        stats["normalized"] = len(normalized)
        logger.info("[%s] Normalized %d records", source, len(normalized))
    except Exception as exc:
        stats["errors"].append(f"normalize: {exc}")
        logger.error("[%s] Normalization failed: %s", source, exc)
        pbar.update(2)
        return stats
    pbar.update(1)

    # Optional TSV export
    if args.export_tsv:
        tsv_path = args.output_dir / f"{source}_evidence.tsv"
        args.output_dir.mkdir(parents=True, exist_ok=True)
        _export_to_tsv(normalized, tsv_path)
        logger.info("[%s] Exported TSV to %s", source, tsv_path)

    # Phase 3: Load into graph
    if args.skip_graph_load:
        pbar.update(1)
        return stats

    pbar.set_postfix_str(f"loading {source}")
    try:
        from rareoncograph.pipelines.ingestion import EvidenceIngestionPipeline
        pipeline = EvidenceIngestionPipeline()
        load_result = await pipeline.load_evidence(
            records=normalized,
            source=source,
            batch_size=args.batch_size,
            update_existing=args.update_existing,
        )
        stats["loaded"] = load_result.get("loaded", 0)
        stats["skipped"] = load_result.get("skipped", 0)
        logger.info("[%s] Loaded %d, skipped %d", source,
                    stats["loaded"], stats["skipped"])
    except Exception as exc:
        stats["errors"].append(f"load: {exc}")
        logger.error("[%s] Graph load failed: %s", source, exc)
    pbar.update(1)

    return stats


def _export_to_tsv(records: list, path: Path) -> None:
    """Export normalized evidence records to a TSV file for human review."""
    import csv

    if not records:
        return

    fieldnames = [
        "source", "gene", "variant", "disease", "evidence_tier",
        "amp_tier", "direction", "significance", "drugs", "pmids",
    ]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t",
                                extrasaction="ignore")
        writer.writeheader()
        for rec in records:
            row = {
                "source": getattr(rec, "source", ""),
                "gene": getattr(rec, "gene_symbol", ""),
                "variant": getattr(rec, "variant_name", ""),
                "disease": getattr(rec, "disease_name", ""),
                "evidence_tier": getattr(rec, "evidence_tier", ""),
                "amp_tier": getattr(rec, "amp_tier", ""),
                "direction": getattr(rec, "direction", ""),
                "significance": getattr(rec, "clinical_significance", ""),
                "drugs": "; ".join(getattr(rec, "drugs", []) or []),
                "pmids": "; ".join(str(p) for p in (getattr(rec, "pmids", []) or [])),
            }
            writer.writerow(row)


async def _run(args: argparse.Namespace) -> int:
    logger = logging.getLogger("ingest_evidence")
    sources = _get_sources(args)
    total_steps = len(sources) * 3  # fetch + normalize + load

    logger.info("Evidence ingestion: sources=%s, genes=%s, diseases=%s",
                sources, args.genes, args.diseases)

    if args.dry_run:
        for src in sources:
            print(f"  [dry-run] Would ingest from {src}")
            if args.genes:
                print(f"            Genes filter: {', '.join(args.genes)}")
            if args.diseases:
                print(f"            Diseases filter: {', '.join(args.diseases)}")
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_stats: list[dict] = []

    pbar = tqdm(total=total_steps, desc="Evidence Ingestion", unit="step",
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]")

    for source in sources:
        result = await _ingest_source(source, args, pbar)
        all_stats.append(result)

    pbar.close()

    # Summary
    total_fetched = sum(s["fetched"] for s in all_stats)
    total_loaded = sum(s["loaded"] for s in all_stats)
    total_errors = sum(len(s["errors"]) for s in all_stats)

    print("\n" + "=" * 60)
    print("Evidence Ingestion Summary")
    print("=" * 60)
    for s in all_stats:
        status = "OK" if not s["errors"] else "ERRORS"
        print(f"  {s['source']:12s}  fetched={s['fetched']:>6,}  "
              f"loaded={s['loaded']:>6,}  [{status}]")
    print("-" * 60)
    print(f"  Total fetched: {total_fetched:,}")
    print(f"  Total loaded : {total_loaded:,}")
    print(f"  Errors       : {total_errors}")
    if total_errors:
        for s in all_stats:
            for err in s["errors"]:
                print(f"    • {s['source']}: {err}")
    print("=" * 60)

    return 1 if total_errors > 0 else 0


def main() -> None:
    args = _parse_args()
    _configure_logging(args.log_level)
    start = time.perf_counter()
    exit_code = asyncio.run(_run(args))
    elapsed = time.perf_counter() - start
    logging.getLogger("ingest_evidence").info("Completed in %.1fs", elapsed)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
