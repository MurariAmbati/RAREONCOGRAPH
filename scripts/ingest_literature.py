#!/usr/bin/env python3
"""
CLI script to ingest biomedical literature from PubMed and Europe PMC.

Searches for rare-cancer articles, extracts structured annotations
(gene–disease associations, variant mentions, drug terms), and loads
them as Paper → EvidenceStatement nodes in the knowledge graph.

Usage:
    python -m scripts.ingest_literature --query "adrenocortical carcinoma BRAF"
    python -m scripts.ingest_literature --sources pubmed europepmc --max-results 500
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time
from datetime import date, timedelta
from pathlib import Path

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="ingest_literature",
        description="Ingest biomedical literature into RareOncoGraph.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  %(prog)s --query 'uveal melanoma BAP1'\n"
            "  %(prog)s --query 'mesothelioma immunotherapy' --sources pubmed europepmc\n"
            "  %(prog)s --disease-codes ACC CHOL --max-results 1000\n"
        ),
    )
    query_group = parser.add_mutually_exclusive_group(required=True)
    query_group.add_argument(
        "--query", type=str,
        help="Free-text PubMed/Europe PMC search query.",
    )
    query_group.add_argument(
        "--disease-codes", nargs="+", metavar="CODE",
        help="Generate queries from disease codes (OncoTree/TCGA).",
    )
    query_group.add_argument(
        "--pmids", nargs="+", metavar="PMID",
        help="Ingest specific PubMed IDs directly.",
    )
    parser.add_argument(
        "--sources", nargs="+", default=["pubmed"],
        choices=["pubmed", "europepmc", "pmc"],
        help="Literature databases to search (default: pubmed).",
    )
    parser.add_argument(
        "--max-results", type=int, default=200,
        help="Maximum articles to retrieve per query (default: 200).",
    )
    parser.add_argument(
        "--date-range", nargs=2, metavar=("FROM", "TO"),
        help="Restrict to publication date range (YYYY-MM-DD YYYY-MM-DD).",
    )
    parser.add_argument(
        "--last-n-days", type=int, metavar="N",
        help="Shortcut: fetch articles from the last N days only.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/literature"),
        help="Directory to cache retrieved articles (default: data/literature).",
    )
    parser.add_argument(
        "--extract-entities", action="store_true", default=True,
        help="Run NER extraction for genes, variants, drugs (default: True).",
    )
    parser.add_argument(
        "--no-extract-entities", dest="extract_entities", action="store_false",
    )
    parser.add_argument(
        "--skip-graph-load", action="store_true",
        help="Fetch and process only; do not load into graph.",
    )
    parser.add_argument(
        "--min-relevance", type=float, default=0.3,
        help="Minimum relevance score to keep an article (0-1, default: 0.3).",
    )
    parser.add_argument(
        "--batch-size", type=int, default=50,
        help="Batch size for graph loading (default: 50).",
    )
    parser.add_argument(
        "--workers", type=int, default=2,
        help="Concurrent fetch workers (default: 2).",
    )
    parser.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _configure_logging(level: str) -> None:
    from config.logging_config import setup_logging
    setup_logging(level=level, module="ingest_literature")


def _resolve_date_range(args: argparse.Namespace) -> tuple[str, str] | None:
    if args.last_n_days:
        end = date.today()
        start = end - timedelta(days=args.last_n_days)
        return start.isoformat(), end.isoformat()
    if args.date_range:
        return args.date_range[0], args.date_range[1]
    return None


def _build_queries(args: argparse.Namespace) -> list[str]:
    """Build search queries from CLI arguments."""
    if args.query:
        return [args.query]
    if args.pmids:
        return []  # Direct PMID fetch, no search needed
    if args.disease_codes:
        from rareoncograph.constants import TCGA_RARE_STUDIES
        queries: list[str] = []
        for code in args.disease_codes:
            name = TCGA_RARE_STUDIES.get(code.upper(), code)
            queries.append(f'"{name}" AND (rare cancer OR treatment OR genomic)')
        return queries
    return []


def _get_literature_adapter(source: str):
    """Return the literature adapter for a source."""
    from rareoncograph.adapters.literature import EuropePMCAdapter, PubMedAdapter

    adapters = {
        "pubmed": PubMedAdapter,
        "europepmc": EuropePMCAdapter,
        "pmc": PubMedAdapter,  # PMC uses same E-utils
    }
    cls = adapters.get(source)
    if cls is None:
        raise ValueError(f"Unknown literature source: {source}")
    return cls()


async def _search_source(
    source: str, query: str, max_results: int,
    date_range: tuple[str, str] | None,
) -> list:
    """Search a single literature source and return article records."""
    adapter = _get_literature_adapter(source)
    kwargs: dict = {"query": query, "max_results": max_results}
    if date_range:
        kwargs["min_date"] = date_range[0]
        kwargs["max_date"] = date_range[1]
    return await adapter.search(**kwargs)


async def _fetch_by_pmids(pmids: list[str]) -> list:
    """Directly fetch articles by their PubMed IDs."""
    from rareoncograph.adapters.literature import PubMedAdapter
    adapter = PubMedAdapter()
    return await adapter.fetch_by_ids(pmids)


async def _run(args: argparse.Namespace) -> int:
    logger = logging.getLogger("ingest_literature")
    queries = _build_queries(args)
    date_range = _resolve_date_range(args)

    logger.info("Literature ingestion: sources=%s, queries=%d, max=%d",
                args.sources, len(queries), args.max_results)

    if args.dry_run:
        if args.pmids:
            print(f"  [dry-run] Would fetch {len(args.pmids)} PMIDs")
        for q in queries:
            for src in args.sources:
                print(f"  [dry-run] {src}: {q!r} (max {args.max_results})")
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Phase 1: Search / fetch
    all_articles: list = []
    n_tasks = max(len(queries) * len(args.sources), 1)
    pbar = tqdm(total=n_tasks + 2, desc="Literature", unit="step",
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]")

    if args.pmids:
        pbar.set_postfix_str("fetching PMIDs")
        all_articles = await _fetch_by_pmids(args.pmids)
        pbar.update(1)
    else:
        for query in queries:
            for source in args.sources:
                pbar.set_postfix_str(f"search {source}")
                try:
                    results = await _search_source(
                        source, query, args.max_results, date_range,
                    )
                    all_articles.extend(results)
                    logger.info("[%s] Query %r returned %d articles",
                                source, query[:40], len(results))
                except Exception as exc:
                    logger.error("[%s] Search failed for %r: %s", source, query[:40], exc)
                pbar.update(1)

    # Deduplicate by PMID
    seen_pmids: set[str] = set()
    unique_articles: list = []
    for article in all_articles:
        pmid = getattr(article, "pmid", None) or getattr(article, "id", None)
        if pmid and str(pmid) not in seen_pmids:
            seen_pmids.add(str(pmid))
            unique_articles.append(article)
    logger.info("Deduplicated: %d → %d unique articles",
                len(all_articles), len(unique_articles))

    # Phase 2: Entity extraction
    extracted: list = unique_articles
    if args.extract_entities and unique_articles:
        pbar.set_postfix_str("extracting entities")
        try:
            from rareoncograph.evidence.retrieval import LiteratureEntityExtractor
            extractor = LiteratureEntityExtractor()
            extracted = await extractor.extract_batch(
                unique_articles, min_relevance=args.min_relevance,
            )
            logger.info("Entity extraction: %d → %d relevant articles",
                        len(unique_articles), len(extracted))
        except Exception as exc:
            logger.error("Entity extraction failed: %s", exc)
            extracted = unique_articles
    pbar.update(1)

    # Phase 3: Load to graph
    loaded = 0
    if not args.skip_graph_load and extracted:
        pbar.set_postfix_str("loading to graph")
        try:
            from rareoncograph.pipelines.ingestion import LiteratureIngestionPipeline
            pipeline = LiteratureIngestionPipeline()
            result = await pipeline.load_articles(
                articles=extracted,
                batch_size=args.batch_size,
            )
            loaded = result.get("loaded", 0)
            logger.info("Loaded %d articles into graph", loaded)
        except Exception as exc:
            logger.error("Graph load failed: %s", exc)
    pbar.update(1)
    pbar.close()

    # Summary
    print("\n" + "=" * 60)
    print("Literature Ingestion Summary")
    print("=" * 60)
    print(f"  Queries          : {len(queries)}")
    print(f"  Sources          : {', '.join(args.sources)}")
    print(f"  Articles found   : {len(all_articles):,}")
    print(f"  After dedup      : {len(unique_articles):,}")
    print(f"  After filtering  : {len(extracted):,}")
    print(f"  Loaded to graph  : {loaded:,}")
    print("=" * 60)

    return 0


def main() -> None:
    args = _parse_args()
    _configure_logging(args.log_level)
    start = time.perf_counter()
    exit_code = asyncio.run(_run(args))
    elapsed = time.perf_counter() - start
    logging.getLogger("ingest_literature").info("Completed in %.1fs", elapsed)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
