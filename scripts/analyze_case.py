#!/usr/bin/env python3
"""
Interactive CLI for single-case analysis with RareOncoGraph.

Accepts a patient case (mutations, clinical features, diagnosis) and
returns transfer-learning recommendations including analog cancers,
treatment hypotheses, evidence grounding, and confidence scores.

Supports both interactive prompts and JSON file input for automation.

Usage:
    python -m scripts.analyze_case --interactive
    python -m scripts.analyze_case --input case.json --output result.json
    python -m scripts.analyze_case --gene BRAF --variant V600E --diagnosis ACC
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="analyze_case",
        description="Analyze a rare-cancer case and get transfer-learning recommendations.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  %(prog)s --interactive\n"
            "  %(prog)s --gene BRAF --variant V600E --diagnosis ACC\n"
            "  %(prog)s --input case.json --output result.json\n"
        ),
    )
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--interactive", action="store_true",
        help="Enter case details interactively via prompts.",
    )
    input_group.add_argument(
        "--input", type=Path, metavar="FILE",
        help="JSON file containing case details.",
    )
    input_group.add_argument(
        "--gene", type=str,
        help="Quick mode: specify gene symbol (use with --variant and --diagnosis).",
    )
    parser.add_argument("--variant", type=str, help="Variant name (e.g. V600E).")
    parser.add_argument("--diagnosis", type=str, help="Diagnosis code (e.g. ACC).")
    parser.add_argument("--age", type=int, help="Patient age.")
    parser.add_argument("--site", type=str, help="Anatomical site.")
    parser.add_argument(
        "--additional-mutations", nargs="+", metavar="GENE:VARIANT",
        help="Additional mutations as GENE:VARIANT pairs.",
    )
    parser.add_argument(
        "--output", type=Path,
        help="Write results to JSON file.",
    )
    parser.add_argument(
        "--format", default="rich",
        choices=["rich", "json", "text"],
        help="Output display format (default: rich).",
    )
    parser.add_argument(
        "--top-k", type=int, default=5,
        help="Number of top analog recommendations (default: 5).",
    )
    parser.add_argument(
        "--include-evidence", action="store_true", default=True,
        help="Include evidence grounding detail (default: True).",
    )
    parser.add_argument("--no-evidence", dest="include_evidence", action="store_false")
    parser.add_argument(
        "--confidence-threshold", type=float, default=0.3,
        help="Minimum confidence to show a recommendation (default: 0.3).",
    )
    parser.add_argument(
        "--log-level", default="WARNING",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args()


def _configure_logging(level: str) -> None:
    from config.logging_config import setup_logging
    setup_logging(level=level, module="analyze_case")


def _interactive_input() -> dict:
    """Gather case details interactively."""
    print("\n╔══════════════════════════════════════════════════╗")
    print("║      RareOncoGraph Interactive Case Analysis     ║")
    print("╚══════════════════════════════════════════════════╝\n")

    case: dict = {"mutations": [], "clinical_features": {}}

    diagnosis = input("  Diagnosis (OncoTree code, e.g. ACC): ").strip()
    if diagnosis:
        case["diagnosis"] = diagnosis

    age_str = input("  Patient age (or press Enter to skip): ").strip()
    if age_str.isdigit():
        case["clinical_features"]["age"] = int(age_str)

    site = input("  Anatomical site (or press Enter to skip): ").strip()
    if site:
        case["clinical_features"]["anatomical_site"] = site

    stage = input("  Stage (I-IV, or press Enter to skip): ").strip()
    if stage:
        case["clinical_features"]["stage"] = stage

    print("\n  Enter mutations (one per line, format GENE:VARIANT, empty line to finish):")
    while True:
        mut = input("    > ").strip()
        if not mut:
            break
        parts = mut.split(":", 1)
        gene = parts[0].strip().upper()
        variant = parts[1].strip() if len(parts) > 1 else ""
        case["mutations"].append({"gene": gene, "variant": variant})

    # CNVs
    print("\n  Enter copy-number events (GENE:AMP or GENE:DEL, empty line to finish):")
    case["cnvs"] = []
    while True:
        cnv = input("    > ").strip()
        if not cnv:
            break
        parts = cnv.split(":", 1)
        gene = parts[0].strip().upper()
        event = parts[1].strip().upper() if len(parts) > 1 else "AMP"
        case["cnvs"].append({"gene": gene, "event": event})

    prior_tx = input("\n  Prior treatments (comma-separated, or Enter to skip): ").strip()
    if prior_tx:
        case["clinical_features"]["prior_treatments"] = [
            t.strip() for t in prior_tx.split(",") if t.strip()
        ]

    return case


def _build_case_from_args(args: argparse.Namespace) -> dict:
    """Build case dict from quick-mode CLI arguments."""
    case: dict = {"mutations": [], "clinical_features": {}}

    if args.gene:
        case["mutations"].append({
            "gene": args.gene.upper(),
            "variant": args.variant or "",
        })
    if args.diagnosis:
        case["diagnosis"] = args.diagnosis
    if args.age is not None:
        case["clinical_features"]["age"] = args.age
    if args.site:
        case["clinical_features"]["anatomical_site"] = args.site
    if args.additional_mutations:
        for pair in args.additional_mutations:
            parts = pair.split(":", 1)
            case["mutations"].append({
                "gene": parts[0].strip().upper(),
                "variant": parts[1].strip() if len(parts) > 1 else "",
            })
    return case


def _load_case(path: Path) -> dict:
    """Load case from JSON file."""
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _print_rich(result: dict, args: argparse.Namespace) -> None:
    """Pretty-print analysis results using rich formatting."""
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table

    console = Console()

    # Header
    case_info = result.get("case_summary", {})
    diagnosis = case_info.get("diagnosis", "Unknown")
    console.print(Panel(
        f"[bold]Diagnosis:[/bold] {diagnosis}\n"
        f"[bold]Mutations:[/bold] {', '.join(case_info.get('mutations', []))}\n"
        f"[bold]Analysis ID:[/bold] {result.get('analysis_id', 'N/A')}",
        title="Case Summary", border_style="blue",
    ))

    # Analog recommendations
    analogs = result.get("analog_recommendations", [])
    if analogs:
        table = Table(title="Analog Cancer Recommendations", show_lines=True)
        table.add_column("Rank", width=5, justify="center")
        table.add_column("Analog Disease", min_width=20)
        table.add_column("Type", width=12)
        table.add_column("Confidence", width=12, justify="center")
        table.add_column("Rationale", min_width=30)

        for i, analog in enumerate(analogs, 1):
            conf = analog.get("confidence", 0)
            color = "green" if conf >= 0.7 else "yellow" if conf >= 0.4 else "red"
            table.add_row(
                str(i),
                analog.get("disease_name", "?"),
                analog.get("analog_type", "?"),
                f"[{color}]{conf:.2f}[/{color}]",
                analog.get("rationale", ""),
            )
        console.print(table)

    # Treatment hypotheses
    hypotheses = result.get("treatment_hypotheses", [])
    if hypotheses:
        table = Table(title="Treatment Hypotheses", show_lines=True)
        table.add_column("#", width=4, justify="center")
        table.add_column("Drug/Regimen", min_width=20)
        table.add_column("Evidence Tier", width=18)
        table.add_column("Source", min_width=15)
        table.add_column("Confidence", width=12, justify="center")

        for i, hyp in enumerate(hypotheses, 1):
            table.add_row(
                str(i),
                hyp.get("drug", "?"),
                hyp.get("evidence_tier", "?"),
                hyp.get("source_disease", "?"),
                f"{hyp.get('confidence', 0):.2f}",
            )
        console.print(table)

    # Warnings
    warnings = result.get("warnings", [])
    if warnings:
        for w in warnings:
            console.print(f"  [yellow]⚠[/yellow] {w}")


def _print_text(result: dict) -> None:
    """Plain-text output."""
    print(json.dumps(result, indent=2, default=str))


async def _analyze(case: dict, args: argparse.Namespace) -> dict:
    """Run the full analysis pipeline on a case."""
    from rareoncograph.case_mapper.case_model import CaseModel
    from rareoncograph.transfer.reasoner import TransferReasoner

    logger = logging.getLogger("analyze_case")
    logger.info("Analyzing case: %s", case.get("diagnosis", "unknown"))

    # Build case model
    case_model = CaseModel.from_dict(case)

    # Run transfer reasoning
    reasoner = TransferReasoner()
    result = await reasoner.analyze(
        case=case_model,
        top_k=args.top_k,
        include_evidence=args.include_evidence,
        confidence_threshold=args.confidence_threshold,
    )

    return result


async def _run(args: argparse.Namespace) -> int:
    logger = logging.getLogger("analyze_case")

    # Build case from input source
    if args.interactive:
        case = _interactive_input()
    elif args.input:
        if not args.input.exists():
            print(f"Error: Input file not found: {args.input}", file=sys.stderr)
            return 1
        case = _load_case(args.input)
    else:
        case = _build_case_from_args(args)
        if not case["mutations"]:
            print("Error: --gene is required in quick mode.", file=sys.stderr)
            return 1

    logger.info("Case loaded: diagnosis=%s, mutations=%d",
                case.get("diagnosis", "?"), len(case.get("mutations", [])))

    # Run analysis
    start = time.perf_counter()
    try:
        result = await _analyze(case, args)
    except Exception as exc:
        logger.error("Analysis failed: %s", exc, exc_info=True)
        print(f"\nAnalysis failed: {exc}", file=sys.stderr)
        return 1
    elapsed = time.perf_counter() - start
    result["elapsed_seconds"] = round(elapsed, 2)

    # Output
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2, default=str)
        print(f"\nResults written to {args.output}")

    if args.format == "rich":
        _print_rich(result, args)
    elif args.format == "json":
        _print_text(result)
    else:
        _print_text(result)

    print(f"\n  Analysis completed in {elapsed:.2f}s")
    return 0


def main() -> None:
    args = _parse_args()
    _configure_logging(args.log_level)
    exit_code = asyncio.run(_run(args))
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
