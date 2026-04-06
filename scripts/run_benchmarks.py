#!/usr/bin/env python3
"""
CLI script to run the RareOncoGraph benchmark suite.

Evaluates system performance on standardized tasks: analog retrieval,
drug repurposing, evidence grounding, leave-one-out cross-validation,
and few-shot classification.

Usage:
    python -m scripts.run_benchmarks --benchmarks retrieval repurposing
    python -m scripts.run_benchmarks --all --output-dir results/ --compare-baseline
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from pathlib import Path

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

AVAILABLE_BENCHMARKS = {
    "retrieval":   "Analog retrieval (recall@k, MRR, NDCG)",
    "repurposing": "Drug repurposing prediction (precision, hit rate)",
    "evidence":    "Evidence grounding accuracy (AMP tier, direction)",
    "loo":         "Leave-one-out cross-validation (per rare cancer)",
    "fewshot":     "Few-shot classification (1/5/10-shot accuracy)",
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="run_benchmarks",
        description="Run the RareOncoGraph benchmark suite.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Available benchmarks:\n" +
            "\n".join(f"  {k:14s}  {v}" for k, v in AVAILABLE_BENCHMARKS.items())
        ),
    )
    bench_group = parser.add_mutually_exclusive_group(required=True)
    bench_group.add_argument(
        "--benchmarks", nargs="+", metavar="NAME",
        choices=list(AVAILABLE_BENCHMARKS.keys()),
        help="Benchmarks to run.",
    )
    bench_group.add_argument(
        "--all", action="store_true",
        help="Run all benchmarks.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/benchmarks"),
        help="Directory for results output (default: results/benchmarks).",
    )
    parser.add_argument(
        "--compare-baseline", action="store_true",
        help="Compare against saved baseline results.",
    )
    parser.add_argument(
        "--baseline-dir", type=Path, default=Path("results/baselines"),
        help="Directory containing baseline result files.",
    )
    parser.add_argument(
        "--datasets-dir", type=Path, default=Path("rareoncograph/benchmarks/datasets"),
        help="Directory containing benchmark datasets.",
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=None,
        help="Model checkpoint to evaluate (default: latest).",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--k-values", nargs="+", type=int, default=[1, 3, 5, 10],
        help="k values for recall@k metrics (default: 1 3 5 10).",
    )
    parser.add_argument(
        "--n-folds", type=int, default=5,
        help="Number of cross-validation folds for LOO (default: 5).",
    )
    parser.add_argument(
        "--format", default="json",
        choices=["json", "csv", "markdown"],
        help="Output format for results (default: json).",
    )
    parser.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _configure_logging(level: str) -> None:
    from config.logging_config import setup_logging
    setup_logging(level=level, module="run_benchmarks")


def _get_benchmark_runner(name: str):
    """Instantiate the benchmark runner for a given benchmark name."""
    from rareoncograph.benchmarks.analog_retrieval import AnalogRetrievalBenchmark
    from rareoncograph.benchmarks.drug_repurposing import DrugRepurposingBenchmark
    from rareoncograph.benchmarks.evidence_grounding import EvidenceGroundingBenchmark
    from rareoncograph.benchmarks.few_shot_eval import FewShotEvalBenchmark
    from rareoncograph.benchmarks.leave_one_out import LeaveOneOutBenchmark

    runners = {
        "retrieval":   AnalogRetrievalBenchmark,
        "repurposing": DrugRepurposingBenchmark,
        "evidence":    EvidenceGroundingBenchmark,
        "loo":         LeaveOneOutBenchmark,
        "fewshot":     FewShotEvalBenchmark,
    }
    return runners[name]()


def _load_baseline(name: str, baseline_dir: Path) -> dict | None:
    """Load baseline results for comparison."""
    path = baseline_dir / f"{name}_baseline.json"
    if path.exists():
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    return None


def _compare_results(current: dict, baseline: dict) -> list[str]:
    """Compare current results against baseline, return diff lines."""
    diffs: list[str] = []
    for metric, value in current.get("metrics", {}).items():
        base_val = baseline.get("metrics", {}).get(metric)
        if base_val is not None and isinstance(value, (int, float)):
            delta = value - base_val
            direction = "↑" if delta > 0 else "↓" if delta < 0 else "="
            diffs.append(f"  {metric:30s}  {base_val:.4f} → {value:.4f}  {direction} ({delta:+.4f})")
    return diffs


def _save_results(results: dict, name: str, output_dir: Path, fmt: str) -> Path:
    """Save benchmark results in the requested format."""
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")

    if fmt == "json":
        path = output_dir / f"{name}_{timestamp}.json"
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2, default=str)
    elif fmt == "csv":
        import csv
        path = output_dir / f"{name}_{timestamp}.csv"
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["metric", "value"])
            for k, v in results.get("metrics", {}).items():
                writer.writerow([k, v])
    elif fmt == "markdown":
        path = output_dir / f"{name}_{timestamp}.md"
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(f"# Benchmark: {name}\n\n")
            fh.write(f"**Date**: {timestamp}\n\n")
            fh.write("| Metric | Value |\n|--------|-------|\n")
            for k, v in results.get("metrics", {}).items():
                fh.write(f"| {k} | {v} |\n")
    else:
        path = output_dir / f"{name}_{timestamp}.json"
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2, default=str)

    return path


async def _run(args: argparse.Namespace) -> int:
    logger = logging.getLogger("run_benchmarks")
    benchmarks = list(AVAILABLE_BENCHMARKS.keys()) if args.all else args.benchmarks

    logger.info("Running benchmarks: %s", benchmarks)

    if args.dry_run:
        for name in benchmarks:
            print(f"  [dry-run] Would run: {name} – {AVAILABLE_BENCHMARKS[name]}")
        return 0

    import random
    import numpy as np
    random.seed(args.seed)
    np.random.seed(args.seed)

    all_results: dict[str, dict] = {}
    pbar = tqdm(total=len(benchmarks), desc="Benchmarks", unit="bench",
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]")

    for name in benchmarks:
        pbar.set_postfix_str(name)
        try:
            runner = _get_benchmark_runner(name)
            config = {
                "k_values": args.k_values,
                "n_folds": args.n_folds,
                "seed": args.seed,
                "checkpoint": str(args.checkpoint) if args.checkpoint else None,
                "datasets_dir": str(args.datasets_dir),
            }
            results = await runner.run(config=config)
            all_results[name] = results

            # Save individual result
            path = _save_results(results, name, args.output_dir, args.format)
            logger.info("Benchmark '%s' complete → %s", name, path)

            # Compare to baseline
            if args.compare_baseline:
                baseline = _load_baseline(name, args.baseline_dir)
                if baseline:
                    diffs = _compare_results(results, baseline)
                    if diffs:
                        print(f"\n  Baseline comparison for {name}:")
                        for d in diffs:
                            print(d)
                else:
                    logger.warning("No baseline found for '%s'", name)

        except Exception as exc:
            logger.error("Benchmark '%s' failed: %s", name, exc)
            all_results[name] = {"error": str(exc)}
        pbar.update(1)

    pbar.close()

    # Final summary
    print("\n" + "=" * 70)
    print("Benchmark Results Summary")
    print("=" * 70)
    for name, results in all_results.items():
        if "error" in results:
            print(f"\n  {name}: FAILED – {results['error']}")
        else:
            print(f"\n  {name}: {AVAILABLE_BENCHMARKS[name]}")
            for metric, value in results.get("metrics", {}).items():
                if isinstance(value, float):
                    print(f"    {metric:30s}  {value:.4f}")
                else:
                    print(f"    {metric:30s}  {value}")
    print("=" * 70)

    errors = sum(1 for r in all_results.values() if "error" in r)
    return 1 if errors > 0 else 0


def main() -> None:
    args = _parse_args()
    _configure_logging(args.log_level)
    start = time.perf_counter()
    exit_code = asyncio.run(_run(args))
    elapsed = time.perf_counter() - start
    logging.getLogger("run_benchmarks").info("All benchmarks done in %.1fs", elapsed)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
