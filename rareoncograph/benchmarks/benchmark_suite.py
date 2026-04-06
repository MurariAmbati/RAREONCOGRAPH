"""
Benchmark orchestration suite for RareOncoGraph.

The :class:`BenchmarkSuite` coordinates all benchmark tasks, collects results,
generates reports, and compares against historical baselines.
"""

from __future__ import annotations

import datetime
import logging
import time
from pathlib import Path
from typing import Any, Optional, Sequence

from pydantic import BaseModel, Field

from rareoncograph.exceptions import BenchmarkConfigError, BenchmarkExecutionError
from rareoncograph.types import BenchmarkResult, EvaluationReport

logger = logging.getLogger(__name__)


class BenchmarkConfig(BaseModel):
    """Configuration for a benchmark run."""
    run_id: str = ""
    model_name: str = "rareoncograph"
    model_version: str = "0.1.0"
    output_dir: str = "benchmark_results"
    baselines_dir: Optional[str] = None
    benchmarks_to_run: list[str] = Field(default_factory=lambda: [
        "analog_retrieval",
        "drug_repurposing",
        "evidence_grounding",
        "leave_one_out",
        "few_shot",
    ])
    random_seed: int = 42
    n_bootstrap: int = 1000
    confidence_level: float = 0.95
    max_parallel_tasks: int = 4
    verbose: bool = True


class BenchmarkTiming(BaseModel):
    """Timing information for a single benchmark."""
    benchmark_name: str
    start_time: datetime.datetime
    end_time: Optional[datetime.datetime] = None
    duration_seconds: float = 0.0
    status: str = "pending"  # pending, running, completed, failed


class BenchmarkRunSummary(BaseModel):
    """Summary of a complete benchmark run."""
    run_id: str
    config: BenchmarkConfig
    timings: list[BenchmarkTiming] = Field(default_factory=list)
    results: list[BenchmarkResult] = Field(default_factory=list)
    report: Optional[EvaluationReport] = None
    total_duration_seconds: float = 0.0
    timestamp: datetime.datetime = Field(default_factory=datetime.datetime.utcnow)
    errors: dict[str, str] = Field(default_factory=dict)


class BenchmarkSuite:
    """
    Orchestrate all benchmark tasks for RareOncoGraph.

    Usage::

        suite = BenchmarkSuite(config=BenchmarkConfig(model_name="v2"))
        summary = suite.run_all()
        suite.print_summary(summary)
        suite.save_results(summary, Path("results/"))
    """

    def __init__(self, config: Optional[BenchmarkConfig] = None) -> None:
        self._config = config or BenchmarkConfig()
        if not self._config.run_id:
            self._config.run_id = datetime.datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        self._logger = logging.getLogger(f"{__name__}.BenchmarkSuite")
        self._benchmark_registry: dict[str, Any] = {}
        self._baselines: dict[str, list[BenchmarkResult]] = {}

    # -------------------------------------------------------------------------
    # Benchmark registration
    # -------------------------------------------------------------------------

    def register_benchmark(self, name: str, benchmark_instance: Any) -> None:
        """Register a benchmark instance with a unique name."""
        self._benchmark_registry[name] = benchmark_instance
        self._logger.info("Registered benchmark: %s", name)

    def _ensure_default_benchmarks(self) -> None:
        """Lazy-register default benchmarks if not already registered."""
        from rareoncograph.benchmarks.analog_retrieval import AnalogRetrievalBenchmark
        from rareoncograph.benchmarks.drug_repurposing import DrugRepurposingBenchmark
        from rareoncograph.benchmarks.evidence_grounding import EvidenceGroundingBenchmark
        from rareoncograph.benchmarks.few_shot_eval import FewShotEvaluationBenchmark
        from rareoncograph.benchmarks.leave_one_out import LeaveOneOutBenchmark

        defaults = {
            "analog_retrieval": AnalogRetrievalBenchmark,
            "drug_repurposing": DrugRepurposingBenchmark,
            "evidence_grounding": EvidenceGroundingBenchmark,
            "leave_one_out": LeaveOneOutBenchmark,
            "few_shot": FewShotEvaluationBenchmark,
        }
        for name, cls in defaults.items():
            if name not in self._benchmark_registry:
                self._benchmark_registry[name] = cls(seed=self._config.random_seed)

    # -------------------------------------------------------------------------
    # Baseline management
    # -------------------------------------------------------------------------

    def load_baselines(self, path: Optional[Path] = None) -> None:
        """Load historical baseline results for comparison."""
        baselines_path = path or (
            Path(self._config.baselines_dir) if self._config.baselines_dir else None
        )
        if baselines_path is None or not baselines_path.exists():
            self._logger.info("No baselines directory found; skipping baseline load")
            return

        import json
        for fp in sorted(baselines_path.glob("*.json")):
            try:
                raw = json.loads(fp.read_text(encoding="utf-8"))
                results = [BenchmarkResult.model_validate(r) for r in raw.get("results", [])]
                self._baselines[fp.stem] = results
                self._logger.info("Loaded baseline: %s (%d results)", fp.stem, len(results))
            except Exception as exc:
                self._logger.warning("Failed to load baseline %s: %s", fp.name, exc)

    # -------------------------------------------------------------------------
    # Execution
    # -------------------------------------------------------------------------

    def run_all(self) -> BenchmarkRunSummary:
        """Run all configured benchmarks and collect results."""
        self._ensure_default_benchmarks()

        summary = BenchmarkRunSummary(
            run_id=self._config.run_id,
            config=self._config,
        )

        global_start = time.time()
        self._logger.info("Starting benchmark run %s", self._config.run_id)

        for bench_name in self._config.benchmarks_to_run:
            benchmark = self._benchmark_registry.get(bench_name)
            if benchmark is None:
                self._logger.warning("Benchmark '%s' not registered; skipping", bench_name)
                summary.errors[bench_name] = "Not registered"
                continue

            timing = BenchmarkTiming(
                benchmark_name=bench_name,
                start_time=datetime.datetime.utcnow(),
                status="running",
            )

            try:
                self._logger.info("Running benchmark: %s", bench_name)
                results = benchmark.run()
                timing.end_time = datetime.datetime.utcnow()
                timing.duration_seconds = (
                    timing.end_time - timing.start_time
                ).total_seconds()
                timing.status = "completed"
                summary.results.extend(results)
                self._logger.info(
                    "Benchmark '%s' completed in %.1fs (%d results)",
                    bench_name,
                    timing.duration_seconds,
                    len(results),
                )
            except Exception as exc:
                timing.end_time = datetime.datetime.utcnow()
                timing.duration_seconds = (
                    timing.end_time - timing.start_time
                ).total_seconds()
                timing.status = "failed"
                summary.errors[bench_name] = str(exc)
                self._logger.error("Benchmark '%s' failed: %s", bench_name, exc)

            summary.timings.append(timing)

        summary.total_duration_seconds = time.time() - global_start

        # Build evaluation report
        summary.report = EvaluationReport(
            model_name=self._config.model_name,
            model_version=self._config.model_version,
            results=summary.results,
            baselines=self._baselines,
            config=self._config.model_dump(),
        )

        self._logger.info(
            "Benchmark run %s completed in %.1fs — %d results, %d errors",
            self._config.run_id,
            summary.total_duration_seconds,
            len(summary.results),
            len(summary.errors),
        )
        return summary

    def run_single(self, benchmark_name: str) -> list[BenchmarkResult]:
        """Run a single benchmark by name."""
        self._ensure_default_benchmarks()
        benchmark = self._benchmark_registry.get(benchmark_name)
        if benchmark is None:
            raise BenchmarkConfigError(f"Unknown benchmark: {benchmark_name}")
        return benchmark.run()

    # -------------------------------------------------------------------------
    # Comparison & analysis
    # -------------------------------------------------------------------------

    def compare_with_baselines(
        self, current_results: list[BenchmarkResult]
    ) -> list[dict[str, Any]]:
        """Compare current results against historical baselines."""
        comparisons: list[dict[str, Any]] = []

        current_by_key: dict[tuple[str, str], BenchmarkResult] = {}
        for r in current_results:
            current_by_key[(r.benchmark_name, r.metric_name)] = r

        for baseline_name, baseline_results in self._baselines.items():
            for br in baseline_results:
                key = (br.benchmark_name, br.metric_name)
                current = current_by_key.get(key)
                if current is None:
                    continue

                delta = current.value - br.value
                pct_change = (delta / br.value * 100) if br.value != 0 else 0.0
                improved = delta > 0  # assumes higher is better

                comparisons.append({
                    "baseline": baseline_name,
                    "benchmark": br.benchmark_name,
                    "metric": br.metric_name,
                    "baseline_value": br.value,
                    "current_value": current.value,
                    "delta": delta,
                    "pct_change": round(pct_change, 2),
                    "improved": improved,
                })

        return comparisons

    def compute_aggregate_score(
        self,
        results: list[BenchmarkResult],
        weights: Optional[dict[str, float]] = None,
    ) -> float:
        """Compute a weighted aggregate score across all benchmarks."""
        if not results:
            return 0.0

        default_weights = {
            "analog_retrieval": 1.0,
            "drug_repurposing": 1.0,
            "evidence_grounding": 1.0,
            "leave_one_out": 1.5,
            "few_shot": 1.5,
        }
        w = weights or default_weights

        weighted_sum = 0.0
        total_weight = 0.0

        for r in results:
            bench_weight = w.get(r.benchmark_name, 1.0)
            weighted_sum += r.value * bench_weight
            total_weight += bench_weight

        return weighted_sum / total_weight if total_weight > 0 else 0.0

    # -------------------------------------------------------------------------
    # Output
    # -------------------------------------------------------------------------

    def save_results(self, summary: BenchmarkRunSummary, output_dir: Path) -> Path:
        """Save benchmark results to JSON."""
        import json
        output_dir.mkdir(parents=True, exist_ok=True)
        fp = output_dir / f"benchmark_{summary.run_id}.json"
        fp.write_text(
            json.dumps(summary.model_dump(mode="json"), indent=2, default=str),
            encoding="utf-8",
        )
        self._logger.info("Results saved to %s", fp)
        return fp

    def print_summary(self, summary: BenchmarkRunSummary) -> None:
        """Print a human-readable summary of the benchmark run."""
        print(f"\n{'='*60}")
        print(f"  RareOncoGraph Benchmark Run: {summary.run_id}")
        print(f"  Model: {self._config.model_name} v{self._config.model_version}")
        print(f"  Duration: {summary.total_duration_seconds:.1f}s")
        print(f"{'='*60}\n")

        for timing in summary.timings:
            status_icon = {
                "completed": "[OK]",
                "failed": "[FAIL]",
                "pending": "[--]",
            }.get(timing.status, "[??]")
            print(
                f"  {status_icon} {timing.benchmark_name:<25} "
                f"{timing.duration_seconds:>6.1f}s"
            )

        if summary.results:
            print(f"\n  {'Metric':<40} {'Value':>10} {'Std':>8}")
            print(f"  {'-'*58}")
            for r in sorted(summary.results, key=lambda x: (x.benchmark_name, x.metric_name)):
                std_str = f"±{r.std:.4f}" if r.std is not None else ""
                print(f"  {r.benchmark_name}/{r.metric_name:<32} {r.value:>10.4f} {std_str:>8}")

        if summary.errors:
            print(f"\n  Errors:")
            for name, err in summary.errors.items():
                print(f"    {name}: {err}")

        # Comparisons
        if self._baselines and summary.results:
            comparisons = self.compare_with_baselines(summary.results)
            if comparisons:
                print(f"\n  Baseline Comparisons:")
                for c in comparisons:
                    arrow = "▲" if c["improved"] else "▼"
                    print(
                        f"    {arrow} {c['benchmark']}/{c['metric']}: "
                        f"{c['baseline_value']:.4f} → {c['current_value']:.4f} "
                        f"({c['pct_change']:+.1f}%)"
                    )

        print(f"\n{'='*60}\n")
