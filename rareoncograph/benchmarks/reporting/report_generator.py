"""
Benchmark report generation for RareOncoGraph.

Generates comprehensive benchmark reports: Markdown/HTML tables, LaTeX
export, comparison with prior runs, and statistical significance tests
(bootstrap CI, paired permutation test).
"""

from __future__ import annotations

import datetime
import json
import logging
import math
import random
from pathlib import Path
from typing import Any, Optional, Sequence

from pydantic import BaseModel, Field

from rareoncograph.exceptions import BenchmarkConfigError
from rareoncograph.types import BenchmarkResult, EvaluationReport

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Report configuration
# ---------------------------------------------------------------------------

class ReportConfig(BaseModel):
    """Configuration for report generation."""
    title: str = "RareOncoGraph Benchmark Report"
    author: str = "RareOncoGraph Team"
    include_per_query: bool = True
    include_baselines: bool = True
    include_ci: bool = True
    include_latex: bool = False
    n_bootstrap: int = 1000
    confidence_level: float = 0.95
    decimal_places: int = 4
    output_format: str = "markdown"  # markdown, html, latex


# ---------------------------------------------------------------------------
# Statistical utilities
# ---------------------------------------------------------------------------

def _bootstrap_ci(
    values: list[float],
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Bootstrap confidence interval for the mean."""
    if len(values) < 2:
        return (values[0], values[0]) if values else (0.0, 0.0)

    rng = random.Random(seed)
    n = len(values)
    alpha = (1 - confidence) / 2
    boot_means: list[float] = []

    for _ in range(n_bootstrap):
        sample = [values[rng.randint(0, n - 1)] for _ in range(n)]
        boot_means.append(sum(sample) / n)

    boot_means.sort()
    lo = boot_means[max(0, int(alpha * n_bootstrap))]
    hi = boot_means[min(n_bootstrap - 1, int((1 - alpha) * n_bootstrap) - 1)]
    return (round(lo, 6), round(hi, 6))


def _paired_permutation_test(
    a: list[float],
    b: list[float],
    n_permutations: int = 5000,
    seed: int = 42,
) -> float:
    """
    Two-sided paired permutation test.
    Returns p-value: probability that the observed difference is due to
    chance.
    """
    if len(a) != len(b) or len(a) < 2:
        return 1.0

    rng = random.Random(seed)
    n = len(a)
    observed_diff = abs(sum(a) / n - sum(b) / n)

    count_extreme = 0
    for _ in range(n_permutations):
        perm_a: list[float] = []
        perm_b: list[float] = []
        for i in range(n):
            if rng.random() < 0.5:
                perm_a.append(a[i])
                perm_b.append(b[i])
            else:
                perm_a.append(b[i])
                perm_b.append(a[i])
        perm_diff = abs(sum(perm_a) / n - sum(perm_b) / n)
        if perm_diff >= observed_diff:
            count_extreme += 1

    return count_extreme / n_permutations


def _cohens_d(a: list[float], b: list[float]) -> float:
    """Cohen's d effect size."""
    if len(a) < 2 or len(b) < 2:
        return 0.0
    mean_a = sum(a) / len(a)
    mean_b = sum(b) / len(b)
    var_a = sum((x - mean_a) ** 2 for x in a) / (len(a) - 1)
    var_b = sum((x - mean_b) ** 2 for x in b) / (len(b) - 1)
    pooled_std = math.sqrt((var_a + var_b) / 2)
    return (mean_a - mean_b) / pooled_std if pooled_std > 0 else 0.0


# ---------------------------------------------------------------------------
# Report Generator
# ---------------------------------------------------------------------------

class ReportGenerator:
    """
    Generate comprehensive benchmark reports in Markdown, HTML, or LaTeX.
    """

    def __init__(self, config: Optional[ReportConfig] = None) -> None:
        self._config = config or ReportConfig()
        self._logger = logging.getLogger(f"{__name__}.ReportGenerator")

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def generate(
        self,
        results: list[BenchmarkResult],
        baselines: Optional[dict[str, list[BenchmarkResult]]] = None,
        output_path: Optional[Path] = None,
    ) -> str:
        """Generate a full report and optionally save to file."""
        fmt = self._config.output_format.lower()

        if fmt == "markdown":
            content = self._generate_markdown(results, baselines)
        elif fmt == "html":
            content = self._generate_html(results, baselines)
        elif fmt == "latex":
            content = self._generate_latex(results, baselines)
        else:
            raise BenchmarkConfigError(f"Unknown format: {fmt}")

        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(content, encoding="utf-8")
            self._logger.info("Report saved to %s", output_path)

        return content

    # ------------------------------------------------------------------
    # Markdown
    # ------------------------------------------------------------------

    def _generate_markdown(
        self,
        results: list[BenchmarkResult],
        baselines: Optional[dict[str, list[BenchmarkResult]]],
    ) -> str:
        dp = self._config.decimal_places
        lines: list[str] = [
            f"# {self._config.title}",
            "",
            f"**Generated**: {datetime.datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}",
            f"**Author**: {self._config.author}",
            "",
            "## Summary",
            "",
        ]

        # Group by benchmark
        grouped = self._group_by_benchmark(results)

        for bench_name, bench_results in sorted(grouped.items()):
            lines.append(f"### {bench_name}")
            lines.append("")
            lines.append(f"| Metric | Value | Std | N | 95% CI |")
            lines.append(f"|--------|------:|----:|--:|--------|")

            for r in sorted(bench_results, key=lambda x: x.metric_name):
                ci_str = ""
                if self._config.include_ci and r.details:
                    per_query = r.details.get("per_query", r.details.get("per_cancer", {}))
                    if per_query and isinstance(per_query, dict):
                        vals = list(per_query.values())
                        if all(isinstance(v, (int, float)) for v in vals) and len(vals) >= 2:
                            lo, hi = _bootstrap_ci(
                                vals,
                                n_bootstrap=self._config.n_bootstrap,
                                confidence=self._config.confidence_level,
                            )
                            ci_str = f"[{lo:.{dp}f}, {hi:.{dp}f}]"

                std_str = f"{r.std:.{dp}f}" if r.std is not None else "—"
                lines.append(
                    f"| {r.metric_name} | {r.value:.{dp}f} | "
                    f"{std_str} | {r.n_samples} | {ci_str} |"
                )

            lines.append("")

        # Baseline comparison
        if baselines and self._config.include_baselines:
            lines.extend(self._markdown_baseline_comparison(results, baselines))

        # Per-query details
        if self._config.include_per_query:
            lines.extend(self._markdown_per_query_details(results))

        return "\n".join(lines)

    def _markdown_baseline_comparison(
        self,
        current: list[BenchmarkResult],
        baselines: dict[str, list[BenchmarkResult]],
    ) -> list[str]:
        lines = ["## Baseline Comparison", ""]
        dp = self._config.decimal_places

        current_map = {(r.benchmark_name, r.metric_name): r for r in current}

        for bl_name, bl_results in sorted(baselines.items()):
            lines.append(f"### vs {bl_name}")
            lines.append("")
            lines.append("| Benchmark | Metric | Baseline | Current | Delta | p-value | Effect |")
            lines.append("|-----------|--------|--------:|--------:|------:|--------:|-------:|")

            for br in bl_results:
                key = (br.benchmark_name, br.metric_name)
                cr = current_map.get(key)
                if cr is None:
                    continue

                delta = cr.value - br.value
                sign = "+" if delta > 0 else ""

                p_val_str = "—"
                effect_str = "—"
                br_pq = br.details.get("per_query", br.details.get("per_cancer", {}))
                cr_pq = cr.details.get("per_query", cr.details.get("per_cancer", {}))
                if isinstance(br_pq, dict) and isinstance(cr_pq, dict):
                    common_keys = set(br_pq) & set(cr_pq)
                    if len(common_keys) >= 3:
                        a_vals = [br_pq[k] for k in sorted(common_keys)]
                        b_vals = [cr_pq[k] for k in sorted(common_keys)]
                        p_val = _paired_permutation_test(a_vals, b_vals)
                        p_val_str = f"{p_val:.4f}"
                        d = _cohens_d(b_vals, a_vals)
                        effect_str = f"{d:.2f}"

                lines.append(
                    f"| {br.benchmark_name} | {br.metric_name} | "
                    f"{br.value:.{dp}f} | {cr.value:.{dp}f} | "
                    f"{sign}{delta:.{dp}f} | {p_val_str} | {effect_str} |"
                )

            lines.append("")

        return lines

    def _markdown_per_query_details(
        self,
        results: list[BenchmarkResult],
    ) -> list[str]:
        lines = ["## Per-Query Details", ""]
        dp = self._config.decimal_places

        for r in results:
            pq = r.details.get("per_query", r.details.get("per_cancer", {}))
            if not isinstance(pq, dict) or not pq:
                continue
            if not all(isinstance(v, (int, float)) for v in pq.values()):
                continue

            lines.append(f"### {r.benchmark_name} / {r.metric_name}")
            lines.append("")
            lines.append("| Query | Value |")
            lines.append("|-------|------:|")
            for qname, qval in sorted(pq.items(), key=lambda x: -x[1]):
                lines.append(f"| {qname} | {qval:.{dp}f} |")
            lines.append("")

        return lines

    # ------------------------------------------------------------------
    # HTML
    # ------------------------------------------------------------------

    def _generate_html(
        self,
        results: list[BenchmarkResult],
        baselines: Optional[dict[str, list[BenchmarkResult]]],
    ) -> str:
        md = self._generate_markdown(results, baselines)
        # Minimal Markdown → HTML conversion
        html_lines = [
            "<!DOCTYPE html>",
            "<html><head>",
            f"<title>{self._config.title}</title>",
            "<style>",
            "body{font-family:sans-serif;max-width:900px;margin:auto;padding:20px}",
            "table{border-collapse:collapse;width:100%;margin:10px 0}",
            "th,td{border:1px solid #ddd;padding:6px 10px;text-align:right}",
            "th{background:#f5f5f5;text-align:left}",
            "h1,h2,h3{color:#333}",
            "</style></head><body>",
        ]

        for line in md.split("\n"):
            if line.startswith("# "):
                html_lines.append(f"<h1>{line[2:]}</h1>")
            elif line.startswith("## "):
                html_lines.append(f"<h2>{line[3:]}</h2>")
            elif line.startswith("### "):
                html_lines.append(f"<h3>{line[4:]}</h3>")
            elif line.startswith("|") and not line.startswith("|---"):
                cells = [c.strip() for c in line.split("|")[1:-1]]
                tag = "th" if all(not c[0].isdigit() and not c.startswith("[") and not c.startswith("+") and not c.startswith("-") and not c.startswith("—") for c in cells if c) else "td"
                row = "".join(f"<{tag}>{c}</{tag}>" for c in cells)
                html_lines.append(f"<tr>{row}</tr>")
            elif line.startswith("**"):
                html_lines.append(f"<p><strong>{line.strip('*')}</strong></p>")
            elif line.strip():
                html_lines.append(f"<p>{line}</p>")

        html_lines.append("</body></html>")
        return "\n".join(html_lines)

    # ------------------------------------------------------------------
    # LaTeX
    # ------------------------------------------------------------------

    def _generate_latex(
        self,
        results: list[BenchmarkResult],
        baselines: Optional[dict[str, list[BenchmarkResult]]],
    ) -> str:
        dp = self._config.decimal_places
        lines: list[str] = [
            r"\documentclass{article}",
            r"\usepackage{booktabs,siunitx}",
            r"\title{" + self._config.title + "}",
            r"\author{" + self._config.author + "}",
            r"\date{" + datetime.datetime.utcnow().strftime("%Y-%m-%d") + "}",
            r"\begin{document}",
            r"\maketitle",
            "",
        ]

        grouped = self._group_by_benchmark(results)

        for bench_name, bench_results in sorted(grouped.items()):
            safe_name = bench_name.replace("_", r"\_")
            lines.append(r"\section{" + safe_name + "}")
            lines.append(r"\begin{table}[ht]")
            lines.append(r"\centering")
            lines.append(
                r"\begin{tabular}{l S[table-format=1."
                + str(dp)
                + r"] S[table-format=1."
                + str(dp)
                + r"] c}"
            )
            lines.append(r"\toprule")
            lines.append(r"Metric & {Value} & {Std} & {N} \\")
            lines.append(r"\midrule")

            for r in sorted(bench_results, key=lambda x: x.metric_name):
                metric_safe = r.metric_name.replace("_", r"\_").replace("@", r"@")
                std_str = f"{r.std:.{dp}f}" if r.std is not None else "---"
                lines.append(
                    f"{metric_safe} & {r.value:.{dp}f} & {std_str} & {r.n_samples} \\\\"
                )

            lines.append(r"\bottomrule")
            lines.append(r"\end{tabular}")
            lines.append(r"\caption{Results for " + safe_name + "}")
            lines.append(r"\end{table}")
            lines.append("")

        lines.append(r"\end{document}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _group_by_benchmark(
        results: list[BenchmarkResult],
    ) -> dict[str, list[BenchmarkResult]]:
        grouped: dict[str, list[BenchmarkResult]] = {}
        for r in results:
            grouped.setdefault(r.benchmark_name, []).append(r)
        return grouped

    def save_json_report(
        self,
        results: list[BenchmarkResult],
        output_path: Path,
    ) -> None:
        """Save raw results as machine-readable JSON."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "title": self._config.title,
            "generated_at": datetime.datetime.utcnow().isoformat(),
            "results": [r.model_dump(mode="json") for r in results],
        }
        output_path.write_text(
            json.dumps(data, indent=2, default=str),
            encoding="utf-8",
        )
        self._logger.info("JSON report saved to %s", output_path)
