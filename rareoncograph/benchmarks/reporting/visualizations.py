"""
Benchmark visualizations for RareOncoGraph.

Provides generation of ROC curves, precision-recall curves, confusion
matrices, radar charts, learning-curve plots, and heatmaps — all using
matplotlib.  Figures can be saved to disk or returned as Figure objects
for embedding in reports.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Optional, Sequence

from rareoncograph.types import BenchmarkResult

logger = logging.getLogger(__name__)


def _safe_import_matplotlib():
    """Import matplotlib with non-interactive backend for headless use."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    return plt, mcolors


# ---------------------------------------------------------------------------
# Colour palette
# ---------------------------------------------------------------------------

_PALETTE = [
    "#2196F3", "#FF5722", "#4CAF50", "#FFC107", "#9C27B0",
    "#00BCD4", "#E91E63", "#795548", "#607D8B", "#CDDC39",
]


def _colour(idx: int) -> str:
    return _PALETTE[idx % len(_PALETTE)]


# ---------------------------------------------------------------------------
# Visualizer
# ---------------------------------------------------------------------------

class BenchmarkVisualizer:
    """
    Generate publication-ready benchmark visualisation figures.
    """

    def __init__(
        self,
        output_dir: Optional[Path] = None,
        fig_dpi: int = 150,
        fig_width: float = 8.0,
        fig_height: float = 5.0,
    ) -> None:
        self._output_dir = output_dir
        self._dpi = fig_dpi
        self._width = fig_width
        self._height = fig_height

    def _save_or_return(self, fig: Any, name: str) -> Any:
        if self._output_dir is not None:
            self._output_dir.mkdir(parents=True, exist_ok=True)
            path = self._output_dir / f"{name}.png"
            fig.savefig(str(path), dpi=self._dpi, bbox_inches="tight")
            logger.info("Saved figure to %s", path)
            plt, _ = _safe_import_matplotlib()
            plt.close(fig)
            return path
        return fig

    # ------------------------------------------------------------------
    # Bar chart: metric comparison across benchmarks
    # ------------------------------------------------------------------

    def metric_bar_chart(
        self,
        results: list[BenchmarkResult],
        metric_filter: Optional[str] = None,
        title: str = "Benchmark Metrics",
    ) -> Any:
        """Bar chart of metric values grouped by benchmark."""
        plt, _ = _safe_import_matplotlib()
        fig, ax = plt.subplots(figsize=(self._width, self._height))

        filtered = [
            r for r in results
            if metric_filter is None or metric_filter in r.metric_name
        ]
        if not filtered:
            ax.text(0.5, 0.5, "No data", ha="center", va="center")
            return self._save_or_return(fig, "metric_bar_empty")

        labels = [f"{r.benchmark_name}\n{r.metric_name}" for r in filtered]
        values = [r.value for r in filtered]
        stds = [r.std if r.std is not None else 0 for r in filtered]
        colours = [_colour(i) for i in range(len(filtered))]

        bars = ax.bar(range(len(filtered)), values, yerr=stds, color=colours,
                      capsize=3, edgecolor="white", linewidth=0.5)
        ax.set_xticks(range(len(filtered)))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
        ax.set_ylabel("Value")
        ax.set_title(title)
        ax.set_ylim(0, max(values) * 1.2 if values else 1)

        fig.tight_layout()
        return self._save_or_return(fig, "metric_bar_chart")

    # ------------------------------------------------------------------
    # Radar chart: per-benchmark profile
    # ------------------------------------------------------------------

    def radar_chart(
        self,
        results: list[BenchmarkResult],
        benchmark_name: str,
        title: Optional[str] = None,
    ) -> Any:
        """Radar chart for one benchmark's metrics."""
        plt, _ = _safe_import_matplotlib()
        import numpy as np

        bench_results = [r for r in results if r.benchmark_name == benchmark_name]
        if not bench_results:
            fig, ax = plt.subplots()
            ax.text(0.5, 0.5, "No data", ha="center", va="center")
            return self._save_or_return(fig, f"radar_{benchmark_name}_empty")

        labels = [r.metric_name for r in bench_results]
        values = [r.value for r in bench_results]
        n = len(labels)

        angles = [i * 2 * math.pi / n for i in range(n)]
        angles.append(angles[0])
        values_plot = values + [values[0]]

        fig, ax = plt.subplots(figsize=(self._width, self._width),
                               subplot_kw={"projection": "polar"})
        ax.plot(angles, values_plot, "o-", color=_colour(0), linewidth=2)
        ax.fill(angles, values_plot, alpha=0.2, color=_colour(0))
        ax.set_thetagrids(
            [a * 180 / math.pi for a in angles[:-1]], labels, fontsize=8
        )
        ax.set_ylim(0, 1)
        ax.set_title(title or f"Radar: {benchmark_name}", pad=20)

        return self._save_or_return(fig, f"radar_{benchmark_name}")

    # ------------------------------------------------------------------
    # Heatmap: per-cancer / per-metric scores
    # ------------------------------------------------------------------

    def heatmap(
        self,
        results: list[BenchmarkResult],
        benchmark_name: str,
        detail_key: str = "per_cancer",
        title: Optional[str] = None,
    ) -> Any:
        """Heatmap of per-item scores for a benchmark."""
        plt, mcolors = _safe_import_matplotlib()
        import numpy as np

        bench_results = [r for r in results if r.benchmark_name == benchmark_name]
        if not bench_results:
            fig, ax = plt.subplots()
            ax.text(0.5, 0.5, "No data", ha="center", va="center")
            return self._save_or_return(fig, f"heatmap_{benchmark_name}_empty")

        # Collect per-item data
        all_items: set[str] = set()
        metric_data: dict[str, dict[str, float]] = {}
        for r in bench_results:
            pq = r.details.get(detail_key, r.details.get("per_query", {}))
            if not isinstance(pq, dict):
                continue
            metric_data[r.metric_name] = {}
            for item, val in pq.items():
                if isinstance(val, (int, float)):
                    metric_data[r.metric_name][item] = val
                    all_items.add(item)

        if not all_items or not metric_data:
            fig, ax = plt.subplots()
            ax.text(0.5, 0.5, "No detail data", ha="center", va="center")
            return self._save_or_return(fig, f"heatmap_{benchmark_name}_nodata")

        items = sorted(all_items)
        metrics = sorted(metric_data.keys())
        matrix = np.zeros((len(metrics), len(items)))
        for mi, m in enumerate(metrics):
            for ii, item in enumerate(items):
                matrix[mi, ii] = metric_data[m].get(item, 0.0)

        fig, ax = plt.subplots(figsize=(max(self._width, len(items) * 0.8),
                                        max(4, len(metrics) * 0.6)))
        im = ax.imshow(matrix, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)
        ax.set_xticks(range(len(items)))
        ax.set_xticklabels(items, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(metrics)))
        ax.set_yticklabels(metrics, fontsize=8)

        # Annotate cells
        for mi in range(len(metrics)):
            for ii in range(len(items)):
                val = matrix[mi, ii]
                color = "white" if val > 0.6 else "black"
                ax.text(ii, mi, f"{val:.2f}", ha="center", va="center",
                        fontsize=7, color=color)

        fig.colorbar(im, ax=ax, shrink=0.8)
        ax.set_title(title or f"Heatmap: {benchmark_name}")
        fig.tight_layout()
        return self._save_or_return(fig, f"heatmap_{benchmark_name}")

    # ------------------------------------------------------------------
    # Learning curve (few-shot)
    # ------------------------------------------------------------------

    def learning_curve(
        self,
        results: list[BenchmarkResult],
        title: str = "Few-Shot Learning Curve",
    ) -> Any:
        """Plot accuracy vs K-shot for each classifier."""
        plt, _ = _safe_import_matplotlib()

        # Parse metric names like "nearest_centroid_acc@k5"
        curves: dict[str, list[tuple[int, float, float]]] = {}
        for r in results:
            if r.benchmark_name != "few_shot":
                continue
            parts = r.metric_name.split("_acc@k")
            if len(parts) != 2:
                continue
            clf_name = parts[0]
            try:
                k = int(parts[1])
            except ValueError:
                continue
            std = r.std if r.std is not None else 0.0
            curves.setdefault(clf_name, []).append((k, r.value, std))

        if not curves:
            fig, ax = plt.subplots()
            ax.text(0.5, 0.5, "No few-shot data", ha="center", va="center")
            return self._save_or_return(fig, "learning_curve_empty")

        fig, ax = plt.subplots(figsize=(self._width, self._height))

        for idx, (clf_name, points) in enumerate(sorted(curves.items())):
            points.sort(key=lambda x: x[0])
            ks = [p[0] for p in points]
            accs = [p[1] for p in points]
            stds = [p[2] for p in points]

            color = _colour(idx)
            ax.errorbar(ks, accs, yerr=stds, marker="o", label=clf_name,
                        color=color, capsize=4, linewidth=2)

        ax.set_xlabel("K (support examples)")
        ax.set_ylabel("Accuracy")
        ax.set_title(title)
        ax.legend(loc="lower right")
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        return self._save_or_return(fig, "learning_curve")

    # ------------------------------------------------------------------
    # Confusion matrix
    # ------------------------------------------------------------------

    def confusion_matrix(
        self,
        matrix: dict[str, dict[str, int]],
        labels: Optional[list[str]] = None,
        title: str = "Tier Confusion Matrix",
    ) -> Any:
        """Plot a confusion matrix from a dict-of-dicts."""
        plt, _ = _safe_import_matplotlib()
        import numpy as np

        if labels is None:
            labels = sorted(matrix.keys())

        n = len(labels)
        data = np.zeros((n, n), dtype=int)
        for i, true_lbl in enumerate(labels):
            for j, pred_lbl in enumerate(labels):
                data[i, j] = matrix.get(true_lbl, {}).get(pred_lbl, 0)

        fig, ax = plt.subplots(figsize=(max(5, n * 1.2), max(5, n * 1.0)))
        im = ax.imshow(data, cmap="Blues")

        ax.set_xticks(range(n))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(n))
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

        max_val = data.max()
        for i in range(n):
            for j in range(n):
                color = "white" if data[i, j] > max_val / 2 else "black"
                ax.text(j, i, str(data[i, j]), ha="center", va="center",
                        fontsize=10, color=color)

        fig.colorbar(im, ax=ax, shrink=0.8)
        ax.set_title(title)
        fig.tight_layout()
        return self._save_or_return(fig, "confusion_matrix")

    # ------------------------------------------------------------------
    # Precision-Recall style curve
    # ------------------------------------------------------------------

    def precision_recall_curve(
        self,
        precision_values: list[float],
        recall_values: list[float],
        label: str = "System",
        title: str = "Precision-Recall Curve",
    ) -> Any:
        """Plot a precision-recall curve from pre-computed points."""
        plt, _ = _safe_import_matplotlib()

        fig, ax = plt.subplots(figsize=(self._width, self._height))
        ax.plot(recall_values, precision_values, "o-", color=_colour(0),
                label=label, linewidth=2)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title(title)
        ax.set_xlim(0, 1.05)
        ax.set_ylim(0, 1.05)
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        return self._save_or_return(fig, "precision_recall_curve")

    # ------------------------------------------------------------------
    # Multi-benchmark comparison
    # ------------------------------------------------------------------

    def comparison_table_figure(
        self,
        current: list[BenchmarkResult],
        baselines: dict[str, list[BenchmarkResult]],
        title: str = "Baseline Comparison",
    ) -> Any:
        """Table-as-figure comparing current results vs baselines."""
        plt, _ = _safe_import_matplotlib()

        current_map = {(r.benchmark_name, r.metric_name): r for r in current}

        rows: list[list[str]] = []
        for bl_name, bl_results in sorted(baselines.items()):
            for br in bl_results:
                key = (br.benchmark_name, br.metric_name)
                cr = current_map.get(key)
                if cr is None:
                    continue
                delta = cr.value - br.value
                arrow = "+" if delta > 0 else ""
                rows.append([
                    br.benchmark_name,
                    br.metric_name,
                    f"{br.value:.4f}",
                    f"{cr.value:.4f}",
                    f"{arrow}{delta:.4f}",
                ])

        if not rows:
            fig, ax = plt.subplots()
            ax.text(0.5, 0.5, "No comparison data", ha="center", va="center")
            return self._save_or_return(fig, "comparison_empty")

        fig, ax = plt.subplots(
            figsize=(self._width, 0.4 * len(rows) + 1.5)
        )
        ax.axis("off")
        table = ax.table(
            cellText=rows,
            colLabels=["Benchmark", "Metric", "Baseline", "Current", "Delta"],
            loc="center",
            cellLoc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.scale(1, 1.4)
        ax.set_title(title, fontsize=12, pad=10)

        fig.tight_layout()
        return self._save_or_return(fig, "comparison_table")
