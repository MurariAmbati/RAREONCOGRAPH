"""
DepMap dependency scorer for rare cancer therapeutic target ranking.

Scores gene dependencies across cell lines for a disease context, computes
selective dependency scores comparing rare vs. common cancer lineages, and
ranks therapeutic targets by dependency strength and selectivity.
"""

from __future__ import annotations

import logging
import math
import statistics
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from rareoncograph.adapters.preclinical.depmap.client import DepMapClient
from rareoncograph.adapters.preclinical.depmap.models import (
    DepMapCellLine,
    DepMapDependency,
    DepMapGeneEffect,
    ScreenType,
)

logger = logging.getLogger(__name__)

# Thresholds calibrated to DepMap Chronos scores
_DEPENDENCY_THRESHOLD = -0.5
_STRONG_DEPENDENCY_THRESHOLD = -1.0
_COMMON_ESSENTIAL_THRESHOLD = -1.5

# Minimum cell lines required for statistical confidence
_MIN_CELL_LINES = 3


@dataclass
class DependencyScore:
    """Scored gene dependency for a lineage or disease."""
    gene_symbol: str
    lineage: str
    screen_type: str = "crispr"

    # Dependency statistics within target lineage
    mean_effect: float = 0.0
    median_effect: float = 0.0
    stdev_effect: float = 0.0
    min_effect: float = 0.0
    max_effect: float = 0.0
    n_cell_lines: int = 0
    n_dependent: int = 0
    fraction_dependent: float = 0.0

    # Selectivity (compared to background)
    background_mean_effect: float = 0.0
    background_n_cell_lines: int = 0
    selectivity_score: float = 0.0
    selectivity_zscore: float = 0.0
    is_selective: bool = False

    # Ranking
    dependency_rank: int = 0
    selectivity_rank: int = 0
    composite_rank: int = 0
    composite_score: float = 0.0

    # Flags
    is_common_essential: bool = False
    is_strongly_selective: bool = False


@dataclass
class TargetRanking:
    """Ranked list of therapeutic targets for a disease."""
    lineage: str
    screen_type: str
    targets: list[DependencyScore] = field(default_factory=list)
    total_genes_evaluated: int = 0
    total_cell_lines: int = 0
    background_cell_lines: int = 0


class DependencyScorer:
    """Score and rank gene dependencies for rare cancer target identification.

    Combines gene effect data across cell lines within a disease lineage,
    computes selectivity by comparing against a background of all other
    lineages, and produces ranked target lists.

    Parameters
    ----------
    client:
        DepMap API client for fetching dependency data.
    dependency_threshold:
        Gene effect threshold below which a gene is considered a dependency.
    selectivity_min_delta:
        Minimum mean-effect difference for selectivity classification.
    """

    def __init__(
        self,
        client: DepMapClient,
        dependency_threshold: float = _DEPENDENCY_THRESHOLD,
        selectivity_min_delta: float = 0.3,
    ) -> None:
        self._client = client
        self._dep_threshold = dependency_threshold
        self._selectivity_delta = selectivity_min_delta
        self._all_cell_lines: Optional[list[DepMapCellLine]] = None

    async def _ensure_cell_lines(self) -> list[DepMapCellLine]:
        """Cache all cell line metadata."""
        if self._all_cell_lines is None:
            self._all_cell_lines = await self._client.get_cell_lines(limit=5000)
        return self._all_cell_lines

    # ------------------------------------------------------------------
    # Core scoring
    # ------------------------------------------------------------------

    async def score_gene(
        self,
        gene_symbol: str,
        lineage: str,
        screen_type: ScreenType = ScreenType.CRISPR,
    ) -> DependencyScore:
        """Compute a comprehensive dependency score for a gene in a lineage.

        Fetches gene effect data, computes within-lineage statistics,
        compares against all other lineages for selectivity, and returns
        a fully populated :class:`DependencyScore`.
        """
        all_cls = await self._ensure_cell_lines()
        target_ids = {cl.depmap_id for cl in all_cls if cl.lineage.lower() == lineage.lower()}
        background_ids = {cl.depmap_id for cl in all_cls if cl.depmap_id not in target_ids}

        effects = await self._client.get_gene_effect(
            gene_symbol=gene_symbol, screen_type=screen_type,
        )

        target_vals = [e.gene_effect for e in effects if e.depmap_id in target_ids]
        bg_vals = [e.gene_effect for e in effects if e.depmap_id in background_ids]

        score = DependencyScore(
            gene_symbol=gene_symbol,
            lineage=lineage,
            screen_type=screen_type.value,
        )

        if len(target_vals) < _MIN_CELL_LINES:
            logger.debug(
                "Insufficient cell lines for %s in %s (%d < %d)",
                gene_symbol, lineage, len(target_vals), _MIN_CELL_LINES,
            )
            score.n_cell_lines = len(target_vals)
            return score

        score.mean_effect = statistics.mean(target_vals)
        score.median_effect = statistics.median(target_vals)
        score.stdev_effect = statistics.stdev(target_vals) if len(target_vals) > 1 else 0.0
        score.min_effect = min(target_vals)
        score.max_effect = max(target_vals)
        score.n_cell_lines = len(target_vals)
        score.n_dependent = sum(1 for v in target_vals if v < self._dep_threshold)
        score.fraction_dependent = score.n_dependent / score.n_cell_lines

        # Background / selectivity
        if bg_vals:
            score.background_mean_effect = statistics.mean(bg_vals)
            score.background_n_cell_lines = len(bg_vals)
            score.selectivity_score = score.background_mean_effect - score.mean_effect

            bg_stdev = statistics.stdev(bg_vals) if len(bg_vals) > 1 else 1.0
            if bg_stdev > 0:
                score.selectivity_zscore = (
                    score.background_mean_effect - score.mean_effect
                ) / bg_stdev
            score.is_selective = score.selectivity_score >= self._selectivity_delta

        # Common essential flag
        score.is_common_essential = (
            score.mean_effect < _COMMON_ESSENTIAL_THRESHOLD
            and score.background_mean_effect < _COMMON_ESSENTIAL_THRESHOLD
        )
        score.is_strongly_selective = (
            score.is_selective
            and score.fraction_dependent >= 0.5
            and not score.is_common_essential
        )

        # Composite score: weighted combination of effect strength and selectivity
        effect_weight = 0.6
        selectivity_weight = 0.4
        score.composite_score = (
            effect_weight * abs(score.mean_effect)
            + selectivity_weight * max(0, score.selectivity_score)
        )

        return score

    # ------------------------------------------------------------------
    # Batch scoring and ranking
    # ------------------------------------------------------------------

    async def rank_targets(
        self,
        lineage: str,
        gene_symbols: Sequence[str],
        screen_type: ScreenType = ScreenType.CRISPR,
        exclude_common_essential: bool = True,
    ) -> TargetRanking:
        """Score and rank a list of genes as therapeutic targets."""
        all_cls = await self._ensure_cell_lines()
        target_cls = [cl for cl in all_cls if cl.lineage.lower() == lineage.lower()]

        scores: list[DependencyScore] = []
        for gene in gene_symbols:
            try:
                score = await self.score_gene(gene, lineage, screen_type)
                if exclude_common_essential and score.is_common_essential:
                    continue
                if score.mean_effect < self._dep_threshold:
                    scores.append(score)
            except Exception:
                logger.warning("Failed to score %s in %s", gene, lineage, exc_info=True)

        # Assign dependency rank (most negative effect = rank 1)
        scores.sort(key=lambda s: s.mean_effect)
        for i, s in enumerate(scores, 1):
            s.dependency_rank = i

        # Assign selectivity rank
        scores.sort(key=lambda s: s.selectivity_score, reverse=True)
        for i, s in enumerate(scores, 1):
            s.selectivity_rank = i

        # Assign composite rank
        scores.sort(key=lambda s: s.composite_score, reverse=True)
        for i, s in enumerate(scores, 1):
            s.composite_rank = i

        return TargetRanking(
            lineage=lineage,
            screen_type=screen_type.value,
            targets=scores,
            total_genes_evaluated=len(gene_symbols),
            total_cell_lines=len(target_cls),
            background_cell_lines=len(all_cls) - len(target_cls),
        )

    async def find_selective_targets(
        self,
        lineage: str,
        gene_symbols: Sequence[str],
        screen_type: ScreenType = ScreenType.CRISPR,
        min_fraction_dependent: float = 0.3,
    ) -> list[DependencyScore]:
        """Find genes that are selectively essential in a lineage.

        Returns only genes that are dependencies in the target lineage,
        selective vs. background, and not common-essential across all lines.
        """
        ranking = await self.rank_targets(
            lineage, gene_symbols, screen_type, exclude_common_essential=True,
        )

        return [
            t for t in ranking.targets
            if t.is_selective and t.fraction_dependent >= min_fraction_dependent
        ]

    # ------------------------------------------------------------------
    # Cross-lineage comparison
    # ------------------------------------------------------------------

    async def compare_across_lineages(
        self,
        gene_symbol: str,
        lineages: Sequence[str],
        screen_type: ScreenType = ScreenType.CRISPR,
    ) -> list[DependencyScore]:
        """Score a gene's dependency across multiple lineages for comparison."""
        scores: list[DependencyScore] = []
        for lineage in lineages:
            score = await self.score_gene(gene_symbol, lineage, screen_type)
            scores.append(score)

        scores.sort(key=lambda s: s.mean_effect)
        return scores

    async def compute_selectivity_matrix(
        self,
        gene_symbols: Sequence[str],
        lineage: str,
        screen_type: ScreenType = ScreenType.CRISPR,
    ) -> dict[str, dict[str, float]]:
        """Compute a gene × metric matrix for visualization.

        Returns a dict mapping gene symbols to their key metrics:
        mean_effect, selectivity_score, fraction_dependent, composite_score.
        """
        matrix: dict[str, dict[str, float]] = {}
        for gene in gene_symbols:
            score = await self.score_gene(gene, lineage, screen_type)
            matrix[gene] = {
                "mean_effect": round(score.mean_effect, 4),
                "selectivity_score": round(score.selectivity_score, 4),
                "fraction_dependent": round(score.fraction_dependent, 4),
                "composite_score": round(score.composite_score, 4),
                "selectivity_zscore": round(score.selectivity_zscore, 4),
            }
        return matrix
