"""
High-level DepMap adapter for RareOncoGraph.

Wraps :class:`DepMapClient` with convenience methods for querying gene
dependencies by lineage/disease, finding selective dependencies for rare
cancers, and comparing dependency profiles across cancer types.
"""

from __future__ import annotations

import logging
import statistics
from typing import Any, Optional, Sequence

from rareoncograph.adapters.preclinical.depmap.client import DepMapClient
from rareoncograph.adapters.preclinical.depmap.models import (
    DepMapCellLine,
    DepMapDependency,
    DepMapDrugSensitivity,
    DepMapGeneEffect,
    DepMapSearchResult,
    ScreenType,
)
from rareoncograph.constants import DataSource
from rareoncograph.exceptions import AdapterError

logger = logging.getLogger(__name__)

# Threshold below which a gene effect is considered a dependency
_DEPENDENCY_THRESHOLD = -0.5
_STRONG_DEPENDENCY_THRESHOLD = -1.0


class DepMapAdapter:
    """High-level DepMap adapter for rare cancer dependency analysis.

    Provides study-level and gene-level queries that auto-filter for
    lineage/disease, compute selectivity scores, and translate data
    into RareOncoGraph core types.

    Parameters
    ----------
    client:
        Low-level :class:`DepMapClient`. Created with defaults if ``None``.
    """

    def __init__(self, client: Optional[DepMapClient] = None) -> None:
        self._client = client or DepMapClient()
        self._lineage_cell_lines: dict[str, list[DepMapCellLine]] = {}

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def connect(self) -> None:
        await self._client.connect()

    async def disconnect(self) -> None:
        await self._client.disconnect()

    async def health_check(self) -> bool:
        return await self._client.health_check()

    # ------------------------------------------------------------------
    # Cell line discovery
    # ------------------------------------------------------------------

    async def get_cell_lines_for_disease(
        self,
        disease: Optional[str] = None,
        lineage: Optional[str] = None,
    ) -> list[DepMapCellLine]:
        """Find DepMap cell lines matching a disease or lineage."""
        if lineage and lineage in self._lineage_cell_lines:
            return self._lineage_cell_lines[lineage]

        cell_lines = await self._client.get_cell_lines(
            lineage=lineage, primary_disease=disease,
        )
        if lineage:
            self._lineage_cell_lines[lineage] = cell_lines
        logger.info(
            "Found %d cell lines for disease=%s lineage=%s",
            len(cell_lines), disease, lineage,
        )
        return cell_lines

    async def get_rare_cancer_cell_lines(self) -> list[DepMapCellLine]:
        """Return all cell lines that map to rare cancer lineages."""
        all_cls = await self._client.get_cell_lines(limit=5000)
        rare_lineages = {
            "uveal_melanoma", "mesothelioma", "adrenal", "thymus",
            "bile_duct", "small_cell_lung", "germ_cell", "sarcoma",
            "peripheral_nervous_system", "eye", "ampulla_of_vater",
        }
        return [
            cl for cl in all_cls
            if cl.lineage.lower().replace(" ", "_") in rare_lineages
            or cl.oncotree_code in {"UVM", "MESO", "ACC", "THYM", "CHOL"}
        ]

    # ------------------------------------------------------------------
    # Gene dependency queries
    # ------------------------------------------------------------------

    async def get_gene_dependencies_by_lineage(
        self,
        gene_symbol: str,
        lineage: str,
        screen_type: ScreenType = ScreenType.CRISPR,
    ) -> list[DepMapDependency]:
        """Fetch dependency scores for a gene within a specific lineage."""
        deps = await self._client.get_gene_dependencies(
            gene_symbol=gene_symbol, screen_type=screen_type, lineage=lineage,
        )
        logger.info(
            "Gene %s: %d dependency values in lineage %s",
            gene_symbol, len(deps), lineage,
        )
        return deps

    async def find_selective_dependencies(
        self,
        lineage: str,
        top_n: int = 50,
        screen_type: ScreenType = ScreenType.CRISPR,
    ) -> list[dict[str, Any]]:
        """Find genes that are selectively essential in a lineage.

        Computes a selectivity score by comparing the mean gene effect
        in the target lineage vs. all other lineages. Returns the top-N
        most selective dependencies.
        """
        target_cls = await self.get_cell_lines_for_disease(lineage=lineage)
        if not target_cls:
            logger.warning("No cell lines found for lineage %s", lineage)
            return []

        target_ids = {cl.depmap_id for cl in target_cls}
        all_cls = await self._client.get_cell_lines(limit=5000)
        other_ids = {cl.depmap_id for cl in all_cls if cl.depmap_id not in target_ids}

        # Collect known essential genes for the lineage
        candidate_genes = await self._get_candidate_genes(target_ids, screen_type)

        results: list[dict[str, Any]] = []
        for gene in candidate_genes:
            effects = await self._client.get_gene_effect(
                gene_symbol=gene, screen_type=screen_type,
            )
            target_effects = [e.gene_effect for e in effects if e.depmap_id in target_ids]
            other_effects = [e.gene_effect for e in effects if e.depmap_id in other_ids]

            if not target_effects or not other_effects:
                continue

            target_mean = statistics.mean(target_effects)
            other_mean = statistics.mean(other_effects)
            selectivity = other_mean - target_mean  # positive = more essential in target

            if target_mean < _DEPENDENCY_THRESHOLD:
                results.append({
                    "gene_symbol": gene,
                    "target_mean_effect": round(target_mean, 4),
                    "other_mean_effect": round(other_mean, 4),
                    "selectivity_score": round(selectivity, 4),
                    "target_cell_lines": len(target_effects),
                    "other_cell_lines": len(other_effects),
                    "fraction_dependent": round(
                        sum(1 for e in target_effects if e < _DEPENDENCY_THRESHOLD) / len(target_effects), 3,
                    ),
                    "screen_type": screen_type.value,
                })

        results.sort(key=lambda r: r["selectivity_score"], reverse=True)
        return results[:top_n]

    async def _get_candidate_genes(
        self,
        depmap_ids: set[str],
        screen_type: ScreenType,
    ) -> list[str]:
        """Get candidate essential genes for a set of cell lines.

        Queries dependency data for a sample of cell lines and returns
        genes that appear to be dependencies in at least one line.
        """
        sample_ids = list(depmap_ids)[:10]
        candidate_set: set[str] = set()
        for dep_id in sample_ids:
            deps = await self._client.get_gene_dependencies(
                gene_symbol="", screen_type=screen_type,
            )
            for d in deps:
                if d.dependency_score < _DEPENDENCY_THRESHOLD:
                    candidate_set.add(d.gene_symbol)

        return sorted(candidate_set)[:200]

    async def compare_dependency_profiles(
        self,
        gene_symbol: str,
        lineage_a: str,
        lineage_b: str,
        screen_type: ScreenType = ScreenType.CRISPR,
    ) -> dict[str, Any]:
        """Compare dependency profiles for a gene between two lineages."""
        deps_a = await self.get_gene_dependencies_by_lineage(
            gene_symbol, lineage_a, screen_type,
        )
        deps_b = await self.get_gene_dependencies_by_lineage(
            gene_symbol, lineage_b, screen_type,
        )

        scores_a = [d.dependency_score for d in deps_a]
        scores_b = [d.dependency_score for d in deps_b]

        def _stats(scores: list[float]) -> dict[str, Any]:
            if not scores:
                return {"mean": None, "median": None, "stdev": None, "n": 0, "fraction_dependent": 0.0}
            return {
                "mean": round(statistics.mean(scores), 4),
                "median": round(statistics.median(scores), 4),
                "stdev": round(statistics.stdev(scores), 4) if len(scores) > 1 else 0.0,
                "n": len(scores),
                "fraction_dependent": round(
                    sum(1 for s in scores if s < _DEPENDENCY_THRESHOLD) / len(scores), 3,
                ),
            }

        stats_a = _stats(scores_a)
        stats_b = _stats(scores_b)

        diff = None
        if stats_a["mean"] is not None and stats_b["mean"] is not None:
            diff = round(stats_a["mean"] - stats_b["mean"], 4)

        return {
            "gene_symbol": gene_symbol,
            "screen_type": screen_type.value,
            "lineage_a": {"lineage": lineage_a, **stats_a},
            "lineage_b": {"lineage": lineage_b, **stats_b},
            "mean_difference": diff,
            "more_dependent_in": lineage_a if (diff is not None and diff < 0) else lineage_b,
        }

    # ------------------------------------------------------------------
    # Drug sensitivity
    # ------------------------------------------------------------------

    async def get_drug_sensitivity_for_disease(
        self,
        lineage: str,
        drug_name: Optional[str] = None,
    ) -> list[DepMapDrugSensitivity]:
        """Fetch drug sensitivity data for a lineage."""
        return await self._client.get_drug_sensitivity(
            drug_name=drug_name, lineage=lineage,
        )

    async def find_effective_drugs(
        self,
        lineage: str,
        top_n: int = 20,
    ) -> list[dict[str, Any]]:
        """Find drugs with the strongest response in a lineage."""
        sensitivities = await self._client.get_drug_sensitivity(lineage=lineage)
        if not sensitivities:
            return []

        # Group by drug and compute mean AUC
        drug_groups: dict[str, list[DepMapDrugSensitivity]] = {}
        for s in sensitivities:
            drug_groups.setdefault(s.drug_name, []).append(s)

        results: list[dict[str, Any]] = []
        for drug_name, entries in drug_groups.items():
            auc_values = [e.auc for e in entries if e.auc is not None]
            if not auc_values:
                continue
            results.append({
                "drug_name": drug_name,
                "moa": entries[0].moa,
                "target": entries[0].target,
                "mean_auc": round(statistics.mean(auc_values), 4),
                "median_auc": round(statistics.median(auc_values), 4),
                "n_cell_lines": len(auc_values),
                "fraction_sensitive": round(
                    sum(1 for e in entries if e.is_sensitive) / len(entries), 3,
                ),
            })

        results.sort(key=lambda r: r["mean_auc"])
        return results[:top_n]

    # ------------------------------------------------------------------
    # Comprehensive search
    # ------------------------------------------------------------------

    async def search(
        self,
        gene_symbol: Optional[str] = None,
        lineage: Optional[str] = None,
        disease: Optional[str] = None,
    ) -> DepMapSearchResult:
        """Comprehensive search across DepMap cell lines and dependencies."""
        cell_lines = await self.get_cell_lines_for_disease(disease=disease, lineage=lineage)
        deps: list[DepMapDependency] = []
        drug_sens: list[DepMapDrugSensitivity] = []

        if gene_symbol:
            deps = await self._client.get_gene_dependencies(
                gene_symbol=gene_symbol, lineage=lineage,
            )
        if lineage:
            drug_sens = await self._client.get_drug_sensitivity(lineage=lineage, limit=100)

        return DepMapSearchResult(
            cell_lines=cell_lines,
            dependencies=deps,
            drug_sensitivities=drug_sens,
            total_count=len(cell_lines),
            query_lineage=lineage,
            query_gene=gene_symbol,
        )
