"""
High-level CCLE adapter for RareOncoGraph.

Wraps :class:`CCLEClient` with convenience methods for querying cell lines
by lineage/disease, expression profiles, mutation profiles, and drug
response data relevant to rare cancer research.
"""

from __future__ import annotations

import logging
import statistics
from typing import Any, Optional, Sequence

from rareoncograph.adapters.preclinical.ccle.client import CCLEClient
from rareoncograph.adapters.preclinical.ccle.models import (
    CCLECellLine,
    CCLEDrugResponse,
    CCLEExpression,
    CCLEExpressionProfile,
    CCLEMutation,
    CCLEMutationProfile,
)
from rareoncograph.constants import DataSource
from rareoncograph.exceptions import AdapterError

logger = logging.getLogger(__name__)


class CCLEAdapter:
    """High-level Cancer Cell Line Encyclopedia adapter.

    Provides convenience methods for cell line queries by lineage/disease,
    expression profiles, mutation profiles, and drug response data for
    rare cancer cell line models.

    Parameters
    ----------
    client:
        Low-level :class:`CCLEClient`. Created with defaults if ``None``.
    """

    def __init__(self, client: Optional[CCLEClient] = None) -> None:
        self._client = client or CCLEClient()
        self._lineage_cache: dict[str, list[CCLECellLine]] = {}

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
    # Cell line queries by lineage / disease
    # ------------------------------------------------------------------

    async def get_cell_lines_by_lineage(self, lineage: str) -> list[CCLECellLine]:
        """Fetch CCLE cell lines for a specific lineage."""
        if lineage in self._lineage_cache:
            return self._lineage_cache[lineage]

        cell_lines = await self._client.get_cell_lines(lineage=lineage)
        self._lineage_cache[lineage] = cell_lines
        logger.info("Found %d CCLE cell lines for lineage: %s", len(cell_lines), lineage)
        return cell_lines

    async def get_cell_lines_by_disease(self, disease: str) -> list[CCLECellLine]:
        """Fetch CCLE cell lines for a specific disease."""
        cell_lines = await self._client.get_cell_lines(primary_disease=disease)
        logger.info("Found %d CCLE cell lines for disease: %s", len(cell_lines), disease)
        return cell_lines

    async def search_cell_lines(self, query: str) -> list[CCLECellLine]:
        """Search cell lines by name, disease, or lineage substring."""
        all_cls = await self._client.get_cell_lines(limit=5000)
        q_lower = query.lower()
        return [
            cl for cl in all_cls
            if q_lower in cl.cell_line_name.lower()
            or q_lower in cl.primary_disease.lower()
            or q_lower in cl.lineage.lower()
            or (cl.oncotree_code and q_lower in cl.oncotree_code.lower())
        ]

    # ------------------------------------------------------------------
    # Expression profiles
    # ------------------------------------------------------------------

    async def get_expression_for_gene(
        self,
        gene_symbol: str,
        lineage: Optional[str] = None,
    ) -> list[CCLEExpression]:
        """Get expression values for a gene, optionally filtered by lineage."""
        expressions = await self._client.get_expression(gene_symbol=gene_symbol)

        if lineage:
            cell_lines = await self.get_cell_lines_by_lineage(lineage)
            valid_ids = {cl.depmap_id for cl in cell_lines}
            expressions = [e for e in expressions if e.depmap_id in valid_ids]

        logger.info(
            "Gene %s: %d expression values (lineage=%s)",
            gene_symbol, len(expressions), lineage,
        )
        return expressions

    async def get_expression_profile(self, depmap_id: str) -> CCLEExpressionProfile:
        """Get the complete expression profile for a cell line."""
        return await self._client.get_expression_profile(depmap_id)

    async def compare_expression(
        self,
        gene_symbol: str,
        lineage_a: str,
        lineage_b: str,
    ) -> dict[str, Any]:
        """Compare expression of a gene between two lineages."""
        expr_a = await self.get_expression_for_gene(gene_symbol, lineage=lineage_a)
        expr_b = await self.get_expression_for_gene(gene_symbol, lineage=lineage_b)

        vals_a = [e.expression_value for e in expr_a]
        vals_b = [e.expression_value for e in expr_b]

        def _expr_stats(vals: list[float]) -> dict[str, Any]:
            if not vals:
                return {"mean": None, "median": None, "stdev": None, "n": 0}
            return {
                "mean": round(statistics.mean(vals), 4),
                "median": round(statistics.median(vals), 4),
                "stdev": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0,
                "n": len(vals),
            }

        return {
            "gene_symbol": gene_symbol,
            "lineage_a": {"lineage": lineage_a, **_expr_stats(vals_a)},
            "lineage_b": {"lineage": lineage_b, **_expr_stats(vals_b)},
        }

    # ------------------------------------------------------------------
    # Mutation profiles
    # ------------------------------------------------------------------

    async def get_mutations_for_gene(
        self,
        gene_symbol: str,
        lineage: Optional[str] = None,
    ) -> list[CCLEMutation]:
        """Get all mutations in a gene, optionally filtered by lineage."""
        mutations = await self._client.get_mutations(gene_symbol=gene_symbol)

        if lineage:
            cell_lines = await self.get_cell_lines_by_lineage(lineage)
            valid_ids = {cl.depmap_id for cl in cell_lines}
            mutations = [m for m in mutations if m.depmap_id in valid_ids]

        return mutations

    async def get_mutation_profile(self, depmap_id: str) -> CCLEMutationProfile:
        """Get the complete mutation profile for a cell line."""
        return await self._client.get_mutation_profile(depmap_id)

    async def get_mutation_frequency(
        self,
        gene_symbol: str,
        lineage: Optional[str] = None,
    ) -> dict[str, Any]:
        """Compute mutation frequency for a gene across cell lines."""
        mutations = await self.get_mutations_for_gene(gene_symbol, lineage)
        if lineage:
            cell_lines = await self.get_cell_lines_by_lineage(lineage)
        else:
            cell_lines = await self._client.get_cell_lines(limit=5000)

        mutated_ids = {m.depmap_id for m in mutations}
        total = len(cell_lines) or 1

        # Count variant classifications
        class_counts: dict[str, int] = {}
        hotspot_count = 0
        for m in mutations:
            vc = m.variant_classification or "unknown"
            class_counts[vc] = class_counts.get(vc, 0) + 1
            if m.is_cosmic_hotspot or m.is_tcga_hotspot:
                hotspot_count += 1

        return {
            "gene_symbol": gene_symbol,
            "lineage": lineage,
            "total_cell_lines": len(cell_lines),
            "mutated_cell_lines": len(mutated_ids),
            "mutation_frequency": round(len(mutated_ids) / total, 4),
            "total_mutations": len(mutations),
            "hotspot_mutations": hotspot_count,
            "variant_classifications": class_counts,
        }

    # ------------------------------------------------------------------
    # Drug response
    # ------------------------------------------------------------------

    async def get_drug_responses(
        self,
        lineage: Optional[str] = None,
        drug_name: Optional[str] = None,
        depmap_id: Optional[str] = None,
    ) -> list[CCLEDrugResponse]:
        """Fetch drug response data with optional filters."""
        return await self._client.get_drug_responses(
            depmap_id=depmap_id, drug_name=drug_name, lineage=lineage,
        )

    async def find_sensitive_drugs(
        self,
        lineage: str,
        top_n: int = 20,
    ) -> list[dict[str, Any]]:
        """Find drugs with the best response in a lineage."""
        responses = await self._client.get_drug_responses(lineage=lineage, limit=2000)
        if not responses:
            return []

        drug_groups: dict[str, list[CCLEDrugResponse]] = {}
        for r in responses:
            drug_groups.setdefault(r.drug_name, []).append(r)

        results: list[dict[str, Any]] = []
        for drug_name, entries in drug_groups.items():
            auc_values = [e.auc for e in entries if e.auc is not None]
            ic50_values = [e.ic50 for e in entries if e.ic50 is not None]
            if not auc_values:
                continue
            results.append({
                "drug_name": drug_name,
                "moa": entries[0].moa,
                "target": entries[0].target,
                "mean_auc": round(statistics.mean(auc_values), 4),
                "mean_ic50": round(statistics.mean(ic50_values), 4) if ic50_values else None,
                "n_cell_lines": len(entries),
                "fraction_sensitive": round(
                    sum(1 for e in entries if e.is_sensitive) / len(entries), 3,
                ),
            })

        results.sort(key=lambda r: r["mean_auc"])
        return results[:top_n]

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    async def get_lineage_summary(self, lineage: str) -> dict[str, Any]:
        """Get a summary of CCLE data available for a lineage."""
        cell_lines = await self.get_cell_lines_by_lineage(lineage)
        depmap_ids = [cl.depmap_id for cl in cell_lines]

        has_mutation = sum(1 for cl in cell_lines if cl.has_mutation_data)
        has_expression = sum(1 for cl in cell_lines if cl.has_expression_data)
        has_drug = sum(1 for cl in cell_lines if cl.has_drug_data)

        return {
            "lineage": lineage,
            "total_cell_lines": len(cell_lines),
            "with_mutation_data": has_mutation,
            "with_expression_data": has_expression,
            "with_drug_data": has_drug,
            "oncotree_codes": sorted({
                cl.oncotree_code for cl in cell_lines if cl.oncotree_code
            }),
            "disease_subtypes": sorted({
                cl.disease_subtype for cl in cell_lines if cl.disease_subtype
            }),
        }
