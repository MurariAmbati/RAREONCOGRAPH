"""
CohortAnalysisPipeline — analyse an entire cohort of cases.

Steps:
1. load_cases           — Load and validate case data
2. batch_process        — Run single-case analysis in parallel (bounded)
3. aggregate_findings   — Merge individual results
4. identify_patterns    — Detect recurrent molecular patterns
5. stratify_subtypes    — Cluster cases by molecular subtype
6. generate_report      — Produce cohort-level summary
"""

from __future__ import annotations

import logging
import math
from collections import Counter, defaultdict
from typing import Any

from rareoncograph.pipelines.base_pipeline import BasePipeline

logger = logging.getLogger(__name__)


class CohortAnalysisPipeline(BasePipeline):
    """Analyse a cohort of rare-cancer cases end-to-end."""

    def __init__(
        self,
        *,
        cases: list[dict[str, Any]] | None = None,
        max_concurrency: int = 8,
        checkpoint_dir: str | None = "checkpoints/cohort",
        **kw: Any,
    ) -> None:
        self._cases = cases or []
        self._max_concurrency = max_concurrency
        super().__init__(name="cohort_analysis", checkpoint_dir=checkpoint_dir, **kw)

    def register_steps(self) -> None:
        self.add_step("load_cases", self._load_cases)
        self.add_step("batch_process", self._batch_process, depends_on=["load_cases"])
        self.add_step("aggregate_findings", self._aggregate_findings, depends_on=["batch_process"])
        self.add_step("identify_patterns", self._identify_patterns, depends_on=["aggregate_findings"])
        self.add_step("stratify_subtypes", self._stratify_subtypes, depends_on=["identify_patterns"])
        self.add_step("generate_report", self._generate_report, depends_on=["stratify_subtypes"])

    # ------------------------------------------------------------------

    async def _load_cases(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Load and validate cohort data."""
        cases = ctx.get("cases", self._cases)
        valid: list[dict[str, Any]] = []
        invalid: list[str] = []

        for i, case in enumerate(cases):
            if not case.get("diagnosis"):
                invalid.append(f"case_{i}: missing diagnosis")
                continue
            case.setdefault("case_id", f"case_{i}")
            valid.append(case)

        ctx["valid_cases"] = valid
        ctx["invalid_cases"] = invalid
        logger.info("Loaded %d valid, %d invalid cases", len(valid), len(invalid))
        return {"valid": len(valid), "invalid": len(invalid)}

    async def _batch_process(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Process each case through single-case analysis (simplified inline)."""
        import asyncio

        cases = ctx.get("valid_cases", [])
        semaphore = asyncio.Semaphore(self._max_concurrency)
        results: list[dict[str, Any]] = []

        async def process_one(case: dict[str, Any]) -> dict[str, Any]:
            async with semaphore:
                mutations = case.get("molecular_profile", {}).get("mutations", [])
                genes = [m["gene"] for m in mutations if "gene" in m]
                return {
                    "case_id": case["case_id"],
                    "diagnosis": case["diagnosis"],
                    "genes": genes,
                    "mutation_count": len(mutations),
                    "has_fusion": len(case.get("molecular_profile", {}).get("fusions", [])) > 0,
                    "age": case.get("age"),
                }

        tasks = [process_one(c) for c in cases]
        results = await asyncio.gather(*tasks)

        ctx["case_results"] = list(results)
        logger.info("Batch processed %d cases", len(results))
        return {"processed": len(results)}

    async def _aggregate_findings(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Aggregate molecular findings across the cohort."""
        results = ctx.get("case_results", [])

        gene_counter: Counter[str] = Counter()
        diagnosis_counter: Counter[str] = Counter()
        mutation_counts: list[int] = []
        ages: list[int] = []

        for r in results:
            gene_counter.update(r.get("genes", []))
            diagnosis_counter[r.get("diagnosis", "")] += 1
            mutation_counts.append(r.get("mutation_count", 0))
            if r.get("age") is not None:
                ages.append(r["age"])

        aggregated = {
            "n_cases": len(results),
            "top_genes": gene_counter.most_common(20),
            "diagnosis_distribution": dict(diagnosis_counter.most_common(15)),
            "mean_mutations": round(sum(mutation_counts) / max(len(mutation_counts), 1), 2),
            "median_age": sorted(ages)[len(ages) // 2] if ages else None,
            "fusion_rate": round(
                sum(1 for r in results if r.get("has_fusion")) / max(len(results), 1), 4
            ),
        }
        ctx["aggregated"] = aggregated
        logger.info("Aggregated: %d cases, %d unique genes", aggregated["n_cases"], len(gene_counter))
        return aggregated

    async def _identify_patterns(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Detect recurrent molecular patterns (co-occurrence, mutual exclusivity)."""
        results = ctx.get("case_results", [])

        # Co-occurrence matrix (top 20 genes)
        top_genes = [g for g, _ in ctx.get("aggregated", {}).get("top_genes", [])[:20]]
        co_occurrence: dict[tuple[str, str], int] = defaultdict(int)
        gene_counts: dict[str, int] = defaultdict(int)

        for r in results:
            case_genes = set(r.get("genes", []))
            for g in case_genes:
                if g in top_genes:
                    gene_counts[g] += 1
            gene_list = sorted(case_genes & set(top_genes))
            for i, g1 in enumerate(gene_list):
                for g2 in gene_list[i + 1:]:
                    co_occurrence[(g1, g2)] += 1

        # Find significant co-occurrences
        n = len(results) or 1
        patterns: list[dict[str, Any]] = []
        for (g1, g2), count in sorted(co_occurrence.items(), key=lambda x: x[1], reverse=True):
            expected = (gene_counts.get(g1, 0) * gene_counts.get(g2, 0)) / n
            if expected > 0:
                ratio = count / expected
                patterns.append({
                    "gene_pair": [g1, g2],
                    "co_occurrence": count,
                    "expected": round(expected, 2),
                    "ratio": round(ratio, 2),
                    "type": "co_occurring" if ratio > 1.5 else ("exclusive" if ratio < 0.5 else "neutral"),
                })

        ctx["patterns"] = patterns[:30]
        logger.info("Identified %d molecular patterns", len(patterns))
        return {"pattern_count": len(patterns)}

    async def _stratify_subtypes(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Cluster cases into molecular subtypes via simple feature-based grouping."""
        results = ctx.get("case_results", [])
        top_genes = [g for g, _ in ctx.get("aggregated", {}).get("top_genes", [])[:10]]

        # Feature vectors: binary presence of top 10 genes
        vectors: list[list[int]] = []
        for r in results:
            case_genes = set(r.get("genes", []))
            vectors.append([1 if g in case_genes else 0 for g in top_genes])

        # Simple k-means-like clustering
        if len(vectors) < 3:
            ctx["subtypes"] = {"clusters": [], "k": 0}
            return ctx["subtypes"]

        import numpy as np
        data = np.array(vectors, dtype=np.float32)
        k = min(5, len(data) // 2 or 1)

        # initialise centroids
        rng = np.random.RandomState(42)
        idx = rng.choice(len(data), size=k, replace=False)
        centroids = data[idx].copy()

        labels = np.zeros(len(data), dtype=int)
        for _ in range(50):
            # assign
            for i in range(len(data)):
                dists = np.sum((centroids - data[i]) ** 2, axis=1)
                labels[i] = int(np.argmin(dists))
            # update
            new_centroids = np.zeros_like(centroids)
            for c in range(k):
                members = data[labels == c]
                if len(members) > 0:
                    new_centroids[c] = members.mean(axis=0)
                else:
                    new_centroids[c] = centroids[c]
            if np.allclose(centroids, new_centroids):
                break
            centroids = new_centroids

        clusters: list[dict[str, Any]] = []
        for c in range(k):
            member_idx = [i for i in range(len(data)) if labels[i] == c]
            if not member_idx:
                continue
            dominant = [top_genes[j] for j in range(len(top_genes)) if centroids[c][j] > 0.5]
            clusters.append({
                "cluster_id": c,
                "size": len(member_idx),
                "dominant_genes": dominant,
                "case_ids": [results[i]["case_id"] for i in member_idx[:20]],
            })

        ctx["subtypes"] = {"clusters": clusters, "k": k, "features": top_genes}
        logger.info("Stratified into %d molecular subtypes", len(clusters))
        return ctx["subtypes"]

    async def _generate_report(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Generate cohort-level summary report."""
        aggregated = ctx.get("aggregated", {})
        patterns = ctx.get("patterns", [])
        subtypes = ctx.get("subtypes", {})

        report = {
            "cohort_summary": {
                "total_cases": aggregated.get("n_cases", 0),
                "mean_mutations_per_case": aggregated.get("mean_mutations", 0),
                "median_age": aggregated.get("median_age"),
                "fusion_rate": aggregated.get("fusion_rate", 0),
            },
            "molecular_landscape": {
                "top_genes": aggregated.get("top_genes", []),
                "diagnosis_distribution": aggregated.get("diagnosis_distribution", {}),
            },
            "molecular_patterns": patterns[:10],
            "subtypes": subtypes.get("clusters", []),
            "actionable_findings": self._extract_actionable(aggregated, patterns),
        }
        ctx["cohort_report"] = report
        logger.info("Generated cohort report")
        return report

    @staticmethod
    def _extract_actionable(aggregated: dict, patterns: list) -> list[dict[str, Any]]:
        """Identify clinically actionable findings."""
        actionable_genes = {
            "BRAF", "KRAS", "EGFR", "ALK", "ROS1", "NTRK1", "NTRK2", "NTRK3",
            "RET", "MET", "ERBB2", "PIK3CA", "IDH1", "IDH2", "FGFR2", "FGFR3",
            "BRCA1", "BRCA2", "KIT", "PDGFRA", "MTOR",
        }
        findings: list[dict[str, Any]] = []
        for gene, count in aggregated.get("top_genes", []):
            if gene in actionable_genes:
                findings.append({
                    "gene": gene,
                    "frequency": count,
                    "actionability": "FDA-approved targeted therapy available",
                })
        return findings[:10]
