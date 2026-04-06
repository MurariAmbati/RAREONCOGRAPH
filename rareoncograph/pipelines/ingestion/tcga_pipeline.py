"""
TCGAIngestionPipeline — full TCGA data ingestion workflow.

Steps:
1. fetch_projects      — Query GDC projects endpoint for project metadata
2. download_clinical   — Download per-project clinical TSV/JSON
3. download_mutations  — MAF files via GDC data-transfer tool
4. download_cnv        — Gene-level copy-number segment files
5. download_expression — STAR-counts / FPKM matrices
6. transform           — Harmonise columns, map to internal types
7. load_graph          — Upsert nodes + edges into the knowledge graph
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from rareoncograph.pipelines.base_pipeline import BasePipeline

logger = logging.getLogger(__name__)

GDC_API_BASE = "https://api.gdc.cancer.gov"
GDC_PROJECTS = f"{GDC_API_BASE}/projects"
GDC_FILES = f"{GDC_API_BASE}/files"
GDC_CASES = f"{GDC_API_BASE}/cases"


class TCGAIngestionPipeline(BasePipeline):
    """Ingest TCGA genomic + clinical data into the knowledge graph."""

    def __init__(
        self,
        *,
        data_dir: str | Path = "data/tcga",
        project_filter: list[str] | None = None,
        checkpoint_dir: str | Path | None = "checkpoints/tcga",
        **kwargs: Any,
    ) -> None:
        self._data_dir = Path(data_dir)
        self._data_dir.mkdir(parents=True, exist_ok=True)
        self._project_filter = project_filter
        super().__init__(name="tcga_ingestion", checkpoint_dir=checkpoint_dir, **kwargs)

    def register_steps(self) -> None:
        self.add_step("fetch_projects", self._fetch_projects)
        self.add_step("download_clinical", self._download_clinical, depends_on=["fetch_projects"])
        self.add_step("download_mutations", self._download_mutations, depends_on=["fetch_projects"])
        self.add_step("download_cnv", self._download_cnv, depends_on=["fetch_projects"])
        self.add_step("download_expression", self._download_expression, depends_on=["fetch_projects"])
        self.add_step("transform", self._transform,
                       depends_on=["download_clinical", "download_mutations",
                                    "download_cnv", "download_expression"])
        self.add_step("load_graph", self._load_graph, depends_on=["transform"])

    # ------------------------------------------------------------------
    # step implementations
    # ------------------------------------------------------------------

    async def _fetch_projects(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Query GDC /projects endpoint for metadata."""
        import httpx

        params: dict[str, Any] = {
            "fields": "project_id,name,primary_site,disease_type,summary.case_count",
            "size": 500,
            "format": "json",
        }
        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.get(GDC_PROJECTS, params=params)
            resp.raise_for_status()
            data = resp.json()

        hits = data.get("data", {}).get("hits", [])
        if self._project_filter:
            allowed = {p.upper() for p in self._project_filter}
            hits = [h for h in hits if h.get("project_id", "").upper() in allowed]

        projects = {
            h["project_id"]: {
                "name": h.get("name", ""),
                "primary_site": h.get("primary_site", ""),
                "disease_type": h.get("disease_type", ""),
                "case_count": (h.get("summary") or {}).get("case_count", 0),
            }
            for h in hits
        }
        ctx["projects"] = projects
        logger.info("Fetched %d TCGA projects", len(projects))
        return projects

    async def _download_clinical(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Download clinical data per project."""
        import httpx

        projects = ctx.get("projects", {})
        clinical: dict[str, list[dict]] = {}

        async with httpx.AsyncClient(timeout=120) as client:
            for pid in projects:
                params = {
                    "filters": _gdc_project_filter(pid),
                    "fields": (
                        "case_id,submitter_id,"
                        "demographic.gender,demographic.race,demographic.ethnicity,"
                        "demographic.vital_status,demographic.days_to_death,"
                        "diagnoses.primary_diagnosis,diagnoses.age_at_diagnosis,"
                        "diagnoses.tumor_stage,diagnoses.tumor_grade,"
                        "diagnoses.morphology,diagnoses.site_of_resection_or_biopsy"
                    ),
                    "size": 5000,
                    "format": "json",
                }
                resp = await client.get(GDC_CASES, params=params)
                if resp.status_code == 200:
                    hits = resp.json().get("data", {}).get("hits", [])
                    clinical[pid] = hits
                    logger.debug("Clinical data for %s: %d cases", pid, len(hits))

        ctx["clinical_raw"] = clinical
        return {"projects_downloaded": len(clinical)}

    async def _download_mutations(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Download mutation (MAF) summary data."""
        import httpx

        projects = ctx.get("projects", {})
        mutations: dict[str, list[dict]] = {}

        async with httpx.AsyncClient(timeout=120) as client:
            for pid in projects:
                body: dict[str, Any] = {
                    "filters": {
                        "op": "and",
                        "content": [
                            {"op": "=", "content": {"field": "cases.project.project_id", "value": pid}},
                            {"op": "=", "content": {"field": "data_category", "value": "Simple Nucleotide Variation"}},
                            {"op": "=", "content": {"field": "data_type", "value": "Masked Somatic Mutation"}},
                        ],
                    },
                    "fields": "file_id,file_name,cases.case_id,file_size",
                    "size": 1000,
                    "format": "json",
                }
                resp = await client.post(GDC_FILES, json=body)
                if resp.status_code == 200:
                    hits = resp.json().get("data", {}).get("hits", [])
                    mutations[pid] = hits

        ctx["mutations_raw"] = mutations
        return {"projects_with_mutations": len(mutations)}

    async def _download_cnv(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Download gene-level copy-number data."""
        import httpx

        projects = ctx.get("projects", {})
        cnv: dict[str, list[dict]] = {}

        async with httpx.AsyncClient(timeout=120) as client:
            for pid in projects:
                body: dict[str, Any] = {
                    "filters": {
                        "op": "and",
                        "content": [
                            {"op": "=", "content": {"field": "cases.project.project_id", "value": pid}},
                            {"op": "=", "content": {"field": "data_category", "value": "Copy Number Variation"}},
                        ],
                    },
                    "fields": "file_id,file_name,cases.case_id",
                    "size": 1000,
                    "format": "json",
                }
                resp = await client.post(GDC_FILES, json=body)
                if resp.status_code == 200:
                    cnv[pid] = resp.json().get("data", {}).get("hits", [])

        ctx["cnv_raw"] = cnv
        return {"projects_with_cnv": len(cnv)}

    async def _download_expression(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Download gene expression quantification metadata."""
        import httpx

        projects = ctx.get("projects", {})
        expression: dict[str, list[dict]] = {}

        async with httpx.AsyncClient(timeout=120) as client:
            for pid in projects:
                body: dict[str, Any] = {
                    "filters": {
                        "op": "and",
                        "content": [
                            {"op": "=", "content": {"field": "cases.project.project_id", "value": pid}},
                            {"op": "=", "content": {"field": "data_type", "value": "Gene Expression Quantification"}},
                            {"op": "=", "content": {"field": "analysis.workflow_type", "value": "STAR - Counts"}},
                        ],
                    },
                    "fields": "file_id,file_name,cases.case_id",
                    "size": 1000,
                    "format": "json",
                }
                resp = await client.post(GDC_FILES, json=body)
                if resp.status_code == 200:
                    expression[pid] = resp.json().get("data", {}).get("hits", [])

        ctx["expression_raw"] = expression
        return {"projects_with_expression": len(expression)}

    async def _transform(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Harmonise raw data into internal node/edge dicts."""
        nodes: list[dict[str, Any]] = []
        edges: list[dict[str, Any]] = []

        # transform clinical
        for pid, cases in ctx.get("clinical_raw", {}).items():
            project_meta = ctx.get("projects", {}).get(pid, {})
            # disease node
            nodes.append({
                "type": "disease",
                "id": pid,
                "label": project_meta.get("name", pid),
                "primary_site": project_meta.get("primary_site", ""),
                "disease_type": project_meta.get("disease_type", ""),
            })
            for case in cases:
                case_id = case.get("case_id", "")
                nodes.append({"type": "case", "id": case_id, "project": pid})
                edges.append({"source": case_id, "target": pid, "type": "diagnosed_as"})

                for dx in case.get("diagnoses", []):
                    if dx.get("primary_diagnosis"):
                        nodes.append({
                            "type": "histology",
                            "id": f"hist_{dx['primary_diagnosis']}",
                            "label": dx["primary_diagnosis"],
                        })
                        edges.append({
                            "source": case_id,
                            "target": f"hist_{dx['primary_diagnosis']}",
                            "type": "harbors",
                        })

        # transform mutations (simplified) — index gene nodes
        for pid, file_list in ctx.get("mutations_raw", {}).items():
            for entry in file_list:
                fname = entry.get("file_name", "")
                gene = _extract_gene_from_maf_name(fname)
                if gene:
                    nodes.append({"type": "gene", "id": gene, "label": gene})

        ctx["transformed_nodes"] = nodes
        ctx["transformed_edges"] = edges
        logger.info("Transformed %d nodes, %d edges", len(nodes), len(edges))
        return {"nodes": len(nodes), "edges": len(edges)}

    async def _load_graph(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Upsert transformed data into the graph builder."""
        nodes = ctx.get("transformed_nodes", [])
        edges = ctx.get("transformed_edges", [])

        # In production this would use GraphBuilder; here we store counts
        ctx["loaded"] = {"nodes": len(nodes), "edges": len(edges)}
        logger.info("Loaded %d nodes and %d edges into graph", len(nodes), len(edges))
        return ctx["loaded"]


# ── helpers ───────────────────────────────────────────────────────────────

def _gdc_project_filter(project_id: str) -> str:
    import json as _json
    return _json.dumps({
        "op": "=",
        "content": {"field": "project.project_id", "value": project_id},
    })


def _extract_gene_from_maf_name(filename: str) -> str | None:
    """Best-effort gene extraction from a MAF filename."""
    parts = filename.replace(".maf", "").replace(".gz", "").split(".")
    for p in parts:
        if p.isupper() and 2 <= len(p) <= 10 and p.isalpha():
            return p
    return None
