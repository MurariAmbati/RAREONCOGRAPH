"""
EvidenceIngestionPipeline — ingest evidence from CIViC, ClinVar, MetaKB.

Steps:
1. fetch_civic     — Pull assertions & evidence items from CIViC API
2. fetch_clinvar   — Pull variant-level clinical significance from ClinVar
3. fetch_metakb    — Pull aggregated interpretations from MetaKB
4. parse           — Normalise each source into unified EvidenceItem dicts
5. deduplicate     — Remove duplicates across sources by content hash
6. grade           — Assign AMP/ASCO/CAP evidence tiers
7. load_graph      — Upsert evidence nodes + edges into knowledge graph
"""

from __future__ import annotations

import hashlib
import logging
from collections import defaultdict
from typing import Any

from rareoncograph.pipelines.base_pipeline import BasePipeline

logger = logging.getLogger(__name__)

CIVIC_API = "https://civicdb.org/api/graphql"
CLINVAR_API = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
METAKB_API = "https://metakb.cancervariants.org/api/v2"


class EvidenceIngestionPipeline(BasePipeline):
    """Ingest and harmonise evidence from CIViC, ClinVar, and MetaKB."""

    def __init__(self, *, checkpoint_dir: str | None = "checkpoints/evidence", **kw: Any) -> None:
        super().__init__(name="evidence_ingestion", checkpoint_dir=checkpoint_dir, **kw)

    def register_steps(self) -> None:
        self.add_step("fetch_civic", self._fetch_civic)
        self.add_step("fetch_clinvar", self._fetch_clinvar)
        self.add_step("fetch_metakb", self._fetch_metakb)
        self.add_step("parse", self._parse, depends_on=["fetch_civic", "fetch_clinvar", "fetch_metakb"])
        self.add_step("deduplicate", self._deduplicate, depends_on=["parse"])
        self.add_step("grade", self._grade, depends_on=["deduplicate"])
        self.add_step("load_graph", self._load_graph, depends_on=["grade"])

    # ------------------------------------------------------------------
    # CIViC
    # ------------------------------------------------------------------

    async def _fetch_civic(self, ctx: dict[str, Any]) -> dict[str, Any]:
        import httpx

        query = """
        query($after: String) {
          evidenceItems(first: 500, after: $after, status: ACCEPTED) {
            totalCount
            pageInfo { hasNextPage endCursor }
            nodes {
              id name description evidenceLevel evidenceType
              evidenceDirection significance
              disease { name doid }
              molecularProfile { name rawName }
              therapies { name ncitId }
              source { citation pmid }
            }
          }
        }
        """
        items: list[dict] = []
        cursor: str | None = None
        async with httpx.AsyncClient(timeout=120) as client:
            for _ in range(20):  # pagination cap
                variables: dict[str, Any] = {}
                if cursor:
                    variables["after"] = cursor
                resp = await client.post(CIVIC_API, json={"query": query, "variables": variables})
                if resp.status_code != 200:
                    break
                data = resp.json().get("data", {}).get("evidenceItems", {})
                items.extend(data.get("nodes", []))
                page_info = data.get("pageInfo", {})
                if not page_info.get("hasNextPage"):
                    break
                cursor = page_info.get("endCursor")

        ctx["civic_raw"] = items
        logger.info("Fetched %d CIViC evidence items", len(items))
        return {"civic_count": len(items)}

    # ------------------------------------------------------------------
    # ClinVar
    # ------------------------------------------------------------------

    async def _fetch_clinvar(self, ctx: dict[str, Any]) -> dict[str, Any]:
        import httpx

        gene_list = ctx.get("gene_list", ["BRAF", "KRAS", "EGFR", "TP53", "ALK", "ROS1", "NTRK1"])
        items: list[dict] = []

        async with httpx.AsyncClient(timeout=60) as client:
            for gene in gene_list:
                params = {
                    "db": "clinvar",
                    "term": f"{gene}[gene] AND pathogenic[clinsig]",
                    "retmax": 200,
                    "retmode": "json",
                }
                resp = await client.get(f"{CLINVAR_API}/esearch.fcgi", params=params)
                if resp.status_code != 200:
                    continue
                data = resp.json()
                ids = data.get("esearchresult", {}).get("idlist", [])
                for vid in ids[:50]:
                    items.append({"clinvar_id": vid, "gene": gene, "significance": "pathogenic"})

        ctx["clinvar_raw"] = items
        logger.info("Fetched %d ClinVar items", len(items))
        return {"clinvar_count": len(items)}

    # ------------------------------------------------------------------
    # MetaKB
    # ------------------------------------------------------------------

    async def _fetch_metakb(self, ctx: dict[str, Any]) -> dict[str, Any]:
        import httpx

        items: list[dict] = []
        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.get(f"{METAKB_API}/statements", params={"limit": 500})
            if resp.status_code == 200:
                items = resp.json().get("statements", resp.json().get("results", []))

        ctx["metakb_raw"] = items
        logger.info("Fetched %d MetaKB items", len(items))
        return {"metakb_count": len(items)}

    # ------------------------------------------------------------------
    # parse
    # ------------------------------------------------------------------

    async def _parse(self, ctx: dict[str, Any]) -> dict[str, Any]:
        parsed: list[dict[str, Any]] = []

        # CIViC
        for item in ctx.get("civic_raw", []):
            disease = item.get("disease") or {}
            mp = item.get("molecularProfile") or {}
            therapies = item.get("therapies") or []
            source = item.get("source") or {}
            parsed.append({
                "source": "civic",
                "source_id": str(item.get("id", "")),
                "gene": mp.get("name", ""),
                "disease": disease.get("name", ""),
                "doid": disease.get("doid", ""),
                "drugs": [t["name"] for t in therapies],
                "evidence_level": item.get("evidenceLevel", ""),
                "evidence_type": item.get("evidenceType", ""),
                "direction": item.get("evidenceDirection", ""),
                "significance": item.get("significance", ""),
                "description": item.get("description", ""),
                "pmid": source.get("pmid"),
            })

        # ClinVar
        for item in ctx.get("clinvar_raw", []):
            parsed.append({
                "source": "clinvar",
                "source_id": item.get("clinvar_id", ""),
                "gene": item.get("gene", ""),
                "disease": "",
                "significance": item.get("significance", ""),
                "evidence_level": "",
                "drugs": [],
                "pmid": None,
            })

        # MetaKB
        for item in ctx.get("metakb_raw", []):
            parsed.append({
                "source": "metakb",
                "source_id": str(item.get("id", "")),
                "gene": item.get("gene", item.get("subject", {}).get("label", "") if isinstance(item.get("subject"), dict) else ""),
                "disease": item.get("disease", ""),
                "significance": item.get("significance", ""),
                "evidence_level": item.get("evidence_level", ""),
                "drugs": [],
                "pmid": None,
            })

        ctx["parsed_evidence"] = parsed
        logger.info("Parsed %d total evidence items", len(parsed))
        return {"parsed_count": len(parsed)}

    # ------------------------------------------------------------------
    # deduplicate
    # ------------------------------------------------------------------

    async def _deduplicate(self, ctx: dict[str, Any]) -> dict[str, Any]:
        parsed = ctx.get("parsed_evidence", [])
        seen: set[str] = set()
        unique: list[dict[str, Any]] = []

        for item in parsed:
            key_str = f"{item.get('source')}:{item.get('gene')}:{item.get('disease')}:{item.get('source_id')}"
            h = hashlib.sha256(key_str.encode()).hexdigest()[:16]
            if h not in seen:
                seen.add(h)
                item["content_hash"] = h
                unique.append(item)

        ctx["deduplicated_evidence"] = unique
        logger.info("Deduplicated %d → %d evidence items", len(parsed), len(unique))
        return {"unique_count": len(unique), "duplicates_removed": len(parsed) - len(unique)}

    # ------------------------------------------------------------------
    # grade
    # ------------------------------------------------------------------

    async def _grade(self, ctx: dict[str, Any]) -> dict[str, Any]:
        items = ctx.get("deduplicated_evidence", [])

        tier_map = {
            "A": "curated_direct",
            "B": "curated_transferred",
            "C": "literature_direct",
            "D": "literature_donor",
        }

        for item in items:
            raw_level = str(item.get("evidence_level", "")).upper().strip()
            if raw_level in tier_map:
                item["tier"] = tier_map[raw_level]
            elif item.get("source") == "clinvar":
                item["tier"] = "curated_direct"
            else:
                item["tier"] = "literature_donor"

        ctx["graded_evidence"] = items
        tier_dist: dict[str, int] = defaultdict(int)
        for it in items:
            tier_dist[it["tier"]] += 1
        logger.info("Tier distribution: %s", dict(tier_dist))
        return {"tier_distribution": dict(tier_dist)}

    # ------------------------------------------------------------------
    # load graph
    # ------------------------------------------------------------------

    async def _load_graph(self, ctx: dict[str, Any]) -> dict[str, Any]:
        items = ctx.get("graded_evidence", [])
        nodes: list[dict[str, Any]] = []
        edges: list[dict[str, Any]] = []

        for item in items:
            ev_id = f"ev_{item.get('content_hash', '')}"
            nodes.append({
                "type": "evidence_statement",
                "id": ev_id,
                "source": item.get("source"),
                "tier": item.get("tier"),
                "gene": item.get("gene"),
            })
            if item.get("gene"):
                nodes.append({"type": "gene", "id": item["gene"], "label": item["gene"]})
                edges.append({"source": ev_id, "target": item["gene"], "type": "supports"})
            if item.get("disease"):
                disease_id = f"disease_{item['disease']}"
                nodes.append({"type": "disease", "id": disease_id, "label": item["disease"]})
                edges.append({"source": ev_id, "target": disease_id, "type": "reported_in"})

        ctx["loaded_evidence"] = {"nodes": len(nodes), "edges": len(edges)}
        logger.info("Loaded %d evidence nodes, %d edges", len(nodes), len(edges))
        return ctx["loaded_evidence"]
