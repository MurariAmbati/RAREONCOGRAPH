"""
LiteratureIngestionPipeline — ingest literature from PubMed and Europe PMC.

Steps:
1. search          — Query PubMed/Europe PMC for disease-relevant publications
2. fetch_abstracts — Download full abstract text + metadata
3. extract_entities — NER for genes, drugs, diseases, variants from abstracts
4. link_to_graph   — Create Paper nodes and connect to gene/disease/drug nodes
5. index           — Build full-text search index of abstracts
"""

from __future__ import annotations

import hashlib
import logging
import re
from typing import Any

from rareoncograph.pipelines.base_pipeline import BasePipeline

logger = logging.getLogger(__name__)

PUBMED_SEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
PUBMED_FETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
EPMC_SEARCH = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"


class LiteratureIngestionPipeline(BasePipeline):
    """Ingest biomedical literature and extract structured knowledge."""

    def __init__(
        self,
        *,
        search_queries: list[str] | None = None,
        max_results_per_query: int = 500,
        checkpoint_dir: str | None = "checkpoints/literature",
        **kw: Any,
    ) -> None:
        self._queries = search_queries or [
            "rare cancer treatment",
            "pediatric oncology targeted therapy",
            "rare tumor molecular profiling",
        ]
        self._max_per_query = max_results_per_query
        super().__init__(name="literature_ingestion", checkpoint_dir=checkpoint_dir, **kw)

    def register_steps(self) -> None:
        self.add_step("search", self._search)
        self.add_step("fetch_abstracts", self._fetch_abstracts, depends_on=["search"])
        self.add_step("extract_entities", self._extract_entities, depends_on=["fetch_abstracts"])
        self.add_step("link_to_graph", self._link_to_graph, depends_on=["extract_entities"])
        self.add_step("index", self._index, depends_on=["fetch_abstracts"])

    # ------------------------------------------------------------------
    # step: search
    # ------------------------------------------------------------------

    async def _search(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Search PubMed + Europe PMC for PMIDs matching each query."""
        import httpx

        all_pmids: set[str] = set()

        async with httpx.AsyncClient(timeout=60) as client:
            for query in self._queries:
                # PubMed
                params = {
                    "db": "pubmed", "term": query,
                    "retmax": self._max_per_query, "retmode": "json",
                }
                resp = await client.get(PUBMED_SEARCH, params=params)
                if resp.status_code == 200:
                    ids = resp.json().get("esearchresult", {}).get("idlist", [])
                    all_pmids.update(ids)
                    logger.debug("PubMed '%s': %d results", query, len(ids))

                # Europe PMC
                epmc_params = {
                    "query": query,
                    "resultType": "idlist",
                    "pageSize": min(self._max_per_query, 1000),
                    "format": "json",
                }
                resp = await client.get(EPMC_SEARCH, params=epmc_params)
                if resp.status_code == 200:
                    results = resp.json().get("resultList", {}).get("result", [])
                    for r in results:
                        pmid = r.get("pmid")
                        if pmid:
                            all_pmids.add(str(pmid))

        ctx["pmids"] = sorted(all_pmids)
        logger.info("Literature search found %d unique PMIDs", len(all_pmids))
        return {"pmid_count": len(all_pmids)}

    # ------------------------------------------------------------------
    # step: fetch_abstracts
    # ------------------------------------------------------------------

    async def _fetch_abstracts(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Fetch abstract text + metadata from PubMed in batches."""
        import httpx
        import xml.etree.ElementTree as ET

        pmids = ctx.get("pmids", [])
        abstracts: list[dict[str, Any]] = []
        batch_size = 200

        async with httpx.AsyncClient(timeout=120) as client:
            for i in range(0, len(pmids), batch_size):
                batch = pmids[i : i + batch_size]
                params = {
                    "db": "pubmed",
                    "id": ",".join(batch),
                    "rettype": "abstract",
                    "retmode": "xml",
                }
                resp = await client.get(PUBMED_FETCH, params=params)
                if resp.status_code != 200:
                    continue

                root = ET.fromstring(resp.text)
                for article in root.findall(".//PubmedArticle"):
                    pmid_el = article.find(".//PMID")
                    title_el = article.find(".//ArticleTitle")
                    abs_el = article.find(".//AbstractText")
                    year_el = article.find(".//PubDate/Year")
                    journal_el = article.find(".//Journal/Title")
                    authors = [
                        f"{a.findtext('LastName', '')} {a.findtext('Initials', '')}".strip()
                        for a in article.findall(".//Author")
                    ]

                    abstracts.append({
                        "pmid": pmid_el.text if pmid_el is not None else "",
                        "title": title_el.text if title_el is not None else "",
                        "abstract": abs_el.text if abs_el is not None else "",
                        "year": int(year_el.text) if year_el is not None and year_el.text and year_el.text.isdigit() else None,
                        "journal": journal_el.text if journal_el is not None else "",
                        "authors": authors[:10],
                    })

        ctx["abstracts"] = abstracts
        logger.info("Fetched %d abstracts", len(abstracts))
        return {"abstract_count": len(abstracts)}

    # ------------------------------------------------------------------
    # step: extract_entities
    # ------------------------------------------------------------------

    async def _extract_entities(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Regex-based NER for genes, drugs, diseases, variants in abstracts."""
        abstracts = ctx.get("abstracts", [])

        gene_pattern = re.compile(r'\b([A-Z][A-Z0-9]{1,8})\b')
        drug_pattern = re.compile(r'\b([A-Z][a-z]+(?:inib|umab|imab|olimus|tinib|ciclib|rafenib|tuzumab))\b')
        variant_pattern = re.compile(r'\b([A-Z]\d{1,4}[A-Z]|p\.\w+\d+\w+|c\.\d+[A-Z]>[A-Z])\b')

        known_genes = {
            "BRAF", "KRAS", "EGFR", "TP53", "ALK", "ROS1", "NTRK1", "NTRK2",
            "NTRK3", "MET", "RET", "FGFR1", "FGFR2", "FGFR3", "PIK3CA",
            "PTEN", "BRCA1", "BRCA2", "IDH1", "IDH2", "KIT", "PDGFRA",
            "ERBB2", "ERBB3", "CDK4", "CDK6", "MTOR", "AKT1", "NF1", "NF2",
            "VHL", "SMARCB1", "EZH2", "CDKN2A", "RB1", "APC", "MLH1",
            "MSH2", "MSH6", "ATM", "CHEK2", "PALB2",
        }

        for abstract in abstracts:
            text = f"{abstract.get('title', '')} {abstract.get('abstract', '')}"
            raw_genes = gene_pattern.findall(text)
            abstract["entities"] = {
                "genes": sorted(set(g for g in raw_genes if g in known_genes)),
                "drugs": sorted(set(drug_pattern.findall(text))),
                "variants": sorted(set(variant_pattern.findall(text))),
            }

        ctx["abstracts"] = abstracts
        gene_counts = sum(len(a.get("entities", {}).get("genes", [])) for a in abstracts)
        logger.info("Extracted entities: %d gene mentions across %d abstracts", gene_counts, len(abstracts))
        return {"abstracts_with_entities": len(abstracts), "total_gene_mentions": gene_counts}

    # ------------------------------------------------------------------
    # step: link_to_graph
    # ------------------------------------------------------------------

    async def _link_to_graph(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Create Paper nodes and gene/drug edges."""
        abstracts = ctx.get("abstracts", [])
        nodes: list[dict[str, Any]] = []
        edges: list[dict[str, Any]] = []

        for abstract in abstracts:
            pmid = abstract.get("pmid", "")
            if not pmid:
                continue
            paper_id = f"paper_{pmid}"
            nodes.append({
                "type": "paper",
                "id": paper_id,
                "pmid": pmid,
                "title": abstract.get("title", ""),
                "year": abstract.get("year"),
                "journal": abstract.get("journal", ""),
            })

            entities = abstract.get("entities", {})
            for gene in entities.get("genes", []):
                nodes.append({"type": "gene", "id": gene, "label": gene})
                edges.append({"source": paper_id, "target": gene, "type": "reported_in"})
            for drug in entities.get("drugs", []):
                drug_id = f"drug_{drug.lower()}"
                nodes.append({"type": "drug", "id": drug_id, "label": drug})
                edges.append({"source": paper_id, "target": drug_id, "type": "studied_in"})

        ctx["literature_nodes"] = nodes
        ctx["literature_edges"] = edges
        logger.info("Created %d literature nodes, %d edges", len(nodes), len(edges))
        return {"nodes": len(nodes), "edges": len(edges)}

    # ------------------------------------------------------------------
    # step: index
    # ------------------------------------------------------------------

    async def _index(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """Build an in-memory full-text inverted index of abstracts."""
        abstracts = ctx.get("abstracts", [])
        index: dict[str, list[str]] = {}

        for abstract in abstracts:
            pmid = abstract.get("pmid", "")
            text = f"{abstract.get('title', '')} {abstract.get('abstract', '')}".lower()
            tokens = re.findall(r'[a-z0-9]+', text)
            for token in set(tokens):
                if len(token) > 2:
                    index.setdefault(token, []).append(pmid)

        ctx["literature_index"] = index
        logger.info("Indexed %d unique terms across %d abstracts", len(index), len(abstracts))
        return {"index_terms": len(index)}
