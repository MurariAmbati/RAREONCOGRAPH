"""
Literature evidence retrieval and ranking.

Queries PubMed and Europe PMC, ranks results by clinical relevance,
extracts key findings, and links papers to graph entities (genes,
variants, diseases, drugs).
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional, Protocol, Sequence

from rareoncograph.constants import DataSource, EvidenceTier
from rareoncograph.types import (
    ConfidenceScore,
    GeneSymbol,
    LiteratureQuery,
    PaperReference,
    VariantName,
)

logger = logging.getLogger(__name__)


# ── Source adapter protocol ──────────────────────────────────────────────────

class LitSearchAdapter(Protocol):
    """Protocol for literature search adapters."""

    @property
    def source(self) -> DataSource: ...

    async def search(
        self,
        query: str,
        max_results: int = 50,
    ) -> list[PaperReference]: ...


# ── Ranking signals ──────────────────────────────────────────────────────────

_STUDY_TYPE_RANK: dict[str, float] = {
    "clinical_trial": 1.0,
    "meta_analysis": 0.95,
    "systematic_review": 0.90,
    "cohort": 0.75,
    "case_control": 0.70,
    "case_series": 0.55,
    "case_report": 0.40,
    "review": 0.50,
    "letter": 0.25,
    "editorial": 0.20,
    "preclinical": 0.35,
    "unknown": 0.30,
}

_CURRENT_YEAR = 2026


# ── Data structures ──────────────────────────────────────────────────────────

@dataclass
class KeyFinding:
    """A key finding extracted from a paper."""
    finding_type: str     # sensitivity | resistance | biomarker | prognostic | mechanism
    gene: str = ""
    variant: str = ""
    drug: str = ""
    disease: str = ""
    snippet: str = ""
    confidence: float = 0.0


@dataclass
class RankedPaper:
    """A paper with computed relevance scores."""
    paper: PaperReference
    relevance_score: float = 0.0
    citation_score: float = 0.0
    recency_score: float = 0.0
    study_type_score: float = 0.0
    entity_match_score: float = 0.0
    key_findings: list[KeyFinding] = field(default_factory=list)
    linked_gene_ids: list[str] = field(default_factory=list)
    linked_variant_ids: list[str] = field(default_factory=list)
    linked_disease_ids: list[str] = field(default_factory=list)
    linked_drug_names: list[str] = field(default_factory=list)


@dataclass
class LiteratureRetrievalResult:
    """Result of literature evidence retrieval."""
    query: LiteratureQuery
    ranked_papers: list[RankedPaper] = field(default_factory=list)
    total_results: int = 0
    sources_queried: list[DataSource] = field(default_factory=list)
    top_genes: list[str] = field(default_factory=list)
    top_drugs: list[str] = field(default_factory=list)


# ── Finding extractor ────────────────────────────────────────────────────────

_FINDING_PATTERNS: dict[str, list[re.Pattern[str]]] = {
    "sensitivity": [
        re.compile(r"(?:sensitiv|respond)\w*\s+to\s+([\w\s-]{3,30})", re.I),
        re.compile(r"([\w\s-]{3,30})\s+(?:efficacy|response|activity)", re.I),
    ],
    "resistance": [
        re.compile(r"(?:resistan|refractor)\w*\s+to\s+([\w\s-]{3,30})", re.I),
        re.compile(r"(?:acquired|intrinsic)\s+resistance\s+to\s+([\w\s-]{3,30})", re.I),
    ],
    "prognostic": [
        re.compile(r"(?:associated\s+with)\s+(?:poor|improved|better|worse)\s+(?:prognos|survival|outcome)", re.I),
        re.compile(r"(?:independent)\s+(?:prognostic|predictive)\s+(?:factor|marker|biomarker)", re.I),
    ],
    "biomarker": [
        re.compile(r"(\b[A-Z][A-Z0-9]{1,10}\b)\s+(?:as\s+a\s+)?(?:biomarker|predictor|marker)", re.I),
        re.compile(r"(?:novel|potential|candidate)\s+(?:biomarker|predictor)\s+(\b[A-Z][A-Z0-9]{1,10}\b)", re.I),
    ],
    "mechanism": [
        re.compile(r"(?:activat|inhibit|regulat|phosphorylat)\w+\s+(?:of|by)\s+(\b[A-Z][A-Z0-9]{1,10}\b)", re.I),
        re.compile(r"(\b[A-Z][A-Z0-9]{1,10}\b)\s+(?:pathway|signaling|cascade)\s+(?:activation|inhibition)", re.I),
    ],
}


class FindingExtractor:
    """Extract key findings from paper abstracts."""

    def extract(
        self,
        paper: PaperReference,
        query_genes: set[str],
        query_variants: set[str],
    ) -> list[KeyFinding]:
        if not paper.abstract:
            return []

        findings: list[KeyFinding] = []
        text = paper.abstract

        for finding_type, patterns in _FINDING_PATTERNS.items():
            for pat in patterns:
                for m in pat.finditer(text):
                    # Determine associated gene
                    gene = ""
                    for g in query_genes:
                        if re.search(rf"\b{re.escape(g)}\b", text, re.I):
                            gene = g
                            break
                    if not gene and paper.cited_genes:
                        for g in paper.cited_genes:
                            if g.upper() in query_genes:
                                gene = g.upper()
                                break

                    drug = ""
                    if finding_type in ("sensitivity", "resistance"):
                        drug = m.group(1).strip().rstrip(".,;")

                    variant = ""
                    for v in query_variants:
                        if v.lower() in text.lower():
                            variant = v
                            break

                    findings.append(KeyFinding(
                        finding_type=finding_type,
                        gene=gene,
                        variant=variant,
                        drug=drug,
                        disease=paper.cited_diseases[0] if paper.cited_diseases else "",
                        snippet=text[max(0, m.start() - 40):m.end() + 40],
                        confidence=0.5,
                    ))

        return findings


# ── Ranking engine ───────────────────────────────────────────────────────────

class PaperRanker:
    """Rank papers by clinical relevance using multiple signals."""

    def __init__(
        self,
        *,
        citation_weight: float = 0.20,
        recency_weight: float = 0.25,
        study_type_weight: float = 0.25,
        entity_match_weight: float = 0.30,
    ) -> None:
        self._cw = citation_weight
        self._rw = recency_weight
        self._sw = study_type_weight
        self._ew = entity_match_weight

    def rank(
        self,
        papers: Sequence[PaperReference],
        query_genes: set[str],
        query_variants: set[str],
        query_disease: str = "",
    ) -> list[RankedPaper]:
        results: list[RankedPaper] = []
        for paper in papers:
            cs = self._citation_score(paper)
            rs = self._recency_score(paper)
            ss = self._study_type_score(paper)
            es = self._entity_match_score(paper, query_genes, query_variants, query_disease)

            relevance = (
                self._cw * cs
                + self._rw * rs
                + self._sw * ss
                + self._ew * es
            )

            results.append(RankedPaper(
                paper=paper,
                relevance_score=relevance,
                citation_score=cs,
                recency_score=rs,
                study_type_score=ss,
                entity_match_score=es,
            ))

        results.sort(key=lambda r: r.relevance_score, reverse=True)
        return results

    @staticmethod
    def _citation_score(paper: PaperReference) -> float:
        if paper.citation_count <= 0:
            return 0.1
        return min(1.0, math.log1p(paper.citation_count) / 7.0)

    @staticmethod
    def _recency_score(paper: PaperReference) -> float:
        if not paper.year:
            return 0.3
        age = max(0, _CURRENT_YEAR - paper.year)
        return math.exp(-0.18 * age)

    @staticmethod
    def _study_type_score(paper: PaperReference) -> float:
        if paper.is_case_report:
            return _STUDY_TYPE_RANK["case_report"]
        if paper.is_review:
            return _STUDY_TYPE_RANK["review"]
        title_lower = paper.title.lower()
        if "phase" in title_lower and "trial" in title_lower:
            return _STUDY_TYPE_RANK["clinical_trial"]
        if "meta-analysis" in title_lower:
            return _STUDY_TYPE_RANK["meta_analysis"]
        if "systematic review" in title_lower:
            return _STUDY_TYPE_RANK["systematic_review"]
        if "cohort" in title_lower:
            return _STUDY_TYPE_RANK["cohort"]
        return _STUDY_TYPE_RANK["unknown"]

    @staticmethod
    def _entity_match_score(
        paper: PaperReference,
        query_genes: set[str],
        query_variants: set[str],
        query_disease: str,
    ) -> float:
        score = 0.0
        text = (paper.title + " " + paper.abstract).upper()

        # Gene matches
        gene_matches = sum(1 for g in query_genes if g.upper() in text)
        score += min(0.4, gene_matches * 0.15)

        # Variant matches
        var_matches = sum(1 for v in query_variants if v.upper() in text)
        score += min(0.3, var_matches * 0.2)

        # Disease match
        if query_disease and query_disease.upper() in text:
            score += 0.3

        # Cited genes overlap
        cited_gene_set = {g.upper() for g in paper.cited_genes}
        if cited_gene_set & query_genes:
            score += 0.1

        return min(1.0, score)


# ── Entity linker ────────────────────────────────────────────────────────────

class EntityLinker:
    """Link papers to knowledge-graph entities."""

    def __init__(
        self,
        *,
        known_genes: Optional[set[str]] = None,
        known_drugs: Optional[set[str]] = None,
    ) -> None:
        self._known_genes = known_genes or set()
        self._known_drugs = known_drugs or set()

    def link(self, ranked: RankedPaper) -> None:
        """Populate linked entity IDs on a RankedPaper."""
        paper = ranked.paper
        text = (paper.title + " " + paper.abstract).upper()

        for gene in self._known_genes:
            if gene.upper() in text or gene.upper() in {g.upper() for g in paper.cited_genes}:
                ranked.linked_gene_ids.append(gene)

        for drug in self._known_drugs:
            if drug.upper() in text:
                ranked.linked_drug_names.append(drug)

        ranked.linked_disease_ids = list(paper.cited_diseases)


# ── Main class ───────────────────────────────────────────────────────────────

class LiteratureEvidenceRetriever:
    """Retrieve and rank literature evidence.

    Coordinates PubMed + Europe PMC queries, ranks by relevance,
    extracts key findings, and links papers to graph entities.
    """

    def __init__(
        self,
        *,
        known_genes: Optional[set[str]] = None,
        known_drugs: Optional[set[str]] = None,
    ) -> None:
        self._adapters: list[LitSearchAdapter] = []
        self._ranker = PaperRanker()
        self._extractor = FindingExtractor()
        self._linker = EntityLinker(
            known_genes=known_genes,
            known_drugs=known_drugs,
        )

    def register_adapter(self, adapter: LitSearchAdapter) -> None:
        self._adapters.append(adapter)

    async def retrieve(
        self,
        query: LiteratureQuery,
    ) -> LiteratureRetrievalResult:
        """Execute literature search, rank, extract findings, link entities."""
        # Build search string
        terms: list[str] = []
        terms.extend(query.gene_symbols)
        terms.extend(query.variant_names)
        terms.extend(query.disease_terms)
        if query.free_text:
            terms.append(query.free_text)
        search_string = " AND ".join(terms[:6]) if terms else ""

        if not search_string:
            return LiteratureRetrievalResult(query=query)

        # Query all adapters in parallel
        tasks = [
            adapter.search(search_string, max_results=query.max_results)
            for adapter in self._adapters
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        all_papers: list[PaperReference] = []
        sources: list[DataSource] = []
        for adapter, result in zip(self._adapters, results):
            sources.append(adapter.source)
            if isinstance(result, BaseException):
                logger.error("Literature search failed for %s: %s", adapter.source.value, result)
                continue
            all_papers.extend(result)

        # Dedup by PMID/DOI
        deduped = self._dedup_papers(all_papers)

        # Rank
        gene_set = {g.upper() for g in query.gene_symbols}
        var_set = {v.upper() for v in query.variant_names}
        disease_str = " ".join(query.disease_terms)

        ranked = self._ranker.rank(deduped, gene_set, var_set, disease_str)

        # Extract findings and link entities
        for rp in ranked:
            rp.key_findings = self._extractor.extract(rp.paper, gene_set, var_set)
            self._linker.link(rp)

        # Compute top genes and drugs
        gene_freq: dict[str, int] = defaultdict(int)
        drug_freq: dict[str, int] = defaultdict(int)
        for rp in ranked:
            for g in rp.linked_gene_ids:
                gene_freq[g] += 1
            for d in rp.linked_drug_names:
                drug_freq[d] += 1

        top_genes = sorted(gene_freq, key=gene_freq.get, reverse=True)[:10]  # type: ignore[arg-type]
        top_drugs = sorted(drug_freq, key=drug_freq.get, reverse=True)[:10]  # type: ignore[arg-type]

        return LiteratureRetrievalResult(
            query=query,
            ranked_papers=ranked,
            total_results=len(ranked),
            sources_queried=sources,
            top_genes=top_genes,
            top_drugs=top_drugs,
        )

    async def quick_search(
        self,
        gene: str,
        variant: str = "",
        disease: str = "",
        max_results: int = 20,
    ) -> list[RankedPaper]:
        """Convenience method for a quick literature search."""
        query = LiteratureQuery(
            gene_symbols=[gene],
            variant_names=[variant] if variant else [],
            disease_terms=[disease] if disease else [],
            max_results=max_results,
        )
        result = await self.retrieve(query)
        return result.ranked_papers

    @staticmethod
    def _dedup_papers(papers: list[PaperReference]) -> list[PaperReference]:
        seen: set[str] = set()
        unique: list[PaperReference] = []
        for p in papers:
            key = p.pubmed_id or p.doi or p.pmc_id or p.title[:80]
            if key and key not in seen:
                seen.add(key)
                unique.append(p)
        return unique
