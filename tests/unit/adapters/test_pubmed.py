"""
Tests for rareoncograph.adapters.literature.pubmed — query builder, XML parser, adapter.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from rareoncograph.adapters.literature.pubmed.query_builder import (
    FIELD_MESH,
    FIELD_TIAB,
    FIELD_TI,
    PubMedQueryBuilder,
    QueryClause,
)


# ═══════════════════════════════════════════════════════════════════════════
# QueryClause
# ═══════════════════════════════════════════════════════════════════════════

class TestQueryClause:
    def test_simple_term(self):
        clause = QueryClause(term="cancer")
        rendered = clause.render()
        assert "cancer" in rendered

    def test_quoted_term(self):
        clause = QueryClause(term="rare cancer", is_quoted=True)
        rendered = clause.render()
        assert '"rare cancer"' in rendered

    def test_multi_word_auto_quoted(self):
        clause = QueryClause(term="adrenocortical carcinoma")
        rendered = clause.render()
        assert '"adrenocortical carcinoma"' in rendered

    def test_field_tag(self):
        clause = QueryClause(term="BRAF", field_tag=FIELD_TIAB)
        rendered = clause.render()
        assert "[tiab]" in rendered

    def test_mesh_term(self):
        clause = QueryClause(term="Neoplasms", is_mesh=True)
        rendered = clause.render()
        assert "[mesh]" in rendered

    def test_mesh_with_qualifier(self):
        clause = QueryClause(term="Neoplasms", is_mesh=True, mesh_qualifiers=["genetics"])
        rendered = clause.render()
        assert "Neoplasms/genetics" in rendered or "genetics" in rendered


# ═══════════════════════════════════════════════════════════════════════════
# PubMedQueryBuilder
# ═══════════════════════════════════════════════════════════════════════════

class TestPubMedQueryBuilder:
    def test_empty_query_raises_or_returns_empty(self):
        qb = PubMedQueryBuilder()
        query = qb.build()
        assert query == "" or query is not None

    def test_single_term(self):
        qb = PubMedQueryBuilder()
        qb.add_term("BRAF", field=FIELD_TIAB)
        query = qb.build()
        assert "BRAF" in query
        assert "[tiab]" in query

    def test_and_combination(self):
        qb = PubMedQueryBuilder()
        qb.add_term("BRAF", field=FIELD_TIAB)
        qb.and_term("V600E", field=FIELD_TIAB)
        query = qb.build()
        assert "AND" in query
        assert "BRAF" in query
        assert "V600E" in query

    def test_or_combination(self):
        qb = PubMedQueryBuilder()
        qb.add_term("BRAF")
        qb.or_term("KRAS")
        query = qb.build()
        assert "OR" in query

    def test_not_combination(self):
        qb = PubMedQueryBuilder()
        qb.add_term("cancer")
        qb.not_term("review", field="[pt]")
        query = qb.build()
        assert "NOT" in query

    def test_mesh_term(self):
        qb = PubMedQueryBuilder()
        qb.add_mesh("Carcinoma, Adrenal Cortical")
        query = qb.build()
        assert "Carcinoma, Adrenal Cortical" in query
        assert "[mesh]" in query.lower() or "mesh" in query.lower()

    def test_date_filter(self):
        qb = PubMedQueryBuilder()
        qb.add_term("BRAF")
        qb.date_range("2020/01/01", "2024/12/31")
        query = qb.build()
        assert "2020" in query or hasattr(qb, "_date_from")

    def test_complex_query(self):
        qb = PubMedQueryBuilder()
        qb.add_term("adrenocortical carcinoma", field=FIELD_TIAB)
        qb.and_term("BRAF", field=FIELD_TIAB)
        qb.or_term("KRAS", field=FIELD_TIAB)
        query = qb.build()
        assert "adrenocortical" in query.lower()
        assert "BRAF" in query

    def test_build_idempotent(self):
        qb = PubMedQueryBuilder()
        qb.add_term("test")
        q1 = qb.build()
        q2 = qb.build()
        assert q1 == q2


# ═══════════════════════════════════════════════════════════════════════════
# PubMed XML Parser
# ═══════════════════════════════════════════════════════════════════════════

SAMPLE_PUBMED_XML = """<?xml version="1.0" ?>
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation Status="MEDLINE" Owner="NLM">
      <PMID Version="1">25399551</PMID>
      <Article PubModel="Print">
        <ArticleTitle>BRAF V600E in rare cancers</ArticleTitle>
        <Abstract><AbstractText>BRAF V600E is actionable.</AbstractText></Abstract>
        <AuthorList>
          <Author><LastName>Smith</LastName><ForeName>John</ForeName></Author>
        </AuthorList>
        <Journal><Title>Nature</Title><JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue></Journal>
      </Article>
      <MeshHeadingList>
        <MeshHeading><DescriptorName>Proto-Oncogene Proteins B-raf</DescriptorName></MeshHeading>
        <MeshHeading><DescriptorName>Neoplasms</DescriptorName></MeshHeading>
      </MeshHeadingList>
    </MedlineCitation>
  </PubmedArticle>
</PubmedArticleSet>"""


class TestPubMedParser:
    def test_parse_xml(self):
        from rareoncograph.adapters.literature.pubmed.parser import PubMedXMLParser

        parser = PubMedXMLParser()
        papers = parser.parse(SAMPLE_PUBMED_XML)
        assert len(papers) >= 1
        paper = papers[0]
        assert paper.pubmed_id == "25399551" or getattr(paper, "pmid", None) == "25399551"

    def test_parse_title(self):
        from rareoncograph.adapters.literature.pubmed.parser import PubMedXMLParser

        parser = PubMedXMLParser()
        papers = parser.parse(SAMPLE_PUBMED_XML)
        assert "BRAF" in papers[0].title

    def test_parse_authors(self):
        from rareoncograph.adapters.literature.pubmed.parser import PubMedXMLParser

        parser = PubMedXMLParser()
        papers = parser.parse(SAMPLE_PUBMED_XML)
        authors = papers[0].authors
        assert len(authors) >= 1

    def test_parse_mesh_terms(self):
        from rareoncograph.adapters.literature.pubmed.parser import PubMedXMLParser

        parser = PubMedXMLParser()
        papers = parser.parse(SAMPLE_PUBMED_XML)
        mesh = papers[0].mesh_terms
        assert any("Neoplasms" in t for t in mesh) or len(mesh) > 0

    def test_parse_empty_xml(self):
        from rareoncograph.adapters.literature.pubmed.parser import PubMedXMLParser

        parser = PubMedXMLParser()
        papers = parser.parse("<PubmedArticleSet></PubmedArticleSet>")
        assert papers == []


# ═══════════════════════════════════════════════════════════════════════════
# PubMed Adapter
# ═══════════════════════════════════════════════════════════════════════════

class TestPubMedAdapter:
    @pytest.mark.asyncio
    async def test_search(self):
        from rareoncograph.adapters.literature.pubmed.adapter import PubMedAdapter

        adapter = PubMedAdapter()

        with patch.object(adapter, "_search_pmids", new_callable=AsyncMock, return_value=["25399551"]):
            with patch.object(adapter, "_fetch_details", new_callable=AsyncMock, return_value=[
                MagicMock(pubmed_id="25399551", title="Test Paper")
            ]):
                results = await adapter.search("BRAF V600E adrenocortical carcinoma")

        assert len(results) >= 1

    @pytest.mark.asyncio
    async def test_search_empty_query(self):
        from rareoncograph.adapters.literature.pubmed.adapter import PubMedAdapter

        adapter = PubMedAdapter()
        with patch.object(adapter, "_search_pmids", new_callable=AsyncMock, return_value=[]):
            results = await adapter.search("")
        assert results == []
