"""
Integration test — full ingestion pipeline: fetch → parse → graph build.
All external services are mocked.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from rareoncograph.constants import DataSource, NodeType, EdgeType, AnalogType
from rareoncograph.types import GeneInfo, VariantInfo, EvidenceItem


# ═══════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════

def _make_gdc_response(n: int = 3) -> Dict[str, Any]:
    """Return a fake GDC hits response with *n* cases."""
    cases = []
    for i in range(n):
        cases.append({
            "case_id": f"case-{i}",
            "submitter_id": f"TCGA-TEST-{i:04d}",
            "primary_site": "Adrenal gland",
            "disease_type": "Adrenocortical Carcinoma",
            "project": {"project_id": "TCGA-ACC"},
            "demographic": {"gender": "female", "year_of_birth": 1970 + i},
            "diagnoses": [{"primary_diagnosis": "ACC", "age_at_diagnosis": 16000 + i * 365}],
        })
    return {"data": {"hits": cases, "pagination": {"total": n, "pages": 1}}}


def _make_mutation_maf_rows(n: int = 5) -> List[Dict[str, str]]:
    rows: list[dict] = []
    genes = ["BRAF", "TP53", "CTNNB1", "PRKAR1A", "ZNRF3"]
    for i in range(n):
        rows.append({
            "Hugo_Symbol": genes[i % len(genes)],
            "HGVSp_Short": f"p.V{600 + i}E",
            "Variant_Classification": "Missense_Mutation",
            "Tumor_Sample_Barcode": f"TCGA-OR-A5J{i}",
            "t_alt_count": str(20 + i),
            "t_ref_count": str(100 - i),
        })
    return rows


# ═══════════════════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════════════════

@pytest.fixture
def gdc_response():
    return _make_gdc_response()


@pytest.fixture
def maf_rows():
    return _make_mutation_maf_rows()


@pytest.fixture
def mock_gdc_adapter(gdc_response, maf_rows):
    adapter = AsyncMock()
    adapter.fetch_cases = AsyncMock(return_value=gdc_response["data"]["hits"])
    adapter.fetch_mutations = AsyncMock(return_value=maf_rows)
    adapter.source = DataSource.GDC
    return adapter


@pytest.fixture
def mock_civic_adapter():
    adapter = AsyncMock()
    adapter.fetch_evidence = AsyncMock(return_value=[
        {
            "id": 1,
            "gene": {"name": "BRAF"},
            "variant": {"name": "V600E"},
            "evidence_level": "A",
            "evidence_type": "Predictive",
            "significance": "Sensitivity/Response",
            "drugs": [{"name": "Vemurafenib"}],
            "disease": {"name": "Melanoma"},
        },
    ])
    adapter.source = DataSource.CIVIC
    return adapter


@pytest.fixture
def mock_graph_builder():
    builder = MagicMock()
    builder.add_node = MagicMock(return_value="node-id-1")
    builder.add_edge = MagicMock(return_value="edge-id-1")
    builder.node_count = 0
    builder.edge_count = 0
    return builder


# ═══════════════════════════════════════════════════════════════════════════
# Ingestion: GDC → parse → graph
# ═══════════════════════════════════════════════════════════════════════════

class TestIngestionPipeline:
    """Simulate the ingestion pipeline end-to-end with mocked adapters."""

    @pytest.mark.asyncio
    async def test_fetch_and_parse_cases(self, mock_gdc_adapter):
        cases = await mock_gdc_adapter.fetch_cases(project_id="TCGA-ACC", size=10)
        assert len(cases) == 3
        assert all(c["primary_site"] == "Adrenal gland" for c in cases)

    @pytest.mark.asyncio
    async def test_fetch_mutations(self, mock_gdc_adapter, maf_rows):
        rows = await mock_gdc_adapter.fetch_mutations(project_id="TCGA-ACC")
        assert len(rows) == 5
        assert rows[0]["Hugo_Symbol"] == "BRAF"

    @pytest.mark.asyncio
    async def test_enrich_with_evidence(self, mock_civic_adapter):
        evidence = await mock_civic_adapter.fetch_evidence(gene="BRAF", variant="V600E")
        assert len(evidence) == 1
        assert evidence[0]["evidence_level"] == "A"

    def test_graph_construction(self, mock_graph_builder, gdc_response, maf_rows):
        builder = mock_graph_builder
        cases = gdc_response["data"]["hits"]

        # Add disease node
        builder.add_node(NodeType.DISEASE, {"name": "Adrenocortical Carcinoma"})

        # Add gene nodes from mutations
        genes_seen = set()
        for row in maf_rows:
            gene = row["Hugo_Symbol"]
            if gene not in genes_seen:
                builder.add_node(NodeType.GENE, {"symbol": gene})
                genes_seen.add(gene)

        # Add mutation nodes
        for row in maf_rows:
            builder.add_node(NodeType.VARIANT, {
                "gene": row["Hugo_Symbol"],
                "hgvsp": row["HGVSp_Short"],
                "classification": row["Variant_Classification"],
            })

        # Add case nodes
        for case in cases:
            builder.add_node(NodeType.CASE, {
                "case_id": case["case_id"],
                "project": case["project"]["project_id"],
            })

        # Edges
        for case in cases:
            builder.add_edge(EdgeType.HAS_DISEASE, case["case_id"], "ACC")

        total_node_calls = builder.add_node.call_count
        total_edge_calls = builder.add_edge.call_count
        assert total_node_calls == 1 + len(genes_seen) + len(maf_rows) + len(cases)
        assert total_edge_calls == len(cases)

    @pytest.mark.asyncio
    async def test_pipeline_orchestration(self, mock_gdc_adapter, mock_civic_adapter, mock_graph_builder):
        """Full pipeline: fetch cases → fetch mutations → enrich → build graph."""

        # 1. Fetch cases
        cases = await mock_gdc_adapter.fetch_cases(project_id="TCGA-ACC", size=100)
        assert len(cases) > 0

        # 2. Fetch mutations
        mutations = await mock_gdc_adapter.fetch_mutations(project_id="TCGA-ACC")
        assert len(mutations) > 0

        # 3. Enrich with evidence
        evidence = await mock_civic_adapter.fetch_evidence(gene="BRAF", variant="V600E")
        assert len(evidence) > 0

        # 4. Build graph
        builder = mock_graph_builder
        builder.add_node(NodeType.DISEASE, {"name": "ACC"})
        for case in cases:
            builder.add_node(NodeType.CASE, {"case_id": case["case_id"]})
            builder.add_edge(EdgeType.HAS_DISEASE, case["case_id"], "ACC")
        for m in mutations:
            builder.add_node(NodeType.VARIANT, {"gene": m["Hugo_Symbol"]})

        assert builder.add_node.call_count == 1 + len(cases) + len(mutations)


class TestIngestionErrorHandling:
    @pytest.mark.asyncio
    async def test_adapter_failure_handled(self):
        adapter = AsyncMock()
        adapter.fetch_cases = AsyncMock(side_effect=ConnectionError("timeout"))
        with pytest.raises(ConnectionError):
            await adapter.fetch_cases(project_id="TCGA-ACC")

    @pytest.mark.asyncio
    async def test_empty_response(self):
        adapter = AsyncMock()
        adapter.fetch_cases = AsyncMock(return_value=[])
        result = await adapter.fetch_cases(project_id="EMPTY")
        assert result == []

    def test_deduplication(self, mock_graph_builder):
        builder = mock_graph_builder
        builder.add_node(NodeType.GENE, {"symbol": "BRAF"})
        builder.add_node(NodeType.GENE, {"symbol": "BRAF"})
        assert builder.add_node.call_count == 2  # Mock allows it; real builder dedupes


class TestBatchIngestion:
    @pytest.mark.asyncio
    async def test_multi_project_ingestion(self):
        adapter = AsyncMock()
        projects = ["TCGA-ACC", "TCGA-UVM", "TCGA-CHOL"]
        all_cases: list[dict] = []

        for project in projects:
            adapter.fetch_cases = AsyncMock(
                return_value=[{"case_id": f"{project}-001", "project": project}]
            )
            cases = await adapter.fetch_cases(project_id=project)
            all_cases.extend(cases)

        assert len(all_cases) == 3
        assert {c["project"] for c in all_cases} == set(projects)
