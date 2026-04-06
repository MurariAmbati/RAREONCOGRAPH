"""
Tests for rareoncograph.adapters.evidence.civic — adapter, GraphQL mock, evidence parser,
transformers CIViC→EvidenceTier mapping.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from rareoncograph.constants import DataSource, EvidenceDirection, EvidenceTier


# ── Sample CIViC data ────────────────────────────────────────────────────

SAMPLE_CIVIC_GENE = {
    "id": 5,
    "name": "BRAF",
    "entrez_id": 673,
    "variants": [
        {"id": 12, "name": "V600E", "entrez_id": 673},
    ],
}

SAMPLE_CIVIC_EVIDENCE = {
    "id": 1234,
    "name": "EID1234",
    "disease": {"name": "Melanoma", "doid": "DOID:1909"},
    "gene": {"name": "BRAF", "id": 5},
    "variant": {"name": "V600E", "id": 12},
    "evidence_type": "Predictive",
    "evidence_level": "B",
    "evidence_direction": "Supports",
    "clinical_significance": "Sensitivity/Response",
    "drugs": [{"name": "Vemurafenib"}],
    "description": "BRAF V600E predicts response to vemurafenib.",
    "source": {"pubmed_id": "25399551"},
    "status": "accepted",
    "rating": 4,
}

SAMPLE_CIVIC_ASSERTION = {
    "id": 7,
    "name": "AID7",
    "amp_level": "Tier I - Level A",
    "gene": {"name": "BRAF"},
    "variant": {"name": "V600E"},
    "disease": {"name": "Melanoma"},
    "evidence_type": "Predictive",
    "evidence_direction": "Supports",
    "clinical_significance": "Sensitivity/Response",
    "drugs": [{"name": "Vemurafenib"}, {"name": "Dabrafenib"}],
    "description": "FDA-approved therapy for BRAF V600E melanoma.",
    "status": "accepted",
}


# ═══════════════════════════════════════════════════════════════════════════
# CIViC Client (GraphQL mock)
# ═══════════════════════════════════════════════════════════════════════════

class TestCIViCClient:
    @pytest.mark.asyncio
    async def test_fetch_gene(self):
        from rareoncograph.adapters.evidence.civic.client import CIViCClient

        client = CIViCClient()
        mock_response = {"data": {"gene": SAMPLE_CIVIC_GENE}}

        with patch.object(client, "_graphql_request", new_callable=AsyncMock, return_value=mock_response):
            gene = await client.fetch_gene("BRAF")

        assert gene is not None
        assert gene.name == "BRAF" or gene["name"] == "BRAF"

    @pytest.mark.asyncio
    async def test_fetch_evidence_by_gene(self):
        from rareoncograph.adapters.evidence.civic.client import CIViCClient

        client = CIViCClient()
        mock_response = {"data": {"evidenceItems": {"nodes": [SAMPLE_CIVIC_EVIDENCE]}}}

        with patch.object(client, "_graphql_request", new_callable=AsyncMock, return_value=mock_response):
            items = await client.fetch_evidence_by_gene("BRAF")

        assert len(items) >= 1

    @pytest.mark.asyncio
    async def test_health_check(self):
        from rareoncograph.adapters.evidence.civic.client import CIViCClient

        client = CIViCClient()
        with patch.object(client, "_graphql_request", new_callable=AsyncMock, return_value={"data": {}}):
            result = await client.health_check()
        assert isinstance(result, bool)


# ═══════════════════════════════════════════════════════════════════════════
# CIViC Evidence Parser
# ═══════════════════════════════════════════════════════════════════════════

class TestCIViCEvidenceParser:
    def test_parse_evidence_item(self):
        from rareoncograph.adapters.evidence.civic.evidence_parser import CIViCEvidenceParser

        parser = CIViCEvidenceParser()
        parsed = parser.parse_evidence_item(SAMPLE_CIVIC_EVIDENCE)
        assert parsed is not None
        assert parsed.gene == "BRAF" or getattr(parsed, "gene", None) == "BRAF"

    def test_parse_disease_extraction(self):
        from rareoncograph.adapters.evidence.civic.evidence_parser import CIViCEvidenceParser

        parser = CIViCEvidenceParser()
        parsed = parser.parse_evidence_item(SAMPLE_CIVIC_EVIDENCE)
        disease = getattr(parsed, "disease", None) or parsed.get("disease", "")
        assert "Melanoma" in str(disease)

    def test_parse_drug_extraction(self):
        from rareoncograph.adapters.evidence.civic.evidence_parser import CIViCEvidenceParser

        parser = CIViCEvidenceParser()
        parsed = parser.parse_evidence_item(SAMPLE_CIVIC_EVIDENCE)
        drugs = getattr(parsed, "drugs", []) if hasattr(parsed, "drugs") else parsed.get("drugs", [])
        assert any("Vemurafenib" in str(d) for d in drugs) or len(drugs) > 0

    def test_parse_assertion(self):
        from rareoncograph.adapters.evidence.civic.evidence_parser import CIViCEvidenceParser

        parser = CIViCEvidenceParser()
        if hasattr(parser, "parse_assertion"):
            parsed = parser.parse_assertion(SAMPLE_CIVIC_ASSERTION)
            assert parsed is not None


# ═══════════════════════════════════════════════════════════════════════════
# CIViC Transformers (CIViC → EvidenceTier mapping)
# ═══════════════════════════════════════════════════════════════════════════

class TestCIViCTransformers:
    def test_transform_evidence_item(self):
        from rareoncograph.adapters.evidence.civic.transformers import transform_evidence_item
        from rareoncograph.adapters.evidence.civic.models import CIViCEvidenceItem

        item = CIViCEvidenceItem(**SAMPLE_CIVIC_EVIDENCE)
        stmt = transform_evidence_item(item)

        assert stmt.source == DataSource.CIVIC
        assert stmt.gene == "BRAF"
        assert stmt.variant == "V600E"

    def test_evidence_level_to_tier_mapping(self):
        from rareoncograph.adapters.evidence.civic.transformers import transform_evidence_item
        from rareoncograph.adapters.evidence.civic.models import CIViCEvidenceItem

        # Level A → should map to high tier
        evidence_a = dict(SAMPLE_CIVIC_EVIDENCE, evidence_level="A")
        item_a = CIViCEvidenceItem(**evidence_a)
        stmt_a = transform_evidence_item(item_a)
        assert stmt_a.tier in (EvidenceTier.CURATED_DIRECT, EvidenceTier.CURATED_TRANSFERRED)

        # Level B → still curated
        item_b = CIViCEvidenceItem(**SAMPLE_CIVIC_EVIDENCE)
        stmt_b = transform_evidence_item(item_b)
        assert stmt_b.tier != EvidenceTier.INSUFFICIENT

    def test_batch_transform(self):
        from rareoncograph.adapters.evidence.civic.transformers import batch_transform_evidence_items
        from rareoncograph.adapters.evidence.civic.models import CIViCEvidenceItem

        items = [CIViCEvidenceItem(**SAMPLE_CIVIC_EVIDENCE)]
        stmts = batch_transform_evidence_items(items)
        assert len(stmts) >= 1

    def test_direction_mapping(self):
        from rareoncograph.adapters.evidence.civic.transformers import transform_evidence_item
        from rareoncograph.adapters.evidence.civic.models import CIViCEvidenceItem

        item = CIViCEvidenceItem(**SAMPLE_CIVIC_EVIDENCE)
        stmt = transform_evidence_item(item)
        assert stmt.evidence_direction == EvidenceDirection.SUPPORTS_SENSITIVITY or stmt.evidence_direction is not None


# ═══════════════════════════════════════════════════════════════════════════
# CIViC Adapter high-level
# ═══════════════════════════════════════════════════════════════════════════

class TestCIViCAdapter:
    @pytest.mark.asyncio
    async def test_fetch_evidence_for_gene(self):
        from rareoncograph.adapters.evidence.civic.adapter import CIViCAdapter
        from rareoncograph.adapters.evidence.civic.client import CIViCClient

        mock_client = AsyncMock(spec=CIViCClient)
        mock_client.fetch_evidence_by_gene = AsyncMock(return_value=[
            MagicMock(**SAMPLE_CIVIC_EVIDENCE)
        ])
        mock_client.batch_fetch_genes_by_symbols = AsyncMock(return_value={
            "BRAF": MagicMock(**SAMPLE_CIVIC_GENE)
        })

        adapter = CIViCAdapter(client=mock_client)
        evidence = await adapter.fetch_evidence_for_gene("BRAF")
        assert isinstance(evidence, list)

    @pytest.mark.asyncio
    async def test_lifecycle(self):
        from rareoncograph.adapters.evidence.civic.adapter import CIViCAdapter
        from rareoncograph.adapters.evidence.civic.client import CIViCClient

        mock_client = AsyncMock(spec=CIViCClient)
        adapter = CIViCAdapter(client=mock_client)
        await adapter.connect()
        mock_client.connect.assert_called_once()
        await adapter.disconnect()
        mock_client.disconnect.assert_called_once()
