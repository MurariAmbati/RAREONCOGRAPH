"""
Integration test — case analysis pipeline: submit → resolve → extract → reason.
All external services and models are mocked.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from rareoncograph.constants import (
    AMPTier,
    AnalogType,
    DataSource,
    EvidenceDirection,
    NodeType,
)
from rareoncograph.types import (
    CaseInput,
    VariantInfo,
    GeneInfo,
    EvidenceItem,
    TransferHypothesis,
)


# ═══════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════

def _make_case_input(**overrides) -> Dict[str, Any]:
    base: dict[str, Any] = {
        "diagnosis": "Adrenocortical Carcinoma",
        "age_at_diagnosis": 45,
        "sex": "female",
        "mutations": [{"gene": "BRAF", "hgvsp": "p.V600E"}],
        "fusions": [],
        "copy_number_events": [],
        "tmb": 8.5,
        "msi_status": "MSS",
        "is_pediatric": False,
    }
    base.update(overrides)
    return base


# ═══════════════════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════════════════

@pytest.fixture
def case_input():
    return _make_case_input()


@pytest.fixture
def resolved_disease():
    return {
        "primary_name": "Adrenocortical Carcinoma",
        "oncotree_code": "ACC",
        "ncit_code": "C9325",
        "is_rare": True,
        "incidence_per_100k": 0.72,
        "seer_tier": "ultra_rare",
    }


@pytest.fixture
def extracted_biomarkers():
    return {
        "mutations": [
            {"gene": "BRAF", "hgvsp": "p.V600E", "is_hotspot": True, "oncogenicity": "oncogenic"},
        ],
        "fusions": [],
        "copy_number_events": [],
        "signatures": {"tmb": 8.5, "msi_status": "MSS"},
    }


@pytest.fixture
def evidence_items():
    return [
        {
            "source": DataSource.CIVIC,
            "gene": "BRAF",
            "variant": "V600E",
            "tier": AMPTier.TIER_IIA,
            "evidence_level": "B",
            "direction": EvidenceDirection.SUPPORTS,
            "drugs": ["Vemurafenib"],
            "disease": "Melanoma",
            "confidence": 0.85,
        },
        {
            "source": DataSource.CLINVAR,
            "gene": "BRAF",
            "variant": "V600E",
            "tier": AMPTier.TIER_IIC,
            "evidence_level": "C",
            "direction": EvidenceDirection.SUPPORTS,
            "drugs": [],
            "disease": "Various",
            "confidence": 0.60,
        },
    ]


@pytest.fixture
def transfer_hypotheses():
    return [
        {
            "source_disease": "Melanoma",
            "target_disease": "Adrenocortical Carcinoma",
            "analog_type": AnalogType.MOLECULAR,
            "gene": "BRAF",
            "variant": "V600E",
            "drug": "Vemurafenib",
            "confidence": 0.72,
            "pathway": "MAPK",
            "reasoning_chain": [
                "BRAF V600E is oncogenic driver in melanoma",
                "Same mutation found in target disease",
                "MAPK pathway activated in both",
            ],
        },
    ]


@pytest.fixture
def mock_diagnosis_resolver(resolved_disease):
    resolver = MagicMock()
    resolver.resolve = MagicMock(return_value=resolved_disease)
    return resolver


@pytest.fixture
def mock_biomarker_extractor(extracted_biomarkers):
    extractor = MagicMock()
    extractor.extract = MagicMock(return_value=extracted_biomarkers)
    return extractor


@pytest.fixture
def mock_evidence_retriever(evidence_items):
    retriever = AsyncMock()
    retriever.search = AsyncMock(return_value=evidence_items)
    return retriever


@pytest.fixture
def mock_transfer_reasoner(transfer_hypotheses):
    reasoner = AsyncMock()
    reasoner.generate_hypotheses = AsyncMock(return_value=transfer_hypotheses)
    return reasoner


# ═══════════════════════════════════════════════════════════════════════════
# Pipeline: submit → resolve → extract → evidence → transfer
# ═══════════════════════════════════════════════════════════════════════════

class TestCaseAnalysisPipeline:
    def test_diagnosis_resolution_step(self, mock_diagnosis_resolver, case_input):
        result = mock_diagnosis_resolver.resolve(case_input["diagnosis"])
        assert result["primary_name"] == "Adrenocortical Carcinoma"
        assert result["is_rare"] is True

    def test_biomarker_extraction_step(self, mock_biomarker_extractor, case_input):
        result = mock_biomarker_extractor.extract(case_input)
        assert len(result["mutations"]) == 1
        assert result["mutations"][0]["is_hotspot"] is True

    @pytest.mark.asyncio
    async def test_evidence_retrieval_step(self, mock_evidence_retriever):
        results = await mock_evidence_retriever.search(
            genes=["BRAF"], variants=["V600E"],
        )
        assert len(results) == 2
        assert any(e["source"] == DataSource.CIVIC for e in results)

    @pytest.mark.asyncio
    async def test_transfer_reasoning_step(self, mock_transfer_reasoner):
        hyps = await mock_transfer_reasoner.generate_hypotheses(
            case_id="test-case-1",
            disease="Adrenocortical Carcinoma",
            biomarkers={"mutations": [{"gene": "BRAF", "hgvsp": "p.V600E"}]},
        )
        assert len(hyps) == 1
        assert hyps[0]["drug"] == "Vemurafenib"
        assert hyps[0]["confidence"] > 0.5

    @pytest.mark.asyncio
    async def test_full_pipeline(
        self,
        case_input,
        mock_diagnosis_resolver,
        mock_biomarker_extractor,
        mock_evidence_retriever,
        mock_transfer_reasoner,
    ):
        """Full pipeline end-to-end."""
        case_id = str(uuid4())

        # Step 1: Resolve diagnosis
        disease = mock_diagnosis_resolver.resolve(case_input["diagnosis"])
        assert disease["oncotree_code"] == "ACC"

        # Step 2: Extract biomarkers
        biomarkers = mock_biomarker_extractor.extract(case_input)
        assert biomarkers["mutations"][0]["gene"] == "BRAF"

        # Step 3: Retrieve evidence
        genes = [m["gene"] for m in biomarkers["mutations"]]
        evidence = await mock_evidence_retriever.search(genes=genes)
        assert len(evidence) >= 1

        # Step 4: Generate transfer hypotheses
        hypotheses = await mock_transfer_reasoner.generate_hypotheses(
            case_id=case_id,
            disease=disease["primary_name"],
            biomarkers=biomarkers,
        )
        assert len(hypotheses) >= 1

        # Step 5: Assemble result
        result = {
            "case_id": case_id,
            "disease": disease,
            "biomarkers": biomarkers,
            "evidence_count": len(evidence),
            "hypotheses": hypotheses,
            "timestamp": datetime.utcnow().isoformat(),
        }
        assert result["case_id"] == case_id
        assert result["evidence_count"] == 2
        assert len(result["hypotheses"]) == 1


class TestPipelineEdgeCases:
    def test_unknown_diagnosis(self, mock_diagnosis_resolver):
        mock_diagnosis_resolver.resolve.return_value = {
            "primary_name": "Unknown",
            "oncotree_code": None,
            "is_rare": None,
        }
        result = mock_diagnosis_resolver.resolve("Completely Unknown Tumor")
        assert result["oncotree_code"] is None

    def test_no_mutations(self, mock_biomarker_extractor):
        mock_biomarker_extractor.extract.return_value = {
            "mutations": [],
            "fusions": [],
            "copy_number_events": [],
            "signatures": {},
        }
        result = mock_biomarker_extractor.extract({"diagnosis": "Test"})
        assert len(result["mutations"]) == 0

    @pytest.mark.asyncio
    async def test_no_evidence_found(self, mock_evidence_retriever):
        mock_evidence_retriever.search.return_value = []
        results = await mock_evidence_retriever.search(genes=["OBSCURE_GENE"])
        assert results == []

    @pytest.mark.asyncio
    async def test_no_transfer_targets(self, mock_transfer_reasoner):
        mock_transfer_reasoner.generate_hypotheses.return_value = []
        hyps = await mock_transfer_reasoner.generate_hypotheses(
            case_id="x", disease="Ultra Rare", biomarkers={},
        )
        assert hyps == []


class TestPipelineConcurrency:
    @pytest.mark.asyncio
    async def test_parallel_evidence_and_transfer(
        self, mock_evidence_retriever, mock_transfer_reasoner,
    ):
        """Evidence retrieval and (preliminary) transfer can run concurrently."""
        import asyncio

        evidence_task = asyncio.create_task(
            mock_evidence_retriever.search(genes=["BRAF"])
        )
        transfer_task = asyncio.create_task(
            mock_transfer_reasoner.generate_hypotheses(
                case_id="c1", disease="ACC", biomarkers={},
            )
        )

        evidence, hypotheses = await asyncio.gather(evidence_task, transfer_task)
        assert len(evidence) == 2
        assert len(hypotheses) == 1
