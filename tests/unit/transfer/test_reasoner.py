"""
Tests for rareoncograph.transfer.reasoner — TransferReasoner, TransferConfig,
TransferResult, PipelineStage, donor selection, hypothesis generation.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from rareoncograph.constants import AnalogType, EvidenceTier
from rareoncograph.exceptions import NoDonorsFoundError, TransferError
from rareoncograph.transfer.reasoner import (
    PipelineStage,
    TransferConfig,
    TransferReasoner,
    TransferResult,
)
from rareoncograph.types import (
    CaseInput,
    DiseaseIdentity,
    DonorCandidate,
    TransferHypothesis,
    VariantInfo,
)


# ═══════════════════════════════════════════════════════════════════════════
# TransferConfig
# ═══════════════════════════════════════════════════════════════════════════

class TestTransferConfig:
    def test_defaults(self):
        cfg = TransferConfig()
        assert cfg.max_donors == 20
        assert cfg.min_composite_similarity == 0.15
        assert cfg.top_k_hypotheses == 15
        assert cfg.enable_uncertainty is True
        assert cfg.mc_dropout_samples == 30

    def test_custom(self):
        cfg = TransferConfig(max_donors=10, min_confidence_threshold=0.5)
        assert cfg.max_donors == 10
        assert cfg.min_confidence_threshold == 0.5

    def test_similarity_weights_sum(self):
        cfg = TransferConfig()
        total = sum(cfg.similarity_weights.values())
        assert total == pytest.approx(1.0)

    def test_device(self):
        cfg = TransferConfig(device="cuda")
        assert cfg.device == "cuda"


# ═══════════════════════════════════════════════════════════════════════════
# TransferResult
# ═══════════════════════════════════════════════════════════════════════════

class TestTransferResult:
    def test_construction(self):
        result = TransferResult(
            case_id="case-001",
            disease=None,
            donors=[],
            hypotheses=[],
            neighborhood=None,
            overall_confidence=0.5,
        )
        assert result.case_id == "case-001"
        assert result.abstained is False

    def test_abstention(self):
        result = TransferResult(
            case_id="case-002",
            disease=None,
            donors=[],
            hypotheses=[],
            neighborhood=None,
            overall_confidence=0.05,
            abstained=True,
            abstention_reason="Insufficient graph support",
        )
        assert result.abstained is True


# ═══════════════════════════════════════════════════════════════════════════
# PipelineStage
# ═══════════════════════════════════════════════════════════════════════════

class TestPipelineStage:
    def test_default(self):
        stage = PipelineStage(name="donor_selection")
        assert stage.status == "pending"
        assert stage.error is None

    def test_completed(self):
        stage = PipelineStage(name="hypothesis_gen", status="completed", duration_ms=125.0)
        assert stage.duration_ms == 125.0


# ═══════════════════════════════════════════════════════════════════════════
# TransferReasoner — mocked pipeline
# ═══════════════════════════════════════════════════════════════════════════

class TestTransferReasoner:
    @pytest.fixture
    def mock_dependencies(self):
        return {
            "graph_store": MagicMock(),
            "evidence_engine": MagicMock(),
            "donor_selector": MagicMock(),
            "hypothesis_generator": MagicMock(),
            "confidence_estimator": MagicMock(),
        }

    @pytest.fixture
    def reasoner(self, mock_dependencies):
        return TransferReasoner(**mock_dependencies)

    @pytest.mark.asyncio
    async def test_run_pipeline(self, reasoner, mock_dependencies):
        case = CaseInput(
            diagnosis="Adrenocortical Carcinoma",
            genes=["BRAF"],
            variants=[VariantInfo(gene="BRAF", variant="V600E")],
        )

        donor = DonorCandidate(
            disease=DiseaseIdentity(name="Melanoma"),
            analog_type=AnalogType.MOLECULAR,
            composite_similarity=0.7,
        )
        mock_dependencies["donor_selector"].select = AsyncMock(return_value=[donor])
        mock_dependencies["hypothesis_generator"].generate = AsyncMock(
            return_value=[
                TransferHypothesis(
                    donor_disease="Melanoma",
                    target_disease="Adrenocortical Carcinoma",
                    gene="BRAF",
                    variant="V600E",
                    evidence_tier=EvidenceTier.CURATED_TRANSFERRED,
                    confidence=0.75,
                ),
            ]
        )
        mock_dependencies["confidence_estimator"].estimate = MagicMock(return_value=0.75)

        result = await reasoner.run(case)
        assert isinstance(result, TransferResult)
        assert len(result.donors) > 0

    @pytest.mark.asyncio
    async def test_no_donors_abstains(self, reasoner, mock_dependencies):
        case = CaseInput(diagnosis="Unknown Rare Disease")
        mock_dependencies["donor_selector"].select = AsyncMock(return_value=[])

        result = await reasoner.run(case)
        assert result.abstained is True or len(result.donors) == 0

    def test_config_propagation(self, mock_dependencies):
        cfg = TransferConfig(max_donors=5, enable_abstention=False)
        reasoner = TransferReasoner(config=cfg, **mock_dependencies)
        assert reasoner._config.max_donors == 5
