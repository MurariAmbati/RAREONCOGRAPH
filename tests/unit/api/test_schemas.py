"""
Tests for rareoncograph.api.schemas — request/response validation, serialization.
"""

from __future__ import annotations

from datetime import datetime
from uuid import uuid4

import pytest
from pydantic import ValidationError

from rareoncograph.api.schemas.requests import (
    AnalysisMode,
    BatchCaseSubmission,
    CaseSubmission,
    CopyNumberInput,
    EvidenceSearchRequest,
    FusionInput,
    TransferAnalysisRequest,
    VariantInput,
)
from rareoncograph.api.schemas.responses import (
    CaseResponse,
    ErrorResponse,
    ResolvedDiseaseResponse,
    StatusResponse,
    TaskStatus,
    VariantResponse,
)
from rareoncograph.constants import AnalogType, DataSource, EvidenceDirection


# ═══════════════════════════════════════════════════════════════════════════
# VariantInput
# ═══════════════════════════════════════════════════════════════════════════

class TestVariantInput:
    def test_valid(self):
        v = VariantInput(gene="BRAF", name="V600E")
        assert v.gene == "BRAF"

    def test_gene_auto_upper(self):
        v = VariantInput(gene="braf", name="V600E")
        assert v.gene == "BRAF"

    def test_invalid_gene(self):
        with pytest.raises(ValidationError):
            VariantInput(gene="123", name="V600E")

    def test_allele_frequency_range(self):
        v = VariantInput(gene="BRAF", name="V600E", allele_frequency=0.45)
        assert v.allele_frequency == 0.45

    def test_allele_frequency_out_of_range(self):
        with pytest.raises(ValidationError):
            VariantInput(gene="BRAF", name="V600E", allele_frequency=1.5)


# ═══════════════════════════════════════════════════════════════════════════
# FusionInput
# ═══════════════════════════════════════════════════════════════════════════

class TestFusionInput:
    def test_valid(self):
        f = FusionInput(gene_5prime="EML4", gene_3prime="ALK")
        assert f.gene_5prime == "EML4"

    def test_optional_fields(self):
        f = FusionInput(gene_5prime="EML4", gene_3prime="ALK",
                        breakpoint_5prime="chr2:42522656")
        assert f.breakpoint_5prime == "chr2:42522656"


# ═══════════════════════════════════════════════════════════════════════════
# CopyNumberInput
# ═══════════════════════════════════════════════════════════════════════════

class TestCopyNumberInput:
    def test_valid(self):
        cn = CopyNumberInput(gene="ERBB2", event_type="amplification")
        assert cn.event_type == "amplification"

    def test_invalid_event_type(self):
        with pytest.raises(ValidationError):
            CopyNumberInput(gene="ERBB2", event_type="INVALID")

    def test_event_type_normalized(self):
        cn = CopyNumberInput(gene="CDKN2A", event_type="Deletion")
        assert cn.event_type == "deletion"

    def test_copy_number_non_negative(self):
        with pytest.raises(ValidationError):
            CopyNumberInput(gene="X", event_type="amplification", copy_number=-1)


# ═══════════════════════════════════════════════════════════════════════════
# CaseSubmission
# ═══════════════════════════════════════════════════════════════════════════

class TestCaseSubmission:
    def test_valid_minimal(self):
        cs = CaseSubmission(diagnosis="Melanoma")
        assert cs.diagnosis == "Melanoma"

    def test_diagnosis_too_short(self):
        with pytest.raises(ValidationError):
            CaseSubmission(diagnosis="X")

    def test_valid_full(self):
        cs = CaseSubmission(
            diagnosis="Adrenocortical Carcinoma",
            age_at_diagnosis=45,
            sex="female",
            mutations=[VariantInput(gene="BRAF", name="V600E")],
            fusions=[FusionInput(gene_5prime="EML4", gene_3prime="ALK")],
            copy_number_events=[CopyNumberInput(gene="ERBB2", event_type="amplification")],
            tmb=12.0,
        )
        assert len(cs.mutations) == 1

    def test_invalid_sex(self):
        with pytest.raises(ValidationError):
            CaseSubmission(diagnosis="Test", sex="INVALID")

    def test_age_out_of_range(self):
        with pytest.raises(ValidationError):
            CaseSubmission(diagnosis="Test", age_at_diagnosis=200)

    def test_pediatric_flag(self):
        cs = CaseSubmission(diagnosis="Neuroblastoma", is_pediatric=True)
        assert cs.is_pediatric is True


# ═══════════════════════════════════════════════════════════════════════════
# BatchCaseSubmission
# ═══════════════════════════════════════════════════════════════════════════

class TestBatchCaseSubmission:
    def test_valid(self):
        batch = BatchCaseSubmission(
            cases=[CaseSubmission(diagnosis="Melanoma")],
            analysis_mode=AnalysisMode.QUICK,
        )
        assert len(batch.cases) == 1

    def test_empty_batch(self):
        with pytest.raises(ValidationError):
            BatchCaseSubmission(cases=[])


# ═══════════════════════════════════════════════════════════════════════════
# TransferAnalysisRequest
# ═══════════════════════════════════════════════════════════════════════════

class TestTransferAnalysisRequest:
    def test_valid(self):
        req = TransferAnalysisRequest(case_id=uuid4())
        assert req.max_donors == 10

    def test_custom_params(self):
        req = TransferAnalysisRequest(
            case_id=uuid4(),
            max_donors=5,
            min_confidence=0.5,
            analysis_mode=AnalysisMode.COMPREHENSIVE,
        )
        assert req.max_donors == 5
        assert req.min_confidence == 0.5

    def test_donors_out_of_range(self):
        with pytest.raises(ValidationError):
            TransferAnalysisRequest(case_id=uuid4(), max_donors=100)


# ═══════════════════════════════════════════════════════════════════════════
# EvidenceSearchRequest
# ═══════════════════════════════════════════════════════════════════════════

class TestEvidenceSearchRequest:
    def test_valid(self):
        req = EvidenceSearchRequest(genes=["BRAF"], variants=["V600E"])
        assert "BRAF" in req.genes

    def test_with_data_sources(self):
        req = EvidenceSearchRequest(
            genes=["BRAF"],
            data_sources=[DataSource.CIVIC, DataSource.CLINVAR],
        )
        assert DataSource.CIVIC in req.data_sources


# ═══════════════════════════════════════════════════════════════════════════
# Response models
# ═══════════════════════════════════════════════════════════════════════════

class TestResponseModels:
    def test_error_response(self):
        err = ErrorResponse(error="not_found", detail="Case not found")
        assert err.error == "not_found"

    def test_status_response(self):
        sr = StatusResponse(status="ok", message="healthy")
        assert sr.status == "ok"

    def test_task_status_enum(self):
        assert TaskStatus.PENDING == "pending"
        assert TaskStatus.COMPLETED == "completed"

    def test_variant_response(self):
        vr = VariantResponse(gene="BRAF", name="V600E")
        assert vr.gene == "BRAF"

    def test_resolved_disease_response(self):
        rdr = ResolvedDiseaseResponse(
            primary_name="Melanoma",
            oncotree_code="MEL",
            is_rare=False,
        )
        assert rdr.primary_name == "Melanoma"

    def test_case_response(self):
        cr = CaseResponse(
            id=uuid4(),
            diagnosis="Test",
            created_at=datetime.utcnow(),
        )
        assert cr.status == TaskStatus.PENDING

    def test_analysis_mode_enum(self):
        assert AnalysisMode.QUICK == "quick"
        assert AnalysisMode.COMPREHENSIVE == "comprehensive"
