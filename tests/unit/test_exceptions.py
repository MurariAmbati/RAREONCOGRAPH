"""
Tests for rareoncograph.exceptions — hierarchy, message formatting, error codes.
"""

from __future__ import annotations

import pytest

from rareoncograph.exceptions import (
    AdapterError,
    AliasResolutionError,
    APIConnectionError,
    APIRateLimitError,
    APIResponseError,
    BiomarkerExtractionError,
    BulkLoadError,
    CaseMapperError,
    CaseValidationError,
    DataTransformError,
    DataValidationError,
    DiagnosisResolutionError,
    DiseaseIdentityError,
    EdgeCreationError,
    FewShotAdaptationError,
    GraphConnectionError,
    GraphError,
    GraphIntegrityError,
    GraphSchemaError,
    InsufficientGraphSupportError,
    MissingRequiredFieldError,
    NoDonorsFoundError,
    NodeNotFoundError,
    OntologyConflictError,
    OntologyError,
    OntologyLoadError,
    OntologyMappingError,
    RareOncoGraphError,
    SourceUnavailableError,
    TransferCalibrationError,
    TransferError,
)


# ═══════════════════════════════════════════════════════════════════════════
# Root exception
# ═══════════════════════════════════════════════════════════════════════════

class TestRareOncoGraphError:
    def test_basic_message(self):
        err = RareOncoGraphError("test error")
        assert str(err) == "test error"
        assert err.message == "test error"
        assert err.details == {}

    def test_with_details(self):
        err = RareOncoGraphError("failure", details={"code": 42, "source": "gdc"})
        assert err.details["code"] == 42
        assert err.details["source"] == "gdc"

    def test_is_exception(self):
        assert issubclass(RareOncoGraphError, Exception)

    def test_catch_as_exception(self):
        with pytest.raises(Exception):
            raise RareOncoGraphError("boom")


# ═══════════════════════════════════════════════════════════════════════════
# Ontology exceptions
# ═══════════════════════════════════════════════════════════════════════════

class TestOntologyExceptions:
    def test_hierarchy(self):
        assert issubclass(OntologyError, RareOncoGraphError)
        assert issubclass(OntologyLoadError, OntologyError)
        assert issubclass(OntologyMappingError, OntologyError)
        assert issubclass(DiseaseIdentityError, OntologyError)
        assert issubclass(AliasResolutionError, OntologyError)
        assert issubclass(OntologyConflictError, OntologyError)

    def test_catch_by_base(self):
        with pytest.raises(OntologyError):
            raise OntologyLoadError("failed to load oncotree")

    def test_catch_by_root(self):
        with pytest.raises(RareOncoGraphError):
            raise DiseaseIdentityError("cannot resolve")

    def test_load_error_message(self):
        err = OntologyLoadError("NCIt OWL fetch failed")
        assert "NCIt" in str(err)

    def test_mapping_error_message(self):
        err = OntologyMappingError("no mapping from ACC to ORPHANET")
        assert "ACC" in str(err)


# ═══════════════════════════════════════════════════════════════════════════
# Adapter exceptions
# ═══════════════════════════════════════════════════════════════════════════

class TestAdapterExceptions:
    def test_hierarchy(self):
        assert issubclass(AdapterError, RareOncoGraphError)
        assert issubclass(APIConnectionError, AdapterError)
        assert issubclass(APIRateLimitError, AdapterError)
        assert issubclass(APIResponseError, AdapterError)
        assert issubclass(DataTransformError, AdapterError)
        assert issubclass(DataValidationError, AdapterError)
        assert issubclass(SourceUnavailableError, AdapterError)

    def test_rate_limit_error_message(self):
        err = APIRateLimitError("gdc", retry_after=30.0)
        assert "gdc" in str(err)
        assert "30" in str(err)
        assert err.source == "gdc"
        assert err.retry_after == 30.0

    def test_rate_limit_no_retry_after(self):
        err = APIRateLimitError("civic")
        assert "civic" in str(err)
        assert err.retry_after is None

    def test_response_error(self):
        err = APIResponseError("pubmed", status_code=500, body="Internal Server Error")
        assert err.source == "pubmed"
        assert err.status_code == 500
        assert "500" in str(err)
        assert "Internal Server Error" in str(err)

    def test_response_error_truncation(self):
        long_body = "x" * 1000
        err = APIResponseError("gdc", status_code=502, body=long_body)
        assert len(str(err)) < 1000  # body truncated to 500

    def test_catch_adapter_by_root(self):
        with pytest.raises(RareOncoGraphError):
            raise APIConnectionError("connection refused")


# ═══════════════════════════════════════════════════════════════════════════
# Graph exceptions
# ═══════════════════════════════════════════════════════════════════════════

class TestGraphExceptions:
    def test_hierarchy(self):
        assert issubclass(GraphError, RareOncoGraphError)
        assert issubclass(GraphConnectionError, GraphError)
        assert issubclass(GraphSchemaError, GraphError)
        assert issubclass(NodeNotFoundError, GraphError)
        assert issubclass(EdgeCreationError, GraphError)
        assert issubclass(GraphIntegrityError, GraphError)
        assert issubclass(BulkLoadError, GraphError)

    def test_node_not_found(self):
        err = NodeNotFoundError("disease", "ACC_001")
        assert err.node_type == "disease"
        assert err.node_id == "ACC_001"
        assert "disease" in str(err)
        assert "ACC_001" in str(err)

    def test_schema_error(self):
        err = GraphSchemaError("invalid property type for 'weight'")
        assert "weight" in str(err)

    def test_catch_graph_by_root(self):
        with pytest.raises(RareOncoGraphError):
            raise GraphConnectionError("bolt://localhost:7687 unreachable")


# ═══════════════════════════════════════════════════════════════════════════
# Case mapper exceptions
# ═══════════════════════════════════════════════════════════════════════════

class TestCaseMapperExceptions:
    def test_hierarchy(self):
        assert issubclass(CaseMapperError, RareOncoGraphError)
        assert issubclass(DiagnosisResolutionError, CaseMapperError)
        assert issubclass(BiomarkerExtractionError, CaseMapperError)
        assert issubclass(CaseValidationError, CaseMapperError)
        assert issubclass(MissingRequiredFieldError, CaseMapperError)

    def test_missing_field_error(self):
        err = MissingRequiredFieldError("diagnosis")
        assert err.field_name == "diagnosis"
        assert "diagnosis" in str(err)

    def test_diagnosis_resolution_error(self):
        err = DiagnosisResolutionError("cannot resolve 'XYZ'")
        assert "XYZ" in str(err)


# ═══════════════════════════════════════════════════════════════════════════
# Transfer exceptions
# ═══════════════════════════════════════════════════════════════════════════

class TestTransferExceptions:
    def test_hierarchy(self):
        assert issubclass(TransferError, RareOncoGraphError)
        assert issubclass(NoDonorsFoundError, TransferError)
        assert issubclass(InsufficientGraphSupportError, TransferError)
        assert issubclass(TransferCalibrationError, TransferError)
        assert issubclass(FewShotAdaptationError, TransferError)

    def test_no_donors_found(self):
        err = NoDonorsFoundError("Adrenocortical Carcinoma")
        assert err.disease == "Adrenocortical Carcinoma"
        assert "Adrenocortical" in str(err)

    def test_insufficient_graph_support(self):
        err = InsufficientGraphSupportError("Mesothelioma", confidence=0.12)
        assert err.disease == "Mesothelioma"
        assert err.confidence == 0.12
        assert "0.120" in str(err)

    def test_catch_transfer_by_root(self):
        with pytest.raises(RareOncoGraphError):
            raise FewShotAdaptationError("adaptation failed")


# ═══════════════════════════════════════════════════════════════════════════
# Details propagation
# ═══════════════════════════════════════════════════════════════════════════

class TestDetailsPropagation:
    @pytest.mark.parametrize("exc_cls", [
        OntologyError, AdapterError, GraphError, CaseMapperError, TransferError
    ])
    def test_details_inherited(self, exc_cls):
        err = exc_cls("msg", details={"key": "value"})
        assert err.details["key"] == "value"

    @pytest.mark.parametrize("exc_cls", [
        OntologyLoadError, APIConnectionError, GraphSchemaError,
        DiagnosisResolutionError, TransferCalibrationError
    ])
    def test_all_inherit_from_root(self, exc_cls):
        assert issubclass(exc_cls, RareOncoGraphError)
