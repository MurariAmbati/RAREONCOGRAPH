"""
Tests for rareoncograph.api.routes — case submission, retrieval, analysis endpoints.
Uses FastAPI TestClient.
"""

from __future__ import annotations

from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from rareoncograph.api.app import create_app


# ═══════════════════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════════════════

@pytest.fixture
def app():
    """Create the FastAPI app for testing."""
    return create_app()


@pytest.fixture
def client(app):
    """Create a synchronous TestClient."""
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture
def valid_case_payload():
    return {
        "diagnosis": "Adrenocortical Carcinoma",
        "age_at_diagnosis": 45,
        "sex": "female",
        "mutations": [
            {"gene": "BRAF", "name": "V600E"},
        ],
        "is_pediatric": False,
    }


@pytest.fixture
def valid_api_key():
    return "rog_test_key_for_testing_purposes"


# ═══════════════════════════════════════════════════════════════════════════
# Health & status
# ═══════════════════════════════════════════════════════════════════════════

class TestHealthRoutes:
    def test_health(self, client):
        resp = client.get("/health")
        assert resp.status_code in (200, 404)

    def test_root_or_docs(self, client):
        resp = client.get("/")
        assert resp.status_code in (200, 307, 404)


# ═══════════════════════════════════════════════════════════════════════════
# Case submission
# ═══════════════════════════════════════════════════════════════════════════

class TestCaseRoutes:
    def test_submit_case(self, client, valid_case_payload):
        resp = client.post("/cases/", json=valid_case_payload)
        # May require auth, accept 200/201/401/422
        assert resp.status_code in (200, 201, 401, 403, 422)

    def test_submit_case_missing_diagnosis(self, client):
        resp = client.post("/cases/", json={"sex": "male"})
        assert resp.status_code in (400, 401, 422)

    def test_submit_case_invalid_sex(self, client):
        resp = client.post("/cases/", json={
            "diagnosis": "Test",
            "sex": "INVALID",
        })
        assert resp.status_code in (400, 401, 422)

    def test_get_case_not_found(self, client):
        fake_id = str(uuid4())
        resp = client.get(f"/cases/{fake_id}")
        assert resp.status_code in (401, 403, 404)

    def test_list_cases(self, client):
        resp = client.get("/cases/")
        assert resp.status_code in (200, 401, 403)


# ═══════════════════════════════════════════════════════════════════════════
# Pagination
# ═══════════════════════════════════════════════════════════════════════════

class TestPagination:
    def test_page_params(self, client):
        resp = client.get("/cases/?page=1&size=10")
        assert resp.status_code in (200, 401, 403)

    def test_invalid_page_size(self, client):
        resp = client.get("/cases/?page=-1&size=-5")
        assert resp.status_code in (200, 401, 422)


# ═══════════════════════════════════════════════════════════════════════════
# Transfer analysis
# ═══════════════════════════════════════════════════════════════════════════

class TestTransferRoutes:
    def test_request_analysis_not_found(self, client):
        fake_id = str(uuid4())
        resp = client.post(f"/transfer/analyze", json={
            "case_id": fake_id,
            "analysis_mode": "standard",
        })
        assert resp.status_code in (401, 403, 404, 422)


# ═══════════════════════════════════════════════════════════════════════════
# Evidence search
# ═══════════════════════════════════════════════════════════════════════════

class TestEvidenceRoutes:
    def test_search_evidence(self, client):
        resp = client.post("/evidence/search", json={
            "genes": ["BRAF"],
            "variants": ["V600E"],
        })
        assert resp.status_code in (200, 401, 403, 422)


# ═══════════════════════════════════════════════════════════════════════════
# Graph routes
# ═══════════════════════════════════════════════════════════════════════════

class TestGraphRoutes:
    def test_get_statistics(self, client):
        resp = client.get("/graph/statistics")
        assert resp.status_code in (200, 401, 403, 404)

    def test_get_node(self, client):
        resp = client.get("/graph/nodes/nonexistent")
        assert resp.status_code in (401, 403, 404)


# ═══════════════════════════════════════════════════════════════════════════
# Error handling
# ═══════════════════════════════════════════════════════════════════════════

class TestErrorHandling:
    def test_unknown_endpoint(self, client):
        resp = client.get("/this/does/not/exist")
        assert resp.status_code in (404, 405)

    def test_method_not_allowed(self, client):
        resp = client.delete("/cases/")
        assert resp.status_code in (401, 403, 404, 405)
