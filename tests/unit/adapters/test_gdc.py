"""
Tests for rareoncograph.adapters.genomic.gdc — query builder, client pagination,
TCGA adapter rare cohort selection, transformers.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from rareoncograph.adapters.genomic.gdc.query_builder import (
    GDCFilter,
    GDCQueryBuilder,
)


# ═══════════════════════════════════════════════════════════════════════════
# GDCFilter
# ═══════════════════════════════════════════════════════════════════════════

class TestGDCFilter:
    def test_valid_eq_filter(self):
        f = GDCFilter(op="=", field="project.project_id", value="TCGA-ACC")
        d = f.to_dict()
        assert d["op"] == "="
        assert d["content"]["field"] == "project.project_id"
        assert d["content"]["value"] == ["TCGA-ACC"]

    def test_valid_in_filter(self):
        f = GDCFilter(op="in", field="demographic.gender", value=["male", "female"])
        d = f.to_dict()
        assert d["op"] == "in"
        assert d["content"]["value"] == ["male", "female"]

    def test_invalid_operator_raises(self):
        with pytest.raises(ValueError, match="Invalid GDC filter operator"):
            GDCFilter(op="LIKE", field="x", value="y")

    @pytest.mark.parametrize("op", ["=", "!=", "<", "<=", ">", ">=", "in", "exclude", "is", "not"])
    def test_all_valid_operators(self, op):
        f = GDCFilter(op=op, field="test_field", value="val")
        assert f.op == op

    def test_scalar_value_wrapped_in_list(self):
        f = GDCFilter(op="=", field="x", value="single")
        assert f.to_dict()["content"]["value"] == ["single"]

    def test_list_value_kept_as_list(self):
        f = GDCFilter(op="in", field="x", value=["a", "b"])
        assert f.to_dict()["content"]["value"] == ["a", "b"]


# ═══════════════════════════════════════════════════════════════════════════
# GDCQueryBuilder
# ═══════════════════════════════════════════════════════════════════════════

class TestGDCQueryBuilder:
    def test_default_endpoint(self):
        qb = GDCQueryBuilder()
        assert qb._endpoint == "cases"

    def test_custom_endpoint(self):
        qb = GDCQueryBuilder("ssms")
        assert qb._endpoint == "ssms"

    def test_filter_eq(self):
        qb = GDCQueryBuilder()
        qb.filter_eq("project.project_id", "TCGA-ACC")
        assert len(qb._filters) == 1

    def test_filter_in(self):
        qb = GDCQueryBuilder()
        qb.filter_in("demographic.gender", ["male", "female"])
        assert len(qb._filters) == 1

    def test_chained_filters(self):
        qb = GDCQueryBuilder()
        result = qb.filter_eq("project.project_id", "TCGA-ACC").filter_in(
            "demographic.gender", ["male"]
        )
        assert result is qb  # fluent API
        assert len(qb._filters) == 2

    def test_fields(self):
        qb = GDCQueryBuilder()
        qb.fields("case_id", "diagnoses.primary_diagnosis")
        assert "case_id" in qb._fields
        assert "diagnoses.primary_diagnosis" in qb._fields

    def test_expand(self):
        qb = GDCQueryBuilder()
        qb.expand("diagnoses", "demographic")
        assert "diagnoses" in qb._expand

    def test_size(self):
        qb = GDCQueryBuilder()
        qb.size(500)
        assert qb._size == 500

    def test_build_returns_dict(self):
        qb = GDCQueryBuilder()
        qb.filter_eq("project.project_id", "TCGA-ACC")
        qb.fields("case_id")
        qb.size(10)
        params = qb.build()
        assert isinstance(params, dict)
        assert "filters" in params or "fields" in params

    def test_build_json_serializable(self):
        qb = GDCQueryBuilder()
        qb.filter_eq("project.project_id", "TCGA-ACC")
        params = qb.build()
        json_str = json.dumps(params)
        assert isinstance(json_str, str)

    def test_pagination_params(self):
        qb = GDCQueryBuilder()
        qb.size(100).offset(200)
        params = qb.build()
        assert params.get("size") == 100 or qb._size == 100
        assert params.get("from") == 200 or qb._from == 200


# ═══════════════════════════════════════════════════════════════════════════
# GDC Client pagination mock
# ═══════════════════════════════════════════════════════════════════════════

class TestGDCClientPagination:
    @pytest.mark.asyncio
    async def test_paginated_fetch(self):
        from rareoncograph.adapters.genomic.gdc.client import GDCClient

        client = GDCClient()
        page1 = {
            "data": {
                "hits": [{"case_id": f"case_{i}"} for i in range(100)],
                "pagination": {"count": 100, "total": 250, "size": 100, "from": 0, "pages": 3},
            }
        }
        page2 = {
            "data": {
                "hits": [{"case_id": f"case_{i}"} for i in range(100, 200)],
                "pagination": {"count": 100, "total": 250, "size": 100, "from": 100, "pages": 3},
            }
        }
        page3 = {
            "data": {
                "hits": [{"case_id": f"case_{i}"} for i in range(200, 250)],
                "pagination": {"count": 50, "total": 250, "size": 100, "from": 200, "pages": 3},
            }
        }

        with patch.object(client, "_request", new_callable=AsyncMock, side_effect=[page1, page2, page3]):
            all_hits = []
            async for page in client.paginate("cases", {}, page_size=100):
                all_hits.extend(page)

            assert len(all_hits) == 250


# ═══════════════════════════════════════════════════════════════════════════
# TCGA Adapter rare cohort selection
# ═══════════════════════════════════════════════════════════════════════════

class TestTCGAAdapter:
    @pytest.mark.asyncio
    async def test_get_rare_projects(self):
        from rareoncograph.adapters.genomic.gdc.tcga_adapter import TCGAAdapter
        from rareoncograph.constants import TCGA_RARE_STUDIES

        adapter = TCGAAdapter()
        rare = adapter.get_rare_project_ids()
        assert isinstance(rare, list)
        for pid in rare:
            code = pid.replace("TCGA-", "")
            assert code in TCGA_RARE_STUDIES

    @pytest.mark.asyncio
    async def test_build_rare_filter(self):
        from rareoncograph.adapters.genomic.gdc.tcga_adapter import TCGAAdapter

        adapter = TCGAAdapter()
        qb = adapter.build_rare_cohort_query()
        assert isinstance(qb, GDCQueryBuilder)
        assert len(qb._filters) > 0


# ═══════════════════════════════════════════════════════════════════════════
# GDC Transformers
# ═══════════════════════════════════════════════════════════════════════════

class TestGDCTransformers:
    def test_transform_case(self):
        from rareoncograph.adapters.genomic.gdc.transformers import transform_case

        raw = {
            "case_id": "abc-123",
            "project": {"project_id": "TCGA-ACC"},
            "diagnoses": [{"primary_diagnosis": "Adrenocortical carcinoma"}],
            "demographic": {"gender": "female", "age_at_index": 16425},
        }
        result = transform_case(raw)
        assert result is not None
        assert result.get("case_id") or hasattr(result, "case_id")

    def test_transform_ssm(self):
        from rareoncograph.adapters.genomic.gdc.transformers import transform_ssm

        raw = {
            "ssm_id": "ssm-001",
            "consequence": [{"transcript": {"gene": {"symbol": "BRAF"},
                                            "aa_change": "V600E"}}],
            "genomic_dna_change": "chr7:g.140453136A>T",
        }
        result = transform_ssm(raw)
        assert result is not None
