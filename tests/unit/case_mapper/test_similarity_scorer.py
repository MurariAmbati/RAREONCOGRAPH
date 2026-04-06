"""
Tests for rareoncograph.case_mapper.similarity_scorer — jaccard, cosine, Gower,
composite scoring.
"""

from __future__ import annotations

import numpy as np
import pytest

from rareoncograph.case_mapper.similarity_scorer import (
    CaseSimilarityScorer,
    _CLINICAL_FEATURE_SPECS,
    cosine_similarity,
    gower_distance,
    gower_distance_element,
    jaccard_similarity,
)


# ═══════════════════════════════════════════════════════════════════════════
# jaccard_similarity
# ═══════════════════════════════════════════════════════════════════════════

class TestJaccard:
    def test_identical_sets(self):
        assert jaccard_similarity({"a", "b"}, {"a", "b"}) == pytest.approx(1.0)

    def test_disjoint_sets(self):
        assert jaccard_similarity({"a"}, {"b"}) == pytest.approx(0.0)

    def test_partial_overlap(self):
        assert jaccard_similarity({"a", "b"}, {"b", "c"}) == pytest.approx(1 / 3)

    def test_both_empty(self):
        assert jaccard_similarity(set(), set()) == pytest.approx(0.0)

    def test_one_empty(self):
        assert jaccard_similarity({"a"}, set()) == pytest.approx(0.0)

    @pytest.mark.parametrize("a,b,expected", [
        ({"BRAF", "TP53"}, {"BRAF", "TP53", "KRAS"}, 2 / 3),
        ({"X"}, {"X"}, 1.0),
    ])
    def test_parametrized(self, a, b, expected):
        assert jaccard_similarity(a, b) == pytest.approx(expected)


# ═══════════════════════════════════════════════════════════════════════════
# cosine_similarity
# ═══════════════════════════════════════════════════════════════════════════

class TestCosine:
    def test_identical_vectors(self):
        v = np.array([1.0, 2.0, 3.0])
        assert cosine_similarity(v, v) == pytest.approx(1.0)

    def test_orthogonal_vectors(self):
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 1.0])
        assert cosine_similarity(a, b) == pytest.approx(0.0)

    def test_opposite_vectors(self):
        a = np.array([1.0, 0.0])
        b = np.array([-1.0, 0.0])
        assert cosine_similarity(a, b) == pytest.approx(-1.0)

    def test_zero_vector(self):
        a = np.array([0.0, 0.0])
        b = np.array([1.0, 1.0])
        assert cosine_similarity(a, b) == pytest.approx(0.0)

    def test_high_dimensional(self):
        rng = np.random.default_rng(42)
        a = rng.standard_normal(128)
        b = a * 2.0 + 0.01  # nearly collinear
        assert cosine_similarity(a, b) > 0.99


# ═══════════════════════════════════════════════════════════════════════════
# gower_distance_element
# ═══════════════════════════════════════════════════════════════════════════

class TestGowerElement:
    def test_numeric_identical(self):
        d, w = gower_distance_element(5.0, 5.0, "numeric", range_val=10.0)
        assert d == pytest.approx(0.0)
        assert w == pytest.approx(1.0)

    def test_numeric_diff(self):
        d, w = gower_distance_element(3.0, 7.0, "numeric", range_val=10.0)
        assert d == pytest.approx(0.4)
        assert w == pytest.approx(1.0)

    def test_binary_same(self):
        d, w = gower_distance_element(True, True, "binary")
        assert d == pytest.approx(0.0)

    def test_binary_diff(self):
        d, w = gower_distance_element(True, False, "binary")
        assert d == pytest.approx(1.0)

    def test_categorical_same(self):
        d, w = gower_distance_element("male", "Male", "categorical")
        assert d == pytest.approx(0.0)  # case-insensitive

    def test_categorical_diff(self):
        d, w = gower_distance_element("male", "female", "categorical")
        assert d == pytest.approx(1.0)

    def test_none_returns_zero_weight(self):
        d, w = gower_distance_element(None, 5.0, "numeric")
        assert w == pytest.approx(0.0)


# ═══════════════════════════════════════════════════════════════════════════
# gower_distance
# ═══════════════════════════════════════════════════════════════════════════

class TestGowerDistance:
    def test_identical_features(self):
        specs = [{"name": "age", "kind": "numeric", "range": 100.0}]
        f = {"age": 50}
        assert gower_distance(f, f, specs) == pytest.approx(0.0)

    def test_max_distance(self):
        specs = [{"name": "age", "kind": "numeric", "range": 100.0}]
        a = {"age": 0}
        b = {"age": 100}
        assert gower_distance(a, b, specs) == pytest.approx(1.0)

    def test_mixed_features(self):
        specs = [
            {"name": "age", "kind": "numeric", "range": 100.0},
            {"name": "sex", "kind": "categorical"},
        ]
        a = {"age": 30, "sex": "male"}
        b = {"age": 30, "sex": "male"}
        assert gower_distance(a, b, specs) == pytest.approx(0.0)

    def test_all_missing(self):
        specs = [{"name": "age", "kind": "numeric", "range": 100.0}]
        a: dict = {}
        b: dict = {}
        assert gower_distance(a, b, specs) == pytest.approx(1.0)

    def test_partial_missing(self):
        specs = [
            {"name": "age", "kind": "numeric", "range": 100.0},
            {"name": "sex", "kind": "categorical"},
        ]
        a = {"age": 50}
        b = {"age": 50, "sex": "female"}
        # age match, sex missing → only age considered
        d = gower_distance(a, b, specs)
        assert 0.0 <= d <= 1.0

    def test_clinical_feature_specs_structure(self):
        assert len(_CLINICAL_FEATURE_SPECS) > 5
        for spec in _CLINICAL_FEATURE_SPECS:
            assert "name" in spec
            assert "kind" in spec


# ═══════════════════════════════════════════════════════════════════════════
# CaseSimilarityScorer
# ═══════════════════════════════════════════════════════════════════════════

class TestCaseSimilarityScorer:
    @pytest.fixture
    def scorer(self):
        return CaseSimilarityScorer()

    def test_default_weights(self, scorer):
        assert scorer._weights["genomic"] == pytest.approx(0.35)
        assert scorer._weights["clinical"] == pytest.approx(0.25)
        assert scorer._weights["pathway"] == pytest.approx(0.25)
        assert scorer._weights["evidence"] == pytest.approx(0.15)

    def test_weights_sum_to_one(self, scorer):
        total = sum(scorer._weights.values())
        assert total == pytest.approx(1.0)

    def test_identical_cases_high_similarity(self, scorer):
        from rareoncograph.case_mapper.case_model import CaseModel, MolecularProfile, ClinicalFeatures
        from rareoncograph.types import CaseInput, VariantInfo

        ci = CaseInput(
            diagnosis="Melanoma",
            genes=["BRAF"],
            variants=[VariantInfo(gene="BRAF", variant="V600E")],
            age=50, sex="male",
        )
        case = CaseModel.from_case_input(ci)
        score = scorer.score(case, case)
        assert score >= 0.9

    def test_very_different_cases_low_similarity(self, scorer):
        from rareoncograph.case_mapper.case_model import CaseModel, MolecularProfile, ClinicalFeatures
        from rareoncograph.types import CaseInput, VariantInfo

        ci1 = CaseInput(
            diagnosis="Melanoma",
            genes=["BRAF"], variants=[VariantInfo(gene="BRAF", variant="V600E")],
            age=60, sex="male",
        )
        ci2 = CaseInput(
            diagnosis="Glioblastoma",
            genes=["IDH1"], variants=[VariantInfo(gene="IDH1", variant="R132H")],
            age=10, sex="female",
        )
        case1 = CaseModel.from_case_input(ci1)
        case2 = CaseModel.from_case_input(ci2)
        score = scorer.score(case1, case2)
        assert score < 0.5

    def test_score_range(self, scorer):
        from rareoncograph.case_mapper.case_model import CaseModel
        from rareoncograph.types import CaseInput

        c1 = CaseModel.from_case_input(CaseInput(diagnosis="Disease A"))
        c2 = CaseModel.from_case_input(CaseInput(diagnosis="Disease B"))
        score = scorer.score(c1, c2)
        assert 0.0 <= score <= 1.0
