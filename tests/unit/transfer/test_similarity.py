"""
Tests for rareoncograph.transfer.similarity — molecular, clinical, pathway, composite.
"""

from __future__ import annotations

import numpy as np
import pytest

from rareoncograph.transfer.similarity.molecular import (
    MolecularSimilarity,
    MolecularSimilarityConfig,
    _ONCOGENIC_DRIVERS,
)
from rareoncograph.types import CaseInput, VariantInfo


# ═══════════════════════════════════════════════════════════════════════════
# Reference data
# ═══════════════════════════════════════════════════════════════════════════

class TestOncogenicDrivers:
    def test_known_drivers(self):
        assert "TP53" in _ONCOGENIC_DRIVERS
        assert "BRAF" in _ONCOGENIC_DRIVERS
        assert _ONCOGENIC_DRIVERS["TP53"] == 1.0

    def test_driver_weights_range(self):
        for gene, w in _ONCOGENIC_DRIVERS.items():
            assert 0.0 <= w <= 1.0, f"{gene} has invalid weight {w}"


# ═══════════════════════════════════════════════════════════════════════════
# MolecularSimilarityConfig
# ═══════════════════════════════════════════════════════════════════════════

class TestMolecularSimilarityConfig:
    def test_defaults(self):
        cfg = MolecularSimilarityConfig()
        assert cfg.mutation_weight == 0.35
        assert cfg.expression_weight == 0.35
        assert cfg.pathway_gene_overlap_weight == 0.30

    def test_weights_sum(self):
        cfg = MolecularSimilarityConfig()
        total = cfg.mutation_weight + cfg.expression_weight + cfg.pathway_gene_overlap_weight
        assert total == pytest.approx(1.0)


# ═══════════════════════════════════════════════════════════════════════════
# MolecularSimilarity — mutation similarity
# ═══════════════════════════════════════════════════════════════════════════

class TestMutationSimilarity:
    @pytest.fixture
    def sim(self):
        return MolecularSimilarity()

    def test_identical_mutations(self, sim):
        muts = [VariantInfo(gene="BRAF", variant="V600E")]
        case_a = CaseInput(diagnosis="A", variants=muts)
        case_b = CaseInput(diagnosis="B", variants=muts)
        score = sim.mutation_similarity(case_a.variants, case_b.variants)
        assert score == pytest.approx(1.0)

    def test_disjoint_mutations(self, sim):
        case_a = CaseInput(diagnosis="A", variants=[VariantInfo(gene="BRAF", variant="V600E")])
        case_b = CaseInput(diagnosis="B", variants=[VariantInfo(gene="IDH1", variant="R132H")])
        score = sim.mutation_similarity(case_a.variants, case_b.variants)
        assert score == pytest.approx(0.0)

    def test_partial_overlap(self, sim):
        v1 = VariantInfo(gene="BRAF", variant="V600E")
        v2 = VariantInfo(gene="TP53", variant="R175H")
        v3 = VariantInfo(gene="BRAF", variant="V600E")
        case_a = CaseInput(diagnosis="A", variants=[v1, v2])
        case_b = CaseInput(diagnosis="B", variants=[v3])
        score = sim.mutation_similarity(case_a.variants, case_b.variants)
        assert 0.0 < score < 1.0

    def test_empty_mutations(self, sim):
        case_a = CaseInput(diagnosis="A", variants=[])
        case_b = CaseInput(diagnosis="B", variants=[])
        score = sim.mutation_similarity(case_a.variants, case_b.variants)
        assert score == pytest.approx(0.0)


# ═══════════════════════════════════════════════════════════════════════════
# MolecularSimilarity — expression similarity
# ═══════════════════════════════════════════════════════════════════════════

class TestExpressionSimilarity:
    @pytest.fixture
    def sim(self):
        return MolecularSimilarity()

    def test_identical_expression(self, sim):
        expr = np.array([1.0, 2.0, 3.0])
        score = sim.expression_similarity(expr, expr)
        assert score == pytest.approx(1.0)

    def test_orthogonal_expression(self, sim):
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 1.0])
        score = sim.expression_similarity(a, b)
        assert score == pytest.approx(0.0)

    def test_none_expression(self, sim):
        score = sim.expression_similarity(None, None)
        assert score == pytest.approx(0.0)


# ═══════════════════════════════════════════════════════════════════════════
# MolecularSimilarity — pathway overlap
# ═══════════════════════════════════════════════════════════════════════════

class TestPathwaySimilarity:
    @pytest.fixture
    def sim(self):
        return MolecularSimilarity()

    def test_identical_pathways(self, sim):
        pw = {"MAPK": {"BRAF", "KRAS", "MEK1"}}
        score = sim.pathway_gene_overlap(pw, pw)
        assert score == pytest.approx(1.0)

    def test_disjoint_pathways(self, sim):
        pw_a = {"MAPK": {"BRAF"}}
        pw_b = {"PI3K": {"PIK3CA"}}
        score = sim.pathway_gene_overlap(pw_a, pw_b)
        assert score == pytest.approx(0.0)

    def test_none_pathways(self, sim):
        score = sim.pathway_gene_overlap(None, None)
        assert score == pytest.approx(0.0)


# ═══════════════════════════════════════════════════════════════════════════
# MolecularSimilarity — composite score
# ═══════════════════════════════════════════════════════════════════════════

class TestComposite:
    @pytest.fixture
    def sim(self):
        return MolecularSimilarity()

    def test_composite_range(self, sim):
        case_a = CaseInput(diagnosis="A", variants=[VariantInfo(gene="BRAF", variant="V600E")])
        case_b = CaseInput(diagnosis="B", variants=[VariantInfo(gene="BRAF", variant="V600E")])
        score = sim.compute(case_a, case_b)
        assert 0.0 <= score <= 1.0

    def test_composite_identical(self, sim):
        v = [VariantInfo(gene="BRAF", variant="V600E")]
        expr = np.array([1.0] * 20)
        pw = {"MAPK": {"BRAF", "KRAS"}}
        case = CaseInput(diagnosis="X", variants=v)
        score = sim.compute(case, case, expr, expr, pw, pw)
        assert score > 0.8


# ═══════════════════════════════════════════════════════════════════════════
# Clinical similarity
# ═══════════════════════════════════════════════════════════════════════════

class TestClinicalSimilarity:
    def test_compute(self):
        from rareoncograph.transfer.similarity.clinical import ClinicalSimilarity

        sim = ClinicalSimilarity()
        case_a = CaseInput(diagnosis="A", age=50, sex="male", stage="III")
        case_b = CaseInput(diagnosis="B", age=52, sex="male", stage="III")
        score = sim.compute(case_a, case_b)
        assert 0.0 <= score <= 1.0


# ═══════════════════════════════════════════════════════════════════════════
# Composite similarity
# ═══════════════════════════════════════════════════════════════════════════

class TestCompositeSimilarity:
    def test_compute(self):
        from rareoncograph.transfer.similarity.composite import CompositeSimilarity

        comp = CompositeSimilarity()
        case_a = CaseInput(
            diagnosis="Melanoma", variants=[VariantInfo(gene="BRAF", variant="V600E")],
            age=55, sex="male",
        )
        case_b = CaseInput(
            diagnosis="ACC", variants=[VariantInfo(gene="BRAF", variant="V600E")],
            age=40, sex="female",
        )
        score = comp.compute(case_a, case_b)
        assert 0.0 <= score <= 1.0
