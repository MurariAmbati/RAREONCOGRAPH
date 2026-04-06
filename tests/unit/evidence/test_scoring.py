"""
Tests for rareoncograph.evidence.scoring — AMP tier calculator, Bayesian confidence,
relevance scorer, actionability scorer.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from rareoncograph.constants import AMPTier, DataSource, EvidenceDirection, EvidenceTier
from rareoncograph.evidence.scoring.tier_calculator import (
    _AMP_ORDER,
    _CIVIC_LEVEL_MAP,
    _CLINGEN_MAP,
    _SIGNIFICANCE_KEYWORDS,
    _TIER_MATRIX,
)
from rareoncograph.types import EvidenceStatement


# ═══════════════════════════════════════════════════════════════════════════
# Reference data integrity
# ═══════════════════════════════════════════════════════════════════════════

class TestTierReferenceData:
    def test_civic_level_map(self):
        assert _CIVIC_LEVEL_MAP["A"] == "A"
        assert _CIVIC_LEVEL_MAP["B"] == "B"
        assert _CIVIC_LEVEL_MAP["E"] == "D"

    def test_clingen_map(self):
        assert _CLINGEN_MAP["Definitive"] == "A"
        assert _CLINGEN_MAP["Strong"] == "A"
        assert _CLINGEN_MAP["Limited"] == "C"

    def test_tier_matrix_entries(self):
        assert _TIER_MATRIX[("A", "therapeutic_fda")] == AMPTier.TIER_IA
        assert _TIER_MATRIX[("B", "therapeutic_fda")] == AMPTier.TIER_IB
        assert _TIER_MATRIX[("D", "prognostic")] == AMPTier.TIER_III

    def test_amp_order(self):
        assert _AMP_ORDER[AMPTier.TIER_IA] < _AMP_ORDER[AMPTier.TIER_IB]
        assert _AMP_ORDER[AMPTier.TIER_IB] < _AMP_ORDER[AMPTier.TIER_III]
        assert _AMP_ORDER[AMPTier.TIER_III] < _AMP_ORDER[AMPTier.TIER_IV]

    def test_significance_keywords(self):
        assert "fda-approved" in _SIGNIFICANCE_KEYWORDS["therapeutic_fda"]
        assert "prognostic" in _SIGNIFICANCE_KEYWORDS["prognostic"]


# ═══════════════════════════════════════════════════════════════════════════
# TierCalculator
# ═══════════════════════════════════════════════════════════════════════════

class TestTierCalculator:
    def test_calculate_tier_ia(self):
        from rareoncograph.evidence.scoring.tier_calculator import TierCalculator

        calc = TierCalculator()
        stmt = EvidenceStatement(
            gene="BRAF", variant="V600E",
            source=DataSource.CIVIC, tier=EvidenceTier.CURATED_DIRECT,
            description="FDA-approved vemurafenib for BRAF V600E melanoma.",
            evidence_level="A",
        )
        tier = calc.calculate(stmt)
        assert tier in (AMPTier.TIER_IA, AMPTier.TIER_IB)

    def test_calculate_tier_low(self):
        from rareoncograph.evidence.scoring.tier_calculator import TierCalculator

        calc = TierCalculator()
        stmt = EvidenceStatement(
            gene="TP53", variant="R175H",
            source=DataSource.PUBMED, tier=EvidenceTier.LITERATURE_DIRECT,
            description="case report of prognostic significance",
            evidence_level="D",
        )
        tier = calc.calculate(stmt)
        assert _AMP_ORDER.get(tier, 99) >= _AMP_ORDER[AMPTier.TIER_IID]

    @pytest.mark.parametrize("level,significance,expected_tier", [
        ("A", "therapeutic_fda", AMPTier.TIER_IA),
        ("B", "therapeutic_guideline", AMPTier.TIER_IB),
        ("C", "therapeutic_offlabel", AMPTier.TIER_IID),
    ])
    def test_tier_matrix_lookup(self, level, significance, expected_tier):
        assert _TIER_MATRIX[(level, significance)] == expected_tier


# ═══════════════════════════════════════════════════════════════════════════
# Bayesian confidence scorer
# ═══════════════════════════════════════════════════════════════════════════

class TestBayesianConfidence:
    def test_updater_single_observation(self):
        from rareoncograph.evidence.scoring.confidence_scorer import BayesianUpdater

        updater = BayesianUpdater(prior=0.5)
        posterior = updater.update([(0.8, 0.2)])
        assert 0.5 < posterior < 1.0

    def test_updater_multiple_positive(self):
        from rareoncograph.evidence.scoring.confidence_scorer import BayesianUpdater

        updater = BayesianUpdater(prior=0.5)
        observations = [(0.9, 0.1)] * 3
        posterior = updater.update(observations)
        assert posterior > 0.9

    def test_updater_conflicting_evidence(self):
        from rareoncograph.evidence.scoring.confidence_scorer import BayesianUpdater

        updater = BayesianUpdater(prior=0.5)
        observations = [(0.9, 0.1), (0.1, 0.9)]
        posterior = updater.update(observations)
        assert 0.3 < posterior < 0.7  # roughly back to prior

    def test_updater_prior_bounds(self):
        from rareoncograph.evidence.scoring.confidence_scorer import BayesianUpdater

        u1 = BayesianUpdater(prior=0.0)
        assert u1._prior >= 0.01
        u2 = BayesianUpdater(prior=1.0)
        assert u2._prior <= 0.99

    def test_confidence_result_fields(self):
        from rareoncograph.evidence.scoring.confidence_scorer import ConfidenceResult

        cr = ConfidenceResult(
            prior=0.5, posterior=0.8,
            n_sources=3, n_agreeing=2, n_conflicting=1,
        )
        assert cr.n_sources == 3


# ═══════════════════════════════════════════════════════════════════════════
# Relevance scorer
# ═══════════════════════════════════════════════════════════════════════════

class TestRelevanceScorer:
    def test_score_direct_match(self):
        from rareoncograph.evidence.scoring.relevance_scorer import RelevanceScorer

        scorer = RelevanceScorer()
        score = scorer.score(
            query_gene="BRAF", query_variant="V600E", query_disease="Melanoma",
            evidence_gene="BRAF", evidence_variant="V600E", evidence_disease="Melanoma",
        )
        assert score > 0.8

    def test_score_disease_mismatch(self):
        from rareoncograph.evidence.scoring.relevance_scorer import RelevanceScorer

        scorer = RelevanceScorer()
        score = scorer.score(
            query_gene="BRAF", query_variant="V600E", query_disease="ACC",
            evidence_gene="BRAF", evidence_variant="V600E", evidence_disease="Melanoma",
        )
        assert score < 1.0

    def test_score_gene_mismatch(self):
        from rareoncograph.evidence.scoring.relevance_scorer import RelevanceScorer

        scorer = RelevanceScorer()
        score = scorer.score(
            query_gene="BRAF", query_variant="V600E", query_disease="Melanoma",
            evidence_gene="KRAS", evidence_variant="G12C", evidence_disease="NSCLC",
        )
        assert score < 0.3


# ═══════════════════════════════════════════════════════════════════════════
# Actionability scorer
# ═══════════════════════════════════════════════════════════════════════════

class TestActionabilityScorer:
    def test_score_high_actionability(self):
        from rareoncograph.evidence.scoring.actionability_scorer import ActionabilityScorer

        scorer = ActionabilityScorer()
        score = scorer.score(
            gene="BRAF", variant="V600E",
            amp_tier=AMPTier.TIER_IA,
            has_fda_approved_drug=True,
        )
        assert score > 0.7

    def test_score_low_actionability(self):
        from rareoncograph.evidence.scoring.actionability_scorer import ActionabilityScorer

        scorer = ActionabilityScorer()
        score = scorer.score(
            gene="TP53", variant="R175H",
            amp_tier=AMPTier.TIER_IV,
            has_fda_approved_drug=False,
        )
        assert score < 0.3
