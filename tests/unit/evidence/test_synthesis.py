"""
Tests for rareoncograph.evidence.synthesis — conflict detection, narrative templates,
synthesis pipeline.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from rareoncograph.constants import AMPTier, DataSource, EvidenceDirection, EvidenceTier
from rareoncograph.evidence.synthesis.conflict_resolver import (
    ConflictResolution,
    ConflictType,
    EvidenceConflict,
    _OPPOSING_DIRECTIONS,
    _SOURCE_AUTHORITY,
    _TIER_AUTHORITY,
)
from rareoncograph.types import EvidenceStatement


# ═══════════════════════════════════════════════════════════════════════════
# Reference data
# ═══════════════════════════════════════════════════════════════════════════

class TestReferenceData:
    def test_source_authority(self):
        assert _SOURCE_AUTHORITY[DataSource.CIVIC] == 1.0
        assert _SOURCE_AUTHORITY[DataSource.PUBMED] < _SOURCE_AUTHORITY[DataSource.CIVIC]

    def test_tier_authority(self):
        assert _TIER_AUTHORITY[EvidenceTier.CURATED_DIRECT] == 1.0
        assert _TIER_AUTHORITY[EvidenceTier.INSUFFICIENT] < 0.1

    def test_opposing_directions(self):
        assert _OPPOSING_DIRECTIONS[EvidenceDirection.SUPPORTS_SENSITIVITY] == EvidenceDirection.SUPPORTS_RESISTANCE
        assert _OPPOSING_DIRECTIONS[EvidenceDirection.PROGNOSTIC_GOOD] == EvidenceDirection.PROGNOSTIC_POOR


# ═══════════════════════════════════════════════════════════════════════════
# EvidenceConflict
# ═══════════════════════════════════════════════════════════════════════════

class TestEvidenceConflict:
    def test_construction(self):
        conflict = EvidenceConflict(
            statement_a_id="s1",
            statement_b_id="s2",
            conflict_type=ConflictType.DIRECTION,
            severity="high",
            statement_a_direction=EvidenceDirection.SUPPORTS_SENSITIVITY,
            statement_b_direction=EvidenceDirection.SUPPORTS_RESISTANCE,
        )
        assert conflict.conflict_type == "direction_conflict"
        assert conflict.severity == "high"

    def test_conflict_types(self):
        assert ConflictType.DIRECTION == "direction_conflict"
        assert ConflictType.SIGNIFICANCE == "significance_conflict"
        assert ConflictType.TIER == "tier_conflict"
        assert ConflictType.DOSAGE == "dosage_conflict"


# ═══════════════════════════════════════════════════════════════════════════
# ConflictResolution
# ═══════════════════════════════════════════════════════════════════════════

class TestConflictResolution:
    def test_resolved(self):
        conflict = EvidenceConflict("s1", "s2", ConflictType.DIRECTION)
        resolution = ConflictResolution(
            conflict=conflict,
            resolved=True,
            winning_direction=EvidenceDirection.SUPPORTS_SENSITIVITY,
            winning_source=DataSource.CIVIC,
            resolution_method="authority",
            confidence=0.85,
        )
        assert resolution.resolved is True
        assert resolution.confidence > 0.8

    def test_unresolved_needs_review(self):
        conflict = EvidenceConflict("s1", "s2", ConflictType.SIGNIFICANCE)
        resolution = ConflictResolution(
            conflict=conflict,
            resolved=False,
            requires_human_review=True,
        )
        assert resolution.requires_human_review is True


# ═══════════════════════════════════════════════════════════════════════════
# ConflictResolver
# ═══════════════════════════════════════════════════════════════════════════

class TestConflictResolver:
    def test_detect_direction_conflict(self):
        from rareoncograph.evidence.synthesis.conflict_resolver import ConflictResolver

        resolver = ConflictResolver()
        stmts = [
            EvidenceStatement(
                gene="BRAF", variant="V600E", source=DataSource.CIVIC,
                tier=EvidenceTier.CURATED_DIRECT,
                evidence_direction=EvidenceDirection.SUPPORTS_SENSITIVITY,
            ),
            EvidenceStatement(
                gene="BRAF", variant="V600E", source=DataSource.PUBMED,
                tier=EvidenceTier.LITERATURE_DIRECT,
                evidence_direction=EvidenceDirection.SUPPORTS_RESISTANCE,
            ),
        ]
        conflicts = resolver.detect_conflicts(stmts)
        assert len(conflicts) >= 1
        assert conflicts[0].conflict_type == ConflictType.DIRECTION

    def test_no_conflict_same_direction(self):
        from rareoncograph.evidence.synthesis.conflict_resolver import ConflictResolver

        resolver = ConflictResolver()
        stmts = [
            EvidenceStatement(
                gene="BRAF", variant="V600E", source=DataSource.CIVIC,
                tier=EvidenceTier.CURATED_DIRECT,
                evidence_direction=EvidenceDirection.SUPPORTS_SENSITIVITY,
            ),
            EvidenceStatement(
                gene="BRAF", variant="V600E", source=DataSource.CLINGEN,
                tier=EvidenceTier.CURATED_DIRECT,
                evidence_direction=EvidenceDirection.SUPPORTS_SENSITIVITY,
            ),
        ]
        conflicts = resolver.detect_conflicts(stmts)
        assert len(conflicts) == 0

    def test_resolve_by_authority(self):
        from rareoncograph.evidence.synthesis.conflict_resolver import ConflictResolver

        resolver = ConflictResolver()
        conflict = EvidenceConflict(
            statement_a_id="s1", statement_b_id="s2",
            conflict_type=ConflictType.DIRECTION,
            statement_a_source=DataSource.CIVIC,
            statement_b_source=DataSource.PUBMED,
            statement_a_direction=EvidenceDirection.SUPPORTS_SENSITIVITY,
            statement_b_direction=EvidenceDirection.SUPPORTS_RESISTANCE,
        )
        resolution = resolver.resolve(conflict)
        assert resolution.resolved is True
        assert resolution.winning_source == DataSource.CIVIC


# ═══════════════════════════════════════════════════════════════════════════
# Narrative generator
# ═══════════════════════════════════════════════════════════════════════════

class TestNarrativeGenerator:
    def test_generate_narrative(self):
        from rareoncograph.evidence.synthesis.narrative_generator import NarrativeGenerator

        gen = NarrativeGenerator()
        stmt = EvidenceStatement(
            gene="BRAF", variant="V600E",
            source=DataSource.CIVIC,
            tier=EvidenceTier.CURATED_DIRECT,
            description="FDA-approved vemurafenib.",
        )
        narrative = gen.generate([stmt])
        assert isinstance(narrative, str)
        assert len(narrative) > 0

    def test_generate_empty(self):
        from rareoncograph.evidence.synthesis.narrative_generator import NarrativeGenerator

        gen = NarrativeGenerator()
        narrative = gen.generate([])
        assert isinstance(narrative, str)


# ═══════════════════════════════════════════════════════════════════════════
# Evidence synthesizer
# ═══════════════════════════════════════════════════════════════════════════

class TestEvidenceSynthesizer:
    def test_synthesize(self):
        from rareoncograph.evidence.synthesis.evidence_synthesizer import EvidenceSynthesizer

        synth = EvidenceSynthesizer()
        stmts = [
            EvidenceStatement(
                gene="BRAF", variant="V600E", source=DataSource.CIVIC,
                tier=EvidenceTier.CURATED_DIRECT,
                evidence_direction=EvidenceDirection.SUPPORTS_SENSITIVITY,
            ),
        ]
        result = synth.synthesize(stmts)
        assert result is not None

    def test_synthesize_conflicting(self):
        from rareoncograph.evidence.synthesis.evidence_synthesizer import EvidenceSynthesizer

        synth = EvidenceSynthesizer()
        stmts = [
            EvidenceStatement(
                gene="BRAF", variant="V600E", source=DataSource.CIVIC,
                tier=EvidenceTier.CURATED_DIRECT,
                evidence_direction=EvidenceDirection.SUPPORTS_SENSITIVITY,
            ),
            EvidenceStatement(
                gene="BRAF", variant="V600E", source=DataSource.PUBMED,
                tier=EvidenceTier.LITERATURE_DIRECT,
                evidence_direction=EvidenceDirection.SUPPORTS_RESISTANCE,
            ),
        ]
        result = synth.synthesize(stmts)
        assert result is not None
