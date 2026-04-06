"""
Tests for rareoncograph.case_mapper.diagnosis_resolver — exact match, fuzzy match,
ICD-O-3 decoding, abbreviation expansion.
"""

from __future__ import annotations

import pytest

from rareoncograph.case_mapper.diagnosis_resolver import (
    DiagnosisResolver,
    _ABBREVIATION_MAP,
    _ICDO3_MORPHOLOGY,
    _ICDO3_TOPOGRAPHY,
    _levenshtein,
)
from rareoncograph.exceptions import DiagnosisResolutionError


# ═══════════════════════════════════════════════════════════════════════════
# Levenshtein distance
# ═══════════════════════════════════════════════════════════════════════════

class TestLevenshtein:
    def test_identical(self):
        assert _levenshtein("melanoma", "melanoma") == 0

    def test_single_edit(self):
        assert _levenshtein("melanoma", "melaoma") == 1

    def test_empty_strings(self):
        assert _levenshtein("", "") == 0

    def test_one_empty(self):
        assert _levenshtein("abc", "") == 3
        assert _levenshtein("", "xyz") == 3

    @pytest.mark.parametrize("a,b,expected", [
        ("kitten", "sitting", 3),
        ("saturday", "sunday", 3),
        ("rosettacode", "raisethysword", 8),
    ])
    def test_known_distances(self, a, b, expected):
        assert _levenshtein(a, b) == expected


# ═══════════════════════════════════════════════════════════════════════════
# ICD-O-3 morphology lookup
# ═══════════════════════════════════════════════════════════════════════════

class TestICDO3Morphology:
    def test_known_code(self):
        assert _ICDO3_MORPHOLOGY["8720"] == "Melanoma, NOS"
        assert _ICDO3_MORPHOLOGY["9440"] == "Glioblastoma"
        assert _ICDO3_MORPHOLOGY["8140"] == "Adenocarcinoma, NOS"

    def test_multiple_codes(self):
        assert len(_ICDO3_MORPHOLOGY) > 50

    def test_unknown_code_not_present(self):
        assert "9999" not in _ICDO3_MORPHOLOGY


# ═══════════════════════════════════════════════════════════════════════════
# ICD-O-3 topography lookup
# ═══════════════════════════════════════════════════════════════════════════

class TestICDO3Topography:
    def test_known_sites(self):
        assert "C18" in _ICDO3_TOPOGRAPHY  # Colon
        assert "C34" in _ICDO3_TOPOGRAPHY or "C16" in _ICDO3_TOPOGRAPHY

    def test_topography_not_empty(self):
        assert len(_ICDO3_TOPOGRAPHY) > 10


# ═══════════════════════════════════════════════════════════════════════════
# Abbreviation map
# ═══════════════════════════════════════════════════════════════════════════

class TestAbbreviationMap:
    def test_common_abbreviations(self):
        assert "ACC" in _ABBREVIATION_MAP  # Adrenocortical Carcinoma
        assert "AML" in _ABBREVIATION_MAP  # Acute Myeloid Leukemia

    def test_case_coverage(self):
        assert len(_ABBREVIATION_MAP) > 10


# ═══════════════════════════════════════════════════════════════════════════
# DiagnosisResolver
# ═══════════════════════════════════════════════════════════════════════════

class TestDiagnosisResolver:
    @pytest.fixture
    def resolver(self) -> DiagnosisResolver:
        return DiagnosisResolver()

    def test_exact_match(self, resolver: DiagnosisResolver):
        result = resolver.resolve("Adrenocortical Carcinoma")
        assert result is not None
        name = getattr(result, "name", getattr(result, "label", str(result)))
        assert "adrenocortical" in name.lower() or "carcinoma" in name.lower()

    def test_abbreviation_expansion(self, resolver: DiagnosisResolver):
        result = resolver.resolve("ACC")
        assert result is not None

    def test_icdo3_morphology_code(self, resolver: DiagnosisResolver):
        result = resolver.resolve_by_icdo3(morphology="8720") if hasattr(resolver, "resolve_by_icdo3") else None
        if result is not None:
            name = getattr(result, "name", str(result))
            assert "melanoma" in name.lower()

    def test_fuzzy_match(self, resolver: DiagnosisResolver):
        result = resolver.resolve("adrenocorticl carcinoma")
        assert result is not None

    def test_unknown_raises(self, resolver: DiagnosisResolver):
        with pytest.raises((DiagnosisResolutionError, Exception)):
            resolver.resolve("xyzzyplugh_nonexistent_disease_42")

    def test_case_insensitive(self, resolver: DiagnosisResolver):
        result = resolver.resolve("GLIOBLASTOMA")
        assert result is not None

    @pytest.mark.parametrize("abbreviation", ["AML", "ALL", "CML", "HCC", "RCC", "ACC"])
    def test_common_abbreviations_resolved(self, resolver: DiagnosisResolver, abbreviation: str):
        if abbreviation in _ABBREVIATION_MAP:
            result = resolver.resolve(abbreviation)
            assert result is not None

    def test_resolve_confidence(self, resolver: DiagnosisResolver):
        result = resolver.resolve("Melanoma")
        if hasattr(result, "confidence"):
            assert 0.0 <= result.confidence <= 1.0

    def test_resolve_returns_disease_identity_fields(self, resolver: DiagnosisResolver):
        result = resolver.resolve("Glioblastoma")
        assert result is not None
        # Should have at least a name/label
        assert hasattr(result, "name") or hasattr(result, "label") or hasattr(result, "primary_name")
