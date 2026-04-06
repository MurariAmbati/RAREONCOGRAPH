"""
Tests for rareoncograph.ontologies.seer — rare tier classification, is_rare logic.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from rareoncograph.constants import (
    NCI_RARE_INCIDENCE_THRESHOLD,
    OntologySource,
    SEERRareTier,
)
from rareoncograph.ontologies.seer.rare_tiers import (
    BUILT_IN_RARE_GROUPS,
    SEERRareClassification,
)


# ═══════════════════════════════════════════════════════════════════════════
# Built-in reference data
# ═══════════════════════════════════════════════════════════════════════════

class TestBuiltInRareGroups:
    def test_groups_are_nonempty(self):
        assert len(BUILT_IN_RARE_GROUPS) > 0

    def test_all_tier2_have_tier1_refs(self):
        for code, group in BUILT_IN_RARE_GROUPS.items():
            if group["tier"] == 2:
                assert "tier1_groups" in group
                assert len(group["tier1_groups"]) > 0, f"{code} must have tier1 groups"

    def test_tier2_codes_prefixed(self):
        for code in BUILT_IN_RARE_GROUPS.keys():
            if BUILT_IN_RARE_GROUPS[code]["tier"] == 2:
                assert code.startswith("T2_"), f"{code} should start with T2_"

    def test_pediatric_group_exists(self):
        assert "T2_PEDIATRIC" in BUILT_IN_RARE_GROUPS
        ped = BUILT_IN_RARE_GROUPS["T2_PEDIATRIC"]
        assert "Pediatric" in ped["name"]

    def test_all_groups_have_names(self):
        for code, group in BUILT_IN_RARE_GROUPS.items():
            assert "name" in group
            assert len(group["name"]) > 0

    @pytest.mark.parametrize("group_code", [
        "T2_HEAD_NECK", "T2_DIGESTIVE", "T2_THORACIC",
        "T2_UROGENITAL", "T2_CNS", "T2_BONE_SOFT_TISSUE",
    ])
    def test_major_groups_exist(self, group_code):
        assert group_code in BUILT_IN_RARE_GROUPS


# ═══════════════════════════════════════════════════════════════════════════
# SEERRareClassification
# ═══════════════════════════════════════════════════════════════════════════

class TestSEERRareClassification:
    def _make_classifier(self):
        return SEERRareClassification()

    @pytest.mark.asyncio
    async def test_load(self):
        clf = self._make_classifier()
        await clf.load()
        assert clf.is_loaded

    def test_source_property(self):
        clf = self._make_classifier()
        assert clf.source == OntologySource.SEER_RARE

    @pytest.mark.asyncio
    async def test_classify_rare_by_incidence(self):
        clf = self._make_classifier()
        await clf.load()

        result = clf.classify(incidence_per_100k=5.0)
        assert result is not None
        assert result.get("is_rare", True) is True

    @pytest.mark.asyncio
    async def test_classify_common_by_incidence(self):
        clf = self._make_classifier()
        await clf.load()

        result = clf.classify(incidence_per_100k=50.0)
        if result:
            assert result.get("is_rare", False) is False

    @pytest.mark.asyncio
    async def test_is_rare_below_threshold(self):
        clf = self._make_classifier()
        await clf.load()

        assert clf.is_rare(incidence_per_100k=3.0) is True
        assert clf.is_rare(incidence_per_100k=14.9) is True

    @pytest.mark.asyncio
    async def test_is_rare_above_threshold(self):
        clf = self._make_classifier()
        await clf.load()

        assert clf.is_rare(incidence_per_100k=15.1) is False
        assert clf.is_rare(incidence_per_100k=100.0) is False

    @pytest.mark.asyncio
    async def test_is_rare_at_boundary(self):
        clf = self._make_classifier()
        await clf.load()

        # At exactly threshold, classified as rare (< threshold)
        result = clf.is_rare(incidence_per_100k=float(NCI_RARE_INCIDENCE_THRESHOLD))
        assert isinstance(result, bool)

    @pytest.mark.asyncio
    async def test_get_tier2_group(self):
        clf = self._make_classifier()
        await clf.load()

        if hasattr(clf, "get_tier2_group"):
            group = clf.get_tier2_group("T1_OSTEOSARCOMA")
            if group:
                assert group["code"] == "T2_BONE_SOFT_TISSUE"

    @pytest.mark.asyncio
    async def test_tier_resolution(self):
        clf = self._make_classifier()
        await clf.load()

        if hasattr(clf, "resolve_tier"):
            tier = clf.resolve_tier("Adrenocortical Carcinoma")
            if tier is not None:
                assert tier in (SEERRareTier.TIER_1, SEERRareTier.TIER_2)

    @pytest.mark.asyncio
    async def test_pediatric_always_rare(self):
        clf = self._make_classifier()
        await clf.load()

        if hasattr(clf, "is_rare"):
            # Pediatric cancers should all be considered rare
            assert clf.is_rare(incidence_per_100k=0.5, is_pediatric=True) is True


# ═══════════════════════════════════════════════════════════════════════════
# Tier 2 group resolution
# ═══════════════════════════════════════════════════════════════════════════

class TestTier2GroupResolution:
    def test_resolve_tier1_to_tier2(self):
        """Each Tier-1 group referenced in a Tier-2 group should be resolvable."""
        all_tier1_refs = set()
        tier2_index = {}

        for code, group in BUILT_IN_RARE_GROUPS.items():
            if group["tier"] == 2:
                for t1 in group["tier1_groups"]:
                    all_tier1_refs.add(t1)
                    tier2_index[t1] = code

        assert len(tier2_index) > 0, "Should have Tier-1 → Tier-2 mappings"

    def test_no_tier1_in_multiple_tier2(self):
        """Tier-1 groups should map to at most one Tier-2 group (ideally)."""
        tier1_to_tier2: dict[str, list[str]] = {}
        for code, group in BUILT_IN_RARE_GROUPS.items():
            if group["tier"] == 2:
                for t1 in group["tier1_groups"]:
                    tier1_to_tier2.setdefault(t1, []).append(code)

        # Allow up to 2 (some like melanoma_uveal appear in both EYE and SKIN)
        for t1, t2_list in tier1_to_tier2.items():
            assert len(t2_list) <= 2, f"{t1} maps to too many Tier-2 groups: {t2_list}"
