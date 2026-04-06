"""
Tests for rareoncograph.ontologies.oncotree — loader mock, parser hierarchy, mapper, cache.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio

from rareoncograph.constants import OntologySource
from rareoncograph.exceptions import OntologyLoadError


# ── Sample OncoTree API response data ─────────────────────────────────────

SAMPLE_ONCOTREE_RESPONSE = [
    {
        "code": "TISSUE",
        "name": "Tissue",
        "mainType": None,
        "color": "Black",
        "parent": None,
        "tissue": "Tissue",
        "children": ["BRAIN", "ADRENAL_GLAND"],
        "level": 0,
        "externalReferences": {},
    },
    {
        "code": "ADRENAL_GLAND",
        "name": "Adrenal Gland",
        "mainType": "Adrenal Gland Cancer",
        "color": "Purple",
        "parent": "TISSUE",
        "tissue": "Adrenal Gland",
        "children": ["ACC", "PCPG"],
        "level": 1,
        "externalReferences": {"UMLS": ["C0001625"], "NCI": ["C12400"]},
    },
    {
        "code": "ACC",
        "name": "Adrenocortical Carcinoma",
        "mainType": "Adrenocortical Carcinoma",
        "color": "Purple",
        "parent": "ADRENAL_GLAND",
        "tissue": "Adrenal Gland",
        "children": [],
        "level": 2,
        "externalReferences": {"UMLS": ["C0206686"], "NCI": ["C9325"]},
    },
    {
        "code": "PCPG",
        "name": "Pheochromocytoma",
        "mainType": "Pheochromocytoma",
        "color": "Purple",
        "parent": "ADRENAL_GLAND",
        "tissue": "Adrenal Gland",
        "children": [],
        "level": 2,
        "externalReferences": {"UMLS": ["C0031511"], "NCI": ["C3326"]},
    },
    {
        "code": "BRAIN",
        "name": "CNS/Brain",
        "mainType": None,
        "color": "Gray",
        "parent": "TISSUE",
        "tissue": "CNS/Brain",
        "children": ["GBM"],
        "level": 1,
        "externalReferences": {},
    },
    {
        "code": "GBM",
        "name": "Glioblastoma Multiforme",
        "mainType": "Glioblastoma",
        "color": "Gray",
        "parent": "BRAIN",
        "tissue": "CNS/Brain",
        "children": [],
        "level": 2,
        "externalReferences": {"NCI": ["C3058"]},
    },
]


# ═══════════════════════════════════════════════════════════════════════════
# OncoTreeParser tests
# ═══════════════════════════════════════════════════════════════════════════

class TestOncoTreeParser:
    def test_parse_builds_nodes(self):
        from rareoncograph.ontologies.oncotree.parser import OncoTreeParser
        parser = OncoTreeParser()
        nodes = parser.parse(SAMPLE_ONCOTREE_RESPONSE)
        assert "ACC" in nodes
        assert "PCPG" in nodes
        assert "ADRENAL_GLAND" in nodes

    def test_parent_child_relationships(self):
        from rareoncograph.ontologies.oncotree.parser import OncoTreeParser
        parser = OncoTreeParser()
        nodes = parser.parse(SAMPLE_ONCOTREE_RESPONSE)
        acc = nodes["ACC"]
        assert acc.parent == "ADRENAL_GLAND"

    def test_root_node_has_no_parent(self):
        from rareoncograph.ontologies.oncotree.parser import OncoTreeParser
        parser = OncoTreeParser()
        nodes = parser.parse(SAMPLE_ONCOTREE_RESPONSE)
        tissue = nodes["TISSUE"]
        assert tissue.parent is None

    def test_children_populated(self):
        from rareoncograph.ontologies.oncotree.parser import OncoTreeParser
        parser = OncoTreeParser()
        nodes = parser.parse(SAMPLE_ONCOTREE_RESPONSE)
        adrenal = nodes["ADRENAL_GLAND"]
        assert "ACC" in adrenal.children
        assert "PCPG" in adrenal.children

    def test_leaf_nodes(self):
        from rareoncograph.ontologies.oncotree.parser import OncoTreeParser
        parser = OncoTreeParser()
        nodes = parser.parse(SAMPLE_ONCOTREE_RESPONSE)
        acc = nodes["ACC"]
        assert acc.children == [] or len(acc.children) == 0

    def test_external_references(self):
        from rareoncograph.ontologies.oncotree.parser import OncoTreeParser
        parser = OncoTreeParser()
        nodes = parser.parse(SAMPLE_ONCOTREE_RESPONSE)
        acc = nodes["ACC"]
        assert hasattr(acc, "nci_code") or "NCI" in getattr(acc, "external_references", {})

    def test_level_mapping(self):
        from rareoncograph.ontologies.oncotree.parser import OncoTreeParser
        parser = OncoTreeParser()
        nodes = parser.parse(SAMPLE_ONCOTREE_RESPONSE)
        assert nodes["TISSUE"].level == 0
        assert nodes["ACC"].level == 2


# ═══════════════════════════════════════════════════════════════════════════
# OncoTreeLoader tests
# ═══════════════════════════════════════════════════════════════════════════

class TestOncoTreeLoader:
    @pytest.mark.asyncio
    async def test_load_from_api_mock(self, tmp_cache_dir):
        from rareoncograph.ontologies.oncotree.loader import OncoTreeLoader

        loader = OncoTreeLoader(cache_dir=tmp_cache_dir)

        with patch.object(loader, "_fetch_from_api", new_callable=AsyncMock) as mock_fetch:
            mock_fetch.return_value = SAMPLE_ONCOTREE_RESPONSE
            with patch.object(loader, "_load_from_cache", return_value=None):
                with patch.object(loader, "_save_to_cache"):
                    await loader.load()

        assert loader.is_loaded
        assert len(loader.nodes) >= 4

    @pytest.mark.asyncio
    async def test_load_from_cache(self, tmp_cache_dir):
        from rareoncograph.ontologies.oncotree.loader import OncoTreeLoader

        loader = OncoTreeLoader(cache_dir=tmp_cache_dir)

        with patch.object(loader, "_load_from_cache", return_value=SAMPLE_ONCOTREE_RESPONSE):
            await loader.load()

        assert loader.is_loaded

    def test_version_property(self):
        from rareoncograph.ontologies.oncotree.loader import OncoTreeLoader
        loader = OncoTreeLoader(version="oncotree_2023_06_01")
        assert loader.version == "oncotree_2023_06_01"


# ═══════════════════════════════════════════════════════════════════════════
# OncoTreeMapper tests
# ═══════════════════════════════════════════════════════════════════════════

class TestOncoTreeMapper:
    def _get_loaded_mapper(self):
        from rareoncograph.ontologies.oncotree.parser import OncoTreeParser
        from rareoncograph.ontologies.oncotree.mapper import OncoTreeMapper

        parser = OncoTreeParser()
        nodes = parser.parse(SAMPLE_ONCOTREE_RESPONSE)
        mapper = OncoTreeMapper(nodes)
        return mapper, nodes

    def test_code_to_name(self):
        mapper, _ = self._get_loaded_mapper()
        name = mapper.code_to_name("ACC")
        assert name == "Adrenocortical Carcinoma"

    def test_code_to_name_unknown(self):
        mapper, _ = self._get_loaded_mapper()
        result = mapper.code_to_name("NONEXISTENT")
        assert result is None or result == ""

    def test_get_parent(self):
        mapper, _ = self._get_loaded_mapper()
        parent = mapper.get_parent("ACC")
        assert parent == "ADRENAL_GLAND"

    def test_get_siblings(self):
        mapper, _ = self._get_loaded_mapper()
        siblings = mapper.get_siblings("ACC")
        assert "PCPG" in siblings

    def test_get_ancestors(self):
        mapper, _ = self._get_loaded_mapper()
        ancestors = mapper.get_ancestors("ACC")
        codes = [a if isinstance(a, str) else getattr(a, "code", a) for a in ancestors]
        assert "ADRENAL_GLAND" in codes

    def test_is_descendant(self):
        mapper, _ = self._get_loaded_mapper()
        assert mapper.is_descendant("ACC", "ADRENAL_GLAND") or \
               mapper.is_descendant("ACC", "TISSUE")


# ═══════════════════════════════════════════════════════════════════════════
# OncoTree cache
# ═══════════════════════════════════════════════════════════════════════════

class TestOncoTreeCache:
    def test_cache_creation(self, tmp_cache_dir):
        from rareoncograph.ontologies.oncotree.cache import OncoTreeCache
        cache = OncoTreeCache(cache_dir=tmp_cache_dir)
        assert cache is not None

    def test_cache_save_and_load(self, tmp_cache_dir):
        from rareoncograph.ontologies.oncotree.cache import OncoTreeCache
        cache = OncoTreeCache(cache_dir=tmp_cache_dir)
        cache.save(SAMPLE_ONCOTREE_RESPONSE, version="test_v1")
        loaded = cache.load(version="test_v1")
        assert loaded is not None
        assert len(loaded) == len(SAMPLE_ONCOTREE_RESPONSE)

    def test_cache_miss(self, tmp_cache_dir):
        from rareoncograph.ontologies.oncotree.cache import OncoTreeCache
        cache = OncoTreeCache(cache_dir=tmp_cache_dir)
        loaded = cache.load(version="nonexistent_version")
        assert loaded is None

    def test_cache_ttl_expiry(self, tmp_cache_dir):
        from rareoncograph.ontologies.oncotree.cache import OncoTreeCache
        cache = OncoTreeCache(cache_dir=tmp_cache_dir, ttl_seconds=0)
        cache.save(SAMPLE_ONCOTREE_RESPONSE, version="test_ttl")
        time.sleep(0.01)
        loaded = cache.load(version="test_ttl")
        # TTL=0 means already expired
        assert loaded is None
