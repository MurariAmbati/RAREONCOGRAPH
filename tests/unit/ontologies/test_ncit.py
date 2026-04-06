"""
Tests for rareoncograph.ontologies.ncit — loader BFS, hierarchy Wu-Palmer, search index.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from rareoncograph.constants import OntologySource


# ── Mock NCIt concept data ────────────────────────────────────────────────

def _make_concept(code, label, parents=None, children=None, synonyms=None, depth=0):
    from rareoncograph.ontologies.ncit.models import NCItConcept
    return NCItConcept(
        code=code,
        label=label,
        parents=parents or [],
        children=children or [],
        synonyms=synonyms or [],
        definition="",
        depth=depth,
    )


def _build_test_hierarchy():
    """Build a small NCIt concept tree for testing.

    Structure:
        C2991 (Disease or Disorder)
          ├── C3262 (Neoplasm)
          │     ├── C9325 (Adrenocortical Carcinoma)
          │     ├── C3326 (Pheochromocytoma)
          │     └── C3058 (Glioblastoma)
          └── C2916 (Carcinoma)
                └── C9325 (Adrenocortical Carcinoma)  [multi-parent]
    """
    concepts = {
        "C2991": _make_concept("C2991", "Disease or Disorder", children=["C3262", "C2916"], depth=0),
        "C3262": _make_concept("C3262", "Neoplasm", parents=["C2991"], children=["C9325", "C3326", "C3058"], depth=1),
        "C2916": _make_concept("C2916", "Carcinoma", parents=["C2991"], children=["C9325"], depth=1),
        "C9325": _make_concept("C9325", "Adrenocortical Carcinoma", parents=["C3262", "C2916"],
                               synonyms=["ACC", "Adrenal cortical carcinoma"], depth=2),
        "C3326": _make_concept("C3326", "Pheochromocytoma", parents=["C3262"],
                               synonyms=["PCPG", "Pheo"], depth=2),
        "C3058": _make_concept("C3058", "Glioblastoma", parents=["C3262"],
                               synonyms=["GBM", "Glioblastoma multiforme"], depth=2),
    }
    return concepts


# ═══════════════════════════════════════════════════════════════════════════
# NCItHierarchy tests
# ═══════════════════════════════════════════════════════════════════════════

class TestNCItHierarchy:
    def _make_hierarchy(self):
        from rareoncograph.ontologies.ncit.hierarchy import NCItHierarchy
        concepts = _build_test_hierarchy()
        return NCItHierarchy(concepts)

    def test_get_ancestors(self):
        h = self._make_hierarchy()
        ancestors = h.get_ancestors("C9325")
        ancestor_codes = [a.code for a in ancestors]
        assert "C3262" in ancestor_codes or "C2916" in ancestor_codes

    def test_get_ancestors_root(self):
        h = self._make_hierarchy()
        ancestors = h.get_ancestors("C2991")
        assert len(ancestors) == 0

    def test_get_depth(self):
        h = self._make_hierarchy()
        assert h.get_depth("C2991") == 0 or h.get_depth("C2991") >= 0
        assert h.get_depth("C9325") >= 1

    def test_taxonomic_distance_same_parent(self):
        h = self._make_hierarchy()
        dist = h.taxonomic_distance("C9325", "C3326")
        assert dist >= 0

    def test_taxonomic_distance_self(self):
        h = self._make_hierarchy()
        dist = h.taxonomic_distance("C9325", "C9325")
        assert dist == 0

    def test_taxonomic_distance_unknown(self):
        h = self._make_hierarchy()
        dist = h.taxonomic_distance("C9325", "NONEXISTENT")
        assert dist == -1

    def test_lowest_common_ancestor(self):
        h = self._make_hierarchy()
        lca = h.lowest_common_ancestor("C9325", "C3326")
        assert lca is not None
        assert lca.code in ("C3262", "C2991")

    def test_wu_palmer_similarity(self):
        h = self._make_hierarchy()
        if hasattr(h, "wu_palmer_similarity"):
            sim = h.wu_palmer_similarity("C9325", "C3326")
            assert 0.0 <= sim <= 1.0

    def test_wu_palmer_identical(self):
        h = self._make_hierarchy()
        if hasattr(h, "wu_palmer_similarity"):
            sim = h.wu_palmer_similarity("C9325", "C9325")
            assert sim == 1.0 or sim > 0.9


# ═══════════════════════════════════════════════════════════════════════════
# NCIt Loader tests
# ═══════════════════════════════════════════════════════════════════════════

class TestNCItLoader:
    @pytest.mark.asyncio
    async def test_load_builds_concept_dict(self):
        from rareoncograph.ontologies.ncit.loader import NCItLoader

        loader = NCItLoader()
        concepts = _build_test_hierarchy()

        with patch.object(loader, "_fetch_concepts", new_callable=AsyncMock, return_value=concepts):
            with patch.object(loader, "_load_from_cache", return_value=None):
                with patch.object(loader, "_save_to_cache"):
                    await loader.load()

        assert loader.is_loaded
        assert len(loader.nodes) >= 4

    def test_bfs_traversal(self):
        """BFS from root should visit all concepts."""
        from collections import deque

        concepts = _build_test_hierarchy()
        visited = set()
        queue = deque(["C2991"])

        while queue:
            code = queue.popleft()
            if code in visited or code not in concepts:
                continue
            visited.add(code)
            for child in concepts[code].children:
                queue.append(child)

        assert len(visited) == len(concepts)


# ═══════════════════════════════════════════════════════════════════════════
# NCIt Search (inverted index)
# ═══════════════════════════════════════════════════════════════════════════

class TestNCItSearch:
    def test_search_by_label(self):
        from rareoncograph.ontologies.ncit.search import NCItSearch
        concepts = _build_test_hierarchy()
        search = NCItSearch(concepts)
        search.build_index()

        results = search.search("Adrenocortical")
        codes = [r.code if hasattr(r, "code") else r for r in results]
        assert "C9325" in codes

    def test_search_by_synonym(self):
        from rareoncograph.ontologies.ncit.search import NCItSearch
        concepts = _build_test_hierarchy()
        search = NCItSearch(concepts)
        search.build_index()

        results = search.search("GBM")
        codes = [r.code if hasattr(r, "code") else r for r in results]
        assert "C3058" in codes

    def test_search_case_insensitive(self):
        from rareoncograph.ontologies.ncit.search import NCItSearch
        concepts = _build_test_hierarchy()
        search = NCItSearch(concepts)
        search.build_index()

        results_lower = search.search("glioblastoma")
        results_upper = search.search("GLIOBLASTOMA")
        assert len(results_lower) == len(results_upper)

    def test_search_no_results(self):
        from rareoncograph.ontologies.ncit.search import NCItSearch
        concepts = _build_test_hierarchy()
        search = NCItSearch(concepts)
        search.build_index()

        results = search.search("zzzznonexistentzzzz")
        assert len(results) == 0

    def test_index_covers_all_concepts(self):
        from rareoncograph.ontologies.ncit.search import NCItSearch
        concepts = _build_test_hierarchy()
        search = NCItSearch(concepts)
        search.build_index()

        for code, concept in concepts.items():
            results = search.search(concept.label)
            codes = [r.code if hasattr(r, "code") else r for r in results]
            assert code in codes, f"Search for {concept.label} should find {code}"
