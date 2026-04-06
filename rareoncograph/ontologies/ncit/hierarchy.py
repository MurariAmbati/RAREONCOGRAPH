"""
NCIt hierarchy operations.

Provides specialized hierarchy traversal for cancer-specific NCIt branches,
including computation of ontological distance, finding taxonomic bridges
between diseases, and extracting the cancer type hierarchy.
"""

from __future__ import annotations

import logging
from collections import deque
from typing import Optional

from rareoncograph.ontologies.ncit.models import NCItConcept

logger = logging.getLogger(__name__)


class NCItHierarchy:
    """NCIt cancer hierarchy analysis for RareOncoGraph.

    This class provides cancer-ontology operations on top of loaded NCIt
    concepts: taxonomic distance computation, bridge-finding between rare
    and common cancers, and hierarchy-based similarity.
    """

    def __init__(self, concepts: dict[str, NCItConcept]) -> None:
        self._concepts = concepts
        self._parent_cache: dict[str, list[str]] = {}
        self._depth_cache: dict[str, int] = {}

    def get_ancestors(self, code: str) -> list[NCItConcept]:
        """Get all ancestor concepts from code to root.

        Returns ancestors in order from immediate parent to root.
        """
        ancestors = []
        visited = set()
        current_code = code

        while current_code and current_code not in visited:
            visited.add(current_code)
            concept = self._concepts.get(current_code)
            if not concept or not concept.parents:
                break
            parent_code = concept.parents[0]
            parent = self._concepts.get(parent_code)
            if parent:
                ancestors.append(parent)
                current_code = parent_code
            else:
                break

        return ancestors

    def get_depth(self, code: str) -> int:
        """Compute the depth of a concept from root."""
        if code in self._depth_cache:
            return self._depth_cache[code]
        depth = len(self.get_ancestors(code))
        self._depth_cache[code] = depth
        return depth

    def taxonomic_distance(self, code_a: str, code_b: str) -> int:
        """Compute taxonomic distance between two concepts.

        Distance = depth(A) + depth(B) - 2 * depth(LCA)
        where LCA is the lowest common ancestor.

        Returns -1 if concepts are not in the same hierarchy.
        """
        lca = self.lowest_common_ancestor(code_a, code_b)
        if not lca:
            return -1
        d_a = self.get_depth(code_a)
        d_b = self.get_depth(code_b)
        d_lca = self.get_depth(lca.code)
        return d_a + d_b - 2 * d_lca

    def lowest_common_ancestor(
        self, code_a: str, code_b: str
    ) -> Optional[NCItConcept]:
        """Find the lowest common ancestor of two concepts."""
        ancestors_a = {code_a}
        for anc in self.get_ancestors(code_a):
            ancestors_a.add(anc.code)

        if code_b in ancestors_a:
            return self._concepts.get(code_b)

        for anc in self.get_ancestors(code_b):
            if anc.code in ancestors_a:
                return anc

        return None

    def ontological_similarity(self, code_a: str, code_b: str) -> float:
        """Compute ontological similarity between two concepts.

        Uses Wu-Palmer similarity: 2*depth(LCA) / (depth(A) + depth(B)).
        Returns 0.0 if concepts are unrelated, 1.0 if identical.
        """
        if code_a == code_b:
            return 1.0

        lca = self.lowest_common_ancestor(code_a, code_b)
        if not lca:
            return 0.0

        d_a = self.get_depth(code_a)
        d_b = self.get_depth(code_b)
        d_lca = self.get_depth(lca.code)

        denominator = d_a + d_b
        if denominator == 0:
            return 0.0

        return (2.0 * d_lca) / denominator

    def find_bridge_concepts(
        self,
        rare_code: str,
        common_code: str,
    ) -> list[NCItConcept]:
        """Find the taxonomic bridge between a rare and common cancer.

        Returns the chain of concepts connecting the two via their LCA.
        Useful for understanding how transfer between diseases is justified.
        """
        lca = self.lowest_common_ancestor(rare_code, common_code)
        if not lca:
            return []

        # Path from rare to LCA
        rare_path = []
        current = rare_code
        visited = set()
        while current and current != lca.code and current not in visited:
            visited.add(current)
            concept = self._concepts.get(current)
            if concept:
                rare_path.append(concept)
                current = concept.parents[0] if concept.parents else None
            else:
                break

        # Path from common to LCA
        common_path = []
        current = common_code
        visited2 = set()
        while current and current != lca.code and current not in visited2:
            visited2.add(current)
            concept = self._concepts.get(current)
            if concept:
                common_path.append(concept)
                current = concept.parents[0] if concept.parents else None
            else:
                break

        bridge = rare_path + [lca] + list(reversed(common_path))
        return bridge

    def get_siblings(self, code: str) -> list[NCItConcept]:
        """Get sibling concepts (same parent)."""
        concept = self._concepts.get(code)
        if not concept or not concept.parents:
            return []

        siblings = []
        for parent_code in concept.parents:
            parent = self._concepts.get(parent_code)
            if parent:
                for child_code in parent.children:
                    if child_code != code:
                        child = self._concepts.get(child_code)
                        if child:
                            siblings.append(child)
        return siblings

    def get_subtree_codes(self, root_code: str, max_depth: int = 50) -> set[str]:
        """Get all concept codes in a subtree."""
        codes = set()
        queue = deque([(root_code, 0)])

        while queue:
            code, depth = queue.popleft()
            if code in codes or depth > max_depth:
                continue
            codes.add(code)
            concept = self._concepts.get(code)
            if concept:
                for child_code in concept.children:
                    queue.append((child_code, depth + 1))

        return codes

    def find_cancer_family(self, code: str, max_distance: int = 3) -> list[NCItConcept]:
        """Find the cancer family around a concept within max_distance hops.

        Uses BFS from the concept, traversing both parent and child edges,
        to find the local neighborhood in the NCIt hierarchy.
        """
        family = []
        visited = set()
        queue = deque([(code, 0)])

        while queue:
            current_code, distance = queue.popleft()
            if current_code in visited or distance > max_distance:
                continue
            visited.add(current_code)

            concept = self._concepts.get(current_code)
            if not concept:
                continue
            if current_code != code:
                family.append(concept)

            # Traverse parents
            for parent_code in concept.parents:
                if parent_code not in visited:
                    queue.append((parent_code, distance + 1))

            # Traverse children
            for child_code in concept.children:
                if child_code not in visited:
                    queue.append((child_code, distance + 1))

        return family
