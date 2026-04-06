"""
NCIt search utilities.

Provides full-text search over loaded NCIt concepts, supporting exact code
lookup, fuzzy name matching, semantic type filtering, and multi-field queries.
"""

from __future__ import annotations

import logging
import re
from typing import Optional

from rareoncograph.ontologies.ncit.models import NCItConcept

logger = logging.getLogger(__name__)


class NCItSearch:
    """Search engine for loaded NCIt concepts.

    Supports multiple search modes:
    - Code lookup: Direct concept code matching.
    - Name search: Substring matching against preferred names and synonyms.
    - Semantic type filter: Restrict to neoplasm, gene, drug concepts.
    - Regex search: Pattern matching across all text fields.
    - Combined: Intersect multiple criteria.
    """

    def __init__(self, concepts: dict[str, NCItConcept]) -> None:
        self._concepts = concepts
        self._name_index: dict[str, set[str]] = {}
        self._build_name_index()

    def _build_name_index(self) -> None:
        """Build inverted index from name tokens to concept codes."""
        for code, concept in self._concepts.items():
            for name in concept.all_names:
                for token in self._tokenize(name):
                    self._name_index.setdefault(token, set()).add(code)

    def _tokenize(self, text: str) -> list[str]:
        """Tokenize text into lowercase words."""
        return [w.lower() for w in re.findall(r'\w+', text) if len(w) >= 2]

    def search_by_code(self, code: str) -> Optional[NCItConcept]:
        """Direct code lookup."""
        return self._concepts.get(code.upper().strip())

    def search_by_name(
        self,
        query: str,
        max_results: int = 20,
        semantic_type_filter: Optional[str] = None,
    ) -> list[NCItConcept]:
        """Search concepts by name (case-insensitive substring match).

        Args:
            query: Search string.
            max_results: Maximum results to return.
            semantic_type_filter: Optional semantic type filter (e.g., 'Neoplastic Process').

        Returns:
            List of matching NCItConcept objects, sorted by relevance.
        """
        query_lower = query.lower()
        scored_results: list[tuple[float, NCItConcept]] = []

        for concept in self._concepts.values():
            if semantic_type_filter:
                if not any(semantic_type_filter.lower() in st.lower() for st in concept.semantic_types):
                    continue

            score = self._compute_match_score(query_lower, concept)
            if score > 0:
                scored_results.append((score, concept))

        scored_results.sort(key=lambda x: x[0], reverse=True)
        return [c for _, c in scored_results[:max_results]]

    def search_by_tokens(
        self, tokens: list[str], max_results: int = 20
    ) -> list[NCItConcept]:
        """Search using token intersection from the inverted index."""
        token_lower = [t.lower() for t in tokens]
        candidate_codes: Optional[set[str]] = None

        for token in token_lower:
            codes = self._name_index.get(token, set())
            if candidate_codes is None:
                candidate_codes = codes.copy()
            else:
                candidate_codes &= codes

        if not candidate_codes:
            return []

        results = [
            self._concepts[c]
            for c in list(candidate_codes)[:max_results]
            if c in self._concepts
        ]
        return results

    def search_neoplasms(self, query: str, max_results: int = 20) -> list[NCItConcept]:
        """Search only neoplasm concepts."""
        return self.search_by_name(
            query, max_results, semantic_type_filter="Neoplastic Process"
        )

    def _compute_match_score(self, query_lower: str, concept: NCItConcept) -> float:
        """Compute relevance score for a query against a concept."""
        score = 0.0

        # Exact preferred name match
        if query_lower == concept.preferred_name.lower():
            score += 10.0
        elif query_lower in concept.preferred_name.lower():
            score += 5.0

        # Display name match
        if concept.display_name and query_lower in concept.display_name.lower():
            score += 3.0

        # Synonym match
        for syn in concept.synonyms:
            if query_lower == syn.term.lower():
                score += 4.0
                break
            elif query_lower in syn.term.lower():
                score += 2.0
                break

        return score
