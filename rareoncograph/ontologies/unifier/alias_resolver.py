"""
Alias resolver — resolves disease name aliases across all ontology systems.

Collects synonyms from OncoTree, NCIt, Orphanet, and supplementary alias
tables to build a comprehensive alias graph for disease name resolution.
"""

from __future__ import annotations

import logging
import re
from typing import Optional

from rareoncograph.constants import OntologySource
from rareoncograph.ontologies.base import OntologyRegistry
from rareoncograph.types import DiseaseIdentity

logger = logging.getLogger(__name__)


class AliasResolver:
    """Resolves and collects disease name aliases across ontology systems.

    Merges synonyms from all loaded ontologies to produce a comprehensive
    set of alternative names for any disease identity. This is critical
    for literature search where a rare cancer may be described under
    many different names across papers.
    """

    def __init__(self, registry: OntologyRegistry) -> None:
        self._registry = registry
        self._supplement_aliases: dict[str, list[str]] = {}  # code -> [aliases]
        self._global_alias_map: dict[str, str] = {}  # alias_lower -> canonical_code

    def add_supplement_aliases(self, code: str, aliases: list[str]) -> None:
        """Add manually curated aliases for a disease code."""
        self._supplement_aliases.setdefault(code, []).extend(aliases)
        for alias in aliases:
            self._global_alias_map[alias.lower()] = code

    def resolve_aliases(self, identity: DiseaseIdentity) -> list[str]:
        """Collect all known aliases for a DiseaseIdentity.

        Queries all loaded ontology systems for the identity's codes
        and merges their synonyms into a deduplicated list.
        """
        all_aliases: set[str] = set()

        # Collect from each system
        codes_to_check = [
            (OntologySource.ONCOTREE, identity.oncotree_code),
            (OntologySource.NCIT, identity.ncit_code),
            (OntologySource.ORPHANET, identity.orphacode),
        ]

        for source, code in codes_to_check:
            if code:
                loader = self._registry.get_loader(source)
                if loader:
                    node = loader.get_node(code)
                    if node:
                        all_aliases.update(node.synonyms)

        # Add supplement aliases for all known codes
        for _, code in codes_to_check:
            if code and code in self._supplement_aliases:
                all_aliases.update(self._supplement_aliases[code])

        # Add the primary name itself
        all_aliases.discard(identity.primary_name)

        return sorted(all_aliases)

    def resolve_to_code(self, text: str) -> Optional[str]:
        """Try to resolve a free-text name to a canonical code."""
        normalized = text.lower().strip()

        # Direct alias map lookup
        if normalized in self._global_alias_map:
            return self._global_alias_map[normalized]

        # Search across ontologies
        results = self._registry.search_all(text, max_per_source=1)
        for source, nodes in results.items():
            if nodes:
                return nodes[0].code

        return None

    def build_alias_index(self) -> None:
        """Pre-build the global alias index from all loaded ontologies."""
        for source in self._registry.loaded_sources:
            loader = self._registry.get_loader(source)
            if not loader:
                continue
            for node in loader.get_all_nodes():
                for synonym in node.synonyms:
                    self._global_alias_map[synonym.lower()] = node.code
                self._global_alias_map[node.label.lower()] = node.code

        logger.info("Built alias index with %d entries", len(self._global_alias_map))

    def get_search_expansion(self, identity: DiseaseIdentity) -> list[str]:
        """Generate expanded search terms for literature queries.

        Produces a list of terms suitable for searching PubMed and other
        literature databases, including the primary name, all aliases,
        ontology-specific terms, and common abbreviations.
        """
        terms = [identity.primary_name]
        terms.extend(identity.aliases)

        # Add acronyms/abbreviations
        terms.extend(self._extract_abbreviations(identity.primary_name))
        for alias in identity.aliases:
            terms.extend(self._extract_abbreviations(alias))

        # Deduplicate preserving order
        seen: set[str] = set()
        unique_terms = []
        for t in terms:
            t_lower = t.lower()
            if t_lower not in seen and len(t) >= 2:
                seen.add(t_lower)
                unique_terms.append(t)

        return unique_terms

    def _extract_abbreviations(self, name: str) -> list[str]:
        """Extract possible abbreviations from a disease name."""
        abbreviations = []
        words = re.findall(r'[A-Z][a-z]+|[A-Z]+', name)
        if len(words) >= 2:
            abbreviation = "".join(w[0] for w in words if w[0].isupper())
            if 2 <= len(abbreviation) <= 6:
                abbreviations.append(abbreviation)
        return abbreviations
