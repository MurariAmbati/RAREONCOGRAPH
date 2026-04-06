"""
NCI Thesaurus loader.

Fetches NCIt concept data via the NCI EVS REST API or from an OWL/flat-file
export. Focuses on the Neoplasm branch (C3262) and its descendants for
cancer-specific concept loading.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import httpx

from rareoncograph.constants import OntologySource
from rareoncograph.exceptions import OntologyLoadError
from rareoncograph.ontologies.base import OntologyLoader
from rareoncograph.ontologies.ncit.models import (
    NCItConcept,
    NCItDefinition,
    NCItProperty,
    NCItRelationship,
    NCItSynonym,
)
from rareoncograph.types import OntologyNode

logger = logging.getLogger(__name__)

EVS_API_BASE = "https://api-evsrest.nci.nih.gov/api/v1"
NEOPLASM_ROOT = "C3262"  # Root concept for all neoplasms


class NCItLoader(OntologyLoader):
    """Loads NCI Thesaurus concepts from the EVS REST API.

    NCIt is NCI's core reference ontology with 192,000+ concepts. This
    loader focuses on the Neoplasm branch and its descendants, extracting
    hierarchical relationships, synonyms, definitions, and cross-references.

    The loader supports:
    - Full neoplasm subtree loading via recursive descent.
    - Targeted concept loading by code list.
    - Cancer-specific property extraction.
    - Cross-references to other ontologies.
    """

    def __init__(
        self,
        root_code: str = NEOPLASM_ROOT,
        max_depth: int = 15,
        cache_dir: Optional[Path] = None,
        api_base: str = EVS_API_BASE,
        timeout: int = 60,
        terminology: str = "ncit",
    ) -> None:
        super().__init__(OntologySource.NCIT)
        self._root_code = root_code
        self._max_depth = max_depth
        self._cache_dir = cache_dir
        self._api_base = api_base.rstrip("/")
        self._timeout = timeout
        self._terminology = terminology
        self._concepts: dict[str, NCItConcept] = {}

    @property
    def concepts(self) -> dict[str, NCItConcept]:
        return self._concepts

    async def load(self) -> None:
        """Load NCIt neoplasm concepts."""
        logger.info("Loading NCIt neoplasm branch from %s...", self._root_code)

        # Load via BFS from root
        queue = [(self._root_code, 0)]
        visited: set[str] = set()

        async with httpx.AsyncClient(timeout=self._timeout) as client:
            while queue:
                code, depth = queue.pop(0)
                if code in visited or depth > self._max_depth:
                    continue
                visited.add(code)

                concept = await self._fetch_concept(client, code)
                if not concept:
                    continue

                self._concepts[code] = concept

                # Convert to generic OntologyNode
                self._nodes[code] = OntologyNode(
                    code=code,
                    label=concept.preferred_name,
                    source=OntologySource.NCIT,
                    parent_code=concept.parents[0] if concept.parents else None,
                    children_codes=concept.children,
                    synonyms=[s.term for s in concept.synonyms],
                    definition=concept.primary_definition,
                    depth=depth,
                    is_leaf=concept.is_leaf,
                )

                # Enqueue children
                for child_code in concept.children:
                    if child_code not in visited:
                        queue.append((child_code, depth + 1))

                if len(visited) % 500 == 0:
                    logger.info("NCIt: loaded %d concepts so far...", len(visited))

        self._loaded = True
        logger.info("NCIt loaded: %d neoplasm concepts", len(self._concepts))

    async def load_by_codes(self, codes: list[str]) -> None:
        """Load specific NCIt concepts by their codes."""
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            for code in codes:
                if code not in self._concepts:
                    concept = await self._fetch_concept(client, code)
                    if concept:
                        self._concepts[code] = concept
                        self._nodes[code] = OntologyNode(
                            code=code,
                            label=concept.preferred_name,
                            source=OntologySource.NCIT,
                            parent_code=concept.parents[0] if concept.parents else None,
                            children_codes=concept.children,
                            synonyms=[s.term for s in concept.synonyms],
                            definition=concept.primary_definition,
                            depth=0,
                            is_leaf=concept.is_leaf,
                        )
        self._loaded = True

    async def _fetch_concept(
        self, client: httpx.AsyncClient, code: str
    ) -> Optional[NCItConcept]:
        """Fetch a single concept from EVS API."""
        url = f"{self._api_base}/concept/{self._terminology}/{code}"
        params = {"include": "full"}
        try:
            response = await client.get(url, params=params)
            if response.status_code == 404:
                logger.debug("NCIt concept %s not found", code)
                return None
            response.raise_for_status()
            return self._parse_concept(response.json())
        except httpx.HTTPStatusError as e:
            logger.warning("NCIt API error for %s: %s", code, e)
            return None
        except httpx.RequestError as e:
            logger.warning("NCIt request failed for %s: %s", code, e)
            return None

    def _parse_concept(self, data: dict[str, Any]) -> NCItConcept:
        """Parse raw EVS API response into an NCItConcept."""
        # Parse synonyms
        synonyms = []
        for syn_data in data.get("synonyms", []):
            synonyms.append(NCItSynonym(
                term=syn_data.get("name", ""),
                source=syn_data.get("source", ""),
                type=syn_data.get("termType", ""),
                group=syn_data.get("termGroup", ""),
            ))

        # Parse definitions
        definitions = []
        for def_data in data.get("definitions", []):
            definitions.append(NCItDefinition(
                definition=def_data.get("definition", ""),
                source=def_data.get("source", ""),
            ))

        # Parse relationships (roles + associations)
        relationships = []
        for role in data.get("roles", []):
            relationships.append(NCItRelationship(
                relationship_type=role.get("type", ""),
                target_code=role.get("relatedCode", ""),
                target_label=role.get("relatedName", ""),
                direction="outgoing",
            ))
        for inv_role in data.get("inverseRoles", []):
            relationships.append(NCItRelationship(
                relationship_type=inv_role.get("type", ""),
                target_code=inv_role.get("relatedCode", ""),
                target_label=inv_role.get("relatedName", ""),
                direction="incoming",
            ))
        for assoc in data.get("associations", []):
            relationships.append(NCItRelationship(
                relationship_type=assoc.get("type", ""),
                target_code=assoc.get("relatedCode", ""),
                target_label=assoc.get("relatedName", ""),
                direction="outgoing",
            ))

        # Parse properties
        properties = []
        for prop in data.get("properties", []):
            properties.append(NCItProperty(
                name=prop.get("type", ""),
                value=prop.get("value", ""),
            ))

        # Extract parent/child codes
        parents = [p.get("code", "") for p in data.get("parents", []) if p.get("code")]
        children = [c.get("code", "") for c in data.get("children", []) if c.get("code")]

        return NCItConcept(
            code=data.get("code", ""),
            preferred_name=data.get("name", ""),
            display_name=data.get("name", ""),
            semantic_types=data.get("semanticTypes", []),
            definitions=definitions,
            synonyms=synonyms,
            parents=parents,
            children=children,
            relationships=relationships,
            properties=properties,
            is_deprecated=data.get("active") is False,
        )

    def get_concept(self, code: str) -> Optional[NCItConcept]:
        """Get a loaded NCIt concept by code."""
        return self._concepts.get(code)

    def search_concepts(
        self, query: str, max_results: int = 20
    ) -> list[NCItConcept]:
        """Search loaded concepts by name/synonym."""
        query_lower = query.lower()
        results = []
        for concept in self._concepts.values():
            if any(query_lower in name.lower() for name in concept.all_names):
                results.append(concept)
                if len(results) >= max_results:
                    break
        return results

    def get_neoplasm_subtypes(self, code: str) -> list[NCItConcept]:
        """Get all neoplasm subtypes of a concept."""
        subtypes = []
        for concept in self._concepts.values():
            if code in concept.parents:
                subtypes.append(concept)
        return subtypes
