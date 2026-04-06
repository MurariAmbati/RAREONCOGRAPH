"""
Disease identity resolver — the central identity module.

Takes a disease reference in any system (OncoTree code, NCIt code,
ORPHAcode, free-text name, ICD-O-3 codes, etc.) and resolves it to a
unified DiseaseIdentity that connects all available ontology codes,
aliases, and classification memberships.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from rareoncograph.constants import OntologySource
from rareoncograph.exceptions import DiseaseIdentityError
from rareoncograph.ontologies.base import OntologyRegistry
from rareoncograph.ontologies.unifier.alias_resolver import AliasResolver
from rareoncograph.ontologies.unifier.cross_mapper import CrossOntologyMapper
from rareoncograph.types import DiseaseIdentity, OntologyMapping

logger = logging.getLogger(__name__)


class DiseaseIdentityResolver:
    """Resolves disease references to unified DiseaseIdentity objects.

    This is the central module for RareOncoGraph's disease identity layer.
    The resolver:
    1. Accepts a disease reference in any format.
    2. Identifies the source ontology system.
    3. Cross-maps to all other loaded systems.
    4. Resolves aliases and synonyms.
    5. Produces a DiseaseIdentity with all available codes.

    Args:
        registry: Loaded OntologyRegistry with all ontology loaders.
        cross_mapper: CrossOntologyMapper for inter-system mappings.
        alias_resolver: AliasResolver for synonym resolution.
    """

    def __init__(
        self,
        registry: OntologyRegistry,
        cross_mapper: Optional[CrossOntologyMapper] = None,
        alias_resolver: Optional[AliasResolver] = None,
    ) -> None:
        self._registry = registry
        self._cross_mapper = cross_mapper or CrossOntologyMapper(registry)
        self._alias_resolver = alias_resolver or AliasResolver(registry)
        self._cache: dict[str, DiseaseIdentity] = {}

    async def resolve(
        self,
        code: Optional[str] = None,
        name: Optional[str] = None,
        source: Optional[OntologySource] = None,
        morphology: Optional[str] = None,
        topography: Optional[str] = None,
    ) -> DiseaseIdentity:
        """Resolve a disease reference to a unified identity.

        Accepts any combination of:
        - code: An ontology code (OncoTree, NCIt, ORPHAcode).
        - name: A free-text disease name.
        - source: Which ontology system the code belongs to.
        - morphology: ICD-O-3 morphology code.
        - topography: ICD-O-3 topography code.

        Returns a DiseaseIdentity with as many cross-mapped codes as possible.

        Raises:
            DiseaseIdentityError: If the reference cannot be resolved.
        """
        cache_key = f"{code}:{name}:{source}:{morphology}:{topography}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        identity = None

        # Strategy 1: Direct code lookup
        if code and source:
            identity = await self._resolve_by_code(code, source)

        # Strategy 2: Auto-detect source from code format
        if not identity and code:
            identity = await self._resolve_by_code_autodetect(code)

        # Strategy 3: Name search across all ontologies
        if not identity and name:
            identity = await self._resolve_by_name(name)

        # Strategy 4: ICD-O-3 morphology/topography
        if not identity and (morphology or topography):
            identity = await self._resolve_by_icd_o3(morphology, topography)

        if not identity:
            raise DiseaseIdentityError(
                f"Cannot resolve disease: code={code}, name={name}, "
                f"source={source}, morphology={morphology}"
            )

        # Enrich with cross-mappings
        identity = await self._enrich_identity(identity)

        self._cache[cache_key] = identity
        return identity

    async def _resolve_by_code(
        self, code: str, source: OntologySource
    ) -> Optional[DiseaseIdentity]:
        """Resolve by direct code in a known system."""
        loader = self._registry.get_loader(source)
        if not loader:
            return None

        node = loader.get_node(code)
        if not node:
            return None

        return DiseaseIdentity(
            primary_name=node.label,
            **self._code_field_for_source(source, code),
            aliases=node.synonyms,
            description=node.definition,
        )

    async def _resolve_by_code_autodetect(
        self, code: str
    ) -> Optional[DiseaseIdentity]:
        """Auto-detect source from code format and resolve."""
        detected_source = self._detect_source(code)
        if detected_source:
            return await self._resolve_by_code(code, detected_source)

        # Try all loaded sources
        for source in self._registry.loaded_sources:
            loader = self._registry.get_loader(source)
            if loader:
                node = loader.get_node(code)
                if node:
                    return DiseaseIdentity(
                        primary_name=node.label,
                        **self._code_field_for_source(source, code),
                        aliases=node.synonyms,
                    )
        return None

    async def _resolve_by_name(self, name: str) -> Optional[DiseaseIdentity]:
        """Resolve by searching all ontologies for a name match."""
        results = self._registry.search_all(name, max_per_source=5)

        # Prefer OncoTree matches for clinical relevance
        for preferred_source in [OntologySource.ONCOTREE, OntologySource.NCIT, OntologySource.ORPHANET]:
            if preferred_source in results and results[preferred_source]:
                best = results[preferred_source][0]
                return DiseaseIdentity(
                    primary_name=best.label,
                    **self._code_field_for_source(preferred_source, best.code),
                    aliases=best.synonyms,
                    description=best.definition,
                )

        # Take any match
        for source, nodes in results.items():
            if nodes:
                best = nodes[0]
                return DiseaseIdentity(
                    primary_name=best.label,
                    **self._code_field_for_source(source, best.code),
                    aliases=best.synonyms,
                )

        return None

    async def _resolve_by_icd_o3(
        self, morphology: Optional[str], topography: Optional[str]
    ) -> Optional[DiseaseIdentity]:
        """Resolve using ICD-O-3 codes."""
        seer_loader = self._registry.get_loader(OntologySource.SEER_RARE)
        if seer_loader and hasattr(seer_loader, "classify"):
            from rareoncograph.ontologies.seer.rare_tiers import SEERRareClassification
            if isinstance(seer_loader, SEERRareClassification):
                cancer = seer_loader.classify(morphology=morphology, topography=topography)
                if cancer:
                    return DiseaseIdentity(
                        primary_name=cancer.name,
                        icd_o_3_morphology=morphology,
                        icd_o_3_topography=topography,
                        is_rare=cancer.is_rare,
                        incidence_per_100k=cancer.annual_incidence_per_100k,
                    )
        return None

    async def _enrich_identity(self, identity: DiseaseIdentity) -> DiseaseIdentity:
        """Enrich a DiseaseIdentity with cross-mapped codes."""
        mappings = self._cross_mapper.get_all_mappings(identity)

        for mapping in mappings:
            if mapping.target_system == OntologySource.ONCOTREE and not identity.oncotree_code:
                identity.oncotree_code = mapping.target_code
            elif mapping.target_system == OntologySource.NCIT and not identity.ncit_code:
                identity.ncit_code = mapping.target_code
            elif mapping.target_system == OntologySource.ORPHANET and not identity.orphacode:
                identity.orphacode = mapping.target_code
            elif mapping.target_system == OntologySource.ICD_10 and not identity.icd_10_code:
                identity.icd_10_code = mapping.target_code

        # Resolve SEER tier
        seer_loader = self._registry.get_loader(OntologySource.SEER_RARE)
        if seer_loader and hasattr(seer_loader, "classify"):
            from rareoncograph.ontologies.seer.rare_tiers import SEERRareClassification
            if isinstance(seer_loader, SEERRareClassification):
                cancer = seer_loader.classify(name=identity.primary_name)
                if cancer and cancer.tier1:
                    identity.seer_tier = cancer.tier1.tier

        # Resolve aliases
        resolved_aliases = self._alias_resolver.resolve_aliases(identity)
        for alias in resolved_aliases:
            if alias not in identity.aliases:
                identity.aliases.append(alias)

        identity.mappings = mappings
        return identity

    def _detect_source(self, code: str) -> Optional[OntologySource]:
        """Detect ontology source from code format."""
        code_upper = code.upper().strip()
        if code_upper.startswith("ORPHA:") or code_upper.startswith("ORPHANET:"):
            return OntologySource.ORPHANET
        if code_upper.startswith("C") and code_upper[1:].isdigit():
            return OntologySource.NCIT
        if code_upper.startswith("NCIT:"):
            return OntologySource.NCIT
        # OncoTree codes are typically 2-8 uppercase letters
        if code_upper.isalpha() and 2 <= len(code_upper) <= 8:
            return OntologySource.ONCOTREE
        return None

    def _code_field_for_source(self, source: OntologySource, code: str) -> dict[str, Any]:
        """Get the correct DiseaseIdentity field name for a source."""
        field_map = {
            OntologySource.ONCOTREE: {"oncotree_code": code},
            OntologySource.NCIT: {"ncit_code": code},
            OntologySource.ORPHANET: {"orphacode": code},
        }
        return field_map.get(source, {})

    def clear_cache(self) -> None:
        """Clear the resolution cache."""
        self._cache.clear()

    @property
    def cache_size(self) -> int:
        return len(self._cache)
