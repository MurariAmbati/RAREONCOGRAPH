"""
OncoTree API loader.

Fetches the OncoTree hierarchy from the public OncoTree API at
http://oncotree.mskcc.org/api/. Supports versioned releases and
caching to avoid repeated network calls.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import httpx

from rareoncograph.constants import OntologySource
from rareoncograph.exceptions import OntologyLoadError
from rareoncograph.ontologies.base import OntologyLoader
from rareoncograph.ontologies.oncotree.parser import OncoTreeParser
from rareoncograph.ontologies.oncotree.models import OncoTreeNode
from rareoncograph.types import OntologyNode

logger = logging.getLogger(__name__)

ONCOTREE_API_BASE = "http://oncotree.mskcc.org/api"
ONCOTREE_TUMOR_TYPES_ENDPOINT = "/tumorTypes"
ONCOTREE_VERSIONS_ENDPOINT = "/versions"
DEFAULT_VERSION = "oncotree_latest_stable"


class OncoTreeLoader(OntologyLoader):
    """Loads OncoTree ontology from the MSK OncoTree API.

    OncoTree is an open-source ontology that standardizes cancer type
    diagnoses using unique codes. It provides a tree-structured taxonomy
    where each node represents a cancer type with mappings to NCIt, UMLS,
    and other coding systems.

    The loader fetches the full tumor type hierarchy, parses it into
    OntologyNode objects, and indexes them for fast lookup.
    """

    def __init__(
        self,
        version: str = DEFAULT_VERSION,
        cache_dir: Optional[Path] = None,
        api_base: str = ONCOTREE_API_BASE,
        timeout: int = 30,
    ) -> None:
        super().__init__(OntologySource.ONCOTREE)
        self._version = version
        self._cache_dir = cache_dir
        self._api_base = api_base.rstrip("/")
        self._timeout = timeout
        self._parser = OncoTreeParser()
        self._oncotree_nodes: dict[str, OncoTreeNode] = {}
        self._tissue_index: dict[str, list[str]] = {}  # tissue -> [codes]
        self._main_type_index: dict[str, list[str]] = {}  # main_type -> [codes]

    @property
    def version(self) -> str:
        return self._version

    @property
    def oncotree_nodes(self) -> dict[str, OncoTreeNode]:
        return self._oncotree_nodes

    async def load(self) -> None:
        """Load OncoTree from API or cache."""
        # Try cache first
        cached = self._load_from_cache()
        if cached:
            logger.info("Loaded OncoTree from cache (%d nodes)", len(cached))
            raw_data = cached
        else:
            raw_data = await self._fetch_from_api()
            self._save_to_cache(raw_data)

        # Parse
        oncotree_nodes = self._parser.parse_tumor_types(raw_data)
        self._oncotree_nodes = {n.code: n for n in oncotree_nodes}

        # Convert to generic OntologyNode for base class
        for ot_node in oncotree_nodes:
            onto_node = OntologyNode(
                code=ot_node.code,
                label=ot_node.name,
                source=OntologySource.ONCOTREE,
                parent_code=ot_node.parent_code,
                children_codes=ot_node.children_codes,
                synonyms=[],
                definition=f"OncoTree: {ot_node.main_type}",
                depth=ot_node.level,
                is_leaf=ot_node.is_leaf,
            )
            self._nodes[ot_node.code] = onto_node

        # Build indexes
        self._build_indexes()
        self._loaded = True
        logger.info(
            "OncoTree loaded: %d tumor types, %d tissues, %d main types",
            len(self._oncotree_nodes),
            len(self._tissue_index),
            len(self._main_type_index),
        )

    async def _fetch_from_api(self) -> list[dict]:
        """Fetch tumor types from OncoTree API."""
        url = f"{self._api_base}{ONCOTREE_TUMOR_TYPES_ENDPOINT}"
        params = {"version": self._version, "flat": "true"}
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                response = await client.get(url, params=params)
                response.raise_for_status()
                data = response.json()
                logger.info("Fetched %d tumor types from OncoTree API", len(data))
                return data
        except httpx.HTTPStatusError as e:
            raise OntologyLoadError(
                f"OncoTree API returned status {e.response.status_code}",
                {"url": url, "status": e.response.status_code},
            ) from e
        except httpx.RequestError as e:
            raise OntologyLoadError(
                f"Failed to connect to OncoTree API: {e}",
                {"url": url},
            ) from e

    async def get_versions(self) -> list[dict]:
        """Fetch available OncoTree versions."""
        url = f"{self._api_base}{ONCOTREE_VERSIONS_ENDPOINT}"
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            response = await client.get(url)
            response.raise_for_status()
            return response.json()

    def get_by_tissue(self, tissue_code: str) -> list[OncoTreeNode]:
        """Get all cancer types in a tissue."""
        codes = self._tissue_index.get(tissue_code, [])
        return [self._oncotree_nodes[c] for c in codes if c in self._oncotree_nodes]

    def get_by_main_type(self, main_type: str) -> list[OncoTreeNode]:
        """Get all cancer types with a given main type."""
        codes = self._main_type_index.get(main_type, [])
        return [self._oncotree_nodes[c] for c in codes if c in self._oncotree_nodes]

    def get_oncotree_node(self, code: str) -> Optional[OncoTreeNode]:
        """Get an OncoTree-specific node (with tissue, color, etc.)."""
        return self._oncotree_nodes.get(code)

    def get_all_main_types(self) -> list[str]:
        """Return all unique main types."""
        return sorted(self._main_type_index.keys())

    def get_all_tissues(self) -> list[str]:
        """Return all unique tissue codes."""
        return sorted(self._tissue_index.keys())

    def _build_indexes(self) -> None:
        """Build tissue and main-type indexes."""
        self._tissue_index.clear()
        self._main_type_index.clear()
        for code, node in self._oncotree_nodes.items():
            if node.tissue:
                self._tissue_index.setdefault(node.tissue.code, []).append(code)
            if node.main_type:
                self._main_type_index.setdefault(node.main_type, []).append(code)

    def _load_from_cache(self) -> Optional[list[dict]]:
        """Attempt to load from disk cache."""
        if not self._cache_dir:
            return None
        cache_file = self._cache_dir / f"oncotree_{self._version}.json"
        if cache_file.exists():
            import json
            return json.loads(cache_file.read_text(encoding="utf-8"))
        return None

    def _save_to_cache(self, data: list[dict]) -> None:
        """Save raw API data to disk cache."""
        if not self._cache_dir:
            return
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = self._cache_dir / f"oncotree_{self._version}.json"
        import json
        cache_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
        logger.debug("Cached OncoTree data to %s", cache_file)
