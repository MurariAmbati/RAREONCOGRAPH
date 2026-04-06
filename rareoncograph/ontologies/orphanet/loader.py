"""
Orphanet data loader.

Loads Orphanet rare disease data from the Orphanet API (api.orphadata.com)
or from local XML/JSON exports. Supports loading the full rare disease
nomenclature, cross-references, epidemiology, and gene associations.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import httpx

from rareoncograph.constants import OntologySource
from rareoncograph.exceptions import OntologyLoadError
from rareoncograph.ontologies.base import OntologyLoader
from rareoncograph.ontologies.orphanet.models import (
    OrphanetClassification,
    OrphanetDisease,
    OrphanetEpidemiologyData,
    OrphanetExternalRef,
    OrphanetGene,
)
from rareoncograph.types import OntologyNode

logger = logging.getLogger(__name__)

ORPHANET_API_BASE = "https://api.orphadata.com"


class OrphanetLoader(OntologyLoader):
    """Loads Orphanet rare disease data.

    Can load from:
    1. Orphanet API (api.orphadata.com) — preferred for latest data.
    2. Local XML/JSON files from Orphadata bulk downloads.
    3. Pre-processed JSON cache files.

    Focuses on the rare neoplasms classification for cancer-relevant entries.
    """

    def __init__(
        self,
        cache_dir: Optional[Path] = None,
        api_base: str = ORPHANET_API_BASE,
        timeout: int = 60,
        language: str = "en",
        cancer_only: bool = True,
    ) -> None:
        super().__init__(OntologySource.ORPHANET)
        self._cache_dir = cache_dir
        self._api_base = api_base.rstrip("/")
        self._timeout = timeout
        self._language = language
        self._cancer_only = cancer_only
        self._diseases: dict[str, OrphanetDisease] = {}
        self._classifications: dict[str, OrphanetClassification] = {}

    @property
    def diseases(self) -> dict[str, OrphanetDisease]:
        return self._diseases

    async def load(self) -> None:
        """Load Orphanet data from API or cache."""
        logger.info("Loading Orphanet nomenclature...")

        # Try loading from API
        try:
            data = await self._fetch_nomenclature()
            self._parse_nomenclature(data)
        except OntologyLoadError:
            logger.warning("Orphanet API unavailable, trying cache...")
            if not self._load_from_cache():
                raise

        # Build generic OntologyNode index
        for orphacode, disease in self._diseases.items():
            parent = None
            if disease.classifications:
                parent = disease.classifications[0].parent_orphacode

            self._nodes[orphacode] = OntologyNode(
                code=orphacode,
                label=disease.name,
                source=OntologySource.ORPHANET,
                parent_code=parent,
                children_codes=[],
                synonyms=disease.synonyms,
                definition=disease.definition,
                depth=0,
                is_leaf=not disease.is_group,
            )

        self._loaded = True
        logger.info("Orphanet loaded: %d diseases", len(self._diseases))

    async def _fetch_nomenclature(self) -> list[dict[str, Any]]:
        """Fetch disease nomenclature from Orphanet API."""
        url = f"{self._api_base}/rd-nomenclature"
        params = {"lang": self._language}
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                response = await client.get(url, params=params)
                response.raise_for_status()
                return response.json()
        except (httpx.HTTPStatusError, httpx.RequestError) as e:
            raise OntologyLoadError(f"Orphanet API error: {e}") from e

    def _parse_nomenclature(self, data: Any) -> None:
        """Parse Orphanet nomenclature response."""
        if isinstance(data, dict):
            entries = data.get("data", data.get("Disorder", []))
        elif isinstance(data, list):
            entries = data
        else:
            entries = []

        for entry in entries:
            disease = self._parse_disease_entry(entry)
            if disease:
                if self._cancer_only and not self._is_cancer_related(disease):
                    continue
                self._diseases[disease.orphacode] = disease

    def _parse_disease_entry(self, entry: dict[str, Any]) -> Optional[OrphanetDisease]:
        """Parse a single disease entry."""
        orphacode = str(entry.get("ORPHAcode", entry.get("OrphaCode", "")))
        if not orphacode:
            return None

        if not orphacode.startswith("ORPHA:"):
            orphacode = f"ORPHA:{orphacode}"

        name = entry.get("Preferred term", entry.get("Name", ""))
        if isinstance(name, dict):
            name = name.get("label", "")

        synonyms = []
        syn_list = entry.get("SynonymList", entry.get("Synonyms", []))
        if isinstance(syn_list, dict):
            syn_list = syn_list.get("Synonym", [])
        if isinstance(syn_list, list):
            for s in syn_list:
                if isinstance(s, str):
                    synonyms.append(s)
                elif isinstance(s, dict):
                    synonyms.append(s.get("label", s.get("Name", "")))

        # External references
        ext_refs = []
        refs_data = entry.get("ExternalReferenceList", entry.get("ExternalReferences", []))
        if isinstance(refs_data, dict):
            refs_data = refs_data.get("ExternalReference", [])
        if isinstance(refs_data, list):
            for ref in refs_data:
                if isinstance(ref, dict):
                    ext_refs.append(OrphanetExternalRef(
                        source=ref.get("Source", ""),
                        reference=ref.get("Reference", ""),
                        mapping_relation=ref.get("DisorderMappingRelation", ""),
                    ))

        # Genes
        genes = []
        gene_data = entry.get("GeneList", entry.get("Genes", []))
        if isinstance(gene_data, dict):
            gene_data = gene_data.get("Gene", [])
        if isinstance(gene_data, list):
            for g in gene_data:
                if isinstance(g, dict):
                    genes.append(OrphanetGene(
                        symbol=g.get("Symbol", g.get("symbol", "")),
                        name=g.get("Name", ""),
                        gene_type=g.get("GeneType", ""),
                        association_type=g.get("DisorderGeneAssociationType", ""),
                        association_status=g.get("DisorderGeneAssociationStatus", ""),
                    ))

        disease_type = entry.get("DisorderType", entry.get("Type", ""))
        if isinstance(disease_type, dict):
            disease_type = disease_type.get("Name", "")

        definition = entry.get("Definition", "")
        if isinstance(definition, dict):
            definition = definition.get("label", "")

        return OrphanetDisease(
            orphacode=orphacode,
            name=name,
            synonyms=synonyms,
            external_references=ext_refs,
            genes=genes,
            definition=definition,
            disease_type=disease_type,
            is_group="group" in str(disease_type).lower(),
        )

    def _is_cancer_related(self, disease: OrphanetDisease) -> bool:
        """Check if a disease is cancer/neoplasm related."""
        cancer_keywords = [
            "cancer", "carcinoma", "sarcoma", "lymphoma", "leukemia",
            "melanoma", "glioma", "blastoma", "tumor", "tumour",
            "neoplasm", "malignant", "mesothelioma", "myeloma",
            "paraganglioma", "pheochromocytoma", "thymoma",
            "cholangiocarcinoma", "hepatoblastoma", "neuroblastoma",
            "retinoblastoma", "nephroblastoma", "medulloblastoma",
            "rhabdo", "osteosarcoma", "ewing",
        ]
        all_text = " ".join([disease.name] + disease.synonyms + [disease.definition]).lower()
        return any(kw in all_text for kw in cancer_keywords)

    def _load_from_cache(self) -> bool:
        """Load from a cached JSON file."""
        if not self._cache_dir:
            return False
        cache_file = self._cache_dir / "orphanet_diseases.json"
        if not cache_file.exists():
            return False
        import json
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        self._parse_nomenclature(data)
        return len(self._diseases) > 0

    def get_disease(self, orphacode: str) -> Optional[OrphanetDisease]:
        """Get disease by ORPHAcode."""
        if not orphacode.startswith("ORPHA:"):
            orphacode = f"ORPHA:{orphacode}"
        return self._diseases.get(orphacode)

    def search_diseases(self, query: str, max_results: int = 20) -> list[OrphanetDisease]:
        """Search diseases by name or synonym."""
        query_lower = query.lower()
        results = []
        for disease in self._diseases.values():
            if any(query_lower in name.lower() for name in disease.all_names):
                results.append(disease)
                if len(results) >= max_results:
                    break
        return results
