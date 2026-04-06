"""
DepMap Portal API client.

Async client for the DepMap Portal API (depmap.org). Fetches CRISPR/RNAi
dependency scores, drug sensitivity data, cell line metadata, and dataset
information from DepMap releases.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any, Optional, Sequence

from rareoncograph.adapters.base import BaseAdapter
from rareoncograph.adapters.cache_manager import CacheManager
from rareoncograph.adapters.preclinical.depmap.models import (
    DepMapCellLine,
    DepMapDataset,
    DepMapDependency,
    DepMapDrugSensitivity,
    DepMapGeneEffect,
    ScreenType,
)
from rareoncograph.constants import DataSource
from rareoncograph.exceptions import AdapterError, APIResponseError

logger = logging.getLogger(__name__)

_DEFAULT_DEPMAP_URL = "https://depmap.org/portal/api"
_DEPMAP_DOWNLOAD_URL = "https://depmap.org/portal/download/api/downloads"


class DepMapClient(BaseAdapter):
    """Async client for the DepMap Portal REST API.

    Parameters
    ----------
    api_url:
        Base URL for the DepMap Portal API.
    release:
        DepMap release identifier (e.g. ``"24Q4"``).
    data_dir:
        Local directory for caching downloaded dataset files.
    rate_limit:
        Max requests per second.
    timeout:
        HTTP timeout in seconds.
    max_retries:
        Number of retry attempts on transient failures.
    """

    def __init__(
        self,
        api_url: str = _DEFAULT_DEPMAP_URL,
        release: str = "24Q4",
        data_dir: str | Path = "data/depmap",
        rate_limit: float = 5.0,
        timeout: float = 60.0,
        max_retries: int = 3,
        cache_dir: str = "cache/adapters",
        cache_enabled: bool = True,
    ) -> None:
        self._api_url = api_url.rstrip("/")
        self._release = release
        self._data_dir = Path(data_dir)
        self._data_dir.mkdir(parents=True, exist_ok=True)
        super().__init__(
            rate_limit=rate_limit,
            timeout=timeout,
            max_retries=max_retries,
            cache_dir=cache_dir,
            cache_enabled=cache_enabled,
        )

    # ------------------------------------------------------------------
    # BaseAdapter interface
    # ------------------------------------------------------------------

    @property
    def source(self) -> DataSource:
        return DataSource.DEPMAP

    @property
    def base_url(self) -> str:
        return self._api_url

    async def connect(self) -> None:
        await self._ensure_client()
        logger.info("DepMapClient connected to %s (release %s)", self._api_url, self._release)

    async def disconnect(self) -> None:
        await self._close_client()
        logger.info("DepMapClient disconnected")

    async def health_check(self) -> bool:
        try:
            client = await self._ensure_client()
            resp = await client.get("/cell_line", params={"limit": 1})
            return resp.status_code == 200
        except Exception:
            logger.warning("DepMap health check failed", exc_info=True)
            return False

    # ------------------------------------------------------------------
    # Cell line queries
    # ------------------------------------------------------------------

    async def get_cell_lines(
        self,
        lineage: Optional[str] = None,
        primary_disease: Optional[str] = None,
        limit: int = 500,
    ) -> list[DepMapCellLine]:
        """Fetch cell line metadata, optionally filtered by lineage or disease."""
        params: dict[str, Any] = {"limit": limit}
        if lineage:
            params["lineage"] = lineage
        if primary_disease:
            params["primary_disease"] = primary_disease

        cache_key = CacheManager.make_key(
            "depmap", "cell_lines", lineage=lineage or "", disease=primary_disease or "", limit=limit
        )
        raw = await self._request("GET", "/cell_line", params=params, cache_key=cache_key)
        if not isinstance(raw, list):
            raw = raw.get("data", []) if isinstance(raw, dict) else []
        return [DepMapCellLine(**item) for item in raw]

    async def get_cell_line(self, depmap_id: str) -> DepMapCellLine:
        """Fetch metadata for a single cell line by DepMap ID."""
        cache_key = CacheManager.make_key("depmap", "cell_line", depmap_id=depmap_id)
        raw = await self._request("GET", f"/cell_line/{depmap_id}", cache_key=cache_key)
        return DepMapCellLine(**raw)

    async def search_cell_lines(self, query: str, limit: int = 100) -> list[DepMapCellLine]:
        """Search cell lines by name, alias, or disease keyword."""
        cache_key = CacheManager.make_key("depmap", "cell_line_search", q=query, limit=limit)
        raw = await self._request(
            "GET", "/cell_line/search", params={"q": query, "limit": limit}, cache_key=cache_key
        )
        if not isinstance(raw, list):
            raw = raw.get("data", []) if isinstance(raw, dict) else []
        return [DepMapCellLine(**item) for item in raw]

    # ------------------------------------------------------------------
    # Gene dependency queries
    # ------------------------------------------------------------------

    async def get_gene_dependencies(
        self,
        gene_symbol: str,
        screen_type: ScreenType = ScreenType.CRISPR,
        lineage: Optional[str] = None,
        limit: int = 1000,
    ) -> list[DepMapDependency]:
        """Fetch dependency scores for a gene across cell lines.

        Parameters
        ----------
        gene_symbol:
            HGNC gene symbol.
        screen_type:
            Filter for CRISPR (Chronos) or RNAi (DEMETER2) data.
        lineage:
            Optional lineage filter to restrict results.
        limit:
            Max records to return.
        """
        params: dict[str, Any] = {
            "gene": gene_symbol,
            "screen_type": screen_type.value,
            "limit": limit,
        }
        if lineage:
            params["lineage"] = lineage

        cache_key = CacheManager.make_key(
            "depmap", "dependency", gene=gene_symbol,
            screen=screen_type.value, lineage=lineage or "",
        )
        raw = await self._request("GET", "/gene_dependency", params=params, cache_key=cache_key)
        if not isinstance(raw, list):
            raw = raw.get("data", []) if isinstance(raw, dict) else []

        results: list[DepMapDependency] = []
        for item in raw:
            dep = DepMapDependency(
                gene_symbol=gene_symbol,
                entrez_id=item.get("entrez_id"),
                depmap_id=item.get("depmap_id", ""),
                cell_line_name=item.get("cell_line_name", ""),
                lineage=item.get("lineage", ""),
                screen_type=screen_type,
                dependency_score=float(item.get("dependency_score", item.get("gene_effect", 0.0))),
                dependency_probability=item.get("dependency_probability"),
                is_common_essential=bool(item.get("is_common_essential", False)),
                is_strongly_selective=bool(item.get("is_strongly_selective", False)),
            )
            results.append(dep)
        return results

    async def get_gene_effect(
        self,
        gene_symbol: str,
        depmap_ids: Optional[list[str]] = None,
        screen_type: ScreenType = ScreenType.CRISPR,
    ) -> list[DepMapGeneEffect]:
        """Fetch raw gene effect scores (Chronos/DEMETER2) for a gene."""
        params: dict[str, Any] = {
            "gene": gene_symbol,
            "screen_type": screen_type.value,
        }
        if depmap_ids:
            params["depmap_ids"] = ",".join(depmap_ids)

        cache_key = CacheManager.make_key(
            "depmap", "gene_effect", gene=gene_symbol, screen=screen_type.value,
            ids=hashlib.md5(",".join(depmap_ids or []).encode()).hexdigest()[:8],
        )
        raw = await self._request("GET", "/gene_effect", params=params, cache_key=cache_key)
        if not isinstance(raw, list):
            raw = raw.get("data", []) if isinstance(raw, dict) else []

        return [
            DepMapGeneEffect(
                gene_symbol=gene_symbol,
                entrez_id=item.get("entrez_id"),
                depmap_id=item.get("depmap_id", ""),
                cell_line_name=item.get("cell_line_name", ""),
                screen_type=screen_type,
                gene_effect=float(item.get("gene_effect", 0.0)),
                gene_effect_std=item.get("gene_effect_std"),
                is_dependency=float(item.get("gene_effect", 0.0)) < -0.5,
            )
            for item in raw
        ]

    # ------------------------------------------------------------------
    # Drug sensitivity queries
    # ------------------------------------------------------------------

    async def get_drug_sensitivity(
        self,
        drug_name: Optional[str] = None,
        depmap_id: Optional[str] = None,
        lineage: Optional[str] = None,
        limit: int = 500,
    ) -> list[DepMapDrugSensitivity]:
        """Fetch PRISM drug sensitivity data."""
        params: dict[str, Any] = {"limit": limit}
        if drug_name:
            params["drug_name"] = drug_name
        if depmap_id:
            params["depmap_id"] = depmap_id
        if lineage:
            params["lineage"] = lineage

        cache_key = CacheManager.make_key(
            "depmap", "drug_sensitivity",
            drug=drug_name or "", depmap=depmap_id or "", lineage=lineage or "",
        )
        raw = await self._request("GET", "/drug_sensitivity", params=params, cache_key=cache_key)
        if not isinstance(raw, list):
            raw = raw.get("data", []) if isinstance(raw, dict) else []

        return [
            DepMapDrugSensitivity(
                drug_name=item.get("drug_name", drug_name or ""),
                drug_id=item.get("drug_id"),
                depmap_id=item.get("depmap_id", ""),
                cell_line_name=item.get("cell_line_name", ""),
                lineage=item.get("lineage", ""),
                moa=item.get("moa", ""),
                target=item.get("target", ""),
                dose=item.get("dose"),
                ic50=item.get("ic50"),
                auc=item.get("auc"),
                ec50=item.get("ec50"),
                log2_fold_change=item.get("log2_fold_change"),
                sensitivity_score=item.get("sensitivity_score"),
                is_sensitive=bool(item.get("is_sensitive", False)),
            )
            for item in raw
        ]

    # ------------------------------------------------------------------
    # Dataset catalogue and download
    # ------------------------------------------------------------------

    async def list_datasets(self, release: Optional[str] = None) -> list[DepMapDataset]:
        """List available datasets for a DepMap release."""
        rel = release or self._release
        cache_key = CacheManager.make_key("depmap", "datasets", release=rel)
        raw = await self._request(
            "GET", "/downloads", params={"release": rel}, cache_key=cache_key,
        )
        if not isinstance(raw, list):
            raw = raw.get("data", []) if isinstance(raw, dict) else []

        return [
            DepMapDataset(
                dataset_id=item.get("dataset_id", item.get("fileName", "")),
                name=item.get("name", item.get("displayName", "")),
                file_name=item.get("fileName", ""),
                release=rel,
                description=item.get("description", ""),
                url=item.get("downloadUrl", ""),
                size_bytes=item.get("fileSize"),
                taiga_id=item.get("taigaId"),
            )
            for item in raw
        ]

    async def download_dataset(self, dataset: DepMapDataset) -> Path:
        """Download a dataset file to the local data directory.

        Returns the local file path. Skips download if file already exists.
        """
        local_path = self._data_dir / self._release / dataset.file_name
        if local_path.exists():
            logger.info("Dataset already cached: %s", local_path)
            return local_path

        if not dataset.url:
            raise AdapterError(
                f"No download URL for dataset {dataset.dataset_id}",
                details={"dataset": dataset.model_dump()},
            )

        local_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading DepMap dataset %s → %s", dataset.file_name, local_path)

        client = await self._ensure_client()
        async with client.stream("GET", dataset.url) as resp:
            if resp.status_code >= 400:
                raise APIResponseError(
                    source=self.source.value,
                    status_code=resp.status_code,
                    body=f"Failed to download {dataset.file_name}",
                )
            with open(local_path, "wb") as fh:
                async for chunk in resp.aiter_bytes(chunk_size=65_536):
                    fh.write(chunk)

        logger.info("Download complete: %s (%d bytes)", local_path, local_path.stat().st_size)
        return local_path
