"""
Cancer Cell Line Encyclopedia (CCLE) data client.

Async client for fetching CCLE cell line metadata, mutation profiles,
gene expression data, and drug sensitivity. CCLE data is hosted via
the DepMap Portal API infrastructure.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Sequence

from rareoncograph.adapters.base import BaseAdapter
from rareoncograph.adapters.cache_manager import CacheManager
from rareoncograph.adapters.preclinical.ccle.models import (
    CCLECellLine,
    CCLEDrugResponse,
    CCLEExpression,
    CCLEExpressionProfile,
    CCLEMutation,
    CCLEMutationProfile,
    ExpressionUnit,
)
from rareoncograph.constants import DataSource
from rareoncograph.exceptions import AdapterError

logger = logging.getLogger(__name__)

_DEFAULT_CCLE_URL = "https://depmap.org/portal/api"


class CCLEClient(BaseAdapter):
    """Async client for Cancer Cell Line Encyclopedia data.

    CCLE data is accessed through the DepMap Portal API, which hosts
    mutation profiles, expression data, and drug sensitivity measurements
    for >1,800 cell lines.

    Parameters
    ----------
    api_url:
        Base URL for the DepMap/CCLE API.
    rate_limit:
        Max requests per second.
    timeout:
        HTTP timeout in seconds.
    max_retries:
        Number of retry attempts on transient failures.
    """

    def __init__(
        self,
        api_url: str = _DEFAULT_CCLE_URL,
        rate_limit: float = 5.0,
        timeout: float = 60.0,
        max_retries: int = 3,
        cache_dir: str = "cache/adapters",
        cache_enabled: bool = True,
    ) -> None:
        self._api_url = api_url.rstrip("/")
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
        return DataSource.CCLE

    @property
    def base_url(self) -> str:
        return self._api_url

    async def connect(self) -> None:
        await self._ensure_client()
        logger.info("CCLEClient connected to %s", self._api_url)

    async def disconnect(self) -> None:
        await self._close_client()
        logger.info("CCLEClient disconnected")

    async def health_check(self) -> bool:
        try:
            client = await self._ensure_client()
            resp = await client.get("/cell_line", params={"limit": 1})
            return resp.status_code == 200
        except Exception:
            logger.warning("CCLE health check failed", exc_info=True)
            return False

    # ------------------------------------------------------------------
    # Cell line metadata
    # ------------------------------------------------------------------

    async def get_cell_lines(
        self,
        lineage: Optional[str] = None,
        primary_disease: Optional[str] = None,
        limit: int = 500,
    ) -> list[CCLECellLine]:
        """Fetch CCLE cell line metadata, optionally filtered by lineage or disease."""
        params: dict[str, Any] = {"limit": limit}
        if lineage:
            params["lineage"] = lineage
        if primary_disease:
            params["primary_disease"] = primary_disease

        cache_key = CacheManager.make_key(
            "ccle", "cell_lines", lineage=lineage or "", disease=primary_disease or "",
        )
        raw = await self._request("GET", "/cell_line", params=params, cache_key=cache_key)
        if not isinstance(raw, list):
            raw = raw.get("data", []) if isinstance(raw, dict) else []

        results: list[CCLECellLine] = []
        for item in raw:
            cl = CCLECellLine(
                depmap_id=item.get("depmap_id", item.get("depmapId", "")),
                cell_line_name=item.get("cell_line_name", item.get("cellLineName", "")),
                stripped_name=item.get("stripped_cell_line_name", ""),
                ccle_name=item.get("ccle_name", item.get("ccleName")),
                lineage=item.get("lineage", ""),
                lineage_subtype=item.get("lineage_subtype", ""),
                primary_disease=item.get("primary_disease", ""),
                disease_subtype=item.get("disease_subtype", ""),
                oncotree_code=item.get("oncotree_code"),
                oncotree_lineage=item.get("oncotree_lineage"),
                culture_type=item.get("culture_type"),
                sample_collection_site=item.get("sample_collection_site"),
                sex=item.get("sex"),
                age=item.get("age"),
                cosmic_id=item.get("cosmic_id"),
                cellosaurus_id=item.get("cellosaurus_id"),
                rrid=item.get("rrid"),
            )
            results.append(cl)
        return results

    async def get_cell_line(self, depmap_id: str) -> CCLECellLine:
        """Fetch metadata for a single cell line."""
        cache_key = CacheManager.make_key("ccle", "cell_line", depmap_id=depmap_id)
        raw = await self._request("GET", f"/cell_line/{depmap_id}", cache_key=cache_key)
        return CCLECellLine(
            depmap_id=raw.get("depmap_id", depmap_id),
            cell_line_name=raw.get("cell_line_name", ""),
            stripped_name=raw.get("stripped_cell_line_name", ""),
            ccle_name=raw.get("ccle_name"),
            lineage=raw.get("lineage", ""),
            lineage_subtype=raw.get("lineage_subtype", ""),
            primary_disease=raw.get("primary_disease", ""),
            disease_subtype=raw.get("disease_subtype", ""),
            oncotree_code=raw.get("oncotree_code"),
        )

    # ------------------------------------------------------------------
    # Mutation data
    # ------------------------------------------------------------------

    async def get_mutations(
        self,
        depmap_id: Optional[str] = None,
        gene_symbol: Optional[str] = None,
        limit: int = 1000,
    ) -> list[CCLEMutation]:
        """Fetch somatic mutations, optionally filtered by cell line or gene."""
        params: dict[str, Any] = {"limit": limit}
        if depmap_id:
            params["depmap_id"] = depmap_id
        if gene_symbol:
            params["gene"] = gene_symbol

        cache_key = CacheManager.make_key(
            "ccle", "mutations", depmap=depmap_id or "", gene=gene_symbol or "",
        )
        raw = await self._request("GET", "/mutations", params=params, cache_key=cache_key)
        if not isinstance(raw, list):
            raw = raw.get("data", []) if isinstance(raw, dict) else []

        return [
            CCLEMutation(
                depmap_id=item.get("depmap_id", ""),
                cell_line_name=item.get("cell_line_name", ""),
                gene_symbol=item.get("gene", item.get("hugo_symbol", "")),
                entrez_id=item.get("entrez_id"),
                protein_change=item.get("protein_change"),
                variant_classification=item.get("variant_classification"),
                variant_type=item.get("variant_type"),
                chromosome=item.get("chromosome"),
                start_position=item.get("start_position"),
                end_position=item.get("end_position"),
                reference_allele=item.get("reference_allele"),
                alternate_allele=item.get("alternate_allele"),
                is_cosmic_hotspot=bool(item.get("is_cosmic_hotspot", False)),
                is_tcga_hotspot=bool(item.get("is_tcga_hotspot", False)),
                is_likely_lof=bool(item.get("is_likely_lof", False)),
                is_likely_gof=bool(item.get("is_likely_gof", False)),
                is_driver=item.get("is_driver"),
                allele_frequency=item.get("allele_frequency"),
            )
            for item in raw
        ]

    async def get_mutation_profile(self, depmap_id: str) -> CCLEMutationProfile:
        """Get the complete mutation profile for a cell line."""
        mutations = await self.get_mutations(depmap_id=depmap_id, limit=5000)
        driver_count = sum(1 for m in mutations if m.is_driver)
        genes = sorted({m.gene_symbol for m in mutations if m.gene_symbol})
        cell_lines = await self.get_cell_lines()
        cl_name = ""
        lineage = ""
        for cl in cell_lines:
            if cl.depmap_id == depmap_id:
                cl_name = cl.cell_line_name
                lineage = cl.lineage
                break
        return CCLEMutationProfile(
            depmap_id=depmap_id,
            cell_line_name=cl_name,
            lineage=lineage,
            mutations=mutations,
            total_mutations=len(mutations),
            driver_mutations=driver_count,
            genes_mutated=genes,
        )

    # ------------------------------------------------------------------
    # Expression data
    # ------------------------------------------------------------------

    async def get_expression(
        self,
        depmap_id: Optional[str] = None,
        gene_symbol: Optional[str] = None,
        limit: int = 1000,
    ) -> list[CCLEExpression]:
        """Fetch gene expression data."""
        params: dict[str, Any] = {"limit": limit}
        if depmap_id:
            params["depmap_id"] = depmap_id
        if gene_symbol:
            params["gene"] = gene_symbol

        cache_key = CacheManager.make_key(
            "ccle", "expression", depmap=depmap_id or "", gene=gene_symbol or "",
        )
        raw = await self._request("GET", "/expression", params=params, cache_key=cache_key)
        if not isinstance(raw, list):
            raw = raw.get("data", []) if isinstance(raw, dict) else []

        return [
            CCLEExpression(
                depmap_id=item.get("depmap_id", ""),
                cell_line_name=item.get("cell_line_name", ""),
                gene_symbol=item.get("gene", ""),
                entrez_id=item.get("entrez_id"),
                ensembl_id=item.get("ensembl_id"),
                expression_value=float(item.get("expression", item.get("tpm", 0.0))),
                unit=ExpressionUnit.LOG2_TPM,
            )
            for item in raw
        ]

    async def get_expression_profile(self, depmap_id: str) -> CCLEExpressionProfile:
        """Get the complete expression profile for a cell line."""
        expressions = await self.get_expression(depmap_id=depmap_id, limit=25000)
        genes = [e.gene_symbol for e in expressions]
        values = [e.expression_value for e in expressions]
        return CCLEExpressionProfile(
            depmap_id=depmap_id,
            genes=genes,
            values=values,
            unit=ExpressionUnit.LOG2_TPM,
        )

    # ------------------------------------------------------------------
    # Drug response data
    # ------------------------------------------------------------------

    async def get_drug_responses(
        self,
        depmap_id: Optional[str] = None,
        drug_name: Optional[str] = None,
        lineage: Optional[str] = None,
        limit: int = 500,
    ) -> list[CCLEDrugResponse]:
        """Fetch drug response / sensitivity data."""
        params: dict[str, Any] = {"limit": limit}
        if depmap_id:
            params["depmap_id"] = depmap_id
        if drug_name:
            params["drug_name"] = drug_name
        if lineage:
            params["lineage"] = lineage

        cache_key = CacheManager.make_key(
            "ccle", "drug_response", depmap=depmap_id or "",
            drug=drug_name or "", lineage=lineage or "",
        )
        raw = await self._request("GET", "/drug_sensitivity", params=params, cache_key=cache_key)
        if not isinstance(raw, list):
            raw = raw.get("data", []) if isinstance(raw, dict) else []

        return [
            CCLEDrugResponse(
                depmap_id=item.get("depmap_id", ""),
                cell_line_name=item.get("cell_line_name", ""),
                lineage=item.get("lineage", ""),
                drug_name=item.get("drug_name", ""),
                drug_id=item.get("drug_id"),
                moa=item.get("moa", ""),
                target=item.get("target", ""),
                ic50=item.get("ic50"),
                auc=item.get("auc"),
                ec50=item.get("ec50"),
                is_sensitive=bool(item.get("is_sensitive", False)),
            )
            for item in raw
        ]
