"""
Proteomic Data Commons (PDC) GraphQL API client.

Async client for the PDC GraphQL API (pdc.cancer.gov/graphql). Queries
proteomic studies, protein expression, phosphoproteomic data, spectral
counts, and quantitative measurements.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from rareoncograph.adapters.base import BaseAdapter
from rareoncograph.adapters.cache_manager import CacheManager
from rareoncograph.adapters.preclinical.pdc.models import (
    PDCPhosphosite,
    PDCProtein,
    PDCQuantification,
    PDCSample,
    PDCStudy,
)
from rareoncograph.constants import DataSource
from rareoncograph.exceptions import AdapterError, APIResponseError

logger = logging.getLogger(__name__)

_DEFAULT_PDC_URL = "https://pdc.cancer.gov/graphql"

# ── GraphQL query fragments ────────────────────────────────────────────────

_STUDY_FIELDS = """
    study_id
    pdc_study_id
    study_submitter_id
    study_name
    program_name
    project_name
    disease_type
    primary_site
    analytical_fraction
    experiment_type
    cases_count
    aliquots_count
    study_description
    embargo_date
"""

_PROTEIN_FIELDS = """
    gene_symbol
    ncbi_gene_id
    authority
    description
    organism
    chromosome
    locus
    proteins
    assays
    spectral_count
    distinct_peptide
    unshared_peptide
    log2_ratio
"""

_SAMPLE_FIELDS = """
    sample_id
    aliquot_id
    case_id
    sample_submitter_id
    sample_type
    disease_type
    primary_site
    tissue_or_organ_of_origin
    tumor_grade
    tumor_stage
"""

_PHOSPHO_FIELDS = """
    gene_symbol
    phosphosite
    peptide
    log2_ratio
"""

_QUANT_FIELDS = """
    study_id
    sample_id
    aliquot_id
    gene_symbol
    protein_accession
    log2_ratio
    unshared_log2_ratio
    unshared_precursor_area
    precursor_area
    spectral_count
    distinct_peptide
"""


class PDCClient(BaseAdapter):
    """Async client for the Proteomic Data Commons (PDC) GraphQL API.

    Parameters
    ----------
    graphql_url:
        Full URL for the PDC GraphQL endpoint.
    rate_limit:
        Max requests per second.
    timeout:
        HTTP timeout in seconds.
    max_retries:
        Number of retry attempts on transient failures.
    """

    def __init__(
        self,
        graphql_url: str = _DEFAULT_PDC_URL,
        rate_limit: float = 5.0,
        timeout: float = 60.0,
        max_retries: int = 3,
        cache_dir: str = "cache/adapters",
        cache_enabled: bool = True,
    ) -> None:
        self._graphql_url = graphql_url.rstrip("/")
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
        return DataSource.PDC

    @property
    def base_url(self) -> str:
        return self._graphql_url

    async def connect(self) -> None:
        await self._ensure_client()
        logger.info("PDCClient connected to %s", self._graphql_url)

    async def disconnect(self) -> None:
        await self._close_client()
        logger.info("PDCClient disconnected")

    async def health_check(self) -> bool:
        try:
            result = await self._graphql_query(
                "{ uiPdcStudies { study_id } }", cache_key=None,
            )
            return bool(result)
        except Exception:
            logger.warning("PDC health check failed", exc_info=True)
            return False

    # ------------------------------------------------------------------
    # GraphQL transport
    # ------------------------------------------------------------------

    async def _graphql_query(
        self,
        query: str,
        variables: Optional[dict[str, Any]] = None,
        cache_key: Optional[str] = None,
    ) -> dict[str, Any]:
        """Execute a GraphQL query against the PDC endpoint."""
        body: dict[str, Any] = {"query": query}
        if variables:
            body["variables"] = variables

        raw = await self._request(
            "POST", "", json_body=body, cache_key=cache_key,
        )

        if isinstance(raw, dict) and "errors" in raw:
            errors = raw["errors"]
            msg = "; ".join(e.get("message", str(e)) for e in errors[:3])
            raise APIResponseError(source=self.source.value, status_code=400, body=msg)

        if isinstance(raw, dict):
            return raw.get("data", raw)
        return {}

    # ------------------------------------------------------------------
    # Studies
    # ------------------------------------------------------------------

    async def get_studies(
        self,
        disease_type: Optional[str] = None,
        analytical_fraction: Optional[str] = None,
    ) -> list[PDCStudy]:
        """Fetch proteomic studies, optionally filtered by disease or fraction."""
        query = f"""
        query {{
            uiPdcStudies {{
                {_STUDY_FIELDS}
            }}
        }}
        """
        cache_key = CacheManager.make_key(
            "pdc", "studies", disease=disease_type or "", fraction=analytical_fraction or "",
        )
        data = await self._graphql_query(query, cache_key=cache_key)
        raw_studies = data.get("uiPdcStudies", [])
        if not isinstance(raw_studies, list):
            return []

        studies = [PDCStudy(**s) for s in raw_studies]

        if disease_type:
            dt_lower = disease_type.lower()
            studies = [s for s in studies if dt_lower in s.disease_type.lower()]
        if analytical_fraction:
            af_lower = analytical_fraction.lower()
            studies = [s for s in studies if af_lower in s.analytical_fraction.lower()]

        return studies

    async def get_study(self, pdc_study_id: str) -> PDCStudy:
        """Fetch a single study by PDC study ID."""
        query = f"""
        query {{
            study(pdc_study_id: "{pdc_study_id}") {{
                {_STUDY_FIELDS}
            }}
        }}
        """
        cache_key = CacheManager.make_key("pdc", "study", id=pdc_study_id)
        data = await self._graphql_query(query, cache_key=cache_key)
        raw = data.get("study", {})
        if isinstance(raw, list):
            raw = raw[0] if raw else {}
        return PDCStudy(**raw)

    # ------------------------------------------------------------------
    # Protein expression
    # ------------------------------------------------------------------

    async def get_proteins_by_study(
        self,
        pdc_study_id: str,
        gene_symbol: Optional[str] = None,
        offset: int = 0,
        limit: int = 500,
    ) -> list[PDCProtein]:
        """Fetch protein-level quantification for a study."""
        gene_filter = f', gene_name: "{gene_symbol}"' if gene_symbol else ""
        query = f"""
        query {{
            quantDataMatrix(
                pdc_study_id: "{pdc_study_id}"
                data_type: "log2_ratio"
                {gene_filter}
            ) {{
                {_PROTEIN_FIELDS}
            }}
        }}
        """
        cache_key = CacheManager.make_key(
            "pdc", "proteins", study=pdc_study_id, gene=gene_symbol or "",
        )
        data = await self._graphql_query(query, cache_key=cache_key)
        raw_proteins = data.get("quantDataMatrix", [])
        if not isinstance(raw_proteins, list):
            return []
        return [PDCProtein(**p) for p in raw_proteins[offset : offset + limit]]

    async def get_protein(
        self,
        gene_symbol: str,
        pdc_study_id: Optional[str] = None,
    ) -> list[PDCProtein]:
        """Fetch protein data by gene symbol across studies."""
        study_filter = f', pdc_study_id: "{pdc_study_id}"' if pdc_study_id else ""
        query = f"""
        query {{
            quantDataMatrix(
                gene_name: "{gene_symbol}"
                data_type: "log2_ratio"
                {study_filter}
            ) {{
                {_PROTEIN_FIELDS}
            }}
        }}
        """
        cache_key = CacheManager.make_key(
            "pdc", "protein", gene=gene_symbol, study=pdc_study_id or "",
        )
        data = await self._graphql_query(query, cache_key=cache_key)
        raw = data.get("quantDataMatrix", [])
        if not isinstance(raw, list):
            return []
        return [PDCProtein(**p) for p in raw]

    # ------------------------------------------------------------------
    # Phosphoproteomic data
    # ------------------------------------------------------------------

    async def get_phosphosites(
        self,
        pdc_study_id: str,
        gene_symbol: Optional[str] = None,
        limit: int = 500,
    ) -> list[PDCPhosphosite]:
        """Fetch phosphosite-level data for a study."""
        gene_filter = f', gene_name: "{gene_symbol}"' if gene_symbol else ""
        query = f"""
        query {{
            phosphosite(
                pdc_study_id: "{pdc_study_id}"
                {gene_filter}
            ) {{
                {_PHOSPHO_FIELDS}
            }}
        }}
        """
        cache_key = CacheManager.make_key(
            "pdc", "phospho", study=pdc_study_id, gene=gene_symbol or "",
        )
        data = await self._graphql_query(query, cache_key=cache_key)
        raw = data.get("phosphosite", [])
        if not isinstance(raw, list):
            return []
        return [
            PDCPhosphosite(
                gene_symbol=p.get("gene_symbol", ""),
                phosphosite=p.get("phosphosite", ""),
                peptide=p.get("peptide", ""),
                log2_ratio=p.get("log2_ratio"),
                study_id=pdc_study_id,
            )
            for p in raw[:limit]
        ]

    # ------------------------------------------------------------------
    # Samples
    # ------------------------------------------------------------------

    async def get_samples(
        self,
        pdc_study_id: str,
        limit: int = 500,
    ) -> list[PDCSample]:
        """Fetch sample metadata for a study."""
        query = f"""
        query {{
            biospecimenPerStudy(pdc_study_id: "{pdc_study_id}") {{
                {_SAMPLE_FIELDS}
            }}
        }}
        """
        cache_key = CacheManager.make_key("pdc", "samples", study=pdc_study_id)
        data = await self._graphql_query(query, cache_key=cache_key)
        raw = data.get("biospecimenPerStudy", [])
        if not isinstance(raw, list):
            return []
        return [PDCSample(**s, study_id=pdc_study_id) for s in raw[:limit]]

    # ------------------------------------------------------------------
    # Per-sample quantification
    # ------------------------------------------------------------------

    async def get_quantification(
        self,
        pdc_study_id: str,
        gene_symbol: Optional[str] = None,
        sample_id: Optional[str] = None,
        analytical_fraction: str = "Proteome",
        limit: int = 1000,
    ) -> list[PDCQuantification]:
        """Fetch per-sample protein quantification data."""
        filters = [f'pdc_study_id: "{pdc_study_id}"']
        if gene_symbol:
            filters.append(f'gene_name: "{gene_symbol}"')

        filter_str = ", ".join(filters)
        query = f"""
        query {{
            quantDataMatrix({filter_str}, data_type: "log2_ratio") {{
                {_QUANT_FIELDS}
            }}
        }}
        """
        cache_key = CacheManager.make_key(
            "pdc", "quant", study=pdc_study_id, gene=gene_symbol or "",
            sample=sample_id or "", fraction=analytical_fraction,
        )
        data = await self._graphql_query(query, cache_key=cache_key)
        raw = data.get("quantDataMatrix", [])
        if not isinstance(raw, list):
            return []

        results = [
            PDCQuantification(**q, analytical_fraction=analytical_fraction)
            for q in raw[:limit]
        ]

        if sample_id:
            results = [q for q in results if q.sample_id == sample_id]

        return results
