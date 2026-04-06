"""
High-level PDC adapter for RareOncoGraph.

Wraps :class:`PDCClient` with convenience methods for querying proteomic
data by study/disease, retrieving protein expression, phosphoproteomic
data, and linking proteomic findings to genomic context.
"""

from __future__ import annotations

import logging
import statistics
from typing import Any, Optional, Sequence

from rareoncograph.adapters.preclinical.pdc.client import PDCClient
from rareoncograph.adapters.preclinical.pdc.models import (
    PDCPhosphosite,
    PDCProtein,
    PDCQuantification,
    PDCSample,
    PDCSearchResult,
    PDCStudy,
)
from rareoncograph.constants import DataSource
from rareoncograph.exceptions import AdapterError

logger = logging.getLogger(__name__)


class PDCAdapter:
    """High-level Proteomic Data Commons adapter.

    Provides convenience methods for querying proteomic studies by disease,
    protein expression analysis, phosphoproteomic data retrieval, and
    cross-study comparisons for rare cancer proteomic profiling.

    Parameters
    ----------
    client:
        Low-level :class:`PDCClient`. Created with defaults if ``None``.
    """

    def __init__(self, client: Optional[PDCClient] = None) -> None:
        self._client = client or PDCClient()
        self._study_cache: dict[str, PDCStudy] = {}

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def connect(self) -> None:
        await self._client.connect()

    async def disconnect(self) -> None:
        await self._client.disconnect()

    async def health_check(self) -> bool:
        return await self._client.health_check()

    # ------------------------------------------------------------------
    # Study queries
    # ------------------------------------------------------------------

    async def get_studies_for_disease(self, disease_type: str) -> list[PDCStudy]:
        """Find proteomic studies matching a disease type."""
        studies = await self._client.get_studies(disease_type=disease_type)
        for s in studies:
            self._study_cache[s.pdc_study_id] = s
        logger.info("Found %d PDC studies for disease: %s", len(studies), disease_type)
        return studies

    async def get_proteome_studies(self) -> list[PDCStudy]:
        """Get all proteome-level (non-phospho) studies."""
        return await self._client.get_studies(analytical_fraction="Proteome")

    async def get_phosphoproteome_studies(self) -> list[PDCStudy]:
        """Get all phosphoproteome studies."""
        return await self._client.get_studies(analytical_fraction="Phosphoproteome")

    async def get_study(self, pdc_study_id: str) -> PDCStudy:
        """Get study details by PDC study ID."""
        if pdc_study_id in self._study_cache:
            return self._study_cache[pdc_study_id]
        study = await self._client.get_study(pdc_study_id)
        self._study_cache[pdc_study_id] = study
        return study

    # ------------------------------------------------------------------
    # Protein expression
    # ------------------------------------------------------------------

    async def get_protein_expression(
        self,
        gene_symbol: str,
        pdc_study_id: Optional[str] = None,
    ) -> list[PDCProtein]:
        """Get protein-level expression data for a gene."""
        if pdc_study_id:
            return await self._client.get_proteins_by_study(
                pdc_study_id, gene_symbol=gene_symbol,
            )
        return await self._client.get_protein(gene_symbol)

    async def compare_protein_expression(
        self,
        gene_symbol: str,
        study_id_a: str,
        study_id_b: str,
    ) -> dict[str, Any]:
        """Compare protein expression between two studies."""
        proteins_a = await self._client.get_proteins_by_study(study_id_a, gene_symbol=gene_symbol)
        proteins_b = await self._client.get_proteins_by_study(study_id_b, gene_symbol=gene_symbol)

        ratios_a = [p.log2_ratio for p in proteins_a if p.log2_ratio is not None]
        ratios_b = [p.log2_ratio for p in proteins_b if p.log2_ratio is not None]

        def _ratio_stats(ratios: list[float]) -> dict[str, Any]:
            if not ratios:
                return {"mean": None, "median": None, "stdev": None, "n": 0}
            return {
                "mean": round(statistics.mean(ratios), 4),
                "median": round(statistics.median(ratios), 4),
                "stdev": round(statistics.stdev(ratios), 4) if len(ratios) > 1 else 0.0,
                "n": len(ratios),
            }

        study_a = await self.get_study(study_id_a)
        study_b = await self.get_study(study_id_b)

        return {
            "gene_symbol": gene_symbol,
            "study_a": {
                "pdc_study_id": study_id_a,
                "study_name": study_a.study_name,
                "disease_type": study_a.disease_type,
                **_ratio_stats(ratios_a),
            },
            "study_b": {
                "pdc_study_id": study_id_b,
                "study_name": study_b.study_name,
                "disease_type": study_b.disease_type,
                **_ratio_stats(ratios_b),
            },
        }

    async def get_differentially_expressed_proteins(
        self,
        pdc_study_id: str,
        fold_change_threshold: float = 1.5,
        top_n: int = 50,
    ) -> list[dict[str, Any]]:
        """Find proteins with high differential expression in a study."""
        proteins = await self._client.get_proteins_by_study(pdc_study_id, limit=5000)
        significant = [
            p for p in proteins
            if p.log2_ratio is not None and abs(p.log2_ratio) >= fold_change_threshold
        ]

        significant.sort(key=lambda p: abs(p.log2_ratio or 0), reverse=True)

        return [
            {
                "gene_symbol": p.gene_symbol,
                "log2_ratio": round(p.log2_ratio, 4) if p.log2_ratio is not None else None,
                "direction": "up" if (p.log2_ratio or 0) > 0 else "down",
                "spectral_count": p.spectral_count,
                "distinct_peptide": p.distinct_peptide,
                "proteins": p.proteins,
            }
            for p in significant[:top_n]
        ]

    # ------------------------------------------------------------------
    # Phosphoproteomic data
    # ------------------------------------------------------------------

    async def get_phosphoproteomic_data(
        self,
        pdc_study_id: str,
        gene_symbol: Optional[str] = None,
    ) -> list[PDCPhosphosite]:
        """Fetch phosphosite-level data for a study."""
        return await self._client.get_phosphosites(pdc_study_id, gene_symbol=gene_symbol)

    async def get_kinase_substrate_activity(
        self,
        pdc_study_id: str,
        kinase_gene: str,
    ) -> dict[str, Any]:
        """Estimate kinase activity from substrate phosphorylation levels."""
        phosphosites = await self._client.get_phosphosites(pdc_study_id)
        substrate_sites = [
            ps for ps in phosphosites if ps.kinase_substrate == kinase_gene
        ]

        if not substrate_sites:
            return {
                "kinase": kinase_gene,
                "study_id": pdc_study_id,
                "substrate_count": 0,
                "activity_score": None,
                "direction": "unknown",
            }

        ratios = [ps.log2_ratio for ps in substrate_sites if ps.log2_ratio is not None]
        if not ratios:
            return {
                "kinase": kinase_gene,
                "study_id": pdc_study_id,
                "substrate_count": len(substrate_sites),
                "activity_score": None,
                "direction": "unknown",
            }

        mean_ratio = statistics.mean(ratios)
        return {
            "kinase": kinase_gene,
            "study_id": pdc_study_id,
            "substrate_count": len(substrate_sites),
            "activity_score": round(mean_ratio, 4),
            "direction": "activated" if mean_ratio > 0 else "inhibited",
            "substrates": [
                {"site": ps.phosphosite, "log2_ratio": ps.log2_ratio}
                for ps in substrate_sites[:20]
            ],
        }

    # ------------------------------------------------------------------
    # Sample queries
    # ------------------------------------------------------------------

    async def get_samples(self, pdc_study_id: str) -> list[PDCSample]:
        """Get sample metadata for a study."""
        return await self._client.get_samples(pdc_study_id)

    async def get_sample_quantification(
        self,
        pdc_study_id: str,
        gene_symbol: str,
    ) -> list[PDCQuantification]:
        """Get per-sample quantification for a protein in a study."""
        return await self._client.get_quantification(
            pdc_study_id, gene_symbol=gene_symbol,
        )

    # ------------------------------------------------------------------
    # Comprehensive search
    # ------------------------------------------------------------------

    async def search(
        self,
        disease_type: Optional[str] = None,
        gene_symbol: Optional[str] = None,
    ) -> PDCSearchResult:
        """Comprehensive search across PDC studies and proteins."""
        studies: list[PDCStudy] = []
        proteins: list[PDCProtein] = []
        phosphosites: list[PDCPhosphosite] = []

        if disease_type:
            studies = await self.get_studies_for_disease(disease_type)

        if gene_symbol:
            proteins = await self._client.get_protein(gene_symbol)
            # Get phosphosite data from matched studies
            for study in studies[:5]:
                ps = await self._client.get_phosphosites(
                    study.pdc_study_id, gene_symbol=gene_symbol,
                )
                phosphosites.extend(ps)

        return PDCSearchResult(
            studies=studies,
            proteins=proteins,
            phosphosites=phosphosites,
            total_count=len(studies),
        )
