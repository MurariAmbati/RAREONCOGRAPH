"""
High-level CIViC adapter for RareOncoGraph.

Wraps :class:`CIViCClient` with convenience methods for fetching evidence
by gene, variant, disease, or therapy. Supports filtering by evidence
level / direction and returns canonical RareOncoGraph types.
"""

from __future__ import annotations

import logging
from typing import Optional, Sequence

from rareoncograph.adapters.evidence.civic.client import CIViCClient
from rareoncograph.adapters.evidence.civic.evidence_parser import CIViCEvidenceParser
from rareoncograph.adapters.evidence.civic.models import (
    CIViCAssertion,
    CIViCEvidenceItem,
    CIViCEvidenceLevel,
    CIViCEvidenceType,
    CIViCGene,
    CIViCVariant,
)
from rareoncograph.adapters.evidence.civic.transformers import (
    batch_transform_assertions,
    batch_transform_evidence_items,
    transform_assertion,
    transform_evidence_item,
)
from rareoncograph.constants import DataSource, EvidenceDirection
from rareoncograph.exceptions import AdapterError
from rareoncograph.types import EvidenceStatement, GeneSymbol

logger = logging.getLogger(__name__)


class CIViCAdapter:
    """High-level CIViC adapter for fetching and transforming evidence.

    Parameters
    ----------
    client:
        Low-level :class:`CIViCClient`.  Created with defaults if ``None``.
    """

    def __init__(self, client: Optional[CIViCClient] = None) -> None:
        self._client = client or CIViCClient()
        self._parser = CIViCEvidenceParser()
        self._gene_cache: dict[str, CIViCGene] = {}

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
    # Gene resolution
    # ------------------------------------------------------------------

    async def _resolve_gene(self, gene_symbol: str) -> Optional[CIViCGene]:
        """Look up a CIViC gene by symbol, caching results."""
        upper = gene_symbol.upper()
        if upper in self._gene_cache:
            return self._gene_cache[upper]

        genes = await self._client.batch_fetch_genes_by_symbols([upper])
        gene = genes.get(upper)
        if gene:
            self._gene_cache[upper] = gene
        return gene

    # ------------------------------------------------------------------
    # Evidence fetching
    # ------------------------------------------------------------------

    async def fetch_evidence_for_gene(
        self,
        gene_symbol: GeneSymbol,
        *,
        min_level: str = "E",
        evidence_types: Optional[Sequence[str]] = None,
        accepted_only: bool = True,
    ) -> list[EvidenceStatement]:
        """Fetch all evidence for a gene symbol, with optional filters.

        Parameters
        ----------
        gene_symbol:
            HGNC gene symbol (e.g. ``"BRAF"``).
        min_level:
            Minimum CIViC evidence level (A is strongest).
        evidence_types:
            Optional list of evidence types to include.
        accepted_only:
            Whether to include only accepted evidence items.
        """
        gene = await self._resolve_gene(gene_symbol)
        if not gene:
            logger.info("Gene %s not found in CIViC", gene_symbol)
            return []

        variants = await self._client.fetch_variants_for_gene(gene.id)
        all_evidence: list[CIViCEvidenceItem] = []

        for variant in variants:
            mp_id = variant.single_variant_molecular_profile_id
            if mp_id is None:
                continue
            items = await self._client.fetch_evidence_items(
                molecular_profile_id=mp_id,
                status="accepted" if accepted_only else "",
            )
            all_evidence.extend(items)

        parsed = self._parser.parse_evidence_items(all_evidence, gene_name=gene.name)
        parsed = self._parser.filter_by_level(parsed, min_level)
        if evidence_types:
            parsed = self._parser.filter_by_type(parsed, evidence_types)

        from rareoncograph.adapters.evidence.civic.transformers import transform_parsed_to_evidence
        return [transform_parsed_to_evidence(p) for p in parsed]

    async def fetch_evidence_for_variant(
        self,
        gene_symbol: GeneSymbol,
        variant_name: str,
        *,
        min_level: str = "E",
        accepted_only: bool = True,
    ) -> list[EvidenceStatement]:
        """Fetch evidence for a specific gene + variant combination."""
        gene = await self._resolve_gene(gene_symbol)
        if not gene:
            return []

        variants = await self._client.fetch_variants_for_gene(gene.id)
        target_variant: Optional[CIViCVariant] = None
        variant_lower = variant_name.lower()
        for v in variants:
            if v.name.lower() == variant_lower or v.full_name.lower() == variant_lower:
                target_variant = v
                break

        if not target_variant:
            logger.info("Variant %s not found for gene %s in CIViC", variant_name, gene_symbol)
            return []

        mp_id = target_variant.single_variant_molecular_profile_id
        if mp_id is None:
            return []

        items = await self._client.fetch_evidence_items(
            molecular_profile_id=mp_id,
            status="accepted" if accepted_only else "",
        )
        parsed = self._parser.parse_evidence_items(
            items, gene_name=gene.name, variant_name=target_variant.name,
        )
        parsed = self._parser.filter_by_level(parsed, min_level)

        from rareoncograph.adapters.evidence.civic.transformers import transform_parsed_to_evidence
        return [transform_parsed_to_evidence(p) for p in parsed]

    async def fetch_assertions(
        self,
        *,
        disease_name: Optional[str] = None,
    ) -> list[EvidenceStatement]:
        """Fetch CIViC assertions, optionally filtered by disease."""
        raw_assertions = await self._client.fetch_assertions()
        if disease_name:
            lower = disease_name.lower()
            raw_assertions = [
                a for a in raw_assertions
                if a.disease and lower in a.disease.name.lower()
            ]
        return batch_transform_assertions(raw_assertions)

    async def fetch_by_disease(
        self,
        disease_name: str,
        *,
        min_level: str = "E",
        accepted_only: bool = True,
    ) -> list[EvidenceStatement]:
        """Fetch all evidence items matching a disease name."""
        items = await self._client.fetch_evidence_items(
            disease_name=disease_name,
            status="accepted" if accepted_only else "",
        )
        parsed = self._parser.parse_evidence_items(items)
        parsed = self._parser.filter_by_level(parsed, min_level)

        from rareoncograph.adapters.evidence.civic.transformers import transform_parsed_to_evidence
        return [transform_parsed_to_evidence(p) for p in parsed]

    async def fetch_therapies(
        self,
        gene_symbol: GeneSymbol,
        *,
        min_level: str = "C",
    ) -> dict[str, list[EvidenceStatement]]:
        """Fetch predictive evidence grouped by therapy name.

        Returns a dict mapping therapy name → evidence statements.
        """
        evidence = await self.fetch_evidence_for_gene(
            gene_symbol,
            min_level=min_level,
            evidence_types=["Predictive"],
        )
        therapy_map: dict[str, list[EvidenceStatement]] = {}
        for stmt in evidence:
            for drug in stmt.drugs:
                therapy_map.setdefault(drug, []).append(stmt)
        return therapy_map
