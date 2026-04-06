"""
Cell line mapper for RareOncoGraph.

Maps CCLE/DepMap cell lines to RareOncoGraph disease identities using:
  - OncoTree code matching
  - NCIt code matching
  - Lineage / tissue-of-origin matching
  - Cellosaurus cross-reference system for external database lookups
"""

from __future__ import annotations

import logging
import re
from typing import Any, Optional, Sequence

from rareoncograph.adapters.preclinical.ccle.models import CCLECellLine
from rareoncograph.adapters.preclinical.depmap.models import DepMapCellLine
from rareoncograph.adapters.preclinical.utils import normalize_cell_line_name, normalize_lineage
from rareoncograph.types import DiseaseIdentity, OntologyMapping

logger = logging.getLogger(__name__)

# Mapping from DepMap lineage names to OncoTree tissue codes
_LINEAGE_TO_ONCOTREE: dict[str, str] = {
    "lung": "LUNG",
    "lung_nsclc": "NSCLC",
    "lung_small_cell": "SCLC",
    "breast": "BREAST",
    "colorectal": "BOWEL",
    "skin": "SKIN",
    "ovary": "OVARY",
    "haematopoietic_and_lymphoid": "BLOOD",
    "kidney": "KIDNEY",
    "cns": "BRAIN",
    "central_nervous_system": "BRAIN",
    "bone": "BONE",
    "soft_tissue": "SOFT_TISSUE",
    "pancreas": "PANCREAS",
    "liver": "LIVER",
    "endometrium": "UTERUS",
    "upper_aerodigestive": "HEAD_NECK",
    "urinary_tract": "BLADDER",
    "stomach": "STOMACH",
    "thyroid": "THYROID",
    "bile_duct": "BILIARY_TRACT",
    "peripheral_nervous_system": "PNS",
    "prostate": "PROSTATE",
    "esophagus": "ESOPHAGUS",
    "cervix": "CERVIX",
    "mesothelioma": "PLEURM",
    "eye": "EYE",
    "adrenal": "ADRENAL_GLAND",
    "fibroblast": "SOFT_TISSUE",
    "pleura": "PLEURM",
    "vulva": "VULVA",
    "ampulla_of_vater": "AMPULLA_OF_VATER",
    "testis": "TESTIS",
}

# Known Cellosaurus accession prefix
_CVCL_PATTERN = re.compile(r"^CVCL_[A-Za-z0-9]+$")


class CellLineMapping:
    """Result of mapping a cell line to a disease identity."""

    def __init__(
        self,
        cell_line_id: str,
        cell_line_name: str,
        disease_identity: Optional[DiseaseIdentity],
        confidence: float,
        mapping_method: str,
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        self.cell_line_id = cell_line_id
        self.cell_line_name = cell_line_name
        self.disease_identity = disease_identity
        self.confidence = confidence
        self.mapping_method = mapping_method
        self.details = details or {}


class CellLineMapper:
    """Map CCLE / DepMap cell lines to RareOncoGraph disease identities.

    Resolves cell lines to unified disease identities using multiple
    strategies: OncoTree code matching, NCIt code, lineage matching,
    and Cellosaurus cross-referencing.

    Parameters
    ----------
    disease_lookup:
        A callable that accepts an oncotree_code or disease name and returns
        a :class:`DiseaseIdentity` or None. Typically provided by the
        ontology unifier subsystem.
    cellosaurus_lookup:
        Optional callable for Cellosaurus ID resolution. Accepts a
        Cellosaurus accession and returns cross-reference metadata.
    """

    def __init__(
        self,
        disease_lookup: Optional[Any] = None,
        cellosaurus_lookup: Optional[Any] = None,
    ) -> None:
        self._disease_lookup = disease_lookup
        self._cellosaurus_lookup = cellosaurus_lookup
        self._cache: dict[str, CellLineMapping] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def map_cell_line(
        self,
        cell_line: CCLECellLine | DepMapCellLine,
    ) -> CellLineMapping:
        """Map a single cell line to a disease identity.

        Tries mapping strategies in order of decreasing confidence:
        1. OncoTree code (highest confidence)
        2. NCIt/Cellosaurus cross-reference
        3. Lineage + disease subtype matching
        4. Lineage-only matching (lowest confidence)
        """
        cell_id = cell_line.depmap_id
        if cell_id in self._cache:
            return self._cache[cell_id]

        cell_name = self._get_cell_line_name(cell_line)

        # Strategy 1: OncoTree code
        mapping = await self._map_by_oncotree(cell_line)
        if mapping:
            self._cache[cell_id] = mapping
            return mapping

        # Strategy 2: Cellosaurus cross-reference
        mapping = await self._map_by_cellosaurus(cell_line)
        if mapping:
            self._cache[cell_id] = mapping
            return mapping

        # Strategy 3: Disease + lineage subtype matching
        mapping = await self._map_by_disease_name(cell_line)
        if mapping:
            self._cache[cell_id] = mapping
            return mapping

        # Strategy 4: Lineage-only fallback
        mapping = await self._map_by_lineage(cell_line)
        if mapping:
            self._cache[cell_id] = mapping
            return mapping

        # No mapping found
        result = CellLineMapping(
            cell_line_id=cell_id,
            cell_line_name=cell_name,
            disease_identity=None,
            confidence=0.0,
            mapping_method="none",
        )
        self._cache[cell_id] = result
        return result

    async def map_cell_lines(
        self,
        cell_lines: Sequence[CCLECellLine | DepMapCellLine],
    ) -> list[CellLineMapping]:
        """Map a batch of cell lines to disease identities."""
        results: list[CellLineMapping] = []
        mapped = 0
        for cl in cell_lines:
            mapping = await self.map_cell_line(cl)
            results.append(mapping)
            if mapping.disease_identity is not None:
                mapped += 1

        logger.info(
            "Mapped %d / %d cell lines to disease identities",
            mapped, len(cell_lines),
        )
        return results

    def get_mapping_stats(self) -> dict[str, Any]:
        """Return statistics on cached cell line mappings."""
        total = len(self._cache)
        methods: dict[str, int] = {}
        confidences: list[float] = []
        unmapped = 0

        for m in self._cache.values():
            methods[m.mapping_method] = methods.get(m.mapping_method, 0) + 1
            confidences.append(m.confidence)
            if m.disease_identity is None:
                unmapped += 1

        return {
            "total_cached": total,
            "mapped": total - unmapped,
            "unmapped": unmapped,
            "methods": methods,
            "mean_confidence": round(sum(confidences) / len(confidences), 3) if confidences else 0.0,
        }

    # ------------------------------------------------------------------
    # Mapping strategies
    # ------------------------------------------------------------------

    async def _map_by_oncotree(
        self,
        cell_line: CCLECellLine | DepMapCellLine,
    ) -> Optional[CellLineMapping]:
        """Try to map using the OncoTree code assigned to the cell line."""
        oncotree_code = cell_line.oncotree_code
        if not oncotree_code or not self._disease_lookup:
            return None

        identity = await self._resolve_disease(oncotree_code=oncotree_code)
        if identity is None:
            return None

        return CellLineMapping(
            cell_line_id=cell_line.depmap_id,
            cell_line_name=self._get_cell_line_name(cell_line),
            disease_identity=identity,
            confidence=0.95,
            mapping_method="oncotree_code",
            details={"oncotree_code": oncotree_code},
        )

    async def _map_by_cellosaurus(
        self,
        cell_line: CCLECellLine | DepMapCellLine,
    ) -> Optional[CellLineMapping]:
        """Try to map using Cellosaurus cross-references."""
        cellosaurus_id = getattr(cell_line, "cellosaurus_id", None)
        if not cellosaurus_id or not self._cellosaurus_lookup:
            return None
        if not _CVCL_PATTERN.match(cellosaurus_id):
            return None

        try:
            xrefs = await self._cellosaurus_lookup(cellosaurus_id)
            if not xrefs:
                return None

            ncit_code = xrefs.get("ncit_code")
            oncotree_code = xrefs.get("oncotree_code")
            disease_name = xrefs.get("disease_name")

            identity = None
            if oncotree_code:
                identity = await self._resolve_disease(oncotree_code=oncotree_code)
            if identity is None and ncit_code:
                identity = await self._resolve_disease(disease_name=disease_name)

            if identity:
                return CellLineMapping(
                    cell_line_id=cell_line.depmap_id,
                    cell_line_name=self._get_cell_line_name(cell_line),
                    disease_identity=identity,
                    confidence=0.85,
                    mapping_method="cellosaurus",
                    details={"cellosaurus_id": cellosaurus_id, "xrefs": xrefs},
                )
        except Exception:
            logger.debug("Cellosaurus lookup failed for %s", cellosaurus_id, exc_info=True)

        return None

    async def _map_by_disease_name(
        self,
        cell_line: CCLECellLine | DepMapCellLine,
    ) -> Optional[CellLineMapping]:
        """Try to map using the disease name and subtype."""
        disease_name = self._get_disease_name(cell_line)
        if not disease_name or not self._disease_lookup:
            return None

        identity = await self._resolve_disease(disease_name=disease_name)
        if identity:
            return CellLineMapping(
                cell_line_id=cell_line.depmap_id,
                cell_line_name=self._get_cell_line_name(cell_line),
                disease_identity=identity,
                confidence=0.70,
                mapping_method="disease_name",
                details={"disease_name": disease_name},
            )
        return None

    async def _map_by_lineage(
        self,
        cell_line: CCLECellLine | DepMapCellLine,
    ) -> Optional[CellLineMapping]:
        """Fallback: map using lineage to OncoTree tissue."""
        lineage = cell_line.lineage
        if not lineage:
            return None

        norm_lineage = normalize_lineage(lineage)
        oncotree_tissue = _LINEAGE_TO_ONCOTREE.get(norm_lineage)

        if not oncotree_tissue or not self._disease_lookup:
            return None

        identity = await self._resolve_disease(oncotree_code=oncotree_tissue)
        if identity:
            return CellLineMapping(
                cell_line_id=cell_line.depmap_id,
                cell_line_name=self._get_cell_line_name(cell_line),
                disease_identity=identity,
                confidence=0.40,
                mapping_method="lineage",
                details={"lineage": lineage, "oncotree_tissue": oncotree_tissue},
            )
        return None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    async def _resolve_disease(
        self,
        oncotree_code: Optional[str] = None,
        disease_name: Optional[str] = None,
    ) -> Optional[DiseaseIdentity]:
        """Resolve a disease identity via the external lookup."""
        if self._disease_lookup is None:
            return None
        try:
            if oncotree_code:
                result = self._disease_lookup(oncotree_code)
            elif disease_name:
                result = self._disease_lookup(disease_name)
            else:
                return None
            # Support both sync and async lookups
            if hasattr(result, "__await__"):
                return await result
            return result
        except Exception:
            return None

    @staticmethod
    def _get_cell_line_name(cell_line: CCLECellLine | DepMapCellLine) -> str:
        """Extract the cell line display name."""
        return cell_line.cell_line_name or getattr(cell_line, "stripped_name", "") or cell_line.depmap_id

    @staticmethod
    def _get_disease_name(cell_line: CCLECellLine | DepMapCellLine) -> str:
        """Build a disease name from cell line metadata."""
        parts: list[str] = []
        disease = getattr(cell_line, "primary_disease", "") or ""
        subtype = getattr(cell_line, "disease_subtype", "") or ""
        if disease:
            parts.append(disease)
        if subtype and subtype.lower() != disease.lower():
            parts.append(subtype)
        return ", ".join(parts)
