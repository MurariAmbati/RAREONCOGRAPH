"""
Proteomic linker for RareOncoGraph.

Links proteomic data from PDC to genomic alterations. Identifies protein-level
consequences of somatic mutations, computes protein activity scores, and
bridges the gap between genomic and proteomic data layers.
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
    PDCStudy,
)
from rareoncograph.types import GeneSymbol, VariantInfo

logger = logging.getLogger(__name__)

# Variant classifications likely to affect protein abundance or function
_PROTEIN_AFFECTING_VARIANTS = {
    "missense_mutation", "nonsense_mutation", "frame_shift_del",
    "frame_shift_ins", "splice_site", "in_frame_del", "in_frame_ins",
    "nonstop_mutation", "start_codon_snp", "de_novo_start_in_frame",
}

# Known oncogenic hotspot residues for cross-referencing with phosphosites
_KINASE_ACTIVATION_RESIDUES: dict[str, list[str]] = {
    "BRAF": ["V600"],
    "EGFR": ["L858", "T790", "C797"],
    "PIK3CA": ["E545", "H1047"],
    "KRAS": ["G12", "G13", "Q61"],
    "ALK": ["F1174", "R1275"],
    "KIT": ["D816"],
    "MET": ["Y1003", "Y1234", "Y1235"],
}


class GenomicProteomicLink:
    """A single link between a genomic alteration and a proteomic observation."""

    def __init__(
        self,
        gene_symbol: str,
        variant: Optional[str] = None,
        protein_log2_ratio: Optional[float] = None,
        phosphosite: Optional[str] = None,
        phospho_log2_ratio: Optional[float] = None,
        link_type: str = "expression",
        confidence: float = 0.5,
        description: str = "",
    ) -> None:
        self.gene_symbol = gene_symbol
        self.variant = variant
        self.protein_log2_ratio = protein_log2_ratio
        self.phosphosite = phosphosite
        self.phospho_log2_ratio = phospho_log2_ratio
        self.link_type = link_type
        self.confidence = confidence
        self.description = description

    def to_dict(self) -> dict[str, Any]:
        return {
            "gene_symbol": self.gene_symbol,
            "variant": self.variant,
            "protein_log2_ratio": self.protein_log2_ratio,
            "phosphosite": self.phosphosite,
            "phospho_log2_ratio": self.phospho_log2_ratio,
            "link_type": self.link_type,
            "confidence": round(self.confidence, 3),
            "description": self.description,
        }


class ProteinActivityScore:
    """Aggregated protein activity score from proteomic data."""

    def __init__(
        self,
        gene_symbol: str,
        expression_score: Optional[float] = None,
        phosphorylation_score: Optional[float] = None,
        activity_score: Optional[float] = None,
        n_phosphosites: int = 0,
        direction: str = "unknown",
    ) -> None:
        self.gene_symbol = gene_symbol
        self.expression_score = expression_score
        self.phosphorylation_score = phosphorylation_score
        self.activity_score = activity_score
        self.n_phosphosites = n_phosphosites
        self.direction = direction

    def to_dict(self) -> dict[str, Any]:
        return {
            "gene_symbol": self.gene_symbol,
            "expression_score": round(self.expression_score, 4) if self.expression_score else None,
            "phosphorylation_score": round(self.phosphorylation_score, 4) if self.phosphorylation_score else None,
            "activity_score": round(self.activity_score, 4) if self.activity_score else None,
            "n_phosphosites": self.n_phosphosites,
            "direction": self.direction,
        }


class ProteomicLinker:
    """Link proteomic data to genomic alterations in RareOncoGraph.

    Bridges PDC proteomic measurements with genomic context by:
    - Identifying protein-level consequences of mutations
    - Computing protein activity scores from expression + phosphorylation
    - Finding proteomic biomarkers associated with genomic subtypes

    Parameters
    ----------
    client:
        PDC API client for fetching proteomic data.
    """

    def __init__(self, client: PDCClient) -> None:
        self._client = client

    # ------------------------------------------------------------------
    # Link mutations to proteomic data
    # ------------------------------------------------------------------

    async def link_mutations_to_proteomics(
        self,
        variants: Sequence[VariantInfo],
        pdc_study_id: str,
    ) -> list[GenomicProteomicLink]:
        """Find proteomic correlates for a set of somatic mutations.

        For each variant, fetches the corresponding protein expression
        and phosphosite data from PDC, then creates links describing
        the proteomic consequences.
        """
        links: list[GenomicProteomicLink] = []
        seen_genes: set[str] = set()

        for variant in variants:
            gene = variant.gene
            if not gene or gene in seen_genes:
                continue
            seen_genes.add(gene)

            # Fetch protein expression
            proteins = await self._client.get_protein(gene, pdc_study_id=pdc_study_id)
            protein_ratio = None
            if proteins:
                ratios = [p.log2_ratio for p in proteins if p.log2_ratio is not None]
                if ratios:
                    protein_ratio = statistics.mean(ratios)

            # Fetch phosphosites
            phosphosites = await self._client.get_phosphosites(
                pdc_study_id, gene_symbol=gene,
            )

            # Create expression link
            if protein_ratio is not None:
                variant_type = (variant.variant_type or "").lower()
                is_lof = variant_type in {"nonsense", "frameshift", "splice"}
                expected_direction = "decreased" if is_lof else "variable"
                observed_direction = "decreased" if protein_ratio < -0.5 else (
                    "increased" if protein_ratio > 0.5 else "unchanged"
                )

                confidence = 0.7 if observed_direction == expected_direction else 0.4
                links.append(GenomicProteomicLink(
                    gene_symbol=gene,
                    variant=variant.name,
                    protein_log2_ratio=protein_ratio,
                    link_type="expression",
                    confidence=confidence,
                    description=(
                        f"{gene} {variant.name}: protein expression "
                        f"{'consistent' if observed_direction == expected_direction else 'inconsistent'} "
                        f"with {variant_type} mutation (log2 ratio: {protein_ratio:.2f})"
                    ),
                ))

            # Create phosphosite links
            for ps in phosphosites:
                if ps.log2_ratio is not None:
                    links.append(GenomicProteomicLink(
                        gene_symbol=gene,
                        variant=variant.name,
                        phosphosite=ps.phosphosite,
                        phospho_log2_ratio=ps.log2_ratio,
                        link_type="phosphorylation",
                        confidence=0.6,
                        description=(
                            f"{gene} {ps.phosphosite}: phosphorylation "
                            f"{'increased' if ps.log2_ratio > 0 else 'decreased'} "
                            f"(log2 ratio: {ps.log2_ratio:.2f})"
                        ),
                    ))

        logger.info(
            "Created %d genomic-proteomic links for %d variants in study %s",
            len(links), len(variants), pdc_study_id,
        )
        return links

    # ------------------------------------------------------------------
    # Protein activity scores
    # ------------------------------------------------------------------

    async def compute_protein_activity(
        self,
        gene_symbol: str,
        pdc_study_id: str,
    ) -> ProteinActivityScore:
        """Compute an integrated protein activity score.

        Combines protein expression (log2 ratio) with phosphosite data
        to estimate overall protein activity.
        """
        proteins = await self._client.get_protein(gene_symbol, pdc_study_id=pdc_study_id)
        phosphosites = await self._client.get_phosphosites(
            pdc_study_id, gene_symbol=gene_symbol,
        )

        # Expression component
        expression_score = None
        if proteins:
            ratios = [p.log2_ratio for p in proteins if p.log2_ratio is not None]
            if ratios:
                expression_score = statistics.mean(ratios)

        # Phosphorylation component
        phospho_score = None
        n_sites = 0
        if phosphosites:
            p_ratios = [ps.log2_ratio for ps in phosphosites if ps.log2_ratio is not None]
            if p_ratios:
                phospho_score = statistics.mean(p_ratios)
                n_sites = len(p_ratios)

        # Combined activity score
        activity = None
        if expression_score is not None and phospho_score is not None:
            activity = 0.5 * expression_score + 0.5 * phospho_score
        elif expression_score is not None:
            activity = expression_score
        elif phospho_score is not None:
            activity = phospho_score

        direction = "unknown"
        if activity is not None:
            direction = "activated" if activity > 0.3 else ("inhibited" if activity < -0.3 else "normal")

        return ProteinActivityScore(
            gene_symbol=gene_symbol,
            expression_score=expression_score,
            phosphorylation_score=phospho_score,
            activity_score=activity,
            n_phosphosites=n_sites,
            direction=direction,
        )

    async def compute_pathway_activity(
        self,
        gene_symbols: Sequence[str],
        pdc_study_id: str,
    ) -> dict[str, Any]:
        """Compute aggregated protein activity for a pathway gene set."""
        scores: list[ProteinActivityScore] = []
        for gene in gene_symbols:
            score = await self.compute_protein_activity(gene, pdc_study_id)
            scores.append(score)

        active_scores = [s for s in scores if s.activity_score is not None]
        if not active_scores:
            return {
                "pathway_genes": list(gene_symbols),
                "study_id": pdc_study_id,
                "n_measured": 0,
                "pathway_activity": None,
                "direction": "unknown",
            }

        vals = [s.activity_score for s in active_scores if s.activity_score is not None]
        pathway_activity = statistics.mean(vals) if vals else None

        activated = sum(1 for s in active_scores if s.direction == "activated")
        inhibited = sum(1 for s in active_scores if s.direction == "inhibited")

        return {
            "pathway_genes": list(gene_symbols),
            "study_id": pdc_study_id,
            "n_measured": len(active_scores),
            "n_total_genes": len(gene_symbols),
            "pathway_activity": round(pathway_activity, 4) if pathway_activity else None,
            "direction": (
                "activated" if activated > inhibited
                else "inhibited" if inhibited > activated
                else "mixed"
            ),
            "activated_genes": [s.gene_symbol for s in active_scores if s.direction == "activated"],
            "inhibited_genes": [s.gene_symbol for s in active_scores if s.direction == "inhibited"],
            "gene_scores": [s.to_dict() for s in active_scores],
        }

    # ------------------------------------------------------------------
    # Hotspot / functional site cross-referencing
    # ------------------------------------------------------------------

    async def check_variant_near_phosphosite(
        self,
        gene_symbol: str,
        protein_position: int,
        pdc_study_id: str,
        window: int = 10,
    ) -> list[dict[str, Any]]:
        """Check if a variant position overlaps or is near known phosphosites.

        This helps identify mutations that may affect post-translational
        modification and signaling.
        """
        phosphosites = await self._client.get_phosphosites(
            pdc_study_id, gene_symbol=gene_symbol,
        )

        nearby: list[dict[str, Any]] = []
        for ps in phosphosites:
            if ps.site_position is None:
                # Try to parse position from phosphosite string (e.g., "S123")
                parsed = self._parse_site_position(ps.phosphosite)
                if parsed is None:
                    continue
                ps_pos = parsed
            else:
                ps_pos = ps.site_position

            distance = abs(ps_pos - protein_position)
            if distance <= window:
                nearby.append({
                    "phosphosite": ps.phosphosite,
                    "position": ps_pos,
                    "residue": ps.residue,
                    "distance_from_variant": distance,
                    "log2_ratio": ps.log2_ratio,
                    "overlapping": distance == 0,
                    "functional": ps.is_known_functional,
                    "kinase": ps.kinase_substrate,
                })

        if nearby:
            logger.info(
                "Found %d phosphosites near %s position %d (±%d)",
                len(nearby), gene_symbol, protein_position, window,
            )

        return nearby

    @staticmethod
    def _parse_site_position(phosphosite: str) -> Optional[int]:
        """Parse a numeric position from a phosphosite string like 'S123'."""
        import re
        match = re.search(r"[STY](\d+)", phosphosite.upper())
        if match:
            return int(match.group(1))
        return None
