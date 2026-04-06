"""
MolecularSimilarity — mutation-set, expression, and pathway-aware similarity.

Computes Jaccard on mutation sets, cosine on expression profiles,
pathway-aware similarity using gene-set overlap, and weights by
oncogenic driver importance.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np

from rareoncograph.types import (
    CaseInput,
    ConfidenceScore,
    GeneSymbol,
    VariantInfo,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Driver gene catalogue
# ---------------------------------------------------------------------------

_ONCOGENIC_DRIVERS: dict[str, float] = {
    "TP53": 1.0, "KRAS": 0.95, "BRAF": 0.90, "PIK3CA": 0.88,
    "EGFR": 0.92, "PTEN": 0.85, "RB1": 0.82, "APC": 0.80,
    "NRAS": 0.78, "IDH1": 0.75, "IDH2": 0.74, "FGFR2": 0.72,
    "ALK": 0.90, "RET": 0.85, "MET": 0.80, "ERBB2": 0.88,
    "BRCA1": 0.87, "BRCA2": 0.86, "CDKN2A": 0.78, "NF1": 0.76,
    "SMAD4": 0.70, "ARID1A": 0.68, "KMT2D": 0.66, "NOTCH1": 0.65,
    "FBXW7": 0.64, "ATM": 0.72, "STAG2": 0.60, "VHL": 0.75,
    "SETD2": 0.62, "BAP1": 0.70,
}

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class MolecularSimilarityConfig:
    """Tuneable parameters for molecular similarity computation."""
    driver_weight_boost: float = 2.0
    expression_weight: float = 0.35
    mutation_weight: float = 0.35
    pathway_gene_overlap_weight: float = 0.30
    min_expression_dim: int = 10
    variant_type_bonus: dict[str, float] = field(default_factory=lambda: {
        "missense": 0.3, "nonsense": 0.5, "frameshift": 0.5,
        "splice": 0.4, "amplification": 0.6, "deletion": 0.6,
    })


# ---------------------------------------------------------------------------
# Similarity computer
# ---------------------------------------------------------------------------

class MolecularSimilarity:
    """Molecular similarity between two cancer profiles.

    Three sub-scores are combined:

    1. **Mutation Jaccard** — overlap of mutated gene sets, with each
       gene weighted by its oncogenic driver importance.
    2. **Expression cosine** — cosine similarity on expression vectors.
    3. **Pathway gene-set overlap** — Jaccard of gene sets aggregated
       per pathway, then averaged over shared pathways.
    """

    def __init__(self, config: Optional[MolecularSimilarityConfig] = None) -> None:
        self.cfg = config or MolecularSimilarityConfig()

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def compute(
        self,
        case_a: CaseInput,
        case_b: CaseInput,
        expression_a: Optional[np.ndarray] = None,
        expression_b: Optional[np.ndarray] = None,
        pathway_genes_a: Optional[dict[str, set[str]]] = None,
        pathway_genes_b: Optional[dict[str, set[str]]] = None,
    ) -> float:
        """Return composite molecular similarity in [0, 1]."""

        mut_sim = self.mutation_similarity(case_a.mutations, case_b.mutations)
        expr_sim = self.expression_similarity(expression_a, expression_b)
        pw_sim = self.pathway_gene_overlap(pathway_genes_a, pathway_genes_b)

        composite = (
            self.cfg.mutation_weight * mut_sim
            + self.cfg.expression_weight * expr_sim
            + self.cfg.pathway_gene_overlap_weight * pw_sim
        )
        return float(np.clip(composite, 0.0, 1.0))

    def compute_from_gene_sets(
        self,
        genes_a: set[GeneSymbol],
        genes_b: set[GeneSymbol],
    ) -> float:
        """Quick similarity from two gene sets only (weighted Jaccard)."""
        return self._weighted_jaccard(genes_a, genes_b)

    # ------------------------------------------------------------------ #
    # Sub-scores
    # ------------------------------------------------------------------ #

    def mutation_similarity(
        self,
        variants_a: Sequence[VariantInfo],
        variants_b: Sequence[VariantInfo],
    ) -> float:
        """Weighted Jaccard over mutated genes + variant-type bonus."""
        genes_a = {v.gene for v in variants_a}
        genes_b = {v.gene for v in variants_b}

        jac = self._weighted_jaccard(genes_a, genes_b)

        # Variant-type bonus: if same gene has same variant type, add bonus
        type_map_a: dict[str, set[str]] = {}
        for v in variants_a:
            type_map_a.setdefault(v.gene, set()).add(v.variant_type)

        type_map_b: dict[str, set[str]] = {}
        for v in variants_b:
            type_map_b.setdefault(v.gene, set()).add(v.variant_type)

        bonus = 0.0
        shared = genes_a & genes_b
        for gene in shared:
            common_types = type_map_a.get(gene, set()) & type_map_b.get(gene, set())
            for vt in common_types:
                bonus += self.cfg.variant_type_bonus.get(vt, 0.1)

        if shared:
            bonus /= len(shared) * 2  # normalise
        return float(np.clip(jac + bonus, 0.0, 1.0))

    def expression_similarity(
        self,
        expr_a: Optional[np.ndarray],
        expr_b: Optional[np.ndarray],
    ) -> float:
        """Cosine similarity on expression profiles."""
        if expr_a is None or expr_b is None:
            return 0.0
        if len(expr_a) < self.cfg.min_expression_dim or len(expr_b) < self.cfg.min_expression_dim:
            return 0.0

        a = expr_a.astype(np.float64).flatten()
        b = expr_b.astype(np.float64).flatten()

        min_len = min(len(a), len(b))
        a, b = a[:min_len], b[:min_len]

        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a < 1e-12 or norm_b < 1e-12:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))

    def pathway_gene_overlap(
        self,
        pw_a: Optional[dict[str, set[str]]],
        pw_b: Optional[dict[str, set[str]]],
    ) -> float:
        """Average Jaccard of gene sets across shared pathways."""
        if not pw_a or not pw_b:
            return 0.0

        shared_pathways = set(pw_a.keys()) & set(pw_b.keys())
        if not shared_pathways:
            all_genes_a = set().union(*pw_a.values())
            all_genes_b = set().union(*pw_b.values())
            return self._jaccard(all_genes_a, all_genes_b) * 0.5

        sims: list[float] = []
        for pw in shared_pathways:
            sims.append(self._jaccard(pw_a[pw], pw_b[pw]))
        return float(np.mean(sims))

    # ------------------------------------------------------------------ #
    # Pairwise matrix
    # ------------------------------------------------------------------ #

    def pairwise_matrix(
        self,
        cases: Sequence[CaseInput],
        expression_matrix: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Return an N×N molecular similarity matrix."""
        n = len(cases)
        mat = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            mat[i, i] = 1.0
            expr_i = expression_matrix[i] if expression_matrix is not None else None
            for j in range(i + 1, n):
                expr_j = expression_matrix[j] if expression_matrix is not None else None
                sim = self.compute(cases[i], cases[j], expr_i, expr_j)
                mat[i, j] = sim
                mat[j, i] = sim
        return mat

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    def _weighted_jaccard(self, a: set[str], b: set[str]) -> float:
        """Jaccard weighted by oncogenic driver importance."""
        if not a and not b:
            return 0.0
        union = a | b
        intersection = a & b
        if not union:
            return 0.0

        num = sum(self._gene_weight(g) for g in intersection)
        den = sum(self._gene_weight(g) for g in union)
        return num / den if den > 0 else 0.0

    def _gene_weight(self, gene: str) -> float:
        """Return weight for a gene: driver importance * boost, else 1."""
        importance = _ONCOGENIC_DRIVERS.get(gene.upper(), 0.0)
        if importance > 0:
            return 1.0 + importance * self.cfg.driver_weight_boost
        return 1.0

    @staticmethod
    def _jaccard(a: set, b: set) -> float:
        if not a and not b:
            return 0.0
        return len(a & b) / len(a | b) if (a | b) else 0.0
