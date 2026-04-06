"""
PathwaySimilarity — pathway activation profile comparison.

Shared-driver pathway detection, signaling-cascade overlap using
graph-based measures, and activation-vector comparison.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np

from rareoncograph.types import GeneSymbol, PathwayInfo

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pathway catalogue (curated oncogenic signalling)
# ---------------------------------------------------------------------------

_ONCOGENIC_PATHWAYS: dict[str, set[str]] = {
    "RTK_RAS": {"KRAS", "NRAS", "HRAS", "BRAF", "RAF1", "MAP2K1", "MAPK1", "EGFR", "ERBB2", "FGFR1", "FGFR2", "FGFR3", "MET", "ALK", "RET", "ROS1", "NF1", "PTPN11"},
    "PI3K_AKT": {"PIK3CA", "PIK3R1", "PTEN", "AKT1", "AKT2", "MTOR", "TSC1", "TSC2", "STK11", "RICTOR"},
    "TP53": {"TP53", "MDM2", "MDM4", "ATM", "ATR", "CHEK2", "CDKN2A"},
    "CELL_CYCLE": {"RB1", "CDKN2A", "CDKN2B", "CDK4", "CDK6", "CCND1", "CCNE1", "E2F1"},
    "WNT": {"APC", "CTNNB1", "AXIN1", "AXIN2", "RNF43", "ZNRF3", "TCF7L2"},
    "NOTCH": {"NOTCH1", "NOTCH2", "NOTCH3", "FBXW7", "MAML1", "HES1"},
    "MYC": {"MYC", "MYCN", "MYCL", "MAX", "MXD1"},
    "HIPPO": {"YAP1", "WWTR1", "LATS1", "LATS2", "NF2", "STK3"},
    "TGF_BETA": {"TGFBR1", "TGFBR2", "SMAD2", "SMAD3", "SMAD4", "ACVR1B"},
    "CHROMATIN": {"ARID1A", "ARID1B", "SMARCA4", "SMARCB1", "KMT2D", "KMT2C", "SETD2", "KDM6A", "EZH2", "BAP1"},
    "DNA_REPAIR": {"BRCA1", "BRCA2", "PALB2", "RAD51C", "ATM", "ATR", "CHEK1", "CHEK2", "FANCA", "FANCC"},
    "IMMUNE": {"CD274", "PDCD1", "CTLA4", "LAG3", "B2M", "JAK1", "JAK2", "IFNGR1"},
}


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class PathwaySimilarityConfig:
    """Tuneable parameters for pathway similarity."""
    activation_weight: float = 0.40
    driver_pathway_weight: float = 0.35
    cascade_overlap_weight: float = 0.25
    driver_importance_boost: float = 1.5
    min_pathway_genes: int = 2


# ---------------------------------------------------------------------------
# Pathway similarity
# ---------------------------------------------------------------------------

class PathwaySimilarity:
    """Pathway-level similarity between two cancer profiles.

    Sub-scores:
    1. **Activation profile cosine** — similarity of per-pathway
       activation vectors (fraction of pathway genes that are altered).
    2. **Driver pathway detection** — overlap of *active* oncogenic
       driver pathways, weighted by importance.
    3. **Signaling cascade overlap** — graph-based measure of shared
       downstream signalling using a simplified pathway graph.
    """

    def __init__(
        self,
        config: Optional[PathwaySimilarityConfig] = None,
        custom_pathways: Optional[dict[str, set[str]]] = None,
        pathway_graph: Optional[dict[str, list[str]]] = None,
    ) -> None:
        self.cfg = config or PathwaySimilarityConfig()
        self.pathways = {**_ONCOGENIC_PATHWAYS}
        if custom_pathways:
            self.pathways.update(custom_pathways)
        # Simplified upstream → downstream adjacency
        self._cascade_graph = pathway_graph or self._default_cascade_graph()

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def compute(
        self,
        genes_a: set[GeneSymbol],
        genes_b: set[GeneSymbol],
        expression_a: Optional[np.ndarray] = None,
        expression_b: Optional[np.ndarray] = None,
    ) -> float:
        """Composite pathway similarity in [0, 1]."""

        act_sim = self.activation_profile_similarity(genes_a, genes_b)
        drv_sim = self.driver_pathway_overlap(genes_a, genes_b)
        cas_sim = self.cascade_overlap(genes_a, genes_b)

        composite = (
            self.cfg.activation_weight * act_sim
            + self.cfg.driver_pathway_weight * drv_sim
            + self.cfg.cascade_overlap_weight * cas_sim
        )
        return float(np.clip(composite, 0.0, 1.0))

    # ------------------------------------------------------------------ #
    # Activation profile
    # ------------------------------------------------------------------ #

    def activation_profile_similarity(
        self, genes_a: set[str], genes_b: set[str]
    ) -> float:
        """Cosine similarity of per-pathway activation fractions."""
        pw_names = sorted(self.pathways.keys())
        vec_a = self._activation_vector(genes_a, pw_names)
        vec_b = self._activation_vector(genes_b, pw_names)
        return self._cosine(vec_a, vec_b)

    def _activation_vector(
        self, genes: set[str], pw_names: list[str]
    ) -> np.ndarray:
        """Fraction of pathway genes that are altered, per pathway."""
        vec: list[float] = []
        genes_upper = {g.upper() for g in genes}
        for pw in pw_names:
            members = self.pathways[pw]
            if len(members) < self.cfg.min_pathway_genes:
                vec.append(0.0)
                continue
            hit = len(genes_upper & members)
            vec.append(hit / len(members))
        return np.array(vec, dtype=np.float64)

    # ------------------------------------------------------------------ #
    # Driver pathway overlap
    # ------------------------------------------------------------------ #

    def driver_pathway_overlap(
        self, genes_a: set[str], genes_b: set[str]
    ) -> float:
        """Weighted Jaccard of active driver pathways."""
        active_a = self._active_pathways(genes_a)
        active_b = self._active_pathways(genes_b)

        union = active_a | active_b
        if not union:
            return 0.0
        intersection = active_a & active_b
        weights = self._pathway_importance_weights()

        num = sum(weights.get(pw, 1.0) for pw in intersection)
        den = sum(weights.get(pw, 1.0) for pw in union)
        return num / den if den > 0 else 0.0

    def _active_pathways(self, genes: set[str]) -> set[str]:
        """Return pathway names with ≥ min_pathway_genes altered."""
        genes_upper = {g.upper() for g in genes}
        active: set[str] = set()
        for pw, members in self.pathways.items():
            if len(genes_upper & members) >= self.cfg.min_pathway_genes:
                active.add(pw)
        return active

    @staticmethod
    def _pathway_importance_weights() -> dict[str, float]:
        return {
            "RTK_RAS": 1.5, "PI3K_AKT": 1.4, "TP53": 1.3,
            "CELL_CYCLE": 1.2, "WNT": 1.1, "NOTCH": 1.0,
            "MYC": 1.2, "HIPPO": 0.9, "TGF_BETA": 0.9,
            "CHROMATIN": 1.0, "DNA_REPAIR": 1.1, "IMMUNE": 1.0,
        }

    # ------------------------------------------------------------------ #
    # Signaling cascade overlap
    # ------------------------------------------------------------------ #

    def cascade_overlap(self, genes_a: set[str], genes_b: set[str]) -> float:
        """Overlap of downstream signalling cascades.

        Uses BFS on a simplified pathway adjacency graph to find all
        reachable downstream pathways from each gene set, then measures
        overlap.
        """
        reach_a = self._reachable_pathways(genes_a)
        reach_b = self._reachable_pathways(genes_b)
        if not reach_a and not reach_b:
            return 0.0
        union = reach_a | reach_b
        intersection = reach_a & reach_b
        return len(intersection) / len(union) if union else 0.0

    def _reachable_pathways(self, genes: set[str]) -> set[str]:
        """BFS reachable downstream pathways from altered genes."""
        start = self._active_pathways(genes)
        visited: set[str] = set()
        queue = list(start)
        while queue:
            pw = queue.pop(0)
            if pw in visited:
                continue
            visited.add(pw)
            for nbr in self._cascade_graph.get(pw, []):
                if nbr not in visited:
                    queue.append(nbr)
        return visited

    # ------------------------------------------------------------------ #
    # Pairwise matrix
    # ------------------------------------------------------------------ #

    def pairwise_matrix(self, gene_sets: Sequence[set[str]]) -> np.ndarray:
        n = len(gene_sets)
        mat = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            mat[i, i] = 1.0
            for j in range(i + 1, n):
                sim = self.compute(gene_sets[i], gene_sets[j])
                mat[i, j] = sim
                mat[j, i] = sim
        return mat

    # ------------------------------------------------------------------ #
    # Default cascade graph
    # ------------------------------------------------------------------ #

    @staticmethod
    def _default_cascade_graph() -> dict[str, list[str]]:
        """Simplified oncogenic signalling cascade adjacency."""
        return {
            "RTK_RAS": ["PI3K_AKT", "CELL_CYCLE", "MYC"],
            "PI3K_AKT": ["CELL_CYCLE", "MYC", "HIPPO"],
            "TP53": ["CELL_CYCLE", "DNA_REPAIR"],
            "CELL_CYCLE": ["MYC"],
            "WNT": ["MYC", "CELL_CYCLE"],
            "NOTCH": ["MYC", "CELL_CYCLE"],
            "MYC": [],
            "HIPPO": ["WNT"],
            "TGF_BETA": ["CELL_CYCLE", "WNT"],
            "CHROMATIN": ["TP53", "CELL_CYCLE"],
            "DNA_REPAIR": ["TP53"],
            "IMMUNE": [],
        }

    # ------------------------------------------------------------------ #
    # Utilities
    # ------------------------------------------------------------------ #

    @staticmethod
    def _cosine(a: np.ndarray, b: np.ndarray) -> float:
        na = np.linalg.norm(a)
        nb = np.linalg.norm(b)
        if na < 1e-12 or nb < 1e-12:
            return 0.0
        return float(np.dot(a, b) / (na * nb))
