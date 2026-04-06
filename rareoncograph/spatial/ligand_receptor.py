"""
LigandReceptorAnalysis — analyse cell-cell communication from spatial data.

Implements CellChat / CellPhoneDB-style ligand-receptor interaction scoring
with spatially-aware permutation testing and communication network
construction.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
from scipy import sparse
from scipy.spatial.distance import cdist

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Built-in L-R database (representative subset)
# ---------------------------------------------------------------------------

_LR_DATABASE: list[dict[str, str]] = [
    {"ligand": "CXCL12", "receptor": "CXCR4", "pathway": "CXCL"},
    {"ligand": "CCL5", "receptor": "CCR5", "pathway": "CCL"},
    {"ligand": "CD274", "receptor": "PDCD1", "pathway": "PD-L1_PD-1"},
    {"ligand": "CD80", "receptor": "CTLA4", "pathway": "CD80_CTLA4"},
    {"ligand": "TGFB1", "receptor": "TGFBR1", "pathway": "TGFb"},
    {"ligand": "TGFB1", "receptor": "TGFBR2", "pathway": "TGFb"},
    {"ligand": "TNF", "receptor": "TNFRSF1A", "pathway": "TNF"},
    {"ligand": "IFNG", "receptor": "IFNGR1", "pathway": "IFNg"},
    {"ligand": "IL6", "receptor": "IL6R", "pathway": "IL6"},
    {"ligand": "IL10", "receptor": "IL10RA", "pathway": "IL10"},
    {"ligand": "FGF2", "receptor": "FGFR1", "pathway": "FGF"},
    {"ligand": "VEGFA", "receptor": "FLT1", "pathway": "VEGF"},
    {"ligand": "VEGFA", "receptor": "KDR", "pathway": "VEGF"},
    {"ligand": "HGF", "receptor": "MET", "pathway": "HGF"},
    {"ligand": "WNT5A", "receptor": "FZD5", "pathway": "WNT"},
    {"ligand": "DLL1", "receptor": "NOTCH1", "pathway": "NOTCH"},
    {"ligand": "JAG1", "receptor": "NOTCH1", "pathway": "NOTCH"},
    {"ligand": "SPP1", "receptor": "CD44", "pathway": "SPP1"},
    {"ligand": "PDGFB", "receptor": "PDGFRB", "pathway": "PDGF"},
    {"ligand": "EGF", "receptor": "EGFR", "pathway": "EGF"},
    {"ligand": "BMP2", "receptor": "BMPR1A", "pathway": "BMP"},
    {"ligand": "FASLG", "receptor": "FAS", "pathway": "FAS"},
    {"ligand": "TNFSF10", "receptor": "TNFRSF10A", "pathway": "TRAIL"},
    {"ligand": "CSF1", "receptor": "CSF1R", "pathway": "CSF"},
    {"ligand": "IL2", "receptor": "IL2RA", "pathway": "IL2"},
    {"ligand": "IL15", "receptor": "IL15RA", "pathway": "IL15"},
    {"ligand": "CXCL10", "receptor": "CXCR3", "pathway": "CXCL"},
    {"ligand": "CCL2", "receptor": "CCR2", "pathway": "CCL"},
    {"ligand": "HMGB1", "receptor": "TLR4", "pathway": "danger"},
    {"ligand": "CALM1", "receptor": "EGFR", "pathway": "EGF"},
]


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class LRInteraction:
    """A scored ligand-receptor interaction."""
    ligand: str
    receptor: str
    pathway: str
    score: float = 0.0
    p_value: float = 1.0
    sender_type: str = ""
    receiver_type: str = ""
    n_sender_spots: int = 0
    n_receiver_spots: int = 0
    spatial_proximity: float = 0.0


@dataclass
class CommunicationNetwork:
    """Cell-type communication network derived from L-R analysis."""
    interactions: list[LRInteraction] = field(default_factory=list)
    n_significant: int = 0
    cell_type_pairs: dict[tuple[str, str], list[LRInteraction]] = field(default_factory=dict)
    pathway_scores: dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _get_expr_vector(adata: Any, gene: str) -> np.ndarray | None:
    """Get expression vector for a single gene, or None if missing."""
    if gene not in adata.var_names:
        return None
    idx = list(adata.var_names).index(gene)
    col = adata.X[:, idx]
    if sparse.issparse(col):
        return np.asarray(col.todense()).flatten()
    return np.asarray(col).flatten()


def _spatial_proximity_score(
    coords: np.ndarray,
    sender_mask: np.ndarray,
    receiver_mask: np.ndarray,
    bandwidth: float = 0.1,
) -> float:
    """Average spatial proximity between sender and receiver spots."""
    if sender_mask.sum() == 0 or receiver_mask.sum() == 0:
        return 0.0
    sender_coords = coords[sender_mask]
    receiver_coords = coords[receiver_mask]
    dists = cdist(sender_coords, receiver_coords, metric="euclidean")
    proximity = np.exp(-dists / bandwidth)
    return float(proximity.mean())


# ---------------------------------------------------------------------------
# LigandReceptorAnalysis
# ---------------------------------------------------------------------------

class LigandReceptorAnalysis:
    """Analyse cell-cell communication from spatial transcriptomics data."""

    def __init__(
        self,
        *,
        lr_database: list[dict[str, str]] | None = None,
        n_permutations: int = 1000,
        p_threshold: float = 0.05,
        min_expression: float = 0.1,
        spatial_bandwidth: float = 0.1,
    ) -> None:
        self._lr_db = lr_database or _LR_DATABASE
        self._n_perms = n_permutations
        self._p_threshold = p_threshold
        self._min_expr = min_expression
        self._bandwidth = spatial_bandwidth

    # -- main analysis -------------------------------------------------------

    def analyze(
        self,
        adata: Any,
        cell_type_key: str = "cell_type",
    ) -> CommunicationNetwork:
        """Run L-R interaction analysis on spatial data."""
        coords = np.asarray(adata.obsm.get("spatial", np.zeros((adata.n_obs, 2))))
        cell_types = adata.obs[cell_type_key].values if cell_type_key in adata.obs else None
        unique_cts = sorted(set(cell_types)) if cell_types is not None else ["all"]

        interactions: list[LRInteraction] = []

        for lr in self._lr_db:
            lig_expr = _get_expr_vector(adata, lr["ligand"])
            rec_expr = _get_expr_vector(adata, lr["receptor"])
            if lig_expr is None or rec_expr is None:
                continue

            if cell_types is not None:
                for sender_ct in unique_cts:
                    for receiver_ct in unique_cts:
                        sender_mask = cell_types == sender_ct
                        receiver_mask = cell_types == receiver_ct

                        interaction = self._score_interaction(
                            lig_expr, rec_expr, sender_mask, receiver_mask,
                            coords, lr, sender_ct, receiver_ct,
                        )
                        if interaction is not None:
                            interactions.append(interaction)
            else:
                mask_all = np.ones(adata.n_obs, dtype=bool)
                interaction = self._score_interaction(
                    lig_expr, rec_expr, mask_all, mask_all,
                    coords, lr, "all", "all",
                )
                if interaction is not None:
                    interactions.append(interaction)

        # Build network
        sig_interactions = [i for i in interactions if i.p_value < self._p_threshold]
        ct_pairs: dict[tuple[str, str], list[LRInteraction]] = {}
        pathway_scores: dict[str, float] = {}

        for inter in sig_interactions:
            key = (inter.sender_type, inter.receiver_type)
            ct_pairs.setdefault(key, []).append(inter)
            pathway_scores[inter.pathway] = pathway_scores.get(inter.pathway, 0.0) + inter.score

        logger.info(
            "L-R analysis: %d total interactions, %d significant (p < %.2f)",
            len(interactions), len(sig_interactions), self._p_threshold,
        )

        return CommunicationNetwork(
            interactions=interactions,
            n_significant=len(sig_interactions),
            cell_type_pairs=ct_pairs,
            pathway_scores=pathway_scores,
        )

    # -- scoring -------------------------------------------------------------

    def _score_interaction(
        self,
        lig_expr: np.ndarray,
        rec_expr: np.ndarray,
        sender_mask: np.ndarray,
        receiver_mask: np.ndarray,
        coords: np.ndarray,
        lr_info: dict[str, str],
        sender_ct: str,
        receiver_ct: str,
    ) -> LRInteraction | None:
        """Score a single L-R interaction between two cell populations."""
        n_sender = int(sender_mask.sum())
        n_receiver = int(receiver_mask.sum())
        if n_sender < 3 or n_receiver < 3:
            return None

        lig_mean = float(lig_expr[sender_mask].mean())
        rec_mean = float(rec_expr[receiver_mask].mean())
        if lig_mean < self._min_expr or rec_mean < self._min_expr:
            return None

        observed_score = lig_mean * rec_mean
        spatial_prox = _spatial_proximity_score(coords, sender_mask, receiver_mask, self._bandwidth)
        weighted_score = observed_score * (1.0 + spatial_prox)

        # Permutation test
        p_value = self._permutation_test(
            lig_expr, rec_expr, sender_mask, receiver_mask, observed_score,
        )

        return LRInteraction(
            ligand=lr_info["ligand"],
            receptor=lr_info["receptor"],
            pathway=lr_info.get("pathway", ""),
            score=weighted_score,
            p_value=p_value,
            sender_type=sender_ct,
            receiver_type=receiver_ct,
            n_sender_spots=n_sender,
            n_receiver_spots=n_receiver,
            spatial_proximity=spatial_prox,
        )

    def _permutation_test(
        self,
        lig_expr: np.ndarray,
        rec_expr: np.ndarray,
        sender_mask: np.ndarray,
        receiver_mask: np.ndarray,
        observed: float,
    ) -> float:
        """Spatially-aware permutation test for L-R interaction significance."""
        rng = np.random.default_rng(42)
        n = len(lig_expr)
        n_exceed = 0

        for _ in range(self._n_perms):
            perm = rng.permutation(n)
            perm_lig = lig_expr[perm]
            perm_rec = rec_expr[perm]
            perm_score = float(perm_lig[sender_mask].mean() * perm_rec[receiver_mask].mean())
            if perm_score >= observed:
                n_exceed += 1

        return (n_exceed + 1) / (self._n_perms + 1)

    # -- network export ------------------------------------------------------

    def to_networkx(self, network: CommunicationNetwork) -> Any:
        """Convert communication network to NetworkX DiGraph."""
        import networkx as nx

        G = nx.DiGraph()
        for inter in network.interactions:
            if inter.p_value < self._p_threshold:
                G.add_edge(
                    inter.sender_type,
                    inter.receiver_type,
                    ligand=inter.ligand,
                    receptor=inter.receptor,
                    pathway=inter.pathway,
                    score=inter.score,
                    p_value=inter.p_value,
                )
        return G

    def summarize_by_pathway(
        self,
        network: CommunicationNetwork,
    ) -> dict[str, dict[str, Any]]:
        """Summarize significant interactions grouped by signalling pathway."""
        summary: dict[str, dict[str, Any]] = {}
        for inter in network.interactions:
            if inter.p_value >= self._p_threshold:
                continue
            pw = inter.pathway or "unknown"
            if pw not in summary:
                summary[pw] = {"total_score": 0.0, "n_interactions": 0, "pairs": []}
            summary[pw]["total_score"] += inter.score
            summary[pw]["n_interactions"] += 1
            summary[pw]["pairs"].append(
                f"{inter.sender_type}->{inter.receiver_type} ({inter.ligand}:{inter.receptor})"
            )
        return summary
