"""
TMEProfiler — profile the tumour microenvironment from scRNA-seq.

Computes:
  * Immune cell composition
  * T-cell exhaustion signatures
  * Macrophage polarisation (M1 / M2)
  * CAF subtype scores
  * Endothelial cell state scores
  * Overall TME score for knowledge-graph integration
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
from scipy import sparse

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Signature gene sets
# ---------------------------------------------------------------------------

_EXHAUSTION_GENES = ["PDCD1", "LAG3", "HAVCR2", "TIGIT", "TOX", "CTLA4", "ENTPD1", "CD244"]
_CYTOTOXICITY_GENES = ["GZMA", "GZMB", "GZMK", "PRF1", "IFNG", "NKG7", "GNLY", "FASLG"]
_M1_GENES = ["NOS2", "IL1B", "IL6", "TNF", "CD80", "CD86", "IRF5", "CXCL10"]
_M2_GENES = ["MRC1", "CD163", "MSR1", "IL10", "ARG1", "TGFB1", "CD200R1", "CCL18"]

_CAF_INFLAMMATORY = ["IL6", "CXCL1", "CXCL12", "PDPN", "FAP", "HAS2"]
_CAF_MYOFIBROBLAST = ["ACTA2", "TAGLN", "MYL9", "LRRC15", "POSTN", "COL11A1"]
_CAF_ANTIGEN_PRESENTING = ["CD74", "HLA-DRA", "HLA-DPA1", "SLPI"]

_ANGIOGENESIS_GENES = ["VEGFA", "FLT1", "KDR", "PECAM1", "VWF", "ANGPT2", "DLL4"]
_PROLIFERATION_GENES = ["MKI67", "TOP2A", "PCNA", "MCM2", "CDK1", "CCNB1"]

_IMMUNE_CHECKPOINT_GENES = [
    "CD274", "PDCD1LG2", "PDCD1", "CTLA4", "LAG3", "HAVCR2",
    "TIGIT", "VSIR", "IDO1", "SIGLEC15",
]


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class SignatureScore:
    """Score for a gene signature."""
    name: str
    score: float
    n_genes_detected: int
    genes_used: list[str] = field(default_factory=list)


@dataclass
class TMEProfile:
    """Full TME profile for a patient / sample."""
    sample_id: str = ""
    # Composition
    cell_type_fractions: dict[str, float] = field(default_factory=dict)
    # T-cell state
    exhaustion_score: float = 0.0
    cytotoxicity_score: float = 0.0
    exhaustion_to_cytotoxicity_ratio: float = 0.0
    # Macrophage
    m1_score: float = 0.0
    m2_score: float = 0.0
    m1_m2_ratio: float = 0.0
    # CAF
    caf_inflammatory_score: float = 0.0
    caf_myofibroblast_score: float = 0.0
    caf_antigen_presenting_score: float = 0.0
    # Other
    angiogenesis_score: float = 0.0
    proliferation_score: float = 0.0
    checkpoint_score: float = 0.0
    # Composite
    tme_score: float = 0.0
    immune_phenotype: str = "unknown"  # "inflamed", "excluded", "desert"
    signatures: list[SignatureScore] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _score_signature(
    adata: Any,
    genes: list[str],
    cell_mask: np.ndarray | None = None,
) -> tuple[float, int, list[str]]:
    """Mean expression of signature genes across cells (optionally masked)."""
    gene_names = list(adata.var_names)
    present = [g for g in genes if g in gene_names]
    if not present:
        return 0.0, 0, []
    idx = [gene_names.index(g) for g in present]
    X = adata.X
    if cell_mask is not None:
        X = X[cell_mask]
    if sparse.issparse(X):
        vals = np.asarray(X[:, idx].mean(axis=0)).flatten()
    else:
        vals = np.asarray(X[:, idx]).mean(axis=0)
    score = float(vals.mean())
    return score, len(present), present


# ---------------------------------------------------------------------------
# TMEProfiler
# ---------------------------------------------------------------------------

class TMEProfiler:
    """Profile the tumour microenvironment from scRNA-seq data."""

    def __init__(
        self,
        *,
        cell_type_key: str = "cell_type",
        custom_signatures: dict[str, list[str]] | None = None,
    ) -> None:
        self._ct_key = cell_type_key
        self._custom_sigs = custom_signatures or {}

    # -- main profiling ------------------------------------------------------

    def profile(
        self,
        adata: Any,
        sample_id: str = "",
    ) -> TMEProfile:
        """Compute the full TME profile."""

        result = TMEProfile(sample_id=sample_id)

        # Cell-type composition
        if self._ct_key in adata.obs.columns:
            ct_col = adata.obs[self._ct_key]
            from collections import Counter
            counts = Counter(ct_col.values)
            total = sum(counts.values()) or 1
            result.cell_type_fractions = {str(k): v / total for k, v in counts.items()}

        # T-cell masks
        t_cell_mask = None
        if self._ct_key in adata.obs.columns:
            t_labels = {"T_CD8", "T_exhausted", "T_CD4", "T_cell"}
            t_cell_mask = adata.obs[self._ct_key].isin(t_labels).values

        # Exhaustion & cytotoxicity
        ex_score, ex_n, ex_genes = _score_signature(adata, _EXHAUSTION_GENES, t_cell_mask)
        cy_score, cy_n, cy_genes = _score_signature(adata, _CYTOTOXICITY_GENES, t_cell_mask)
        result.exhaustion_score = ex_score
        result.cytotoxicity_score = cy_score
        result.exhaustion_to_cytotoxicity_ratio = ex_score / cy_score if cy_score > 1e-9 else 0.0
        result.signatures.append(SignatureScore("exhaustion", ex_score, ex_n, ex_genes))
        result.signatures.append(SignatureScore("cytotoxicity", cy_score, cy_n, cy_genes))

        # Macrophage masks
        mac_mask = None
        if self._ct_key in adata.obs.columns:
            mac_labels = {"Macrophage_M1", "Macrophage_M2", "Macrophage", "Mono_classical"}
            mac_mask = adata.obs[self._ct_key].isin(mac_labels).values

        m1, m1_n, m1_g = _score_signature(adata, _M1_GENES, mac_mask)
        m2, m2_n, m2_g = _score_signature(adata, _M2_GENES, mac_mask)
        result.m1_score = m1
        result.m2_score = m2
        result.m1_m2_ratio = m1 / m2 if m2 > 1e-9 else 0.0
        result.signatures.append(SignatureScore("M1_macrophage", m1, m1_n, m1_g))
        result.signatures.append(SignatureScore("M2_macrophage", m2, m2_n, m2_g))

        # CAF signatures
        caf_mask = None
        if self._ct_key in adata.obs.columns:
            caf_labels = {"CAF", "Fibroblast"}
            caf_mask = adata.obs[self._ct_key].isin(caf_labels).values

        ci, _, _ = _score_signature(adata, _CAF_INFLAMMATORY, caf_mask)
        cm, _, _ = _score_signature(adata, _CAF_MYOFIBROBLAST, caf_mask)
        ca, _, _ = _score_signature(adata, _CAF_ANTIGEN_PRESENTING, caf_mask)
        result.caf_inflammatory_score = ci
        result.caf_myofibroblast_score = cm
        result.caf_antigen_presenting_score = ca

        # Global scores
        ang, _, _ = _score_signature(adata, _ANGIOGENESIS_GENES)
        prol, _, _ = _score_signature(adata, _PROLIFERATION_GENES)
        chk, _, _ = _score_signature(adata, _IMMUNE_CHECKPOINT_GENES)
        result.angiogenesis_score = ang
        result.proliferation_score = prol
        result.checkpoint_score = chk

        # Custom signatures
        for name, genes in self._custom_sigs.items():
            s, n, g = _score_signature(adata, genes)
            result.signatures.append(SignatureScore(name, s, n, g))

        # Composite TME score & phenotype
        result.tme_score = self._compute_tme_score(result)
        result.immune_phenotype = self._classify_phenotype(result)

        logger.info("TME profile for %s: score=%.3f, phenotype=%s",
                     sample_id, result.tme_score, result.immune_phenotype)
        return result

    # -- composite score -----------------------------------------------------

    @staticmethod
    def _compute_tme_score(p: TMEProfile) -> float:
        """Weighted composite TME score in [0, 1]."""
        immune_frac = sum(
            v for k, v in p.cell_type_fractions.items()
            if any(t in k.lower() for t in ("t_", "nk", "b_cell", "macro", "dc", "dendritic"))
        )
        score = (
            0.25 * min(immune_frac, 1.0)
            + 0.20 * min(p.cytotoxicity_score, 1.0)
            + 0.15 * (1.0 - min(p.exhaustion_to_cytotoxicity_ratio, 1.0))
            + 0.15 * min(p.m1_m2_ratio / 3.0, 1.0)
            + 0.10 * min(p.checkpoint_score, 1.0)
            + 0.15 * min(p.angiogenesis_score, 1.0)
        )
        return float(np.clip(score, 0.0, 1.0))

    @staticmethod
    def _classify_phenotype(p: TMEProfile) -> str:
        """Classify immune phenotype: inflamed, excluded, or desert."""
        immune_frac = sum(
            v for k, v in p.cell_type_fractions.items()
            if any(t in k.lower() for t in ("t_", "nk", "macro"))
        )
        if immune_frac > 0.3 and p.cytotoxicity_score > 0.3:
            return "inflamed"
        if immune_frac > 0.1:
            return "excluded"
        return "desert"
