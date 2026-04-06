"""
Neoantigen prediction from somatic mutations.

Generates candidate neopeptides from missense mutations, predicts MHC
class I binding affinity using a neural network surrogate, scores
immunogenicity, and prioritises neoantigens by a composite quality
metric (foreignness, agretopicity, differential agretopicity index).
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import percentileofscore
from sklearn.preprocessing import MinMaxScaler

from rareoncograph.constants import NodeType
from rareoncograph.exceptions import ModelError, RareOncoGraphError
from rareoncograph.types import ConfidenceScore, GeneSymbol, VariantInfo

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Amino-acid encoding
# ---------------------------------------------------------------------------

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX: dict[str, int] = {aa: i for i, aa in enumerate(AA_ALPHABET)}
BLOSUM62_DIAG = {
    "A": 4, "C": 9, "D": 6, "E": 5, "F": 6, "G": 6, "H": 8,
    "I": 4, "K": 5, "L": 4, "M": 5, "N": 6, "P": 7, "Q": 5,
    "R": 5, "S": 4, "T": 5, "V": 4, "W": 11, "Y": 7,
}


def one_hot_encode(peptide: str, max_len: int = 15) -> np.ndarray:
    """One-hot encode a peptide with zero-padding to max_len."""
    mat = np.zeros((max_len, len(AA_ALPHABET)), dtype=np.float32)
    for i, aa in enumerate(peptide[:max_len]):
        idx = AA_TO_IDX.get(aa.upper())
        if idx is not None:
            mat[i, idx] = 1.0
    return mat


def blosum_features(peptide: str) -> np.ndarray:
    """Per-residue BLOSUM62 diagonal feature vector."""
    feats = np.zeros(len(peptide), dtype=np.float32)
    for i, aa in enumerate(peptide):
        feats[i] = BLOSUM62_DIAG.get(aa.upper(), 0) / 11.0  # normalise
    return feats


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class Mutation:
    """A somatic mutation for neoantigen generation."""
    gene: GeneSymbol
    chromosome: str = ""
    position: int = 0
    ref_aa: str = ""
    alt_aa: str = ""
    hgvs_protein: str = ""
    variant_type: str = "missense"
    vaf: float = 0.0  # variant allele frequency
    wild_type_context: str = ""  # surrounding AA context (≥25 residues)
    mutant_context: str = ""


@dataclass
class Neopeptide:
    """A candidate neoantigen peptide."""
    peptide: str
    mutation: Mutation
    position_in_protein: int = 0
    window_size: int = 9
    wild_type_peptide: str = ""
    gene: GeneSymbol = ""


@dataclass
class MHCBindingPrediction:
    """MHC-I binding prediction for a peptide."""
    peptide: str
    hla_allele: str
    binding_affinity_nm: float = 50000.0  # lower = stronger
    percentile_rank: float = 100.0
    is_strong_binder: bool = False  # < 50 nM or < 0.5 %
    is_weak_binder: bool = False    # < 500 nM or < 2 %
    presentation_score: float = 0.0


@dataclass
class NeoantigenScore:
    """Comprehensive neoantigen quality assessment."""
    peptide: str
    gene: GeneSymbol
    hla_allele: str
    binding_affinity_nm: float
    foreignness: float = 0.0          # dissimilarity to self proteome
    agretopicity: float = 0.0         # mut / WT binding ratio
    dai: float = 0.0                  # differential agretopicity index
    immunogenicity_score: float = 0.0
    quality_score: float = 0.0        # composite
    expression_level: float = 0.0
    clonality: float = 0.0            # VAF proxy
    priority_rank: int = 0


# ---------------------------------------------------------------------------
# Lightweight MHC-I binding network (surrogate)
# ---------------------------------------------------------------------------

class MHCBindingNet(nn.Module):
    """Simple CNN for MHC-I binding affinity prediction (surrogate model)."""

    def __init__(self, max_peptide_len: int = 15, n_aa: int = 20, n_hla: int = 100):
        super().__init__()
        self.conv1 = nn.Conv1d(n_aa, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.hla_embed = nn.Embedding(n_hla, 32)
        self.fc = nn.Sequential(
            nn.Linear(128 + 32, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, peptide_oh: torch.Tensor, hla_idx: torch.Tensor) -> torch.Tensor:
        x = peptide_oh.transpose(1, 2)  # (B, n_aa, L)
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.pool(x).squeeze(-1)  # (B, 128)
        h = self.hla_embed(hla_idx)    # (B, 32)
        combined = torch.cat([x, h], dim=-1)
        return self.fc(combined).squeeze(-1)


# ---------------------------------------------------------------------------
# Neoantigen predictor
# ---------------------------------------------------------------------------

class NeoantigenPredictor:
    """Predict neoantigens from somatic mutations.

    Pipeline:
        1. Generate candidate peptides from mutations (sliding window).
        2. Predict MHC-I binding for each peptide × HLA allele.
        3. Score immunogenicity and neoantigen quality.
        4. Prioritise by composite score for vaccine / biomarker use.
    """

    # Common HLA supertypes
    HLA_SUPERTYPES: dict[str, list[str]] = {
        "A02": ["HLA-A*02:01", "HLA-A*02:06", "HLA-A*02:03"],
        "A03": ["HLA-A*03:01", "HLA-A*11:01", "HLA-A*31:01"],
        "A01": ["HLA-A*01:01", "HLA-A*26:01"],
        "B07": ["HLA-B*07:02", "HLA-B*35:01", "HLA-B*51:01"],
        "B44": ["HLA-B*44:02", "HLA-B*44:03", "HLA-B*18:01"],
    }

    def __init__(
        self,
        binding_threshold_nm: float = 500.0,
        strong_threshold_nm: float = 50.0,
        max_peptide_len: int = 15,
        device: str | None = None,
    ) -> None:
        self.weak_threshold = binding_threshold_nm
        self.strong_threshold = strong_threshold_nm
        self.max_len = max_peptide_len
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._model = MHCBindingNet(max_peptide_len=max_peptide_len).to(self.device)
        self._hla_index: dict[str, int] = {}
        self._hla_counter = 0
        self._self_peptides: set[str] = set()
        logger.info("NeoantigenPredictor initialised (device=%s)", self.device)

    # ------------------------------------------------------------------
    # Self-proteome loading
    # ------------------------------------------------------------------

    def load_self_proteome(self, peptides: Sequence[str]) -> None:
        """Load a set of self peptides for foreignness calculation."""
        self._self_peptides = set(peptides)
        logger.info("Loaded %d self peptides", len(self._self_peptides))

    # ------------------------------------------------------------------
    # Peptide generation
    # ------------------------------------------------------------------

    def generate_peptides(
        self,
        mutations: Sequence[Mutation],
        window_sizes: Sequence[int] = (8, 9, 10, 11),
    ) -> list[Neopeptide]:
        """Generate candidate neopeptides using a sliding window around each mutation.

        For each mutation, slide windows of each size across the mutant
        context such that the mutated residue is included in the window.
        Also emit the corresponding wild-type peptide for agretopicity.
        """
        candidates: list[Neopeptide] = []
        for mut in mutations:
            if mut.variant_type != "missense" or not mut.mutant_context:
                continue

            mut_ctx = mut.mutant_context
            wt_ctx = mut.wild_type_context or mut_ctx

            # Find mutation position within context (centre)
            mut_pos = len(mut_ctx) // 2

            for wsize in window_sizes:
                start_min = max(0, mut_pos - wsize + 1)
                start_max = min(len(mut_ctx) - wsize, mut_pos)
                for start in range(start_min, start_max + 1):
                    pep = mut_ctx[start : start + wsize]
                    wt_pep = wt_ctx[start : start + wsize] if len(wt_ctx) >= start + wsize else ""

                    if len(pep) != wsize:
                        continue
                    # Must contain mutation
                    if not (start <= mut_pos < start + wsize):
                        continue
                    # Skip if has non-standard AA
                    if any(c not in AA_ALPHABET for c in pep.upper()):
                        continue

                    candidates.append(Neopeptide(
                        peptide=pep.upper(),
                        mutation=mut,
                        position_in_protein=start,
                        window_size=wsize,
                        wild_type_peptide=wt_pep.upper() if wt_pep else "",
                        gene=mut.gene,
                    ))

        logger.info(
            "Generated %d neopeptide candidates from %d mutations",
            len(candidates), len(mutations),
        )
        return candidates

    # ------------------------------------------------------------------
    # MHC-I binding prediction
    # ------------------------------------------------------------------

    def _get_hla_idx(self, allele: str) -> int:
        if allele not in self._hla_index:
            self._hla_index[allele] = self._hla_counter % 100
            self._hla_counter += 1
        return self._hla_index[allele]

    @torch.no_grad()
    def predict_mhc_binding(
        self,
        peptides: Sequence[str],
        hla_alleles: Sequence[str],
    ) -> list[MHCBindingPrediction]:
        """Predict MHC-I binding affinity for peptide × allele pairs."""
        self._model.eval()
        results: list[MHCBindingPrediction] = []

        for allele in hla_alleles:
            hla_idx = self._get_hla_idx(allele)
            for pep in peptides:
                oh = one_hot_encode(pep, self.max_len)
                pep_t = torch.tensor(oh, dtype=torch.float32, device=self.device).unsqueeze(0)
                hla_t = torch.tensor([hla_idx], dtype=torch.long, device=self.device)
                logit = self._model(pep_t, hla_t).item()

                # Map logit to affinity: lower logit → higher affinity
                affinity_nm = float(np.exp(5.0 - logit) * 10.0)
                affinity_nm = max(1.0, min(affinity_nm, 50000.0))

                is_strong = affinity_nm < self.strong_threshold
                is_weak = affinity_nm < self.weak_threshold
                presentation = max(0.0, 1.0 - np.log10(affinity_nm) / np.log10(50000))

                results.append(MHCBindingPrediction(
                    peptide=pep,
                    hla_allele=allele,
                    binding_affinity_nm=affinity_nm,
                    is_strong_binder=is_strong,
                    is_weak_binder=is_weak,
                    presentation_score=presentation,
                ))

        return results

    # ------------------------------------------------------------------
    # Immunogenicity scoring
    # ------------------------------------------------------------------

    def score_immunogenicity(
        self,
        peptide_mhc_pairs: Sequence[MHCBindingPrediction],
    ) -> list[MHCBindingPrediction]:
        """Score T-cell immunogenicity for predicted binders.

        Uses hydrophobicity at TCR-facing positions (P4, P5, P6 for
        9-mers) as a proxy for TCR recognition potential.
        """
        hydro = {
            "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8,
            "G": -0.4, "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8,
            "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5,
            "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
        }
        for pred in peptide_mhc_pairs:
            pep = pred.peptide
            # TCR-facing positions (0-indexed): positions 3, 4, 5 for 9-mers
            tcr_positions = [3, 4, 5] if len(pep) >= 9 else [len(pep) // 2]
            tcr_hydro = 0.0
            for p in tcr_positions:
                if p < len(pep):
                    tcr_hydro += hydro.get(pep[p], 0.0)
            tcr_hydro /= max(len(tcr_positions), 1)

            # Immunogenicity ~ binding strength × TCR recognition
            immuno = pred.presentation_score * (1.0 + max(tcr_hydro, 0.0) / 4.5)
            pred.presentation_score = float(np.clip(immuno, 0.0, 1.0))

        return list(peptide_mhc_pairs)

    # ------------------------------------------------------------------
    # Neoantigen quality
    # ------------------------------------------------------------------

    def neoantigen_quality(
        self,
        peptide: str,
        self_proteome: set[str] | None = None,
        wt_peptide: str = "",
        mut_affinity: float = 500.0,
        wt_affinity: float = 5000.0,
    ) -> dict[str, float]:
        """Compute neoantigen quality sub-scores.

        - foreignness: 1 − max similarity to any self peptide.
        - agretopicity: ratio of mutant to WT binding (higher is better).
        - DAI: differential agretopicity index = log(Kd_wt / Kd_mut).
        """
        proteome = self_proteome or self._self_peptides

        # Foreignness
        if proteome:
            max_sim = 0.0
            pep_set = set(peptide)
            for sp in proteome:
                overlap = len(pep_set & set(sp)) / max(len(pep_set | set(sp)), 1)
                if overlap > max_sim:
                    max_sim = overlap
            foreignness = 1.0 - max_sim
        else:
            foreignness = 0.5  # unknown

        # Agretopicity
        if wt_affinity > 0 and mut_affinity > 0:
            agretopicity = wt_affinity / mut_affinity
        else:
            agretopicity = 1.0

        # DAI
        dai = 0.0
        if mut_affinity > 0 and wt_affinity > 0:
            dai = float(np.log10(wt_affinity / mut_affinity))

        return {
            "foreignness": float(np.clip(foreignness, 0, 1)),
            "agretopicity": float(min(agretopicity, 100.0)),
            "dai": float(dai),
        }

    # ------------------------------------------------------------------
    # Prioritisation
    # ------------------------------------------------------------------

    def prioritize_neoantigens(
        self,
        neoantigen_scores: Sequence[NeoantigenScore],
        weights: dict[str, float] | None = None,
    ) -> list[NeoantigenScore]:
        """Rank neoantigens by composite quality score.

        Default weighting:
            quality = 0.30 * binding + 0.25 * foreignness + 0.20 * agretopicity
                    + 0.15 * expression + 0.10 * clonality
        """
        w = weights or {
            "binding": 0.30,
            "foreignness": 0.25,
            "agretopicity": 0.20,
            "expression": 0.15,
            "clonality": 0.10,
        }

        scored = list(neoantigen_scores)
        for neo in scored:
            binding_norm = max(0.0, 1.0 - np.log10(max(neo.binding_affinity_nm, 1.0)) / np.log10(50000))
            agreto_norm = min(neo.agretopicity / 10.0, 1.0)

            neo.quality_score = (
                w.get("binding", 0.3) * binding_norm
                + w.get("foreignness", 0.25) * neo.foreignness
                + w.get("agretopicity", 0.2) * agreto_norm
                + w.get("expression", 0.15) * neo.expression_level
                + w.get("clonality", 0.1) * neo.clonality
            )

        scored.sort(key=lambda n: n.quality_score, reverse=True)
        for rank, neo in enumerate(scored, 1):
            neo.priority_rank = rank

        logger.info(
            "Prioritised %d neoantigens. Top: %s (quality=%.3f)",
            len(scored),
            scored[0].peptide if scored else "none",
            scored[0].quality_score if scored else 0.0,
        )
        return scored
