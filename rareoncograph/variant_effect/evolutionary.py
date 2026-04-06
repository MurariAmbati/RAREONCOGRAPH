"""
Evolutionary conservation analysis for variant effect prediction.

Provides MSA-based conservation scoring, SIFT-like deleteriousness
prediction, position-specific scoring matrices (PSSM), and direct
coupling analysis (DCA) for co-evolution detection.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
from scipy.special import softmax
from scipy.stats import entropy
from sklearn.decomposition import PCA

from rareoncograph.constants import NodeType
from rareoncograph.exceptions import RareOncoGraphError
from rareoncograph.types import GeneSymbol, ConfidenceScore

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")
AA_TO_IDX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
N_AA = len(AMINO_ACIDS)
GAP_CHAR = "-"
PSEUDOCOUNT = 0.01
SIFT_DELETERIOUS_THRESHOLD = 0.05
CONSERVATION_HIGH_THRESHOLD = 0.8

# BLOSUM62-derived background frequencies (Robinson & Robinson, 1991)
BG_FREQ = np.array([
    0.0743, 0.0178, 0.0537, 0.0594, 0.0370, 0.0745, 0.0224, 0.0538,
    0.0585, 0.0943, 0.0236, 0.0426, 0.0509, 0.0399, 0.0515, 0.0713,
    0.0576, 0.0656, 0.0133, 0.0296,
])
BG_FREQ = BG_FREQ / BG_FREQ.sum()  # re-normalize

# BLOSUM62 substitution matrix (log-odds, half-bit)
_BLOSUM62_FLAT = [
    4,-1,-2,-2,0,-1,-1,0,-2,-1,-1,-1,-1,-2,-1,1,0,-3,-2,0,
    -1,5,0,-2,-3,1,0,-2,0,-3,-2,2,-1,-3,-2,-1,-1,-3,-2,-3,
    -2,0,6,1,-3,0,0,0,1,-3,-3,0,-2,-3,-2,1,0,-4,-2,-3,
    -2,-2,1,6,-3,0,2,-1,-1,-3,-4,-1,-3,-3,-1,0,-1,-4,-3,-3,
    0,-3,-3,-3,9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1,
    -1,1,0,0,-3,5,2,-2,0,-3,-2,1,0,-3,-1,0,-1,-2,-1,-2,
    -1,0,0,2,-4,2,5,-2,0,-3,-3,1,-2,-3,-1,0,-1,-3,-2,-2,
    0,-2,0,-1,-3,-2,-2,6,-2,-4,-4,-2,-3,-3,-2,0,-2,-2,-3,-3,
    -2,0,1,-1,-3,0,0,-2,8,-3,-3,-1,-2,-1,-2,-1,-2,-2,2,-3,
    -1,-3,-3,-3,-1,-3,-3,-4,-3,4,2,-3,1,0,-3,-2,-1,-3,-1,3,
    -1,-2,-3,-4,-1,-2,-3,-4,-3,2,4,-2,2,0,-3,-2,-1,-2,-1,1,
    -1,2,0,-1,-3,1,1,-2,-1,-3,-2,5,-1,-3,-1,0,-1,-3,-2,-2,
    -1,-1,-2,-3,-1,0,-2,-3,-2,1,2,-1,5,0,-2,-1,-1,-1,-1,1,
    -2,-3,-3,-3,-2,-3,-3,-3,-1,0,0,-3,0,6,-4,-2,-2,1,3,-1,
    -1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4,7,-1,-1,-4,-3,-2,
    1,-1,1,0,-1,0,0,0,-1,-2,-2,0,-1,-2,-1,4,1,-3,-2,-2,
    0,-1,0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1,1,5,-2,-2,0,
    -3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1,1,-4,-3,-2,11,2,-3,
    -2,-2,-2,-3,-2,-1,-2,-3,2,-1,-1,-2,-1,3,-3,-2,-2,2,7,-1,
    0,-3,-3,-3,-1,-2,-2,-3,-3,3,1,-2,1,-1,-2,-2,0,-3,-1,4,
]
BLOSUM62 = np.array(_BLOSUM62_FLAT, dtype=np.float64).reshape(N_AA, N_AA)


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class MSAColumn:
    """Amino acid counts and frequencies at a single alignment column."""
    position: int
    counts: np.ndarray  # shape (20,)
    frequencies: np.ndarray  # shape (20,), with pseudocounts
    gap_fraction: float
    n_sequences: int
    consensus_aa: str
    shannon_entropy: float
    conservation_score: float  # 0–1


@dataclass
class ConservationResult:
    """Conservation analysis for a single residue position."""
    position: int
    residue: str
    conservation: float  # Jensen-Shannon divergence against background
    shannon_entropy: float
    relative_entropy: float
    consensus_aa: str
    is_highly_conserved: bool
    n_effective_sequences: float


@dataclass
class SIFTResult:
    """SIFT-like prediction for a single variant."""
    gene: str
    position: int
    wild_type: str
    mutant: str
    score: float  # lower = more deleterious
    prediction: str  # "deleterious" or "tolerated"
    median_conservation: float
    n_sequences: int
    confidence: ConfidenceScore


@dataclass
class PSSMScore:
    """Position-specific scoring matrix score for a variant."""
    position: int
    wild_type: str
    mutant: str
    wt_score: float
    mut_score: float
    delta_score: float  # negative = unfavorable substitution
    percentile: float  # relative to all possible substitutions at this site


@dataclass
class CoevolutionPartner:
    """A residue that co-evolves with a query position."""
    position_a: int
    position_b: int
    dca_score: float  # direct information
    mutual_information: float
    corrected_mi: float  # APC-corrected
    distance_angstrom: float | None = None


# ---------------------------------------------------------------------------
# EvolutionaryAnalyzer
# ---------------------------------------------------------------------------

class EvolutionaryAnalyzer:
    """MSA-based evolutionary conservation and co-evolution analysis.

    Accepts a multiple sequence alignment (MSA) as a 2-D character array
    or list of sequences.  Computes per-column frequencies, PSSM,
    SIFT-like scores, and DCA co-evolution coupling scores.
    """

    def __init__(
        self,
        pseudocount_weight: float = PSEUDOCOUNT,
        sequence_reweighting_threshold: float = 0.8,
        sift_threshold: float = SIFT_DELETERIOUS_THRESHOLD,
    ) -> None:
        self._pseudocount = pseudocount_weight
        self._reweight_threshold = sequence_reweighting_threshold
        self._sift_threshold = sift_threshold
        self._msa: np.ndarray | None = None  # (n_seq, n_pos) int array
        self._weights: np.ndarray | None = None  # per-sequence weights
        self._freq: np.ndarray | None = None  # (n_pos, 20)
        self._pssm: np.ndarray | None = None  # (n_pos, 20)
        self._n_eff: float = 0.0
        self._gene: str = ""

    # ---- public API -------------------------------------------------------

    def fit(self, msa: Sequence[str], gene: str = "") -> None:
        """Fit the analyzer on a multiple sequence alignment.

        Parameters
        ----------
        msa : list of str
            Equal-length aligned sequences.  Standard 1-letter codes plus '-'.
        gene : str
            Gene symbol (for labeling outputs).
        """
        if not msa:
            raise RareOncoGraphError("MSA is empty")
        self._gene = gene
        self._msa = self._encode_msa(msa)
        self._weights = self._compute_sequence_weights(self._msa)
        self._n_eff = float(self._weights.sum())
        self._freq = self._compute_weighted_frequencies(self._msa, self._weights)
        self._pssm = self._build_pssm(self._freq)
        logger.info(
            "Fitted EvolutionaryAnalyzer on %d sequences × %d positions (Neff=%.1f)",
            self._msa.shape[0], self._msa.shape[1], self._n_eff,
        )

    def compute_conservation(self, position: int) -> ConservationResult:
        """Compute conservation metrics at a single alignment column.

        Uses Jensen-Shannon divergence against BLOSUM62 background.
        """
        self._require_fitted()
        col_idx = position - 1
        assert self._freq is not None and self._msa is not None
        if col_idx < 0 or col_idx >= self._freq.shape[0]:
            raise RareOncoGraphError(f"Position {position} out of range")

        freq = self._freq[col_idx]
        se = entropy(freq + 1e-12, base=2)
        re = entropy(freq + 1e-12, BG_FREQ + 1e-12, base=2)
        jsd = self._jensen_shannon(freq, BG_FREQ)

        consensus_idx = int(np.argmax(freq))
        consensus_aa = AMINO_ACIDS[consensus_idx]

        return ConservationResult(
            position=position,
            residue=consensus_aa,
            conservation=jsd,
            shannon_entropy=se,
            relative_entropy=re,
            consensus_aa=consensus_aa,
            is_highly_conserved=jsd > CONSERVATION_HIGH_THRESHOLD,
            n_effective_sequences=self._n_eff,
        )

    def conservation_profile(self) -> list[ConservationResult]:
        """Compute conservation across all positions."""
        self._require_fitted()
        assert self._freq is not None
        return [self.compute_conservation(i + 1) for i in range(self._freq.shape[0])]

    def sift_score(self, position: int, mutant_aa: str) -> SIFTResult:
        """Compute a SIFT-like score for a single substitution.

        The score is the normalized frequency of the mutant amino acid
        at the alignment position.  Scores ≤ 0.05 are *deleterious*.
        """
        self._require_fitted()
        col_idx = position - 1
        assert self._freq is not None and self._msa is not None

        if col_idx < 0 or col_idx >= self._freq.shape[0]:
            raise RareOncoGraphError(f"Position {position} out of range")

        if mutant_aa not in AA_TO_IDX:
            raise RareOncoGraphError(f"Unknown amino acid: {mutant_aa}")

        freq = self._freq[col_idx]
        mut_idx = AA_TO_IDX[mutant_aa]
        wt_idx = int(np.argmax(freq))
        wt_aa = AMINO_ACIDS[wt_idx]

        # SIFT: normalized probability at the mutant position
        raw_score = float(freq[mut_idx])
        # Median conservation info
        median_cons = float(np.median([self._jensen_shannon(self._freq[i], BG_FREQ)
                                        for i in range(self._freq.shape[0])]))

        # Scale by median conservation (SIFT adjustment)
        if median_cons > 0:
            adjusted = raw_score / max(freq.max(), 1e-6)
        else:
            adjusted = raw_score

        score = float(np.clip(adjusted, 0.0, 1.0))
        prediction = "deleterious" if score <= self._sift_threshold else "tolerated"
        n_seq = self._msa.shape[0]

        confidence = min(1.0, self._n_eff / 50.0) * min(1.0, n_seq / 100.0)

        return SIFTResult(
            gene=self._gene,
            position=position,
            wild_type=wt_aa,
            mutant=mutant_aa,
            score=score,
            prediction=prediction,
            median_conservation=median_cons,
            n_sequences=n_seq,
            confidence=confidence,
        )

    def pssm_score(self, position: int, mutant_aa: str) -> PSSMScore:
        """Look up the PSSM delta score for a substitution."""
        self._require_fitted()
        col_idx = position - 1
        assert self._pssm is not None and self._freq is not None

        if col_idx < 0 or col_idx >= self._pssm.shape[0]:
            raise RareOncoGraphError(f"Position {position} out of range")
        if mutant_aa not in AA_TO_IDX:
            raise RareOncoGraphError(f"Unknown amino acid: {mutant_aa}")

        wt_idx = int(np.argmax(self._freq[col_idx]))
        mut_idx = AA_TO_IDX[mutant_aa]

        wt_score = float(self._pssm[col_idx, wt_idx])
        mut_score = float(self._pssm[col_idx, mut_idx])
        delta = mut_score - wt_score

        # Percentile among all substitutions at this position
        all_scores = self._pssm[col_idx] - wt_score
        percentile = float(np.mean(all_scores <= delta))

        return PSSMScore(
            position=position,
            wild_type=AMINO_ACIDS[wt_idx],
            mutant=mutant_aa,
            wt_score=wt_score,
            mut_score=mut_score,
            delta_score=delta,
            percentile=percentile,
        )

    def coevolution_partners(
        self,
        position: int,
        top_k: int = 10,
        min_score: float = 0.0,
    ) -> list[CoevolutionPartner]:
        """Find residues co-evolving with the query position using DCA.

        Computes mutual information with average product correction (APC),
        then applies a mean-field DCA approximation.
        """
        self._require_fitted()
        assert self._msa is not None and self._freq is not None
        col_idx = position - 1
        n_pos = self._freq.shape[0]

        if col_idx < 0 or col_idx >= n_pos:
            raise RareOncoGraphError(f"Position {position} out of range")

        # Compute pairwise MI matrix (or use cached)
        mi_matrix = self._compute_mi_matrix()
        apc_matrix = self._apc_correction(mi_matrix)

        # DCA scores via mean-field inverse
        dca_scores = self._mean_field_dca(col_idx, apc_matrix)

        partners: list[CoevolutionPartner] = []
        ranked = np.argsort(-dca_scores)

        for idx in ranked[:top_k + 1]:
            if idx == col_idx:
                continue
            dca_val = float(dca_scores[idx])
            if dca_val < min_score:
                break
            partners.append(CoevolutionPartner(
                position_a=position,
                position_b=idx + 1,
                dca_score=dca_val,
                mutual_information=float(mi_matrix[col_idx, idx]),
                corrected_mi=float(apc_matrix[col_idx, idx]),
            ))
            if len(partners) >= top_k:
                break

        return partners

    # ---- private helpers --------------------------------------------------

    def _require_fitted(self) -> None:
        if self._msa is None:
            raise RareOncoGraphError("EvolutionaryAnalyzer not fitted — call fit() first")

    def _encode_msa(self, msa: Sequence[str]) -> np.ndarray:
        """Encode character MSA to integer array (gap = -1)."""
        n_seq = len(msa)
        n_pos = len(msa[0])
        encoded = np.full((n_seq, n_pos), -1, dtype=np.int8)
        for i, seq in enumerate(msa):
            for j, ch in enumerate(seq):
                ch_upper = ch.upper()
                if ch_upper in AA_TO_IDX:
                    encoded[i, j] = AA_TO_IDX[ch_upper]
        return encoded

    def _compute_sequence_weights(self, msa: np.ndarray) -> np.ndarray:
        """Henikoff-style sequence reweighting by pairwise identity."""
        n_seq, n_pos = msa.shape
        if n_seq <= 1:
            return np.ones(n_seq)

        # For large MSAs, use sampling
        if n_seq > 5000:
            sample_idx = np.random.choice(n_seq, 5000, replace=False)
            msa_sample = msa[sample_idx]
        else:
            msa_sample = msa
            sample_idx = np.arange(n_seq)

        weights = np.ones(n_seq)
        n_sample = msa_sample.shape[0]

        for i in range(n_sample):
            ident_count = 0
            for j in range(i + 1, n_sample):
                identity = np.mean(msa_sample[i] == msa_sample[j])
                if identity > self._reweight_threshold:
                    ident_count += 1
            weights[sample_idx[i]] = 1.0 / max(ident_count, 1)

        return weights / weights.sum() * n_seq

    def _compute_weighted_frequencies(self, msa: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Weighted amino acid frequencies with pseudocounts."""
        n_seq, n_pos = msa.shape
        freq = np.zeros((n_pos, N_AA), dtype=np.float64)

        for s in range(n_seq):
            for p in range(n_pos):
                aa = msa[s, p]
                if 0 <= aa < N_AA:
                    freq[p, aa] += weights[s]

        # Add pseudocounts
        total = freq.sum(axis=1, keepdims=True)
        total = np.maximum(total, 1e-10)
        freq = (1.0 - self._pseudocount) * (freq / total) + self._pseudocount * BG_FREQ.reshape(1, -1)

        # Renormalize
        freq = freq / freq.sum(axis=1, keepdims=True)
        return freq

    def _build_pssm(self, freq: np.ndarray) -> np.ndarray:
        """Build log-odds PSSM from frequencies."""
        log_odds = np.log2((freq + 1e-10) / (BG_FREQ.reshape(1, -1) + 1e-10))
        return log_odds

    def _jensen_shannon(self, p: np.ndarray, q: np.ndarray) -> float:
        """Jensen-Shannon divergence (base 2)."""
        m = 0.5 * (p + q)
        jsd = 0.5 * entropy(p + 1e-12, m + 1e-12, base=2) + 0.5 * entropy(q + 1e-12, m + 1e-12, base=2)
        return float(np.clip(jsd, 0.0, 1.0))

    def _compute_mi_matrix(self) -> np.ndarray:
        """Compute pairwise mutual information matrix."""
        assert self._msa is not None and self._weights is not None
        n_seq, n_pos = self._msa.shape
        freq = self._freq
        assert freq is not None

        # Joint frequency matrices (expensive, so subsample if large)
        mi = np.zeros((n_pos, n_pos), dtype=np.float64)

        # Pre-compute single-site frequencies
        fi = freq  # (n_pos, 20)

        for a in range(n_pos):
            for b in range(a + 1, n_pos):
                # Joint frequency
                fij = np.zeros((N_AA, N_AA), dtype=np.float64)
                for s in range(n_seq):
                    aa_a = self._msa[s, a]
                    aa_b = self._msa[s, b]
                    if 0 <= aa_a < N_AA and 0 <= aa_b < N_AA:
                        fij[aa_a, aa_b] += self._weights[s]

                total = fij.sum()
                if total > 0:
                    fij /= total
                    fij = (1 - self._pseudocount) * fij + self._pseudocount * np.outer(BG_FREQ, BG_FREQ)
                    fij /= fij.sum()

                    # MI = sum fij * log(fij / fi*fj)
                    for x in range(N_AA):
                        for y in range(N_AA):
                            if fij[x, y] > 1e-12:
                                expected = fi[a, x] * fi[b, y]
                                if expected > 1e-12:
                                    mi[a, b] += fij[x, y] * math.log2(fij[x, y] / expected)

                mi[b, a] = mi[a, b]

        return mi

    def _apc_correction(self, mi: np.ndarray) -> np.ndarray:
        """Average Product Correction for mutual information."""
        n = mi.shape[0]
        row_means = mi.sum(axis=1) / max(n - 1, 1)
        total_mean = row_means.sum() / max(n, 1)
        apc = np.zeros_like(mi)

        for i in range(n):
            for j in range(i + 1, n):
                correction = row_means[i] * row_means[j] / max(total_mean, 1e-12)
                apc[i, j] = max(mi[i, j] - correction, 0.0)
                apc[j, i] = apc[i, j]

        return apc

    def _mean_field_dca(self, query_col: int, apc_mi: np.ndarray) -> np.ndarray:
        """Mean-field DCA approximation: use inverse covariance as coupling proxy.

        For computational efficiency, uses the APC-corrected MI as a proxy
        for direct couplings, with a shrinkage correction.
        """
        n_pos = apc_mi.shape[0]
        # Regularized pseudo-inverse of MI matrix gives direct couplings
        reg = 0.01 * np.eye(n_pos)
        try:
            precision = np.linalg.inv(apc_mi + reg)
        except np.linalg.LinAlgError:
            precision = np.linalg.pinv(apc_mi + reg)

        # Direct information for the query column
        di = np.abs(precision[query_col])
        di[query_col] = 0.0

        # Normalize to 0-1
        max_val = di.max()
        if max_val > 0:
            di = di / max_val

        return di

    def generate_synthetic_msa(
        self,
        sequence: str,
        n_sequences: int = 200,
        mutation_rate: float = 0.15,
        conservation_bias: float = 0.7,
    ) -> list[str]:
        """Generate a synthetic MSA for testing when no real alignment is available.

        Uses a simple evolutionary model: conserved sites mutate less.
        """
        rng = np.random.RandomState(abs(hash(sequence)) % (2**31))
        seqs = [sequence]

        for _ in range(n_sequences - 1):
            new_seq = list(sequence)
            for j, aa in enumerate(sequence):
                if aa not in AA_TO_IDX:
                    continue
                # Position-specific mutation rate: vary conservation
                pos_rate = mutation_rate * (1.0 - conservation_bias * ((j * 7 + 3) % 10) / 10.0)
                if rng.random() < pos_rate:
                    # Weighted by BLOSUM62 row for realistic substitution
                    aa_idx = AA_TO_IDX[aa]
                    blosum_row = BLOSUM62[aa_idx].copy()
                    probs = softmax(blosum_row)
                    new_aa_idx = rng.choice(N_AA, p=probs)
                    new_seq[j] = AMINO_ACIDS[new_aa_idx]
            seqs.append("".join(new_seq))

        return seqs
