"""
T-cell receptor repertoire analysis.

Analyses TCR sequencing data to compute clonality, diversity, V/J gene
usage, and clone tracking across time-points.  Designed for integration
with the immune profiling pipeline in RareOncoGraph.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import entropy as scipy_entropy
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA

from rareoncograph.exceptions import RareOncoGraphError
from rareoncograph.types import ConfidenceScore

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class TCRSequence:
    """Single T-cell receptor sequence record."""
    clone_id: str
    cdr3_aa: str
    cdr3_nt: str = ""
    v_gene: str = ""
    j_gene: str = ""
    d_gene: str = ""
    count: int = 1
    frequency: float = 0.0
    is_productive: bool = True
    sample_id: str = ""
    timepoint: str = ""


@dataclass
class DiversityMetrics:
    """Collection of repertoire diversity indices."""
    shannon_entropy: float = 0.0
    simpson_index: float = 0.0
    inverse_simpson: float = 0.0
    gini_coefficient: float = 0.0
    chao1_estimate: float = 0.0
    observed_richness: int = 0
    evenness: float = 0.0
    clonality: float = 0.0
    d50_index: float = 0.0


@dataclass
class VJUsage:
    """V and J gene usage statistics."""
    v_gene_counts: dict[str, int] = field(default_factory=dict)
    j_gene_counts: dict[str, int] = field(default_factory=dict)
    vj_pair_counts: dict[str, int] = field(default_factory=dict)
    top_v_genes: list[tuple[str, float]] = field(default_factory=list)
    top_j_genes: list[tuple[str, float]] = field(default_factory=list)
    skewness_v: float = 0.0
    skewness_j: float = 0.0


@dataclass
class CloneTrackingResult:
    """Result of tracking clones across time-points."""
    timepoint_ids: list[str] = field(default_factory=list)
    persistent_clones: list[str] = field(default_factory=list)
    expanding_clones: list[str] = field(default_factory=list)
    contracting_clones: list[str] = field(default_factory=list)
    novel_clones_per_timepoint: dict[str, list[str]] = field(default_factory=dict)
    turnover_rate: float = 0.0
    jaccard_similarity_pairs: list[tuple[str, str, float]] = field(default_factory=list)


@dataclass
class ExpandedClone:
    """A significantly expanded clone."""
    clone_id: str
    cdr3_aa: str
    frequency: float
    fold_change: float = 0.0
    p_value: float = 1.0
    v_gene: str = ""
    j_gene: str = ""


# ---------------------------------------------------------------------------
# TCR Analyzer
# ---------------------------------------------------------------------------

class TCRAnalyzer:
    """Analyse T-cell receptor repertoires from sequencing data.

    Supports bulk TCR-seq and single-cell TCR-seq inputs.  Computes
    standard diversity and clonality metrics, V/J usage, and longitudinal
    clone tracking.
    """

    def __init__(
        self,
        min_clone_count: int = 2,
        expansion_threshold: float = 2.0,
        productive_only: bool = True,
    ) -> None:
        self.min_clone_count = min_clone_count
        self.expansion_threshold = expansion_threshold
        self.productive_only = productive_only

    # ------------------------------------------------------------------
    # Clonality
    # ------------------------------------------------------------------

    def compute_clonality(
        self,
        clone_counts: np.ndarray | Sequence[int],
    ) -> float:
        """Compute Clonality = 1 − normalised Shannon entropy.

        Values close to 1 indicate oligoclonal; close to 0 indicate polyclonal.
        """
        counts = np.asarray(clone_counts, dtype=np.float64)
        counts = counts[counts > 0]
        if len(counts) <= 1:
            return 1.0

        freqs = counts / counts.sum()
        h = float(-np.sum(freqs * np.log2(freqs + 1e-30)))
        h_max = np.log2(len(freqs))
        if h_max == 0:
            return 1.0
        return float(1.0 - h / h_max)

    # ------------------------------------------------------------------
    # Diversity indices
    # ------------------------------------------------------------------

    def diversity_indices(
        self,
        clone_counts: np.ndarray | Sequence[int],
    ) -> DiversityMetrics:
        """Compute a full suite of diversity indices."""
        counts = np.asarray(clone_counts, dtype=np.float64)
        counts = counts[counts > 0]
        n = counts.sum()
        s = len(counts)

        if s == 0:
            return DiversityMetrics()

        freqs = counts / n

        # Shannon entropy (natural log)
        shannon = float(-np.sum(freqs * np.log(freqs + 1e-30)))

        # Simpson index (probability two random reads are same clone)
        simpson = float(np.sum(freqs ** 2))
        inv_simpson = 1.0 / max(simpson, 1e-12)

        # Gini coefficient
        gini = self._gini(counts)

        # Chao1 richness estimator
        f1 = float(np.sum(counts == 1))
        f2 = float(np.sum(counts == 2))
        chao1 = s + (f1 * (f1 - 1)) / (2 * max(f2, 1))

        # Evenness (Pielou's J)
        h_max = np.log(s) if s > 1 else 1.0
        evenness = shannon / h_max if h_max > 0 else 1.0

        # Clonality
        clonality = self.compute_clonality(counts)

        # D50: minimum clone fraction to reach 50 % of reads
        sorted_freqs = np.sort(freqs)[::-1]
        cum = np.cumsum(sorted_freqs)
        d50_idx = int(np.searchsorted(cum, 0.5)) + 1
        d50 = d50_idx / max(s, 1)

        return DiversityMetrics(
            shannon_entropy=shannon,
            simpson_index=simpson,
            inverse_simpson=inv_simpson,
            gini_coefficient=gini,
            chao1_estimate=chao1,
            observed_richness=s,
            evenness=evenness,
            clonality=clonality,
            d50_index=d50,
        )

    @staticmethod
    def _gini(values: np.ndarray) -> float:
        """Compute the Gini coefficient for inequality measurement."""
        v = np.sort(values.copy())
        n = len(v)
        if n == 0:
            return 0.0
        index = np.arange(1, n + 1)
        return float((2.0 * np.sum(index * v) / (n * np.sum(v))) - (n + 1) / n)

    # ------------------------------------------------------------------
    # V / J gene usage
    # ------------------------------------------------------------------

    def vj_gene_usage(
        self,
        tcr_sequences: Sequence[TCRSequence],
    ) -> VJUsage:
        """Compute V and J gene usage frequencies."""
        seqs = self._filter_productive(tcr_sequences)
        if not seqs:
            return VJUsage()

        v_counter: Counter[str] = Counter()
        j_counter: Counter[str] = Counter()
        vj_counter: Counter[str] = Counter()

        for seq in seqs:
            if seq.v_gene:
                v_counter[seq.v_gene] += seq.count
            if seq.j_gene:
                j_counter[seq.j_gene] += seq.count
            if seq.v_gene and seq.j_gene:
                vj_counter[f"{seq.v_gene}|{seq.j_gene}"] += seq.count

        total = sum(s.count for s in seqs)
        top_v = [(gene, cnt / total) for gene, cnt in v_counter.most_common(20)]
        top_j = [(gene, cnt / total) for gene, cnt in j_counter.most_common(20)]

        # Skewness of V-gene usage
        v_freqs = np.array(list(v_counter.values()), dtype=np.float64)
        j_freqs = np.array(list(j_counter.values()), dtype=np.float64)

        from scipy.stats import skew as sp_skew
        v_skew = float(sp_skew(v_freqs)) if len(v_freqs) > 2 else 0.0
        j_skew = float(sp_skew(j_freqs)) if len(j_freqs) > 2 else 0.0

        return VJUsage(
            v_gene_counts=dict(v_counter),
            j_gene_counts=dict(j_counter),
            vj_pair_counts=dict(vj_counter),
            top_v_genes=top_v,
            top_j_genes=top_j,
            skewness_v=v_skew,
            skewness_j=j_skew,
        )

    # ------------------------------------------------------------------
    # Clone tracking
    # ------------------------------------------------------------------

    def track_clones(
        self,
        timepoints: Sequence[tuple[str, Sequence[TCRSequence]]],
    ) -> CloneTrackingResult:
        """Track clonotype dynamics across ordered time-points.

        Parameters
        ----------
        timepoints : list of (timepoint_id, sequences).
        """
        tp_ids = [tp[0] for tp in timepoints]
        tp_clones: dict[str, dict[str, float]] = {}  # tp_id → {clone_id: freq}

        for tp_id, seqs in timepoints:
            filtered = self._filter_productive(seqs)
            total = sum(s.count for s in filtered) or 1
            freq_map: dict[str, float] = {}
            for s in filtered:
                freq_map[s.clone_id] = freq_map.get(s.clone_id, 0.0) + s.count / total
            tp_clones[tp_id] = freq_map

        # Persistent clones: present in ALL time-points
        all_ids = [set(c.keys()) for c in tp_clones.values()]
        persistent = sorted(set.intersection(*all_ids)) if all_ids else []

        # Expanding / contracting between first and last
        expanding: list[str] = []
        contracting: list[str] = []
        if len(tp_ids) >= 2:
            first = tp_clones[tp_ids[0]]
            last = tp_clones[tp_ids[-1]]
            for cid in persistent:
                fc = last.get(cid, 0.0) / max(first.get(cid, 1e-8), 1e-8)
                if fc >= self.expansion_threshold:
                    expanding.append(cid)
                elif fc <= 1.0 / self.expansion_threshold:
                    contracting.append(cid)

        # Novel clones per time-point
        novel_per_tp: dict[str, list[str]] = {}
        cumulative: set[str] = set()
        for tp_id in tp_ids:
            current = set(tp_clones[tp_id].keys())
            novel_per_tp[tp_id] = sorted(current - cumulative)
            cumulative |= current

        # Pairwise Jaccard
        jaccard_pairs: list[tuple[str, str, float]] = []
        for i in range(len(tp_ids)):
            for j in range(i + 1, len(tp_ids)):
                s_i = set(tp_clones[tp_ids[i]].keys())
                s_j = set(tp_clones[tp_ids[j]].keys())
                union = s_i | s_j
                if union:
                    jac = len(s_i & s_j) / len(union)
                else:
                    jac = 0.0
                jaccard_pairs.append((tp_ids[i], tp_ids[j], jac))

        # Turnover = 1 − Jaccard between consecutive time-points
        turnover_vals: list[float] = []
        for i in range(len(tp_ids) - 1):
            s_a = set(tp_clones[tp_ids[i]].keys())
            s_b = set(tp_clones[tp_ids[i + 1]].keys())
            union = s_a | s_b
            jac = len(s_a & s_b) / len(union) if union else 1.0
            turnover_vals.append(1.0 - jac)
        turnover = float(np.mean(turnover_vals)) if turnover_vals else 0.0

        return CloneTrackingResult(
            timepoint_ids=tp_ids,
            persistent_clones=persistent,
            expanding_clones=expanding,
            contracting_clones=contracting,
            novel_clones_per_timepoint=novel_per_tp,
            turnover_rate=turnover,
            jaccard_similarity_pairs=jaccard_pairs,
        )

    # ------------------------------------------------------------------
    # Expanded clone detection
    # ------------------------------------------------------------------

    def identify_expanded_clones(
        self,
        clone_counts: Mapping[str, int],
        threshold: float | None = None,
        cdr3_map: dict[str, str] | None = None,
    ) -> list[ExpandedClone]:
        """Identify clones expanded beyond a frequency threshold.

        Parameters
        ----------
        clone_counts : {clone_id: read_count}.
        threshold : frequency cutoff (default: top-5 percentile).
        cdr3_map : optional {clone_id: CDR3_aa} for annotation.
        """
        total = sum(clone_counts.values())
        if total == 0:
            return []

        freqs = {cid: cnt / total for cid, cnt in clone_counts.items()}

        if threshold is None:
            all_f = np.array(list(freqs.values()))
            threshold = float(np.percentile(all_f, 95))

        expanded: list[ExpandedClone] = []
        mean_freq = 1.0 / max(len(freqs), 1)

        for cid, freq in freqs.items():
            if freq >= threshold:
                cdr3 = (cdr3_map or {}).get(cid, "")
                fold = freq / max(mean_freq, 1e-12)
                # Approximate Poisson p-value for this count
                k = clone_counts[cid]
                lam = mean_freq * total
                from scipy.stats import poisson
                pval = float(1.0 - poisson.cdf(k - 1, lam))

                expanded.append(ExpandedClone(
                    clone_id=cid,
                    cdr3_aa=cdr3,
                    frequency=freq,
                    fold_change=fold,
                    p_value=pval,
                ))

        expanded.sort(key=lambda e: e.frequency, reverse=True)
        logger.info("Found %d expanded clones (threshold=%.4f)", len(expanded), threshold)
        return expanded

    # ------------------------------------------------------------------
    # CDR3 clustering
    # ------------------------------------------------------------------

    def cluster_cdr3(
        self,
        sequences: Sequence[TCRSequence],
        max_edit_distance: int = 1,
    ) -> list[list[str]]:
        """Cluster CDR3 amino-acid sequences by Levenshtein distance.

        Returns groups of clone IDs whose CDR3s are within
        *max_edit_distance* edits of each other.
        """
        seqs = self._filter_productive(sequences)
        if len(seqs) < 2:
            return [[s.clone_id for s in seqs]]

        n = len(seqs)
        dist_matrix = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            for j in range(i + 1, n):
                d = self._levenshtein(seqs[i].cdr3_aa, seqs[j].cdr3_aa)
                dist_matrix[i, j] = d
                dist_matrix[j, i] = d

        clustering = DBSCAN(eps=max_edit_distance + 0.5, min_samples=1, metric="precomputed")
        labels = clustering.fit_predict(dist_matrix)

        groups: dict[int, list[str]] = {}
        for idx, lab in enumerate(labels):
            groups.setdefault(lab, []).append(seqs[idx].clone_id)
        return list(groups.values())

    @staticmethod
    def _levenshtein(s1: str, s2: str) -> int:
        """Standard Levenshtein edit distance (dynamic programming)."""
        if len(s1) < len(s2):
            return TCRAnalyzer._levenshtein(s2, s1)
        if not s2:
            return len(s1)
        prev = list(range(len(s2) + 1))
        for i, c1 in enumerate(s1):
            curr = [i + 1]
            for j, c2 in enumerate(s2):
                cost = 0 if c1 == c2 else 1
                curr.append(min(curr[j] + 1, prev[j + 1] + 1, prev[j] + cost))
            prev = curr
        return prev[-1]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _filter_productive(self, seqs: Sequence[TCRSequence]) -> list[TCRSequence]:
        if self.productive_only:
            return [s for s in seqs if s.is_productive and s.count >= self.min_clone_count]
        return [s for s in seqs if s.count >= self.min_clone_count]
