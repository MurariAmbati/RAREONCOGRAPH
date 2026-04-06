"""
Tumor evolution tracking across serial biopsies.

Analyses variant allele frequencies (VAFs) over time to reconstruct
clonal dynamics, detect treatment-induced selection, identify
resistance emergence, and predict future tumour states.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from scipy.stats import fisher_exact, mannwhitneyu

from rareoncograph.exceptions import RareOncoGraphError

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class Timepoint:
    """A single biopsy / sequencing timepoint."""
    label: str
    time_days: float
    variant_vafs: dict[str, float] = field(default_factory=dict)   # variant_id -> VAF
    treatment: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CloneTrajectory:
    """VAF trajectory of a clone across timepoints."""
    clone_id: str
    variants: list[str]
    vafs_over_time: list[float]          # ordered by timepoint
    timepoints: list[str]
    trend: str = "stable"                # expanding, contracting, stable, emerged, lost


@dataclass
class SelectionEvent:
    """A detected selection event between two timepoints."""
    variant_id: str
    pre_vaf: float
    post_vaf: float
    fold_change: float
    direction: str               # positive, negative, neutral
    p_value: float = 1.0
    treatment: Optional[str] = None


@dataclass
class EvolutionResult:
    """Full evolution tracking result."""
    clone_trajectories: list[CloneTrajectory] = field(default_factory=list)
    selection_events: list[SelectionEvent] = field(default_factory=list)
    resistance_variants: list[str] = field(default_factory=list)
    phylogeny_newick: str = ""
    predicted_next_vafs: dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# TumorEvolutionTracker
# ---------------------------------------------------------------------------

class TumorEvolutionTracker:
    """Track molecular tumour evolution across serial timepoints.

    Parameters
    ----------
    vaf_threshold : float
        Minimum VAF to consider a variant present.
    cluster_distance : float
        Linkage distance cutoff for clone clustering.
    selection_fc_threshold : float
        Fold-change threshold to call a selection event.
    """

    def __init__(
        self,
        vaf_threshold: float = 0.02,
        cluster_distance: float = 0.10,
        selection_fc_threshold: float = 2.0,
    ) -> None:
        self.vaf_threshold = vaf_threshold
        self.cluster_distance = cluster_distance
        self.selection_fc_threshold = selection_fc_threshold

    # -- main entry --------------------------------------------------------

    def track_evolution(
        self,
        serial_samples: Sequence[Timepoint],
    ) -> EvolutionResult:
        """Track clonal evolution across ordered timepoints."""
        if len(serial_samples) < 2:
            raise RareOncoGraphError("Need at least 2 timepoints for evolution tracking.")

        # gather all variant ids
        all_variants: set[str] = set()
        for tp in serial_samples:
            all_variants.update(tp.variant_vafs.keys())
        variant_list = sorted(all_variants)

        # build VAF matrix (variants × timepoints)
        vaf_matrix = np.zeros((len(variant_list), len(serial_samples)))
        for j, tp in enumerate(serial_samples):
            for i, vid in enumerate(variant_list):
                vaf_matrix[i, j] = tp.variant_vafs.get(vid, 0.0)

        result = EvolutionResult()

        # cluster mutations into clones
        clone_labels = self._cluster_variants(vaf_matrix)
        clone_ids = sorted(set(clone_labels))

        for cid in clone_ids:
            mask = np.array([cl == cid for cl in clone_labels])
            clone_variants = [variant_list[i] for i in range(len(variant_list)) if mask[i]]
            mean_vafs = vaf_matrix[mask].mean(axis=0).tolist()
            tp_labels = [tp.label for tp in serial_samples]

            trend = self._classify_trend(mean_vafs)
            result.clone_trajectories.append(CloneTrajectory(
                clone_id=f"clone_{cid}",
                variants=clone_variants,
                vafs_over_time=mean_vafs,
                timepoints=tp_labels,
                trend=trend,
            ))

        # detect selection between consecutive timepoints
        for j in range(len(serial_samples) - 1):
            pre_tp = serial_samples[j]
            post_tp = serial_samples[j + 1]
            events = self.detect_selection(pre_tp, post_tp)
            result.selection_events.extend(events)

        # identify resistance variants
        result.resistance_variants = self._find_resistance_variants(
            serial_samples, variant_list, vaf_matrix
        )

        # build newick string from clone trajectories
        result.phylogeny_newick = self.build_phylogeny(
            {vid: vaf_matrix[i].tolist() for i, vid in enumerate(variant_list)}
        )

        # predict next state
        last_tp = serial_samples[-1]
        treatment = last_tp.treatment
        result.predicted_next_vafs = self.predict_next_state(
            {vid: vaf_matrix[i].tolist() for i, vid in enumerate(variant_list)},
            treatment,
        )

        logger.info(
            "Evolution tracked: %d clones, %d selection events, %d resistance variants",
            len(result.clone_trajectories), len(result.selection_events),
            len(result.resistance_variants),
        )
        return result

    # -- clone clustering --------------------------------------------------

    def _cluster_variants(self, vaf_matrix: np.ndarray) -> list[int]:
        """Cluster variants by VAF co-occurrence across timepoints."""
        n_variants = vaf_matrix.shape[0]
        if n_variants <= 1:
            return list(range(n_variants))

        dists = pdist(vaf_matrix, metric="euclidean")
        Z = linkage(dists, method="average")
        labels = fcluster(Z, t=self.cluster_distance, criterion="distance")
        return labels.tolist()

    # -- phylogeny ---------------------------------------------------------

    def build_phylogeny(
        self,
        variant_allele_frequencies: dict[str, list[float]],
    ) -> str:
        """Build a simple Newick phylogeny string from VAF trajectories.

        Uses UPGMA hierarchical clustering of variants by their temporal
        VAF profiles.
        """
        vids = sorted(variant_allele_frequencies.keys())
        if len(vids) <= 1:
            return f"({vids[0]}:0.0);" if vids else "();"

        mat = np.array([variant_allele_frequencies[v] for v in vids])
        dists = pdist(mat, metric="euclidean")
        Z = linkage(dists, method="average")
        return self._linkage_to_newick(Z, vids)

    @staticmethod
    def _linkage_to_newick(Z: np.ndarray, labels: list[str]) -> str:
        n = len(labels)
        nodes: dict[int, str] = {i: labels[i] for i in range(n)}
        for i, row in enumerate(Z):
            left, right, dist, _ = row
            left_lbl = nodes[int(left)]
            right_lbl = nodes[int(right)]
            half = dist / 2
            nodes[n + i] = f"({left_lbl}:{half:.4f},{right_lbl}:{half:.4f})"
        root = nodes[n + len(Z) - 1]
        return root + ";"

    # -- selection detection -----------------------------------------------

    def detect_selection(
        self,
        pre_treatment: Timepoint,
        post_treatment: Timepoint,
    ) -> list[SelectionEvent]:
        """Detect selection events between two timepoints."""
        events: list[SelectionEvent] = []
        all_variants = set(pre_treatment.variant_vafs) | set(post_treatment.variant_vafs)

        for vid in all_variants:
            pre_vaf = pre_treatment.variant_vafs.get(vid, 0.0)
            post_vaf = post_treatment.variant_vafs.get(vid, 0.0)

            if pre_vaf < self.vaf_threshold and post_vaf < self.vaf_threshold:
                continue

            denom = max(pre_vaf, 1e-6)
            fc = post_vaf / denom

            if fc >= self.selection_fc_threshold:
                direction = "positive"
            elif fc <= 1.0 / self.selection_fc_threshold:
                direction = "negative"
            else:
                direction = "neutral"

            # Fisher exact test approximation using counts
            depth = 500
            pre_alt = int(round(pre_vaf * depth))
            post_alt = int(round(post_vaf * depth))
            pre_ref = depth - pre_alt
            post_ref = depth - post_alt
            _, p_val = fisher_exact([[pre_alt, pre_ref], [post_alt, post_ref]])

            if direction != "neutral":
                events.append(SelectionEvent(
                    variant_id=vid,
                    pre_vaf=pre_vaf,
                    post_vaf=post_vaf,
                    fold_change=fc,
                    direction=direction,
                    p_value=p_val,
                    treatment=post_treatment.treatment,
                ))

        return events

    # -- resistance monitoring --------------------------------------------

    def monitor_resistance(
        self,
        timepoint_data: Sequence[Timepoint],
    ) -> list[str]:
        """Identify variants that emerge or expand during treatment."""
        return self._find_resistance_variants(
            timepoint_data,
            sorted({v for tp in timepoint_data for v in tp.variant_vafs}),
            self._build_vaf_matrix(timepoint_data),
        )

    def _find_resistance_variants(
        self,
        timepoints: Sequence[Timepoint],
        variant_list: list[str],
        vaf_matrix: np.ndarray,
    ) -> list[str]:
        """Variants that consistently increase during treatment."""
        resistance: list[str] = []
        for i, vid in enumerate(variant_list):
            trajectory = vaf_matrix[i]
            if len(trajectory) < 2:
                continue
            # check monotonically increasing in last half of timepoints
            mid = max(len(trajectory) // 2, 1)
            later = trajectory[mid:]
            diffs = np.diff(later)
            if np.all(diffs > 0) and later[-1] > self.vaf_threshold * 2:
                resistance.append(vid)
        return resistance

    # -- predict next state -----------------------------------------------

    def predict_next_state(
        self,
        current_state: dict[str, list[float]],
        treatment: Optional[str] = None,
    ) -> dict[str, float]:
        """Extrapolate VAFs one step using linear regression on history."""
        predicted: dict[str, float] = {}
        for vid, vafs in current_state.items():
            if len(vafs) < 2:
                predicted[vid] = vafs[-1] if vafs else 0.0
                continue
            x = np.arange(len(vafs))
            coeffs = np.polyfit(x, vafs, deg=1)
            next_val = float(np.polyval(coeffs, len(vafs)))
            predicted[vid] = max(0.0, min(1.0, next_val))
        return predicted

    # -- internal helpers --------------------------------------------------

    @staticmethod
    def _build_vaf_matrix(timepoints: Sequence[Timepoint]) -> np.ndarray:
        all_v = sorted({v for tp in timepoints for v in tp.variant_vafs})
        mat = np.zeros((len(all_v), len(timepoints)))
        for j, tp in enumerate(timepoints):
            for i, vid in enumerate(all_v):
                mat[i, j] = tp.variant_vafs.get(vid, 0.0)
        return mat

    @staticmethod
    def _classify_trend(vafs: list[float]) -> str:
        if len(vafs) < 2:
            return "stable"
        first, last = vafs[0], vafs[-1]
        if last > first * 1.5:
            return "expanding"
        if last < first * 0.5:
            return "contracting"
        if first < 0.01 and last > 0.05:
            return "emerged"
        if first > 0.05 and last < 0.01:
            return "lost"
        return "stable"
