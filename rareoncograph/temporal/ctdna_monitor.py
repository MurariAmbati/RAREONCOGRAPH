"""
Circulating tumour DNA (ctDNA) monitoring module.

Tracks tumour fraction over time from liquid biopsies, detects minimal
residual disease (MRD), provides early relapse prediction from rising
ctDNA kinetics, and supports clone-specific ctDNA tracking.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import linregress

from rareoncograph.exceptions import RareOncoGraphError

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class CtDNATimepoint:
    """A single liquid-biopsy timepoint."""
    label: str
    time_days: float
    variant_vafs: dict[str, float] = field(default_factory=dict)
    total_cfDNA_ng_ml: Optional[float] = None
    treatment: Optional[str] = None


@dataclass
class TumorFractionEstimate:
    """Estimated tumour fraction at a timepoint."""
    time_days: float
    tumor_fraction: float
    method: str = "max_vaf"
    confidence_interval: tuple[float, float] = (0.0, 1.0)


@dataclass
class MRDResult:
    """Minimal Residual Disease detection result."""
    detected: bool = False
    tumor_fraction: float = 0.0
    detection_timepoint: Optional[str] = None
    variant_evidence: dict[str, float] = field(default_factory=dict)
    sensitivity: float = 0.0


@dataclass
class RelapseRisk:
    """Predicted relapse risk from ctDNA kinetics."""
    risk_score: float = 0.0   # 0-1
    risk_category: str = "low"  # low, moderate, high
    doubling_time_days: Optional[float] = None
    projected_days_to_threshold: Optional[float] = None
    slope: float = 0.0


@dataclass
class ResponseAssessment:
    """ctDNA-based treatment response assessment."""
    response_category: str = "stable_disease"
    log2_fold_change: float = 0.0
    clearance_rate: Optional[float] = None
    nadir_time_days: Optional[float] = None
    nadir_fraction: float = 0.0
    molecular_response: bool = False


# ---------------------------------------------------------------------------
# CtDNAMonitor
# ---------------------------------------------------------------------------

class CtDNAMonitor:
    """Liquid biopsy / ctDNA monitoring module.

    Parameters
    ----------
    mrd_threshold : float
        Tumour fraction below which MRD is considered undetectable.
    relapse_doubling_cutoff : float
        Doubling-time (days) below which relapse risk is high.
    response_log2fc_cutoff : float
        Log2 fold-change cutoff for molecular response classification.
    min_variants_for_tracking : int
        Minimum variant count for reliable clone tracking.
    """

    def __init__(
        self,
        mrd_threshold: float = 0.001,
        relapse_doubling_cutoff: float = 21.0,
        response_log2fc_cutoff: float = -1.0,
        min_variants_for_tracking: int = 2,
    ) -> None:
        self.mrd_threshold = mrd_threshold
        self.relapse_doubling_cutoff = relapse_doubling_cutoff
        self.response_log2fc_cutoff = response_log2fc_cutoff
        self.min_variants_for_tracking = min_variants_for_tracking

    # -- tumour fraction ---------------------------------------------------

    def compute_tumor_fraction(
        self,
        ctdna_vafs: dict[str, float],
        method: str = "max_vaf",
    ) -> float:
        """Estimate tumour fraction from a set of ctDNA VAFs.

        Methods
        -------
        max_vaf : 2 × max(VAFs) — assumes at least one clonal heterozygous.
        mean_clonal : 2 × mean of top-quartile VAFs.
        ichor : placeholder for ichorCNA-style shallow-WGS estimate.
        """
        if not ctdna_vafs:
            return 0.0

        vals = np.array(list(ctdna_vafs.values()))

        if method == "max_vaf":
            return float(min(2.0 * vals.max(), 1.0))

        if method == "mean_clonal":
            q75 = np.percentile(vals, 75)
            clonal = vals[vals >= q75]
            return float(min(2.0 * clonal.mean(), 1.0)) if len(clonal) else 0.0

        if method == "ichor":
            # simplified: use median VAF × 2 as proxy
            return float(min(2.0 * np.median(vals), 1.0))

        return float(min(2.0 * vals.max(), 1.0))

    # -- MRD detection -----------------------------------------------------

    def detect_mrd(
        self,
        ctdna_levels: Sequence[CtDNATimepoint],
        threshold: Optional[float] = None,
    ) -> MRDResult:
        """Detect minimal residual disease across serial ctDNA timepoints.

        Scans post-treatment timepoints for any tumour fraction above
        *threshold*.
        """
        threshold = threshold or self.mrd_threshold
        result = MRDResult(sensitivity=threshold)

        for tp in ctdna_levels:
            tf = self.compute_tumor_fraction(tp.variant_vafs)
            if tf >= threshold:
                result.detected = True
                result.tumor_fraction = tf
                result.detection_timepoint = tp.label
                result.variant_evidence = {
                    v: vaf for v, vaf in tp.variant_vafs.items() if vaf > 0
                }
                logger.info(
                    "MRD detected at %s  TF=%.6f  threshold=%.6f",
                    tp.label, tf, threshold,
                )
                return result

        logger.info("MRD not detected above threshold %.6f", threshold)
        return result

    # -- clone tracking in blood -------------------------------------------

    def track_clones_in_blood(
        self,
        serial_ctdna: Sequence[CtDNATimepoint],
    ) -> dict[str, list[float]]:
        """Track individual variant VAFs over serial liquid biopsies.

        Returns ``{variant_id: [vaf_t0, vaf_t1, ...]}``.
        """
        all_variants: set[str] = set()
        for tp in serial_ctdna:
            all_variants.update(tp.variant_vafs.keys())

        trajectories: dict[str, list[float]] = {v: [] for v in sorted(all_variants)}
        for tp in serial_ctdna:
            for vid in trajectories:
                trajectories[vid].append(tp.variant_vafs.get(vid, 0.0))

        # filter out variants with too few detections
        filtered: dict[str, list[float]] = {}
        for vid, vafs in trajectories.items():
            detected = sum(1 for v in vafs if v > 0)
            if detected >= self.min_variants_for_tracking:
                filtered[vid] = vafs

        logger.info(
            "Tracking %d / %d variants in blood across %d timepoints",
            len(filtered), len(trajectories), len(serial_ctdna),
        )
        return filtered

    # -- relapse prediction ------------------------------------------------

    def predict_relapse(
        self,
        ctdna_trajectory: Sequence[CtDNATimepoint],
    ) -> RelapseRisk:
        """Predict relapse risk from ctDNA kinetics.

        Fits an exponential growth model to rising tumour-fraction and
        estimates doubling time.
        """
        if len(ctdna_trajectory) < 2:
            return RelapseRisk(risk_score=0.0, risk_category="low")

        times = np.array([tp.time_days for tp in ctdna_trajectory])
        tfs = np.array([
            self.compute_tumor_fraction(tp.variant_vafs)
            for tp in ctdna_trajectory
        ])

        # find the nadir and only use the rising portion after it
        nadir_idx = int(np.argmin(tfs))
        rising_times = times[nadir_idx:]
        rising_tfs = tfs[nadir_idx:]

        if len(rising_times) < 2 or rising_tfs[-1] <= rising_tfs[0]:
            return RelapseRisk(risk_score=0.1, risk_category="low", slope=0.0)

        # log-linear regression on rising segment
        log_tfs = np.log(np.clip(rising_tfs, 1e-10, None))
        slope, intercept, r_value, p_value, std_err = linregress(rising_times, log_tfs)

        doubling_time = np.log(2) / slope if slope > 0 else None

        # risk scoring
        risk_score = 0.0
        if slope > 0:
            risk_score = min(1.0, slope * 100)  # scale slope to 0-1
        if doubling_time and doubling_time < self.relapse_doubling_cutoff:
            risk_score = max(risk_score, 0.8)

        if risk_score >= 0.7:
            category = "high"
        elif risk_score >= 0.3:
            category = "moderate"
        else:
            category = "low"

        # project time to clinical threshold (TF = 0.01)
        projected_days = None
        if slope > 0 and rising_tfs[-1] < 0.01:
            target_log = np.log(0.01)
            projected_days = float((target_log - intercept) / slope - rising_times[-1])
            if projected_days < 0:
                projected_days = None

        logger.info(
            "Relapse risk: score=%.2f  category=%s  doubling_time=%s days",
            risk_score, category,
            f"{doubling_time:.1f}" if doubling_time else "N/A",
        )
        return RelapseRisk(
            risk_score=risk_score,
            risk_category=category,
            doubling_time_days=doubling_time,
            projected_days_to_threshold=projected_days,
            slope=float(slope),
        )

    # -- response assessment -----------------------------------------------

    def response_assessment(
        self,
        ctdna_kinetics: Sequence[CtDNATimepoint],
    ) -> ResponseAssessment:
        """Assess treatment response from ctDNA kinetics.

        Categories: molecular_complete_response, molecular_partial_response,
        stable_disease, molecular_progression.
        """
        if len(ctdna_kinetics) < 2:
            return ResponseAssessment()

        tfs = [
            self.compute_tumor_fraction(tp.variant_vafs)
            for tp in ctdna_kinetics
        ]
        times = [tp.time_days for tp in ctdna_kinetics]

        baseline_tf = tfs[0]
        nadir_idx = int(np.argmin(tfs))
        nadir_tf = tfs[nadir_idx]
        current_tf = tfs[-1]

        log2fc = float(np.log2(max(current_tf, 1e-10) / max(baseline_tf, 1e-10)))

        # clearance rate: exponential decay constant from baseline to nadir
        clearance_rate = None
        if nadir_idx > 0 and baseline_tf > nadir_tf:
            dt = times[nadir_idx] - times[0]
            if dt > 0:
                clearance_rate = float(-np.log(max(nadir_tf, 1e-10) / max(baseline_tf, 1e-10)) / dt)

        # molecular response
        molecular_response = current_tf < self.mrd_threshold

        # classify
        if current_tf < self.mrd_threshold:
            category = "molecular_complete_response"
        elif log2fc <= self.response_log2fc_cutoff:
            category = "molecular_partial_response"
        elif log2fc >= 1.0:
            category = "molecular_progression"
        else:
            category = "stable_disease"

        logger.info(
            "Response assessment: %s  log2FC=%.2f  clearance=%.4f/day",
            category, log2fc, clearance_rate or 0.0,
        )
        return ResponseAssessment(
            response_category=category,
            log2_fold_change=log2fc,
            clearance_rate=clearance_rate,
            nadir_time_days=times[nadir_idx] if nadir_idx > 0 else None,
            nadir_fraction=nadir_tf,
            molecular_response=molecular_response,
        )
