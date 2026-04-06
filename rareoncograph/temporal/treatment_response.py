"""
Treatment response modelling over time.

Generates RECIST response curves, best-response classification,
waterfall / swimmer / spider plot data, and time-series projection
of tumour burden.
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
class TumorMeasurement:
    """A single RECIST-style tumour measurement."""
    time_days: float
    sum_longest_diameters_mm: float
    new_lesions: bool = False
    non_target_progression: bool = False
    treatment: Optional[str] = None
    label: str = ""


@dataclass
class ResponseCurve:
    """Fitted response curve with model parameters."""
    times: list[float] = field(default_factory=list)
    values: list[float] = field(default_factory=list)
    pct_changes: list[float] = field(default_factory=list)
    best_response_pct: float = 0.0
    model_type: str = "biexponential"
    model_params: dict[str, float] = field(default_factory=dict)
    r_squared: float = 0.0


@dataclass
class WaterfallEntry:
    """One bar in a waterfall plot."""
    patient_id: str
    best_pct_change: float
    best_response: str = ""
    treatment: str = ""


@dataclass
class SwimmerEntry:
    """One lane in a swimmer plot."""
    patient_id: str
    start_day: float = 0.0
    end_day: float = 0.0
    events: list[dict[str, Any]] = field(default_factory=list)
    best_response: str = ""
    ongoing: bool = False


@dataclass
class ProgressionPrediction:
    """Predicted time to progression."""
    predicted_day: Optional[float] = None
    confidence: float = 0.0
    current_trend: str = "stable"
    growth_rate: float = 0.0


# ---------------------------------------------------------------------------
# RECIST classifications
# ---------------------------------------------------------------------------

def _recist_classify(pct_change: float, new_lesions: bool, ntp: bool) -> str:
    """Classify single timepoint per RECIST 1.1."""
    if new_lesions or ntp:
        return "PD"
    if pct_change <= -100.0:
        return "CR"
    if pct_change <= -30.0:
        return "PR"
    if pct_change >= 20.0:
        return "PD"
    return "SD"


def _best_overall_response(responses: Sequence[str]) -> str:
    """RECIST best overall response from ordered per-timepoint responses."""
    priority = {"CR": 0, "PR": 1, "SD": 2, "PD": 3}
    best = "PD"
    best_rank = 3
    has_pd = False
    for r in responses:
        if r == "PD":
            has_pd = True
            break
        rank = priority.get(r, 3)
        if rank < best_rank:
            best = r
            best_rank = rank
    if has_pd and best_rank >= 2:
        return "PD"
    return best


# ---------------------------------------------------------------------------
# TreatmentResponseModeler
# ---------------------------------------------------------------------------

class TreatmentResponseModeler:
    """Model treatment responses using RECIST-style tumour measurements.

    Parameters
    ----------
    response_threshold : float
        Percent-change threshold for partial response (default -30%).
    progression_threshold : float
        Percent-change threshold for progressive disease (default +20%).
    min_measurements : int
        Minimum measurements needed for curve fitting.
    """

    def __init__(
        self,
        response_threshold: float = -30.0,
        progression_threshold: float = 20.0,
        min_measurements: int = 3,
    ) -> None:
        self.response_threshold = response_threshold
        self.progression_threshold = progression_threshold
        self.min_measurements = min_measurements

    # -- response curve ----------------------------------------------------

    def model_response_curve(
        self,
        tumor_measurements: Sequence[TumorMeasurement],
    ) -> ResponseCurve:
        """Fit a response curve to serial tumour measurements.

        Attempts a bi-exponential model  ``y = a*exp(-b*t) + c*exp(d*t)``
        to capture initial shrinkage and eventual regrowth.  Falls back
        to linear interpolation if fitting fails.
        """
        if len(tumor_measurements) < 2:
            raise RareOncoGraphError("Need >= 2 measurements for response curve.")

        baseline = tumor_measurements[0].sum_longest_diameters_mm
        if baseline <= 0:
            raise RareOncoGraphError("Baseline measurement must be > 0.")

        times = [m.time_days for m in tumor_measurements]
        values = [m.sum_longest_diameters_mm for m in tumor_measurements]
        pct_changes = [(v - baseline) / baseline * 100.0 for v in values]

        curve = ResponseCurve(
            times=times,
            values=values,
            pct_changes=pct_changes,
            best_response_pct=min(pct_changes),
        )

        # try bi-exponential fit
        t_arr = np.array(times, dtype=float)
        v_arr = np.array(values, dtype=float)

        def biexp(t: np.ndarray, a: float, b: float, c: float, d: float) -> np.ndarray:
            return a * np.exp(-b * t) + c * np.exp(d * t)

        try:
            p0 = [baseline * 0.7, 0.01, baseline * 0.3, 0.001]
            bounds = ([0, 0, 0, 0], [baseline * 5, 1, baseline * 5, 1])
            popt, _ = curve_fit(biexp, t_arr, v_arr, p0=p0, bounds=bounds, maxfev=5000)
            predicted = biexp(t_arr, *popt)
            ss_res = float(np.sum((v_arr - predicted) ** 2))
            ss_tot = float(np.sum((v_arr - v_arr.mean()) ** 2))
            r2 = 1.0 - ss_res / max(ss_tot, 1e-10)

            curve.model_type = "biexponential"
            curve.model_params = {
                "a": float(popt[0]), "b": float(popt[1]),
                "c": float(popt[2]), "d": float(popt[3]),
            }
            curve.r_squared = max(r2, 0.0)
        except (RuntimeError, ValueError):
            # fallback: linear
            slope, intercept, r_value, _, _ = linregress(t_arr, v_arr)
            curve.model_type = "linear"
            curve.model_params = {"slope": float(slope), "intercept": float(intercept)}
            curve.r_squared = float(r_value ** 2)

        logger.info(
            "Response curve fitted (%s): best_response=%.1f%%  R²=%.3f",
            curve.model_type, curve.best_response_pct, curve.r_squared,
        )
        return curve

    # -- RECIST best response classification -------------------------------

    def classify_best_response(
        self,
        measurements: Sequence[TumorMeasurement],
        baseline: Optional[TumorMeasurement] = None,
    ) -> dict[str, Any]:
        """Classify per-timepoint and best overall RECIST response."""
        bl = baseline or measurements[0]
        bl_val = bl.sum_longest_diameters_mm

        per_tp: list[dict[str, Any]] = []
        for m in measurements:
            pct = (m.sum_longest_diameters_mm - bl_val) / max(bl_val, 1e-6) * 100
            resp = _recist_classify(pct, m.new_lesions, m.non_target_progression)
            per_tp.append({
                "time_days": m.time_days,
                "pct_change": pct,
                "response": resp,
                "label": m.label,
            })

        responses = [tp["response"] for tp in per_tp]
        best = _best_overall_response(responses)
        return {"per_timepoint": per_tp, "best_overall_response": best}

    # -- waterfall plot data -----------------------------------------------

    def waterfall_data(
        self,
        cohort_responses: dict[str, Sequence[TumorMeasurement]],
    ) -> list[WaterfallEntry]:
        """Generate waterfall plot data for an entire cohort.

        Parameters
        ----------
        cohort_responses : dict
            ``{patient_id: [TumorMeasurement, ...]}``.
        """
        entries: list[WaterfallEntry] = []
        for pid, measurements in cohort_responses.items():
            if len(measurements) < 2:
                continue
            bl = measurements[0].sum_longest_diameters_mm
            if bl <= 0:
                continue
            pct_changes = [
                (m.sum_longest_diameters_mm - bl) / bl * 100
                for m in measurements
            ]
            best_pct = min(pct_changes)
            # determine best response
            classification = self.classify_best_response(measurements)
            best_resp = classification["best_overall_response"]
            treatment = measurements[0].treatment or ""

            entries.append(WaterfallEntry(
                patient_id=pid,
                best_pct_change=best_pct,
                best_response=best_resp,
                treatment=treatment,
            ))

        # sort by best percent change for waterfall display
        entries.sort(key=lambda e: e.best_pct_change)
        logger.info("Waterfall data: %d patients", len(entries))
        return entries

    # -- swimmer plot data -------------------------------------------------

    def swimmer_data(
        self,
        patient_timelines: dict[str, dict[str, Any]],
    ) -> list[SwimmerEntry]:
        """Generate swimmer plot data.

        Parameters
        ----------
        patient_timelines : dict
            ``{patient_id: {"start": float, "end": float,
              "events": [...], "best_response": str, "ongoing": bool}}``.
        """
        entries: list[SwimmerEntry] = []
        for pid, info in patient_timelines.items():
            entries.append(SwimmerEntry(
                patient_id=pid,
                start_day=info.get("start", 0.0),
                end_day=info.get("end", 0.0),
                events=info.get("events", []),
                best_response=info.get("best_response", ""),
                ongoing=info.get("ongoing", False),
            ))

        # sort by duration (longest first)
        entries.sort(key=lambda e: e.end_day - e.start_day, reverse=True)
        logger.info("Swimmer data: %d patients", len(entries))
        return entries

    # -- predict progression -----------------------------------------------

    def predict_progression(
        self,
        response_curve: ResponseCurve,
    ) -> ProgressionPrediction:
        """Predict time to progression from a fitted response curve.

        Uses the fitted model to extrapolate when percent-change will
        exceed the progression threshold.
        """
        if not response_curve.times or not response_curve.values:
            return ProgressionPrediction()

        baseline = response_curve.values[0]

        # extrapolate using the fitted model
        last_time = response_curve.times[-1]
        future_times = np.linspace(last_time, last_time + 365 * 2, 500)

        if response_curve.model_type == "biexponential":
            p = response_curve.model_params
            predicted = (
                p["a"] * np.exp(-p["b"] * future_times)
                + p["c"] * np.exp(p["d"] * future_times)
            )
        elif response_curve.model_type == "linear":
            p = response_curve.model_params
            predicted = p["slope"] * future_times + p["intercept"]
        else:
            return ProgressionPrediction()

        pct_changes = (predicted - baseline) / max(baseline, 1e-6) * 100

        # find first time pct_change >= progression threshold
        prog_mask = pct_changes >= self.progression_threshold
        pred_day = None
        confidence = 0.0

        if prog_mask.any():
            idx = int(np.argmax(prog_mask))
            pred_day = float(future_times[idx])
            # confidence degrades with distance from data
            dist = pred_day - last_time
            confidence = max(0.0, 1.0 - dist / (365 * 2))

        # current trend from last 2 pct_changes
        trend = "stable"
        if len(response_curve.pct_changes) >= 2:
            recent_slope = response_curve.pct_changes[-1] - response_curve.pct_changes[-2]
            if recent_slope > 5:
                trend = "growing"
            elif recent_slope < -5:
                trend = "shrinking"

        # growth rate
        growth_rate = 0.0
        if response_curve.model_type == "biexponential":
            growth_rate = response_curve.model_params.get("d", 0.0)
        elif response_curve.model_type == "linear":
            growth_rate = response_curve.model_params.get("slope", 0.0) / max(baseline, 1e-6)

        logger.info(
            "Progression prediction: day=%s  confidence=%.2f  trend=%s",
            f"{pred_day:.0f}" if pred_day else "N/A", confidence, trend,
        )
        return ProgressionPrediction(
            predicted_day=pred_day,
            confidence=confidence,
            current_trend=trend,
            growth_rate=growth_rate,
        )
