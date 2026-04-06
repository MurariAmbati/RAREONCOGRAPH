"""
Synergy scoring from dose-response matrices.

Implements four classical synergy metrics—Bliss independence, Loewe
additivity, HSA (Highest Single Agent), and ZIP (Zero Interaction
Potency)—plus a unified delta-scoring framework and a synergy
landscape builder for visualisation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum, unique
from typing import Optional

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import brentq, minimize_scalar
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression

from rareoncograph.exceptions import RareOncoGraphError

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Enums / containers
# ---------------------------------------------------------------------------

@unique
class SynergyClassification(str, Enum):
    STRONG_SYNERGY = "strong_synergy"
    MODERATE_SYNERGY = "moderate_synergy"
    ADDITIVE = "additive"
    MODERATE_ANTAGONISM = "moderate_antagonism"
    STRONG_ANTAGONISM = "strong_antagonism"


@unique
class ScoringMethod(str, Enum):
    BLISS = "bliss"
    LOEWE = "loewe"
    HSA = "hsa"
    ZIP = "zip"
    DELTA = "delta"


@dataclass
class SynergyResult:
    """Result of a synergy computation."""
    method: ScoringMethod
    score: float
    score_matrix: np.ndarray | None = None
    classification: SynergyClassification = SynergyClassification.ADDITIVE
    p_value: float | None = None
    confidence_interval: tuple[float, float] | None = None
    landscape: dict | None = None


@dataclass
class DoseResponseCurve:
    """Single-agent dose-response data."""
    doses: np.ndarray
    responses: np.ndarray
    drug_name: str = ""
    ic50: float | None = None
    hill_slope: float | None = None
    emax: float | None = None

    def __post_init__(self) -> None:
        if self.ic50 is None:
            self.ic50 = self._estimate_ic50()
        if self.hill_slope is None:
            self.hill_slope = self._estimate_hill()

    def _estimate_ic50(self) -> float:
        """Estimate IC50 by linear interpolation of response crossing 0.5."""
        r = np.asarray(self.responses, dtype=np.float64)
        d = np.asarray(self.doses, dtype=np.float64)
        if r[0] > r[-1]:  # decreasing (inhibition curve)
            r = 1.0 - r
        below = np.where(r >= 0.5)[0]
        if len(below) == 0:
            return float(d[-1])
        idx = below[0]
        if idx == 0:
            return float(d[0])
        frac = (0.5 - r[idx - 1]) / max(r[idx] - r[idx - 1], 1e-12)
        return float(d[idx - 1] + frac * (d[idx] - d[idx - 1]))

    def _estimate_hill(self) -> float:
        """Rough Hill slope estimation via log-logistic midpoint slope."""
        r = np.asarray(self.responses, dtype=np.float64)
        d = np.asarray(self.doses, dtype=np.float64)
        d_safe = np.maximum(d, 1e-12)
        log_d = np.log10(d_safe)
        mid_idx = len(r) // 2
        if mid_idx == 0 or mid_idx >= len(r) - 1:
            return 1.0
        dr = r[mid_idx + 1] - r[mid_idx - 1]
        dd = log_d[mid_idx + 1] - log_d[mid_idx - 1]
        if abs(dd) < 1e-12:
            return 1.0
        return float(max(0.2, min(abs(dr / dd), 5.0)))

    def predict(self, dose: float) -> float:
        """Four-parameter log-logistic response at *dose*."""
        ic = self.ic50 if self.ic50 and self.ic50 > 0 else 1.0
        h = self.hill_slope or 1.0
        emax = self.emax if self.emax is not None else 1.0
        return float(emax / (1.0 + (dose / ic) ** h))


# ---------------------------------------------------------------------------
# Synergy scorer
# ---------------------------------------------------------------------------

class SynergyScorer:
    """Compute synergy scores from dose-response matrices.

    Accepts an *n×m* response matrix where rows correspond to drug-1 doses
    and columns to drug-2 doses.  Each entry [i, j] is the measured
    fractional growth (0 = total kill, 1 = no effect).
    """

    def __init__(
        self,
        null_threshold: float = 0.05,
        bootstrap_iterations: int = 1000,
        random_state: int = 42,
    ) -> None:
        self.null_threshold = null_threshold
        self.bootstrap_iterations = bootstrap_iterations
        self._rng = np.random.default_rng(random_state)

    # ------------------------------------------------------------------
    # Bliss independence
    # ------------------------------------------------------------------

    def bliss_score(
        self,
        response_matrix: np.ndarray,
        single_agent1: np.ndarray,
        single_agent2: np.ndarray,
    ) -> SynergyResult:
        """Bliss independence model: E_combo = E_a + E_b − E_a·E_b.

        Parameters
        ----------
        response_matrix : 2-D array (n_doses_drug1, n_doses_drug2)
            Observed combo responses (fractional growth 0–1).
        single_agent1 : 1-D array (n_doses_drug1,)
            Growth under drug 1 alone.
        single_agent2 : 1-D array (n_doses_drug2,)
            Growth under drug 2 alone.

        Returns
        -------
        SynergyResult with Bliss excess matrix and summary score.
        """
        rm = np.asarray(response_matrix, dtype=np.float64)
        sa1 = np.asarray(single_agent1, dtype=np.float64)
        sa2 = np.asarray(single_agent2, dtype=np.float64)

        # Bliss expected (in terms of inhibition: I1 + I2 - I1*I2)
        inh1 = 1.0 - sa1
        inh2 = 1.0 - sa2
        expected_inhib = inh1[:, None] + inh2[None, :] - inh1[:, None] * inh2[None, :]
        expected_growth = 1.0 - expected_inhib

        excess = expected_growth - rm  # positive = synergy
        summary = float(np.nanmean(excess))

        ci = self._bootstrap_ci(excess)
        classification = self.classify_synergy(summary, ScoringMethod.BLISS)

        return SynergyResult(
            method=ScoringMethod.BLISS,
            score=summary,
            score_matrix=excess,
            classification=classification,
            confidence_interval=ci,
        )

    # ------------------------------------------------------------------
    # Loewe additivity
    # ------------------------------------------------------------------

    def loewe_score(
        self,
        response_matrix: np.ndarray,
        ic50_1: float,
        ic50_2: float,
        hill1: float = 1.0,
        hill2: float = 1.0,
        doses1: np.ndarray | None = None,
        doses2: np.ndarray | None = None,
    ) -> SynergyResult:
        """Loewe additivity: combination index CI = d1/D1 + d2/D2.

        CI < 1 → synergy, CI = 1 → additive, CI > 1 → antagonism.
        """
        rm = np.asarray(response_matrix, dtype=np.float64)
        n1, n2 = rm.shape
        if doses1 is None:
            doses1 = np.logspace(-2, 2, n1)
        if doses2 is None:
            doses2 = np.logspace(-2, 2, n2)

        def isobologram_dose(effect: float, ic50: float, hill: float) -> float:
            eff = np.clip(effect, 1e-6, 1.0 - 1e-6)
            return ic50 * ((1.0 / eff - 1.0) ** (1.0 / max(hill, 0.1)))

        ci_matrix = np.full_like(rm, np.nan)
        for i in range(n1):
            for j in range(n2):
                effect = 1.0 - rm[i, j]
                if effect < 0.01 or effect > 0.99:
                    continue
                D1 = isobologram_dose(1.0 - effect, ic50_1, hill1)
                D2 = isobologram_dose(1.0 - effect, ic50_2, hill2)
                if D1 > 0 and D2 > 0:
                    ci_matrix[i, j] = doses1[i] / D1 + doses2[j] / D2

        loewe_excess = 1.0 - ci_matrix  # positive = synergy
        summary = float(np.nanmean(loewe_excess))
        classification = self.classify_synergy(summary, ScoringMethod.LOEWE)

        return SynergyResult(
            method=ScoringMethod.LOEWE,
            score=summary,
            score_matrix=loewe_excess,
            classification=classification,
        )

    # ------------------------------------------------------------------
    # HSA (Highest Single Agent)
    # ------------------------------------------------------------------

    def hsa_score(
        self,
        response_matrix: np.ndarray,
        single_agent1: np.ndarray,
        single_agent2: np.ndarray,
    ) -> SynergyResult:
        """HSA model: synergy = improvement over the best single agent.

        HSA_excess[i,j] = min(single1[i], single2[j]) - combo[i,j]
        Positive means the combo beats the best single agent.
        """
        rm = np.asarray(response_matrix, dtype=np.float64)
        sa1 = np.asarray(single_agent1, dtype=np.float64)
        sa2 = np.asarray(single_agent2, dtype=np.float64)

        min_single = np.minimum(sa1[:, None], sa2[None, :])
        excess = min_single - rm  # positive = synergy (lower growth = better)
        summary = float(np.nanmean(excess))
        ci = self._bootstrap_ci(excess)
        classification = self.classify_synergy(summary, ScoringMethod.HSA)

        return SynergyResult(
            method=ScoringMethod.HSA,
            score=summary,
            score_matrix=excess,
            classification=classification,
            confidence_interval=ci,
        )

    # ------------------------------------------------------------------
    # ZIP (Zero Interaction Potency)
    # ------------------------------------------------------------------

    def zip_score(
        self,
        response_matrix: np.ndarray,
        doses1: np.ndarray | None = None,
        doses2: np.ndarray | None = None,
    ) -> SynergyResult:
        """ZIP: delta between observed and expected from dose-shift model.

        ZIP assumes that each drug shifts the dose-response curve of the
        other without altering its shape.  We fit marginal 4PL curves and
        compute the expected interaction surface, then measure delta.
        """
        rm = np.asarray(response_matrix, dtype=np.float64)
        n1, n2 = rm.shape
        if doses1 is None:
            doses1 = np.logspace(-2, 2, n1)
        if doses2 is None:
            doses2 = np.logspace(-2, 2, n2)

        # Marginal curves: average over the other drug dimension
        marginal1 = np.nanmean(rm, axis=1)
        marginal2 = np.nanmean(rm, axis=0)

        curve1 = DoseResponseCurve(doses=doses1, responses=marginal1)
        curve2 = DoseResponseCurve(doses=doses2, responses=marginal2)

        # Expected ZIP surface
        expected = np.zeros_like(rm)
        for i in range(n1):
            for j in range(n2):
                # Drug 1 effect at dose i + drug 2 potency shift
                e1 = 1.0 - curve1.predict(doses1[i])
                e2 = 1.0 - curve2.predict(doses2[j])
                lambda_zip = e1 + e2 - e1 * e2
                expected[i, j] = 1.0 - lambda_zip

        delta = expected - rm  # positive = synergy
        summary = float(np.nanmean(delta))
        ci = self._bootstrap_ci(delta)
        classification = self.classify_synergy(summary, ScoringMethod.ZIP)

        return SynergyResult(
            method=ScoringMethod.ZIP,
            score=summary,
            score_matrix=delta,
            classification=classification,
            confidence_interval=ci,
        )

    # ------------------------------------------------------------------
    # Delta score (unified)
    # ------------------------------------------------------------------

    def delta_score(
        self,
        response_matrix: np.ndarray,
        single_agent1: np.ndarray | None = None,
        single_agent2: np.ndarray | None = None,
        ic50_1: float | None = None,
        ic50_2: float | None = None,
    ) -> SynergyResult:
        """Unified delta score: average of available Bliss, HSA, and ZIP deltas.

        Falls back gracefully when not all inputs are provided.
        """
        rm = np.asarray(response_matrix, dtype=np.float64)
        scores: list[float] = []
        matrices: list[np.ndarray] = []

        if single_agent1 is not None and single_agent2 is not None:
            bliss = self.bliss_score(rm, single_agent1, single_agent2)
            scores.append(bliss.score)
            if bliss.score_matrix is not None:
                matrices.append(bliss.score_matrix)

            hsa = self.hsa_score(rm, single_agent1, single_agent2)
            scores.append(hsa.score)
            if hsa.score_matrix is not None:
                matrices.append(hsa.score_matrix)

        zip_res = self.zip_score(rm)
        scores.append(zip_res.score)
        if zip_res.score_matrix is not None:
            matrices.append(zip_res.score_matrix)

        if ic50_1 is not None and ic50_2 is not None:
            loewe = self.loewe_score(rm, ic50_1, ic50_2)
            scores.append(loewe.score)
            if loewe.score_matrix is not None:
                matrices.append(loewe.score_matrix)

        summary = float(np.mean(scores)) if scores else 0.0
        avg_matrix = np.mean(matrices, axis=0) if matrices else None
        classification = self.classify_synergy(summary, ScoringMethod.DELTA)

        return SynergyResult(
            method=ScoringMethod.DELTA,
            score=summary,
            score_matrix=avg_matrix,
            classification=classification,
        )

    # ------------------------------------------------------------------
    # Landscape & classification
    # ------------------------------------------------------------------

    def synergy_landscape(
        self,
        score_matrix: np.ndarray,
        doses1: np.ndarray,
        doses2: np.ndarray,
        resolution: int = 50,
    ) -> dict:
        """Generate a smooth synergy landscape for visualization.

        Returns a dict with keys ``doses1``, ``doses2``, ``synergy_surface``
        suitable for 3-D surface plotting.
        """
        d1_fine = np.linspace(doses1.min(), doses1.max(), resolution)
        d2_fine = np.linspace(doses2.min(), doses2.max(), resolution)
        interpolator = RegularGridInterpolator(
            (doses1, doses2), score_matrix, method="linear", bounds_error=False, fill_value=0.0,
        )
        grid = np.meshgrid(d1_fine, d2_fine, indexing="ij")
        points = np.column_stack([g.ravel() for g in grid])
        surface = interpolator(points).reshape(resolution, resolution)

        peak_idx = np.unravel_index(np.nanargmax(surface), surface.shape)
        hotspot = (float(d1_fine[peak_idx[0]]), float(d2_fine[peak_idx[1]]))

        return {
            "doses1": d1_fine.tolist(),
            "doses2": d2_fine.tolist(),
            "synergy_surface": surface.tolist(),
            "peak_synergy": float(np.nanmax(surface)),
            "hotspot_doses": hotspot,
        }

    def classify_synergy(
        self,
        score: float,
        method: ScoringMethod,
    ) -> SynergyClassification:
        """Classify a synergy score as strong/moderate/additive/antagonistic.

        Thresholds are method-aware because each model has different scales.
        """
        thresholds = {
            ScoringMethod.BLISS: (0.10, 0.03, -0.03, -0.10),
            ScoringMethod.LOEWE: (0.20, 0.05, -0.05, -0.20),
            ScoringMethod.HSA: (0.10, 0.03, -0.03, -0.10),
            ScoringMethod.ZIP: (10.0, 2.0, -2.0, -10.0),
            ScoringMethod.DELTA: (0.10, 0.03, -0.03, -0.10),
        }
        strong_syn, mod_syn, mod_ant, strong_ant = thresholds.get(
            method, (0.10, 0.03, -0.03, -0.10)
        )

        if score >= strong_syn:
            return SynergyClassification.STRONG_SYNERGY
        if score >= mod_syn:
            return SynergyClassification.MODERATE_SYNERGY
        if score >= mod_ant:
            return SynergyClassification.ADDITIVE
        if score >= strong_ant:
            return SynergyClassification.MODERATE_ANTAGONISM
        return SynergyClassification.STRONG_ANTAGONISM

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _bootstrap_ci(
        self, matrix: np.ndarray, alpha: float = 0.05
    ) -> tuple[float, float]:
        """Bootstrap confidence interval for the mean score."""
        flat = matrix[~np.isnan(matrix)].ravel()
        if len(flat) < 3:
            m = float(np.nanmean(flat)) if len(flat) > 0 else 0.0
            return (m, m)

        means: list[float] = []
        for _ in range(self.bootstrap_iterations):
            sample = self._rng.choice(flat, size=len(flat), replace=True)
            means.append(float(np.mean(sample)))

        lo = float(np.percentile(means, 100 * alpha / 2))
        hi = float(np.percentile(means, 100 * (1 - alpha / 2)))
        return (lo, hi)
