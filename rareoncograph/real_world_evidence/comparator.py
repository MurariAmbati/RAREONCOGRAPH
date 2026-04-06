"""
Real-World Comparator for RareOncoGraph Real-World Evidence Engine.

Compares treatment outcomes using propensity score matching, Kaplan-Meier
estimation, Cox proportional hazards regression, standardised mortality
ratios, and forest plot data synthesis.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
from scipy import stats as sp_stats
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from rareoncograph.exceptions import (
    DataTransformError,
    DataValidationError,
    RareOncoGraphError,
)
from rareoncograph.types import ConfidenceScore

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Result models
# ---------------------------------------------------------------------------


@dataclass
class PropensityMatchResult:
    """Result of propensity score matching."""
    treated_indices: list[int] = field(default_factory=list)
    control_indices: list[int] = field(default_factory=list)
    propensity_scores: np.ndarray = field(default_factory=lambda: np.array([]))
    matched_pairs: list[tuple[int, int]] = field(default_factory=list)
    standardised_mean_diffs_before: dict[str, float] = field(default_factory=dict)
    standardised_mean_diffs_after: dict[str, float] = field(default_factory=dict)
    n_treated: int = 0
    n_control: int = 0
    caliper: float = 0.0


@dataclass
class KaplanMeierResult:
    """Kaplan-Meier survival curve data."""
    times: np.ndarray = field(default_factory=lambda: np.array([]))
    survival_prob: np.ndarray = field(default_factory=lambda: np.array([]))
    confidence_lower: np.ndarray = field(default_factory=lambda: np.array([]))
    confidence_upper: np.ndarray = field(default_factory=lambda: np.array([]))
    at_risk: np.ndarray = field(default_factory=lambda: np.array([]))
    events: np.ndarray = field(default_factory=lambda: np.array([]))
    median_survival: Optional[float] = None
    group_label: str = ""
    n_subjects: int = 0
    n_events: int = 0


@dataclass
class CoxRegressionResult:
    """Cox proportional hazards regression result."""
    covariate_names: list[str] = field(default_factory=list)
    coefficients: np.ndarray = field(default_factory=lambda: np.array([]))
    hazard_ratios: np.ndarray = field(default_factory=lambda: np.array([]))
    standard_errors: np.ndarray = field(default_factory=lambda: np.array([]))
    ci_lower: np.ndarray = field(default_factory=lambda: np.array([]))
    ci_upper: np.ndarray = field(default_factory=lambda: np.array([]))
    p_values: np.ndarray = field(default_factory=lambda: np.array([]))
    concordance_index: float = 0.0
    log_likelihood: float = 0.0
    n_subjects: int = 0
    n_events: int = 0


@dataclass
class TreatmentComparisonResult:
    """Comprehensive treatment comparison output."""
    treatment_label: str = ""
    control_label: str = ""
    km_treatment: Optional[KaplanMeierResult] = None
    km_control: Optional[KaplanMeierResult] = None
    cox_result: Optional[CoxRegressionResult] = None
    logrank_statistic: float = 0.0
    logrank_p_value: float = 1.0
    restricted_mean_treatment: Optional[float] = None
    restricted_mean_control: Optional[float] = None
    smr: Optional[float] = None
    smr_ci: tuple[float, float] = (0.0, 0.0)


@dataclass
class ForestPlotEntry:
    """One row in a forest plot."""
    label: str = ""
    hazard_ratio: float = 1.0
    ci_lower: float = 1.0
    ci_upper: float = 1.0
    p_value: float = 1.0
    n_events: int = 0
    weight: float = 0.0


# ---------------------------------------------------------------------------
# RealWorldComparator
# ---------------------------------------------------------------------------


class RealWorldComparator:
    """Compare treatment outcomes using statistical methods on RWD."""

    def __init__(
        self,
        *,
        caliper: float = 0.2,
        n_neighbors: int = 1,
        alpha: float = 0.05,
        random_state: int = 42,
    ) -> None:
        self._caliper = caliper
        self._n_neighbors = n_neighbors
        self._alpha = alpha
        self._rng = np.random.RandomState(random_state)

    # ------------------------------------------------------------------
    # Propensity score matching
    # ------------------------------------------------------------------

    def propensity_match(
        self,
        covariates: np.ndarray,
        treatment: np.ndarray,
        *,
        caliper: Optional[float] = None,
        covariate_names: Optional[list[str]] = None,
    ) -> PropensityMatchResult:
        """1:1 nearest-neighbour propensity score matching with caliper."""
        covariates = np.asarray(covariates, dtype=np.float64)
        treatment = np.asarray(treatment, dtype=np.int32).ravel()

        if covariates.shape[0] != treatment.shape[0]:
            raise DataValidationError("covariates and treatment must have same length")
        if set(np.unique(treatment)) - {0, 1}:
            raise DataValidationError("treatment must be binary (0/1)")

        n = covariates.shape[0]
        cal = caliper if caliper is not None else self._caliper

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(covariates)

        lr = LogisticRegression(
            max_iter=1000, solver="lbfgs", random_state=self._rng.randint(0, 2**31)
        )
        lr.fit(X_scaled, treatment)
        ps = lr.predict_proba(X_scaled)[:, 1]

        treated_idx = np.where(treatment == 1)[0]
        control_idx = np.where(treatment == 0)[0]

        ps_std = np.std(ps)
        caliper_abs = cal * ps_std if ps_std > 0 else cal

        nn = NearestNeighbors(n_neighbors=1, metric="euclidean")
        nn.fit(ps[control_idx].reshape(-1, 1))
        distances, indices = nn.kneighbors(ps[treated_idx].reshape(-1, 1))

        matched_pairs: list[tuple[int, int]] = []
        used_controls: set[int] = set()
        for i, (dist, idx) in enumerate(zip(distances.ravel(), indices.ravel())):
            ctrl = control_idx[idx]
            if dist <= caliper_abs and ctrl not in used_controls:
                matched_pairs.append((int(treated_idx[i]), int(ctrl)))
                used_controls.add(ctrl)

        cov_names = covariate_names or [f"X{i}" for i in range(covariates.shape[1])]
        smd_before = self._compute_smd(covariates, treated_idx, control_idx, cov_names)

        m_t = np.array([p[0] for p in matched_pairs])
        m_c = np.array([p[1] for p in matched_pairs])
        smd_after = self._compute_smd(covariates, m_t, m_c, cov_names) if matched_pairs else {}

        return PropensityMatchResult(
            treated_indices=[p[0] for p in matched_pairs],
            control_indices=[p[1] for p in matched_pairs],
            propensity_scores=ps,
            matched_pairs=matched_pairs,
            standardised_mean_diffs_before=smd_before,
            standardised_mean_diffs_after=smd_after,
            n_treated=len(matched_pairs),
            n_control=len(matched_pairs),
            caliper=caliper_abs,
        )

    # ------------------------------------------------------------------
    # Kaplan-Meier estimator
    # ------------------------------------------------------------------

    def kaplan_meier(
        self,
        times: np.ndarray,
        events: np.ndarray,
        *,
        label: str = "",
    ) -> KaplanMeierResult:
        """Compute Kaplan-Meier survival with Greenwood CI."""
        times = np.asarray(times, dtype=np.float64).ravel()
        events = np.asarray(events, dtype=np.int32).ravel()

        if times.shape[0] != events.shape[0]:
            raise DataValidationError("times and events must have same length")
        if times.shape[0] == 0:
            raise DataValidationError("No observations provided")

        order = np.argsort(times)
        t_sorted = times[order]
        e_sorted = events[order]

        unique_times = np.unique(t_sorted)
        n_total = len(times)
        n_events_total = int(np.sum(events))

        km_times = [0.0]
        km_surv = [1.0]
        km_lower = [1.0]
        km_upper = [1.0]
        km_at_risk = [n_total]
        km_events_at_t = [0]

        n_at_risk = n_total
        surv = 1.0
        var_sum = 0.0  # Greenwood variance accumulator

        z = sp_stats.norm.ppf(1 - self._alpha / 2)

        for t in unique_times:
            mask = t_sorted == t
            d_i = int(np.sum(e_sorted[mask]))
            n_i = n_at_risk

            if n_i <= 0:
                break

            if d_i > 0:
                surv *= (1 - d_i / n_i)
                if n_i > d_i:
                    var_sum += d_i / (n_i * (n_i - d_i))

            se = surv * np.sqrt(var_sum) if var_sum > 0 else 0.0

            km_times.append(float(t))
            km_surv.append(float(surv))
            km_lower.append(float(max(0.0, surv - z * se)))
            km_upper.append(float(min(1.0, surv + z * se)))
            km_at_risk.append(int(n_at_risk))
            km_events_at_t.append(d_i)

            n_at_risk -= int(np.sum(mask))

        median = self._km_median(np.array(km_times), np.array(km_surv))

        return KaplanMeierResult(
            times=np.array(km_times),
            survival_prob=np.array(km_surv),
            confidence_lower=np.array(km_lower),
            confidence_upper=np.array(km_upper),
            at_risk=np.array(km_at_risk),
            events=np.array(km_events_at_t),
            median_survival=median,
            group_label=label,
            n_subjects=n_total,
            n_events=n_events_total,
        )

    # ------------------------------------------------------------------
    # Cox proportional hazards (Newton-Raphson)
    # ------------------------------------------------------------------

    def cox_regression(
        self,
        times: np.ndarray,
        events: np.ndarray,
        covariates: np.ndarray,
        *,
        covariate_names: Optional[list[str]] = None,
        max_iter: int = 100,
        tol: float = 1e-9,
    ) -> CoxRegressionResult:
        """Fit Cox PH model via partial likelihood Newton-Raphson."""
        T = np.asarray(times, dtype=np.float64).ravel()
        E = np.asarray(events, dtype=np.int32).ravel()
        X = np.asarray(covariates, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        n, p = X.shape
        if n != T.shape[0] or n != E.shape[0]:
            raise DataValidationError("Dimension mismatch in Cox inputs")
        if n < p + 1:
            raise DataValidationError("Insufficient observations for Cox regression")

        names = covariate_names or [f"X{i}" for i in range(p)]

        order = np.argsort(-T)
        T, E, X = T[order], E[order], X[order]

        scaler = StandardScaler()
        X = scaler.fit_transform(X)

        beta = np.zeros(p)
        for iteration in range(max_iter):
            theta = X @ beta
            theta = np.clip(theta, -500, 500)
            exp_theta = np.exp(theta)

            risk_sum = np.cumsum(exp_theta)
            risk_X_sum = np.cumsum(exp_theta[:, None] * X, axis=0)
            risk_XX_sum = np.cumsum(
                exp_theta[:, None, None] * (X[:, :, None] * X[:, None, :]),
                axis=0,
            )

            gradient = np.zeros(p)
            hessian = np.zeros((p, p))

            for i in range(n):
                if E[i] == 0:
                    continue
                rsum = risk_sum[i]
                if rsum <= 0:
                    continue
                xbar = risk_X_sum[i] / rsum
                gradient += X[i] - xbar
                xxbar = risk_XX_sum[i] / rsum
                hessian -= xxbar - np.outer(xbar, xbar)

            if np.linalg.det(hessian) == 0:
                logger.warning("Singular Hessian at iteration %d", iteration)
                break

            try:
                step = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                logger.warning("Hessian solve failed at iteration %d", iteration)
                break
            beta -= step

            if np.max(np.abs(step)) < tol:
                break

        hr = np.exp(beta)
        try:
            var = np.diag(np.linalg.inv(-hessian))
            var = np.maximum(var, 1e-16)
        except np.linalg.LinAlgError:
            var = np.ones(p) * 1e-4

        se = np.sqrt(var)
        z_val = sp_stats.norm.ppf(1 - self._alpha / 2)
        ci_lo = np.exp(beta - z_val * se)
        ci_hi = np.exp(beta + z_val * se)
        p_vals = 2 * (1 - sp_stats.norm.cdf(np.abs(beta / se)))

        ll = float(np.sum(E * theta) - np.sum(E * np.log(np.maximum(risk_sum[np.where(E == 1)[0]], 1e-16))))
        conc = self._concordance_index(T, exp_theta, E)

        return CoxRegressionResult(
            covariate_names=names,
            coefficients=beta,
            hazard_ratios=hr,
            standard_errors=se,
            ci_lower=ci_lo,
            ci_upper=ci_hi,
            p_values=p_vals,
            concordance_index=conc,
            log_likelihood=ll,
            n_subjects=n,
            n_events=int(np.sum(E)),
        )

    # ------------------------------------------------------------------
    # Combined treatment comparison
    # ------------------------------------------------------------------

    def compare_treatments(
        self,
        times_treatment: np.ndarray,
        events_treatment: np.ndarray,
        times_control: np.ndarray,
        events_control: np.ndarray,
        *,
        treatment_label: str = "Treatment",
        control_label: str = "Control",
        tau: Optional[float] = None,
    ) -> TreatmentComparisonResult:
        """Full comparison: KM, log-rank, Cox, SMR, RMST."""
        km_t = self.kaplan_meier(times_treatment, events_treatment, label=treatment_label)
        km_c = self.kaplan_meier(times_control, events_control, label=control_label)

        lr_stat, lr_p = self._logrank_test(
            times_treatment, events_treatment, times_control, events_control
        )

        all_times = np.concatenate([times_treatment, times_control])
        all_events = np.concatenate([events_treatment, events_control])
        group = np.concatenate([np.ones(len(times_treatment)), np.zeros(len(times_control))])
        cox = self.cox_regression(
            all_times, all_events, group.reshape(-1, 1),
            covariate_names=[treatment_label],
        )

        tau_val = tau or float(min(np.max(times_treatment), np.max(times_control)))
        rmst_t = self._rmst(km_t.times, km_t.survival_prob, tau_val)
        rmst_c = self._rmst(km_c.times, km_c.survival_prob, tau_val)

        smr, smr_ci = self._standardised_mortality_ratio(
            events_treatment, events_control, times_treatment, times_control
        )

        return TreatmentComparisonResult(
            treatment_label=treatment_label,
            control_label=control_label,
            km_treatment=km_t,
            km_control=km_c,
            cox_result=cox,
            logrank_statistic=lr_stat,
            logrank_p_value=lr_p,
            restricted_mean_treatment=rmst_t,
            restricted_mean_control=rmst_c,
            smr=smr,
            smr_ci=smr_ci,
        )

    # ------------------------------------------------------------------
    # Forest plot data
    # ------------------------------------------------------------------

    def forest_plot_data(
        self,
        subgroup_results: Sequence[dict[str, Any]],
    ) -> list[ForestPlotEntry]:
        """Build forest plot entries from subgroup analyses."""
        entries: list[ForestPlotEntry] = []
        total_events = 0
        total_weight = 0.0

        for sg in subgroup_results:
            label = sg.get("label", "")
            hr = float(sg.get("hazard_ratio", 1.0))
            ci_lo = float(sg.get("ci_lower", hr))
            ci_hi = float(sg.get("ci_upper", hr))
            p_val = float(sg.get("p_value", 1.0))
            n_ev = int(sg.get("n_events", 0))

            se_log_hr = (np.log(ci_hi) - np.log(ci_lo)) / (2 * 1.96) if ci_hi > ci_lo > 0 else 1.0
            weight = 1.0 / (se_log_hr ** 2) if se_log_hr > 0 else 0.0

            entries.append(ForestPlotEntry(
                label=label,
                hazard_ratio=hr,
                ci_lower=ci_lo,
                ci_upper=ci_hi,
                p_value=p_val,
                n_events=n_ev,
                weight=weight,
            ))
            total_events += n_ev
            total_weight += weight

        if total_weight > 0:
            for entry in entries:
                entry.weight = round(entry.weight / total_weight * 100, 1)

        if len(entries) >= 2 and total_weight > 0:
            pooled_log_hr = sum(
                e.weight / 100 * np.log(e.hazard_ratio) for e in entries
            )
            pooled_se = 1.0 / np.sqrt(total_weight)
            pooled_hr = np.exp(pooled_log_hr)
            entries.append(ForestPlotEntry(
                label="Overall",
                hazard_ratio=float(pooled_hr),
                ci_lower=float(np.exp(pooled_log_hr - 1.96 * pooled_se)),
                ci_upper=float(np.exp(pooled_log_hr + 1.96 * pooled_se)),
                p_value=float(2 * (1 - sp_stats.norm.cdf(abs(pooled_log_hr / pooled_se)))) if pooled_se > 0 else 1.0,
                n_events=total_events,
                weight=100.0,
            ))

        return entries

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_smd(
        X: np.ndarray, idx_a: np.ndarray, idx_b: np.ndarray, names: list[str]
    ) -> dict[str, float]:
        smds: dict[str, float] = {}
        for j, name in enumerate(names):
            xa = X[idx_a, j]
            xb = X[idx_b, j]
            pooled_std = np.sqrt((np.var(xa) + np.var(xb)) / 2)
            smd = (np.mean(xa) - np.mean(xb)) / pooled_std if pooled_std > 0 else 0.0
            smds[name] = round(float(smd), 4)
        return smds

    @staticmethod
    def _km_median(times: np.ndarray, surv: np.ndarray) -> Optional[float]:
        crossings = np.where(surv <= 0.5)[0]
        if len(crossings) > 0:
            return float(times[crossings[0]])
        return None

    @staticmethod
    def _logrank_test(
        t1: np.ndarray, e1: np.ndarray, t2: np.ndarray, e2: np.ndarray
    ) -> tuple[float, float]:
        all_t = np.concatenate([t1, t2])
        all_e = np.concatenate([e1, e2])
        group = np.concatenate([np.ones(len(t1)), np.zeros(len(t2))])

        unique_times = np.unique(all_t[all_e == 1])
        unique_times.sort()

        numerator = 0.0
        denominator = 0.0

        for ut in unique_times:
            at_risk_1 = np.sum(t1 >= ut)
            at_risk_2 = np.sum(t2 >= ut)
            n_total = at_risk_1 + at_risk_2
            if n_total == 0:
                continue

            events_1 = np.sum((t1 == ut) & (e1 == 1))
            events_2 = np.sum((t2 == ut) & (e2 == 1))
            d_total = events_1 + events_2

            expected_1 = d_total * at_risk_1 / n_total
            numerator += events_1 - expected_1

            if n_total > 1:
                denominator += (
                    d_total * at_risk_1 * at_risk_2 * (n_total - d_total)
                    / (n_total ** 2 * (n_total - 1))
                )

        if denominator <= 0:
            return 0.0, 1.0

        chi2 = numerator ** 2 / denominator
        p_value = float(1 - sp_stats.chi2.cdf(chi2, df=1))
        return float(chi2), p_value

    @staticmethod
    def _rmst(times: np.ndarray, surv: np.ndarray, tau: float) -> float:
        mask = times <= tau
        t = times[mask]
        s = surv[mask]
        if len(t) < 2:
            return 0.0
        return float(np.trapz(s, t))

    @staticmethod
    def _standardised_mortality_ratio(
        events_obs: np.ndarray, events_exp: np.ndarray,
        times_obs: np.ndarray, times_exp: np.ndarray,
    ) -> tuple[float, tuple[float, float]]:
        o = float(np.sum(events_obs))
        total_pt_obs = float(np.sum(times_obs))
        total_pt_exp = float(np.sum(times_exp))
        e_events = float(np.sum(events_exp))
        rate_exp = e_events / total_pt_exp if total_pt_exp > 0 else 0
        expected = rate_exp * total_pt_obs

        if expected <= 0:
            return 0.0, (0.0, 0.0)

        smr = o / expected
        se_log = 1.0 / np.sqrt(o) if o > 0 else 1.0
        ci_lo = smr * np.exp(-1.96 * se_log)
        ci_hi = smr * np.exp(1.96 * se_log)
        return round(float(smr), 4), (round(float(ci_lo), 4), round(float(ci_hi), 4))

    @staticmethod
    def _concordance_index(
        times: np.ndarray, risk_scores: np.ndarray, events: np.ndarray
    ) -> float:
        concordant = 0
        discordant = 0
        tied = 0
        n = len(times)
        for i in range(n):
            if events[i] == 0:
                continue
            for j in range(n):
                if i == j:
                    continue
                if times[j] > times[i]:
                    if risk_scores[i] > risk_scores[j]:
                        concordant += 1
                    elif risk_scores[i] < risk_scores[j]:
                        discordant += 1
                    else:
                        tied += 1
        total = concordant + discordant + tied
        if total == 0:
            return 0.5
        return round(float((concordant + 0.5 * tied) / total), 4)
