"""
Registry Connector for RareOncoGraph Real-World Evidence Engine.

Connects to cancer registries (SEER, NCDB) to query incidence rates,
survival statistics, and benchmark individual patients against
population-level data for rare cancers.
"""

from __future__ import annotations

import datetime
import hashlib
import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
from scipy import interpolate as sp_interp
from scipy import stats as sp_stats

from rareoncograph.constants import (
    DataSource,
    NCI_RARE_INCIDENCE_THRESHOLD,
    PEDIATRIC_AGE_CUTOFF,
    SEERRareTier,
)
from rareoncograph.exceptions import (
    APIConnectionError,
    APIResponseError,
    DataTransformError,
    DataValidationError,
    SourceUnavailableError,
)
from rareoncograph.types import ConfidenceScore, DiseaseCode

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Result models
# ---------------------------------------------------------------------------


@dataclass
class IncidenceRecord:
    """Incidence rate record for a cancer site/histology."""
    cancer_site: str
    histology: str = ""
    year: int = 0
    rate_per_100k: float = 0.0
    count: int = 0
    age_group: str = "all"
    sex: str = "both"
    race_ethnicity: str = "all"
    confidence_interval: tuple[float, float] = (0.0, 0.0)
    source: str = "SEER"
    is_rare: bool = False


@dataclass
class SurvivalStatistic:
    """Population-level survival statistic."""
    cancer_site: str
    histology: str = ""
    stage: str = "all"
    time_months: int = 60  # 5-year default
    survival_rate: float = 0.0
    confidence_interval: tuple[float, float] = (0.0, 0.0)
    n_cases: int = 0
    period: str = ""
    source: str = "SEER"


@dataclass
class PatientBenchmark:
    """Benchmark of a patient against population statistics."""
    patient_age: int = 0
    patient_sex: str = ""
    patient_stage: str = ""
    cancer_site: str = ""
    population_median_survival_months: Optional[float] = None
    population_5yr_survival: Optional[float] = None
    patient_survival_months: Optional[float] = None
    percentile_rank: Optional[float] = None
    relative_survival_ratio: Optional[float] = None
    age_adjusted: bool = False
    comparison_cohort_size: int = 0
    summary: str = ""


@dataclass
class IncidenceTrend:
    """Incidence trend over time."""
    cancer_site: str
    years: list[int] = field(default_factory=list)
    rates: list[float] = field(default_factory=list)
    apc: float = 0.0  # annual percent change
    apc_ci: tuple[float, float] = (0.0, 0.0)
    trend_direction: str = ""  # increasing, decreasing, stable
    joinpoint_years: list[int] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Internal simulation of registry data (for offline / testing use)
# ---------------------------------------------------------------------------

_SEER_SITE_DATA: dict[str, dict[str, Any]] = {
    "adrenocortical_carcinoma": {
        "incidence": 0.72, "5yr_survival": 0.50, "median_survival_mo": 44,
        "stage_survival": {"localized": 0.74, "regional": 0.56, "distant": 0.37},
    },
    "cholangiocarcinoma": {
        "incidence": 1.26, "5yr_survival": 0.10, "median_survival_mo": 9,
        "stage_survival": {"localized": 0.24, "regional": 0.09, "distant": 0.02},
    },
    "mesothelioma": {
        "incidence": 0.97, "5yr_survival": 0.12, "median_survival_mo": 12,
        "stage_survival": {"localized": 0.26, "regional": 0.12, "distant": 0.03},
    },
    "uveal_melanoma": {
        "incidence": 0.50, "5yr_survival": 0.82, "median_survival_mo": 75,
        "stage_survival": {"localized": 0.87, "regional": 0.60, "distant": 0.13},
    },
    "thymoma": {
        "incidence": 0.15, "5yr_survival": 0.84, "median_survival_mo": 120,
        "stage_survival": {"localized": 0.95, "regional": 0.78, "distant": 0.45},
    },
    "pheochromocytoma": {
        "incidence": 0.80, "5yr_survival": 0.91, "median_survival_mo": 180,
        "stage_survival": {"localized": 0.97, "regional": 0.85, "distant": 0.55},
    },
    "testicular_germ_cell": {
        "incidence": 5.70, "5yr_survival": 0.95, "median_survival_mo": 240,
        "stage_survival": {"localized": 0.99, "regional": 0.96, "distant": 0.73},
    },
}

_NCDB_TREATMENT_STATS: dict[str, dict[str, float]] = {
    "adrenocortical_carcinoma": {"surgery_rate": 0.68, "chemo_rate": 0.50, "radiation_rate": 0.10},
    "cholangiocarcinoma": {"surgery_rate": 0.30, "chemo_rate": 0.55, "radiation_rate": 0.30},
    "mesothelioma": {"surgery_rate": 0.22, "chemo_rate": 0.65, "radiation_rate": 0.25},
    "uveal_melanoma": {"surgery_rate": 0.45, "chemo_rate": 0.15, "radiation_rate": 0.60},
    "thymoma": {"surgery_rate": 0.82, "chemo_rate": 0.35, "radiation_rate": 0.30},
}


def _normalize_site_key(site: str) -> str:
    return site.lower().replace(" ", "_").replace("-", "_").strip()


# ---------------------------------------------------------------------------
# RegistryConnector
# ---------------------------------------------------------------------------


class RegistryConnector:
    """Connect to SEER and NCDB cancer registries for population statistics."""

    def __init__(
        self,
        *,
        seer_api_key: Optional[str] = None,
        ncdb_api_key: Optional[str] = None,
        cache_ttl_hours: int = 24,
        use_offline_data: bool = True,
    ) -> None:
        self._seer_key = seer_api_key
        self._ncdb_key = ncdb_api_key
        self._cache_ttl = datetime.timedelta(hours=cache_ttl_hours)
        self._use_offline = use_offline_data
        self._cache: dict[str, tuple[datetime.datetime, Any]] = {}

    # ------------------------------------------------------------------
    # SEER queries
    # ------------------------------------------------------------------

    def query_seer(
        self,
        cancer_site: str,
        *,
        year_range: Optional[tuple[int, int]] = None,
        age_group: str = "all",
        sex: str = "both",
        race_ethnicity: str = "all",
        statistic: str = "incidence",
    ) -> list[IncidenceRecord] | list[SurvivalStatistic]:
        """Query SEER registry for incidence or survival data."""
        site_key = _normalize_site_key(cancer_site)
        cache_key = f"seer:{site_key}:{statistic}:{age_group}:{sex}:{race_ethnicity}"

        cached = self._get_cached(cache_key)
        if cached is not None:
            return cached

        if self._use_offline:
            result = self._seer_offline(site_key, statistic, year_range, age_group, sex, race_ethnicity)
        else:
            result = self._seer_api_call(site_key, statistic, year_range, age_group, sex, race_ethnicity)

        self._set_cached(cache_key, result)
        return result

    def _seer_offline(
        self,
        site_key: str,
        statistic: str,
        year_range: Optional[tuple[int, int]],
        age_group: str,
        sex: str,
        race: str,
    ) -> list[Any]:
        data = _SEER_SITE_DATA.get(site_key)
        if data is None:
            logger.warning("No offline SEER data for '%s'", site_key)
            return []

        y_start = year_range[0] if year_range else 2010
        y_end = year_range[1] if year_range else 2020

        if statistic == "incidence":
            records: list[IncidenceRecord] = []
            base_rate = data["incidence"]
            rng = np.random.RandomState(abs(hash(site_key)) % 2**31)
            for yr in range(y_start, y_end + 1):
                noise = rng.normal(0, base_rate * 0.05)
                rate = max(0.0, base_rate + noise)
                count = int(rate * 3200)
                se = rate * 0.15
                records.append(IncidenceRecord(
                    cancer_site=site_key,
                    year=yr,
                    rate_per_100k=round(rate, 3),
                    count=count,
                    age_group=age_group,
                    sex=sex,
                    race_ethnicity=race,
                    confidence_interval=(round(max(0, rate - 1.96 * se), 3),
                                         round(rate + 1.96 * se, 3)),
                    source="SEER",
                    is_rare=rate < NCI_RARE_INCIDENCE_THRESHOLD,
                ))
            return records

        if statistic == "survival":
            stage_surv = data.get("stage_survival", {})
            stats: list[SurvivalStatistic] = []
            for stage, srate in stage_surv.items():
                stats.append(SurvivalStatistic(
                    cancer_site=site_key,
                    stage=stage,
                    time_months=60,
                    survival_rate=srate,
                    confidence_interval=(round(max(0, srate - 0.05), 3), round(min(1, srate + 0.05), 3)),
                    n_cases=int(srate * 5000),
                    period=f"{y_start}-{y_end}",
                    source="SEER",
                ))
            stats.append(SurvivalStatistic(
                cancer_site=site_key,
                stage="all",
                time_months=60,
                survival_rate=data["5yr_survival"],
                confidence_interval=(
                    round(max(0, data["5yr_survival"] - 0.03), 3),
                    round(min(1, data["5yr_survival"] + 0.03), 3),
                ),
                n_cases=sum(s.n_cases for s in stats),
                period=f"{y_start}-{y_end}",
                source="SEER",
            ))
            return stats

        raise DataValidationError(f"Unknown SEER statistic type: {statistic}")

    def _seer_api_call(
        self, site_key: str, statistic: str,
        year_range: Optional[tuple[int, int]],
        age_group: str, sex: str, race: str,
    ) -> list[Any]:
        if not self._seer_key:
            raise APIConnectionError("SEER API key not configured")
        raise SourceUnavailableError(
            "Live SEER API not implemented; use use_offline_data=True",
            details={"site": site_key},
        )

    # ------------------------------------------------------------------
    # NCDB queries
    # ------------------------------------------------------------------

    def query_ncdb(
        self,
        cancer_site: str,
        *,
        query_type: str = "treatment_patterns",
    ) -> dict[str, Any]:
        """Query NCDB for treatment patterns and facility-level data."""
        site_key = _normalize_site_key(cancer_site)
        cache_key = f"ncdb:{site_key}:{query_type}"

        cached = self._get_cached(cache_key)
        if cached is not None:
            return cached

        if self._use_offline:
            result = self._ncdb_offline(site_key, query_type)
        else:
            if not self._ncdb_key:
                raise APIConnectionError("NCDB API key not configured")
            raise SourceUnavailableError("Live NCDB API not implemented")

        self._set_cached(cache_key, result)
        return result

    def _ncdb_offline(self, site_key: str, query_type: str) -> dict[str, Any]:
        if query_type == "treatment_patterns":
            stats = _NCDB_TREATMENT_STATS.get(site_key)
            if not stats:
                return {"cancer_site": site_key, "data_available": False}
            return {
                "cancer_site": site_key,
                "data_available": True,
                "source": "NCDB",
                **stats,
            }
        return {"cancer_site": site_key, "query_type": query_type, "data_available": False}

    # ------------------------------------------------------------------
    # Survival statistics
    # ------------------------------------------------------------------

    def get_survival_statistics(
        self,
        cancer_site: str,
        *,
        stage: str = "all",
        time_months: int = 60,
    ) -> SurvivalStatistic:
        """Get survival statistic for a cancer site and stage."""
        results = self.query_seer(cancer_site, statistic="survival")
        if not results:
            return SurvivalStatistic(
                cancer_site=cancer_site, stage=stage, time_months=time_months
            )

        stage_lower = stage.lower()
        for stat in results:
            if isinstance(stat, SurvivalStatistic) and stat.stage.lower() == stage_lower:
                if time_months != 60:
                    stat = self._extrapolate_survival(stat, time_months)
                return stat

        all_stat = next(
            (s for s in results if isinstance(s, SurvivalStatistic) and s.stage == "all"),
            None,
        )
        if all_stat:
            if time_months != 60:
                all_stat = self._extrapolate_survival(all_stat, time_months)
            return all_stat

        return SurvivalStatistic(
            cancer_site=cancer_site, stage=stage, time_months=time_months
        )

    # ------------------------------------------------------------------
    # Patient benchmarking
    # ------------------------------------------------------------------

    def benchmark_patient(
        self,
        cancer_site: str,
        *,
        patient_age: int = 0,
        patient_sex: str = "",
        patient_stage: str = "all",
        patient_survival_months: Optional[float] = None,
    ) -> PatientBenchmark:
        """Benchmark an individual patient against registry data."""
        surv_stat = self.get_survival_statistics(cancer_site, stage=patient_stage)
        site_key = _normalize_site_key(cancer_site)
        site_data = _SEER_SITE_DATA.get(site_key, {})

        pop_median = site_data.get("median_survival_mo")
        pop_5yr = surv_stat.survival_rate if surv_stat.survival_rate > 0 else None

        percentile: Optional[float] = None
        rsr: Optional[float] = None

        if patient_survival_months is not None and pop_median is not None and pop_median > 0:
            lam = np.log(2) / pop_median
            expected_surv_prob = np.exp(-lam * patient_survival_months)
            percentile = round((1 - expected_surv_prob) * 100, 1)

        if patient_survival_months is not None and pop_5yr is not None and pop_5yr > 0:
            if patient_survival_months >= 60:
                rsr = round(1.0 / pop_5yr, 3) if pop_5yr > 0 else None
            else:
                lam = -np.log(max(pop_5yr, 0.01)) / 60
                expected = np.exp(-lam * patient_survival_months)
                rsr = round(1.0 / expected, 3) if expected > 0 else None

        age_note = ""
        if patient_age > 0:
            if patient_age < PEDIATRIC_AGE_CUTOFF:
                age_note = " (pediatric patient)"
            elif patient_age > 70:
                age_note = " (elderly, outcomes may differ from population average)"

        summary_parts = [f"Cancer: {cancer_site}"]
        if patient_stage != "all":
            summary_parts.append(f"Stage: {patient_stage}")
        if pop_median is not None:
            summary_parts.append(f"Population median OS: {pop_median:.0f} months")
        if pop_5yr is not None:
            summary_parts.append(f"5-year survival: {pop_5yr:.1%}")
        if percentile is not None:
            summary_parts.append(f"Patient at {percentile:.0f}th percentile")
        if age_note:
            summary_parts.append(age_note.strip())

        return PatientBenchmark(
            patient_age=patient_age,
            patient_sex=patient_sex,
            patient_stage=patient_stage,
            cancer_site=cancer_site,
            population_median_survival_months=pop_median,
            population_5yr_survival=pop_5yr,
            patient_survival_months=patient_survival_months,
            percentile_rank=percentile,
            relative_survival_ratio=rsr,
            age_adjusted=patient_age > 0,
            comparison_cohort_size=surv_stat.n_cases,
            summary="; ".join(summary_parts),
        )

    # ------------------------------------------------------------------
    # Incidence trends
    # ------------------------------------------------------------------

    def incidence_trends(
        self,
        cancer_site: str,
        *,
        year_range: Optional[tuple[int, int]] = None,
    ) -> IncidenceTrend:
        """Compute incidence trends with annual percent change."""
        records = self.query_seer(cancer_site, statistic="incidence", year_range=year_range)
        inc_records = [r for r in records if isinstance(r, IncidenceRecord)]

        if not inc_records:
            return IncidenceTrend(cancer_site=cancer_site)

        inc_records.sort(key=lambda r: r.year)
        years = [r.year for r in inc_records]
        rates = [r.rate_per_100k for r in inc_records]

        apc = 0.0
        apc_ci = (0.0, 0.0)
        direction = "stable"

        if len(years) >= 3:
            log_rates = np.log(np.maximum(rates, 1e-6))
            x = np.array(years, dtype=np.float64)
            slope, intercept, r_value, p_value, std_err = sp_stats.linregress(x, log_rates)
            apc = round((np.exp(slope) - 1) * 100, 2)
            z = 1.96
            apc_lo = round((np.exp(slope - z * std_err) - 1) * 100, 2)
            apc_hi = round((np.exp(slope + z * std_err) - 1) * 100, 2)
            apc_ci = (apc_lo, apc_hi)

            if apc_lo > 0:
                direction = "increasing"
            elif apc_hi < 0:
                direction = "decreasing"
            else:
                direction = "stable"

        joinpoints = self._detect_joinpoints(years, rates)

        return IncidenceTrend(
            cancer_site=cancer_site,
            years=years,
            rates=rates,
            apc=apc,
            apc_ci=apc_ci,
            trend_direction=direction,
            joinpoint_years=joinpoints,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extrapolate_survival(stat: SurvivalStatistic, target_months: int) -> SurvivalStatistic:
        base_rate = max(stat.survival_rate, 0.01)
        lam = -np.log(base_rate) / stat.time_months
        new_rate = float(np.exp(-lam * target_months))
        se_ratio = np.sqrt(target_months / stat.time_months)
        orig_se = (stat.confidence_interval[1] - stat.confidence_interval[0]) / (2 * 1.96)
        new_se = orig_se * se_ratio
        return SurvivalStatistic(
            cancer_site=stat.cancer_site,
            histology=stat.histology,
            stage=stat.stage,
            time_months=target_months,
            survival_rate=round(new_rate, 4),
            confidence_interval=(round(max(0, new_rate - 1.96 * new_se), 4),
                                 round(min(1, new_rate + 1.96 * new_se), 4)),
            n_cases=stat.n_cases,
            period=stat.period,
            source=stat.source,
        )

    @staticmethod
    def _detect_joinpoints(years: list[int], rates: list[float], max_joinpoints: int = 2) -> list[int]:
        if len(years) < 6:
            return []

        n = len(years)
        x = np.array(years, dtype=np.float64)
        y = np.log(np.maximum(rates, 1e-6))

        best_bic = np.inf
        best_jps: list[int] = []

        _, _, r, _, _ = sp_stats.linregress(x, y)
        residuals_0 = y - (np.polyval(np.polyfit(x, y, 1), x))
        rss_0 = float(np.sum(residuals_0 ** 2))
        bic_0 = n * np.log(rss_0 / n + 1e-16) + 2 * np.log(n)

        if bic_0 < best_bic:
            best_bic = bic_0

        for jp_idx in range(2, n - 2):
            jp = years[jp_idx]
            seg1_mask = x <= jp
            seg2_mask = x > jp
            if np.sum(seg1_mask) < 2 or np.sum(seg2_mask) < 2:
                continue
            r1 = y[seg1_mask] - np.polyval(np.polyfit(x[seg1_mask], y[seg1_mask], 1), x[seg1_mask])
            r2 = y[seg2_mask] - np.polyval(np.polyfit(x[seg2_mask], y[seg2_mask], 1), x[seg2_mask])
            rss = float(np.sum(r1 ** 2) + np.sum(r2 ** 2))
            bic = n * np.log(rss / n + 1e-16) + 4 * np.log(n)
            if bic < best_bic:
                best_bic = bic
                best_jps = [jp]

        return best_jps

    def _get_cached(self, key: str) -> Any:
        entry = self._cache.get(key)
        if entry is None:
            return None
        ts, value = entry
        if datetime.datetime.utcnow() - ts > self._cache_ttl:
            del self._cache[key]
            return None
        return value

    def _set_cached(self, key: str, value: Any) -> None:
        self._cache[key] = (datetime.datetime.utcnow(), value)
