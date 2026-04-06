"""
ResponsePredictor — hybrid ODE + ML treatment response prediction.

Combines mechanistic tumour-dynamics simulation from the digital twin
with learned feature embeddings (e.g. from a GNN over the knowledge
graph) to produce RECIST-like response classifications, PFS estimates,
and ensemble predictions with uncertainty.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import weibull_min

from rareoncograph.exceptions import RareOncoGraphError
from rareoncograph.digital_twin.patient_twin import PatientDigitalTwin

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class ResponsePrediction:
    """Prediction result for a treatment on a twin."""
    response_category: str     # CR, PR, SD, PD
    confidence: float          # 0..1
    tumor_change_pct: float    # % change from baseline
    time_to_best_response_days: float
    predicted_pfs_days: float
    predicted_os_months: float
    features_used: list[str] = field(default_factory=list)


@dataclass
class TreatmentSpec:
    """Lightweight treatment specification for the predictor."""
    drugs: list[str]
    doses_mg_m2: list[float]
    schedule: str = "q21d"     # cycle descriptor
    duration_days: int = 365
    is_immunotherapy: bool = False


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

class _FeatureExtractor:
    """Extract numerical features from a twin + treatment pair."""

    @staticmethod
    def extract(twin: PatientDigitalTwin, treatment: TreatmentSpec) -> np.ndarray:
        features: list[float] = []

        # tumour features
        tumor_state = twin.tumor_model.get_state()
        features.append(np.log10(max(tumor_state.total_cells, 1.0)))
        features.append(len(twin.tumor_model.clones))

        # clonal diversity
        dm = twin.clonal_sim.get_diversity_metrics() if twin.clonal_sim.clones else {}
        features.append(dm.get("shannon", 0.0))
        features.append(dm.get("simpson", 0.0))

        # immune features
        ip = twin.immune_model.params
        features.append(ip.neoantigen_scaling)
        features.append(ip.pd1_expression)
        features.append(ip.kill_rate * 1e7)

        # physiology
        features.append(twin.physiology.get("weight_kg", 70.0) / 100.0)
        features.append(twin.physiology.get("gfr_ml_min", 90.0) / 120.0)
        features.append(twin.physiology.get("albumin_g_dl", 4.0) / 5.0)
        features.append(twin.physiology.get("ldh_u_l", 200.0) / 400.0)

        # treatment features
        features.append(len(treatment.drugs))
        features.append(np.mean(treatment.doses_mg_m2) / 100.0 if treatment.doses_mg_m2 else 0.0)
        features.append(float(treatment.is_immunotherapy))

        # ECOG
        features.append(twin.ecog_ps / 4.0)

        # tumour burden
        features.append(twin.tumor_burden_mm / 200.0)

        return np.array(features, dtype=np.float64)


# ---------------------------------------------------------------------------
# Response classifier (lightweight learned model surrogate)
# ---------------------------------------------------------------------------

class _ResponseClassifier:
    """Logistic-regression-style surrogate for RECIST classification.

    In production this would be a trained GNN or gradient-boosted model.
    Here we use a manually-calibrated weight vector reflecting known
    oncology associations.
    """

    # weight vector aligned with _FeatureExtractor output order
    _WEIGHTS = np.array([
        -0.15,  # log10(tumour cells) — larger tumour → worse
        -0.10,  # n_clones
        -0.08,  # shannon diversity
        -0.05,  # simpson diversity
         0.20,  # neoantigen scaling
        -0.10,  # pd1 expression
         0.15,  # kill rate
         0.02,  # weight
         0.05,  # gfr
         0.05,  # albumin
        -0.05,  # ldh
         0.08,  # n_drugs
         0.10,  # mean dose
         0.10,  # is_immunotherapy
        -0.15,  # ecog
        -0.20,  # tumour burden
    ])
    _BIAS = 0.3

    def predict_score(self, features: np.ndarray) -> float:
        """Return a response score in [0, 1], higher = better response."""
        raw = float(np.dot(self._WEIGHTS, features) + self._BIAS)
        return float(1.0 / (1.0 + np.exp(-raw)))  # sigmoid

    def classify(self, score: float) -> tuple[str, float]:
        """Map score to RECIST category + confidence."""
        if score > 0.75:
            return "CR", min(1.0, score)
        elif score > 0.55:
            return "PR", score
        elif score > 0.35:
            return "SD", 0.5
        else:
            return "PD", min(1.0, 1.0 - score)


# ---------------------------------------------------------------------------
# PFS / OS estimator
# ---------------------------------------------------------------------------

class _SurvivalEstimator:
    """Parametric survival estimation using Weibull distribution.

    Parameters are modulated by the response score and patient features.
    """

    @staticmethod
    def estimate_pfs(response_score: float, features: np.ndarray) -> float:
        """Estimate median PFS in days."""
        # shape & scale derived from response score
        shape = 1.2 + 0.5 * response_score
        scale = 90.0 + 300.0 * response_score  # days
        # ECOG adjustment
        ecog = features[14] * 4.0  # de-normalise
        scale *= max(0.3, 1.0 - 0.15 * ecog)
        # diversity penalty
        shannon = features[2]
        scale *= max(0.5, 1.0 - 0.1 * shannon)
        return float(weibull_min.median(shape, scale=scale))

    @staticmethod
    def estimate_os(pfs_days: float, response_score: float) -> float:
        """Estimate median OS in months (post-PFS progression survival added)."""
        pfs_months = pfs_days / 30.44
        post_progression = max(2.0, 6.0 * response_score)
        return float(pfs_months + post_progression)


# ---------------------------------------------------------------------------
# Main predictor
# ---------------------------------------------------------------------------

class ResponsePredictor:
    """Predict treatment response combining mechanistic simulation + ML."""

    def __init__(self) -> None:
        self._extractor = _FeatureExtractor()
        self._classifier = _ResponseClassifier()
        self._survival = _SurvivalEstimator()

    # -- core predictions ---------------------------------------------------

    def predict_response(
        self,
        twin: PatientDigitalTwin,
        treatment: TreatmentSpec,
    ) -> ResponsePrediction:
        """Full response prediction for a twin–treatment pair."""
        features = self._extractor.extract(twin, treatment)
        score = self._classifier.predict_score(features)
        category, confidence = self._classifier.classify(score)
        pfs = self._survival.estimate_pfs(score, features)
        os_months = self._survival.estimate_os(pfs, score)

        # tumour change from simulation
        change_pct = self._simulate_tumor_change(twin, treatment)
        # time to best response from dynamics
        ttbr = self._estimate_time_to_best(twin, treatment)

        return ResponsePrediction(
            response_category=category,
            confidence=confidence,
            tumor_change_pct=change_pct,
            time_to_best_response_days=ttbr,
            predicted_pfs_days=pfs,
            predicted_os_months=os_months,
            features_used=[
                "log_tumor_cells", "n_clones", "shannon", "simpson",
                "neoantigen_scaling", "pd1", "kill_rate", "weight", "gfr",
                "albumin", "ldh", "n_drugs", "mean_dose", "is_immuno",
                "ecog", "tumor_burden",
            ],
        )

    def predict_best_response(
        self,
        twin: PatientDigitalTwin,
        treatment: TreatmentSpec,
    ) -> dict[str, Any]:
        """Predict the best achievable RECIST response category."""
        pred = self.predict_response(twin, treatment)
        return {
            "best_response": pred.response_category,
            "confidence": pred.confidence,
            "tumor_change_pct": pred.tumor_change_pct,
            "time_to_best_days": pred.time_to_best_response_days,
        }

    def predict_pfs(
        self,
        twin: PatientDigitalTwin,
        treatment: TreatmentSpec,
    ) -> dict[str, Any]:
        """Predict progression-free survival with confidence intervals."""
        features = self._extractor.extract(twin, treatment)
        score = self._classifier.predict_score(features)
        median_pfs = self._survival.estimate_pfs(score, features)

        # bootstrap CI via perturbation
        pfs_samples = []
        for _ in range(200):
            perturbed = features + np.random.normal(0, 0.05, size=features.shape)
            s = self._classifier.predict_score(perturbed)
            pfs_samples.append(self._survival.estimate_pfs(s, perturbed))

        pfs_arr = np.array(pfs_samples)
        return {
            "median_pfs_days": float(median_pfs),
            "pfs_ci_lower": float(np.percentile(pfs_arr, 2.5)),
            "pfs_ci_upper": float(np.percentile(pfs_arr, 97.5)),
            "pfs_months": float(median_pfs / 30.44),
        }

    def classify_recist(
        self,
        twin: PatientDigitalTwin,
        treatment: TreatmentSpec,
    ) -> dict[str, Any]:
        """Classify expected RECIST 1.1 response with probability per category."""
        features = self._extractor.extract(twin, treatment)
        score = self._classifier.predict_score(features)

        # softmax-style probabilities
        thresholds = np.array([0.75, 0.55, 0.35, 0.0])
        logits = score - thresholds
        exp_logits = np.exp(logits * 5.0)
        probs = exp_logits / exp_logits.sum()

        categories = ["CR", "PR", "SD", "PD"]
        predicted = categories[int(np.argmax(probs))]

        return {
            "predicted_category": predicted,
            "probabilities": {c: float(p) for c, p in zip(categories, probs)},
            "response_score": float(score),
        }

    def ensemble_prediction(
        self,
        twin: PatientDigitalTwin,
        treatment: TreatmentSpec,
        n_perturbations: int = 100,
    ) -> dict[str, Any]:
        """Ensemble prediction with parameter perturbation for uncertainty.

        Perturbs twin parameters stochastically, re-predicts, and
        aggregates to estimate prediction uncertainty.
        """
        base_pred = self.predict_response(twin, treatment)
        categories: list[str] = []
        pfs_values: list[float] = []
        scores: list[float] = []

        for _ in range(n_perturbations):
            # perturb twin
            perturbed = twin.clone()
            for cid, clone in perturbed.tumor_model.clones.items():
                clone.growth_rate *= max(0.5, 1.0 + np.random.normal(0, 0.1))
                clone.carrying_capacity *= max(0.5, 1.0 + np.random.normal(0, 0.1))
            perturbed.immune_model.params.kill_rate *= max(0.5, 1.0 + np.random.normal(0, 0.15))
            perturbed.immune_model.params.neoantigen_scaling *= max(0.5, 1.0 + np.random.normal(0, 0.1))

            features = self._extractor.extract(perturbed, treatment)
            score = self._classifier.predict_score(features)
            cat, _ = self._classifier.classify(score)
            pfs = self._survival.estimate_pfs(score, features)

            categories.append(cat)
            pfs_values.append(pfs)
            scores.append(score)

        # aggregate
        cat_counts = {c: categories.count(c) / len(categories) for c in ["CR", "PR", "SD", "PD"]}
        consensus = max(cat_counts, key=cat_counts.get)  # type: ignore[arg-type]
        pfs_arr = np.array(pfs_values)

        return {
            "consensus_response": consensus,
            "category_probabilities": cat_counts,
            "base_prediction": {
                "category": base_pred.response_category,
                "confidence": base_pred.confidence,
            },
            "pfs_median_days": float(np.median(pfs_arr)),
            "pfs_ci_lower": float(np.percentile(pfs_arr, 2.5)),
            "pfs_ci_upper": float(np.percentile(pfs_arr, 97.5)),
            "response_score_mean": float(np.mean(scores)),
            "response_score_std": float(np.std(scores)),
            "n_perturbations": n_perturbations,
        }

    # -- internal simulation helpers ----------------------------------------

    def _simulate_tumor_change(
        self,
        twin: PatientDigitalTwin,
        treatment: TreatmentSpec,
    ) -> float:
        """Estimate % tumour change from short simulation on a cloned twin."""
        sim_twin = twin.clone()
        baseline = sim_twin.tumor_model.get_total_burden()
        for drug, dose in zip(treatment.drugs, treatment.doses_mg_m2):
            sim_twin.tumor_model.apply_treatment(
                drug=drug, dose=dose * sim_twin.physiology.get("bsa_m2", 1.73),
                duration=min(treatment.duration_days, 90.0), kill_rate=0.04,
            )
        try:
            states = sim_twin.tumor_model.simulate_growth(timesteps=min(treatment.duration_days, 90))
            final = states[-1].total_cells
        except RareOncoGraphError:
            final = baseline
        if baseline > 0:
            return float((final - baseline) / baseline * 100.0)
        return 0.0

    def _estimate_time_to_best(
        self,
        twin: PatientDigitalTwin,
        treatment: TreatmentSpec,
    ) -> float:
        """Estimate days to nadir tumour burden."""
        sim_twin = twin.clone()
        for drug, dose in zip(treatment.drugs, treatment.doses_mg_m2):
            sim_twin.tumor_model.apply_treatment(
                drug=drug, dose=dose * sim_twin.physiology.get("bsa_m2", 1.73),
                duration=float(treatment.duration_days), kill_rate=0.04,
            )
        try:
            states = sim_twin.tumor_model.simulate_growth(timesteps=min(treatment.duration_days, 180))
            min_idx = np.argmin([s.total_cells for s in states])
            return float(states[min_idx].time)
        except RareOncoGraphError:
            return 90.0
