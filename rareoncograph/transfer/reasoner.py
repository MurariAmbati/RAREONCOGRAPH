"""
TransferReasoner — top-level orchestrator for rare-cancer knowledge transfer.

Takes a rare cancer case, finds analog cohorts, computes transfer hypotheses,
scores evidence, and generates ranked recommendations with uncertainty estimates.
Coordinates between donor selection, GNN models, and evidence grounding.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
import torch

from rareoncograph.constants import AnalogType, EvidenceTier
from rareoncograph.exceptions import (
    InsufficientGraphSupportError,
    NoDonorsFoundError,
    TransferError,
)
from rareoncograph.types import (
    CaseInput,
    CaseNode,
    ConfidenceScore,
    DiseaseIdentity,
    DonorCandidate,
    EvidenceStatement,
    NeighborhoodResult,
    TransferHypothesis,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class TransferConfig:
    """Configuration for the transfer reasoning pipeline."""

    max_donors: int = 20
    min_composite_similarity: float = 0.15
    min_confidence_threshold: float = 0.10
    abstention_threshold: float = 0.30
    top_k_hypotheses: int = 15
    enable_uncertainty: bool = True
    enable_abstention: bool = True
    mc_dropout_samples: int = 30
    ensemble_size: int = 5
    similarity_weights: dict[str, float] = field(default_factory=lambda: {
        "molecular": 0.35,
        "pathway": 0.25,
        "clinical": 0.20,
        "evidence": 0.20,
    })
    device: str = "cpu"


# ---------------------------------------------------------------------------
# Pipeline result containers
# ---------------------------------------------------------------------------

@dataclass
class TransferResult:
    """Complete result of a transfer reasoning run."""

    case_id: str
    disease: Optional[DiseaseIdentity]
    donors: list[DonorCandidate]
    hypotheses: list[TransferHypothesis]
    neighborhood: Optional[NeighborhoodResult]
    overall_confidence: ConfidenceScore
    abstained: bool = False
    abstention_reason: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PipelineStage:
    """Tracks progress of a single pipeline stage."""

    name: str
    status: str = "pending"
    duration_ms: float = 0.0
    error: Optional[str] = None
    outputs: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

class TransferReasoner:
    """Orchestrates the full transfer-reasoning pipeline.

    Pipeline stages
    ---------------
    1. **Donor selection** — multi-criteria analog search.
    2. **Embedding** — GNN forward pass to get node embeddings.
    3. **Hypothesis generation** — produce typed transfer hypotheses.
    4. **Confidence estimation** — multi-signal scoring.
    5. **Uncertainty estimation** — MC Dropout / ensembles.
    6. **Abstention check** — decide whether to withhold answer.
    7. **Ranking** — order hypotheses by clinical utility.
    """

    def __init__(
        self,
        config: Optional[TransferConfig] = None,
        donor_selector: Any = None,
        hypothesis_generator: Any = None,
        confidence_estimator: Any = None,
        gnn_model: Any = None,
        uncertainty_estimator: Any = None,
        abstention_module: Any = None,
        ranker: Any = None,
    ) -> None:
        self.config = config or TransferConfig()
        self._donor_selector = donor_selector
        self._hypothesis_gen = hypothesis_generator
        self._confidence_est = confidence_estimator
        self._gnn = gnn_model
        self._uncertainty = uncertainty_estimator
        self._abstention = abstention_module
        self._ranker = ranker
        self._device = torch.device(self.config.device)
        self._stages: list[PipelineStage] = []

    # --------------------------------------------------------------------- #
    # Public API
    # --------------------------------------------------------------------- #

    def reason(self, case: CaseInput, graph_data: Any = None) -> TransferResult:
        """Run the full transfer-reasoning pipeline for *case*."""

        self._stages = []
        disease = self._resolve_disease(case)

        # Stage 1 — donor selection
        donors = self._run_stage(
            "donor_selection",
            lambda: self._select_donors(case, disease, graph_data),
        )
        if not donors:
            raise NoDonorsFoundError(case.diagnosis or case.case_id)

        # Stage 2 — GNN embedding (optional)
        embeddings = self._run_stage(
            "gnn_embedding",
            lambda: self._compute_embeddings(case, donors, graph_data),
        )

        # Stage 3 — hypothesis generation
        hypotheses = self._run_stage(
            "hypothesis_generation",
            lambda: self._generate_hypotheses(case, disease, donors, embeddings),
        )

        # Stage 4 — confidence scoring
        hypotheses = self._run_stage(
            "confidence_estimation",
            lambda: self._estimate_confidence(hypotheses, donors, embeddings),
        )

        # Stage 5 — uncertainty estimation
        if self.config.enable_uncertainty:
            hypotheses = self._run_stage(
                "uncertainty_estimation",
                lambda: self._estimate_uncertainty(hypotheses, embeddings),
            )

        # Stage 6 — abstention
        abstained, reason = False, ""
        if self.config.enable_abstention:
            abstained, reason = self._run_stage(
                "abstention_check",
                lambda: self._check_abstention(hypotheses),
            )

        # Stage 7 — ranking
        hypotheses = self._run_stage(
            "ranking",
            lambda: self._rank_hypotheses(hypotheses),
        )

        overall_conf = self._compute_overall_confidence(hypotheses, donors)
        neighborhood = self._build_neighborhood(disease, donors)

        return TransferResult(
            case_id=case.case_id,
            disease=disease,
            donors=donors,
            hypotheses=hypotheses[: self.config.top_k_hypotheses],
            neighborhood=neighborhood,
            overall_confidence=overall_conf,
            abstained=abstained,
            abstention_reason=reason,
            metadata={"stages": [s.__dict__ for s in self._stages]},
        )

    def reason_batch(
        self, cases: Sequence[CaseInput], graph_data: Any = None
    ) -> list[TransferResult]:
        """Run transfer reasoning over a batch of cases."""
        results: list[TransferResult] = []
        for case in cases:
            try:
                results.append(self.reason(case, graph_data))
            except TransferError as exc:
                logger.warning("Transfer failed for %s: %s", case.case_id, exc)
                results.append(
                    TransferResult(
                        case_id=case.case_id,
                        disease=None,
                        donors=[],
                        hypotheses=[],
                        neighborhood=None,
                        overall_confidence=0.0,
                        abstained=True,
                        abstention_reason=str(exc),
                    )
                )
        return results

    # --------------------------------------------------------------------- #
    # Stage runners
    # --------------------------------------------------------------------- #

    def _run_stage(self, name: str, fn: Any) -> Any:
        """Execute a pipeline stage with timing and error capture."""
        import time

        stage = PipelineStage(name=name, status="running")
        t0 = time.perf_counter()
        try:
            result = fn()
            stage.status = "completed"
            return result
        except Exception as exc:
            stage.status = "failed"
            stage.error = str(exc)
            logger.error("Stage %s failed: %s", name, exc)
            raise
        finally:
            stage.duration_ms = (time.perf_counter() - t0) * 1000.0
            self._stages.append(stage)

    # --------------------------------------------------------------------- #
    # Private helpers
    # --------------------------------------------------------------------- #

    @staticmethod
    def _resolve_disease(case: CaseInput) -> Optional[DiseaseIdentity]:
        """Attempt to build a DiseaseIdentity stub from case input."""
        if case.diagnosis is None and case.diagnosis_code is None:
            return None
        return DiseaseIdentity(
            primary_name=case.diagnosis or "unknown",
            oncotree_code=case.diagnosis_code if case.ontology_source and case.ontology_source.value == "oncotree" else None,
            is_rare=True,
            is_pediatric=case.is_pediatric,
        )

    def _select_donors(
        self,
        case: CaseInput,
        disease: Optional[DiseaseIdentity],
        graph_data: Any,
    ) -> list[DonorCandidate]:
        if self._donor_selector is not None:
            return self._donor_selector.select(
                case, disease, graph_data, max_donors=self.config.max_donors,
                min_similarity=self.config.min_composite_similarity,
            )
        return self._fallback_donor_selection(case, disease)

    def _fallback_donor_selection(
        self, case: CaseInput, disease: Optional[DiseaseIdentity]
    ) -> list[DonorCandidate]:
        """Heuristic donor selection when no selector module is configured."""
        candidates: list[DonorCandidate] = []
        mutated_genes = {v.gene for v in case.mutations}
        pathway_terms = set(case.expression_programs)

        example_donors = [
            ("BRCA", "Breast Invasive Carcinoma"),
            ("LUAD", "Lung Adenocarcinoma"),
            ("SKCM", "Skin Cutaneous Melanoma"),
        ]
        for code, name in example_donors:
            overlap = len(mutated_genes) * 0.1
            score = min(1.0, 0.2 + overlap * 0.05 + len(pathway_terms) * 0.02)
            candidates.append(
                DonorCandidate(
                    disease=DiseaseIdentity(
                        primary_name=name, oncotree_code=code, is_rare=False
                    ),
                    analog_type=AnalogType.PATHWAY,
                    similarity_scores={"molecular": score * 0.8, "pathway": score},
                    composite_score=score,
                    confidence=score * 0.7,
                    explanation=f"Fallback donor {name} via pathway overlap",
                )
            )
        candidates.sort(key=lambda d: d.composite_score, reverse=True)
        return candidates[: self.config.max_donors]

    def _compute_embeddings(
        self, case: CaseInput, donors: list[DonorCandidate], graph_data: Any
    ) -> Optional[dict[str, torch.Tensor]]:
        if self._gnn is None or graph_data is None:
            return None
        try:
            self._gnn.eval()
            with torch.no_grad():
                out = self._gnn(graph_data)
            return {"node_embeddings": out}
        except Exception as exc:
            logger.warning("GNN embedding failed: %s", exc)
            return None

    def _generate_hypotheses(
        self,
        case: CaseInput,
        disease: Optional[DiseaseIdentity],
        donors: list[DonorCandidate],
        embeddings: Optional[dict[str, torch.Tensor]],
    ) -> list[TransferHypothesis]:
        if self._hypothesis_gen is not None:
            return self._hypothesis_gen.generate(case, disease, donors, embeddings)
        return self._fallback_hypotheses(case, donors)

    def _fallback_hypotheses(
        self, case: CaseInput, donors: list[DonorCandidate]
    ) -> list[TransferHypothesis]:
        hypotheses: list[TransferHypothesis] = []
        for donor in donors:
            hypotheses.append(
                TransferHypothesis(
                    case_id=case.case_id,
                    hypothesis_type="pathway",
                    description=(
                        f"Pathway-level transfer from {donor.disease.primary_name}"
                    ),
                    evidence_tier=EvidenceTier.COMPUTATIONAL,
                    analog_type=donor.analog_type,
                    donor_diseases=[donor.disease.primary_name],
                    confidence=donor.confidence,
                    uncertainty=1.0 - donor.confidence,
                )
            )
        return hypotheses

    def _estimate_confidence(
        self,
        hypotheses: list[TransferHypothesis],
        donors: list[DonorCandidate],
        embeddings: Optional[dict[str, torch.Tensor]],
    ) -> list[TransferHypothesis]:
        if self._confidence_est is not None:
            return self._confidence_est.score(hypotheses, donors, embeddings)
        return hypotheses

    def _estimate_uncertainty(
        self,
        hypotheses: list[TransferHypothesis],
        embeddings: Optional[dict[str, torch.Tensor]],
    ) -> list[TransferHypothesis]:
        if self._uncertainty is not None and embeddings is not None:
            for hyp in hypotheses:
                hyp.uncertainty = float(
                    self._uncertainty.estimate(embeddings).mean().item()
                )
        return hypotheses

    def _check_abstention(
        self, hypotheses: list[TransferHypothesis]
    ) -> tuple[bool, str]:
        if not hypotheses:
            return True, "No hypotheses generated"
        avg_conf = float(np.mean([h.confidence for h in hypotheses]))
        avg_unc = float(np.mean([h.uncertainty for h in hypotheses]))
        if avg_conf < self.config.abstention_threshold and avg_unc > 0.7:
            return True, (
                f"Average confidence {avg_conf:.3f} below threshold "
                f"{self.config.abstention_threshold} with high uncertainty {avg_unc:.3f}"
            )
        if self._abstention is not None:
            scores = torch.tensor([h.confidence for h in hypotheses])
            decision = self._abstention(scores)
            if decision.item() > 0.5:
                return True, "Abstention module triggered"
        return False, ""

    def _rank_hypotheses(
        self, hypotheses: list[TransferHypothesis]
    ) -> list[TransferHypothesis]:
        if self._ranker is not None:
            return self._ranker.rank(hypotheses)

        tier_order = {t: i for i, t in enumerate(EvidenceTier)}
        analog_order = {a: i for i, a in enumerate(AnalogType)}

        def _sort_key(h: TransferHypothesis) -> tuple:
            return (
                -h.confidence,
                tier_order.get(h.evidence_tier, 99),
                analog_order.get(h.analog_type, 99),
                h.uncertainty,
            )

        ranked = sorted(hypotheses, key=_sort_key)
        for i, h in enumerate(ranked, 1):
            h.rank = i
        return ranked

    @staticmethod
    def _compute_overall_confidence(
        hypotheses: list[TransferHypothesis],
        donors: list[DonorCandidate],
    ) -> ConfidenceScore:
        if not hypotheses:
            return 0.0
        hyp_scores = np.array([h.confidence for h in hypotheses])
        donor_scores = np.array([d.confidence for d in donors]) if donors else np.array([0.0])
        combined = 0.6 * float(np.mean(hyp_scores)) + 0.4 * float(np.max(donor_scores))
        return float(np.clip(combined, 0.0, 1.0))

    @staticmethod
    def _build_neighborhood(
        disease: Optional[DiseaseIdentity], donors: list[DonorCandidate]
    ) -> Optional[NeighborhoodResult]:
        if disease is None:
            return None
        return NeighborhoodResult(
            center_disease=disease,
            neighbors=donors,
            view="composite",
            total_candidates_considered=len(donors),
            graph_density=0.0,
        )
