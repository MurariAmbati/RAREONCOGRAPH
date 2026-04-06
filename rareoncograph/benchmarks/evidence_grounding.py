"""
Evidence grounding benchmark for RareOncoGraph.

Evaluates how well the system retrieves and grades clinical evidence,
using CIViC gold-standard assertions as ground truth.  Measures evidence-
tier accuracy, completeness of evidence chains, and citation accuracy.
"""

from __future__ import annotations

import collections
import logging
import math
import random
from typing import Any, Optional

from pydantic import BaseModel, Field

from rareoncograph.constants import EvidenceTier, DataSource
from rareoncograph.exceptions import BenchmarkExecutionError, InsufficientTestDataError
from rareoncograph.types import BenchmarkResult, EvidenceStatement

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Gold-standard evidence (curated from CIViC / MOAlmanac / OncoKB)
# ---------------------------------------------------------------------------

class GoldEvidenceItem(BaseModel):
    """One expert-curated evidence assertion."""
    gene: str
    variant: str
    disease: str
    tier: EvidenceTier
    direction: str = "supports"  # supports, does_not_support
    drugs: list[str] = Field(default_factory=list)
    source: DataSource = DataSource.CIVIC
    pmids: list[str] = Field(default_factory=list)
    civic_eid: Optional[str] = None


_GOLD_EVIDENCE: list[dict[str, Any]] = [
    # ACC
    {"gene": "TP53", "variant": "loss_of_function", "disease": "ACC",
     "tier": EvidenceTier.TIER_2B, "drugs": ["mitotane"],
     "pmids": ["26018084"], "civic_eid": "EID912"},
    # CHOL
    {"gene": "FGFR2", "variant": "fusion", "disease": "CHOL",
     "tier": EvidenceTier.TIER_1A, "drugs": ["pemigatinib", "futibatinib"],
     "pmids": ["32203698", "36753694"], "civic_eid": "EID7932"},
    {"gene": "IDH1", "variant": "R132C", "disease": "CHOL",
     "tier": EvidenceTier.TIER_1A, "drugs": ["ivosidenib"],
     "pmids": ["33418756"], "civic_eid": "EID9001"},
    # MESO
    {"gene": "BAP1", "variant": "loss_of_function", "disease": "MESO",
     "tier": EvidenceTier.TIER_2B, "drugs": ["tazemetostat"],
     "pmids": ["29489754"]},
    {"gene": "NF2", "variant": "loss_of_function", "disease": "MESO",
     "tier": EvidenceTier.TIER_3, "drugs": ["FAK_inhibitor"],
     "pmids": ["30413610"]},
    # PCPG
    {"gene": "SDHB", "variant": "loss_of_function", "disease": "PCPG",
     "tier": EvidenceTier.TIER_2B, "drugs": ["temozolomide"],
     "pmids": ["21606412"]},
    {"gene": "RET", "variant": "gain_of_function", "disease": "PCPG",
     "tier": EvidenceTier.TIER_1A, "drugs": ["selpercatinib"],
     "pmids": ["36028527"]},
    # UVM
    {"gene": "GNAQ", "variant": "Q209L", "disease": "UVM",
     "tier": EvidenceTier.TIER_1A, "drugs": ["tebentafusp"],
     "pmids": ["35309836"], "civic_eid": "EID4511"},
    {"gene": "BAP1", "variant": "loss_of_function", "disease": "UVM",
     "tier": EvidenceTier.TIER_2A, "drugs": [],
     "pmids": ["28249167"]},
    {"gene": "SF3B1", "variant": "R625H", "disease": "UVM",
     "tier": EvidenceTier.TIER_3, "drugs": [],
     "pmids": ["23313955"]},
    # UCS
    {"gene": "TP53", "variant": "loss_of_function", "disease": "UCS",
     "tier": EvidenceTier.TIER_2A, "drugs": ["carboplatin", "paclitaxel"],
     "pmids": ["28249182"]},
    {"gene": "ERBB2", "variant": "amplification", "disease": "UCS",
     "tier": EvidenceTier.TIER_2B, "drugs": ["trastuzumab"],
     "pmids": ["30007693"]},
    # THYM
    {"gene": "GTF2I", "variant": "L424H", "disease": "THYM",
     "tier": EvidenceTier.TIER_2B, "drugs": [],
     "pmids": ["25261205"]},
    {"gene": "KIT", "variant": "overexpression", "disease": "THYM",
     "tier": EvidenceTier.TIER_3, "drugs": ["sunitinib"],
     "pmids": ["26370223"]},
    # Cross-type agnostic
    {"gene": "NTRK1", "variant": "fusion", "disease": "ANY",
     "tier": EvidenceTier.TIER_1A, "drugs": ["larotrectinib", "entrectinib"],
     "pmids": ["29466156", "31838007"]},
    {"gene": "BRAF", "variant": "V600E", "disease": "ANY",
     "tier": EvidenceTier.TIER_1A, "drugs": ["dabrafenib", "trametinib"],
     "pmids": ["35486694"]},
]


def _build_gold_standard() -> list[GoldEvidenceItem]:
    return [GoldEvidenceItem.model_validate(d) for d in _GOLD_EVIDENCE]


# ---------------------------------------------------------------------------
# Grounding evaluator
# ---------------------------------------------------------------------------

class _TierConfusionMatrix:
    """Accumulates tier-level predictions vs truth."""

    def __init__(self, tier_labels: list[str]) -> None:
        self.labels = tier_labels
        self.matrix: dict[str, dict[str, int]] = {
            t: {p: 0 for p in tier_labels} for t in tier_labels
        }

    def add(self, true_tier: str, pred_tier: str) -> None:
        if true_tier in self.matrix and pred_tier in self.matrix[true_tier]:
            self.matrix[true_tier][pred_tier] += 1

    def accuracy(self) -> float:
        correct = sum(self.matrix[t][t] for t in self.labels)
        total = sum(
            self.matrix[t][p] for t in self.labels for p in self.labels
        )
        return correct / total if total > 0 else 0.0

    def per_tier_f1(self) -> dict[str, float]:
        result: dict[str, float] = {}
        for tier in self.labels:
            tp = self.matrix[tier][tier]
            fp = sum(self.matrix[t][tier] for t in self.labels) - tp
            fn = sum(self.matrix[tier][p] for p in self.labels) - tp
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            result[tier] = (
                2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            )
        return result

    def to_dict(self) -> dict[str, dict[str, int]]:
        return {t: dict(row) for t, row in self.matrix.items()}


# ---------------------------------------------------------------------------
# Grounding predictor interface
# ---------------------------------------------------------------------------

class EvidenceGrounder:
    """Interface for evidence grounding systems."""

    def ground(
        self,
        gene: str,
        variant: str,
        disease: str,
    ) -> list[EvidenceStatement]:
        """Return ranked evidence statements for the query."""
        raise NotImplementedError


class HeuristicGrounder(EvidenceGrounder):
    """
    Baseline grounder that returns curated evidence filtered
    by exact gene match and optional disease match.
    """

    def __init__(self, gold: list[GoldEvidenceItem], seed: int = 42):
        self._gold = gold
        self._rng = random.Random(seed)
        # Precomputed tier flip noise for simulation
        self._tier_values = [
            EvidenceTier.TIER_1A, EvidenceTier.TIER_1B,
            EvidenceTier.TIER_2A, EvidenceTier.TIER_2B,
            EvidenceTier.TIER_3,
        ]

    def ground(
        self,
        gene: str,
        variant: str,
        disease: str,
    ) -> list[EvidenceStatement]:
        statements: list[EvidenceStatement] = []
        for item in self._gold:
            if item.gene.upper() != gene.upper():
                continue
            if item.disease != "ANY" and item.disease.upper() != disease.upper():
                continue

            # Simulate imperfect tier assignment (80% correct)
            if self._rng.random() < 0.8:
                pred_tier = item.tier
            else:
                pred_tier = self._rng.choice(self._tier_values)

            stmt = EvidenceStatement(
                statement_id=f"SIM_{item.gene}_{item.disease}",
                gene=item.gene,
                variant=item.variant,
                disease=item.disease,
                tier=pred_tier,
                direction=item.direction,
                drugs=item.drugs,
                sources=[item.source.value if hasattr(item.source, "value") else str(item.source)],
                pmids=item.pmids,
            )
            statements.append(stmt)

        return statements


# ---------------------------------------------------------------------------
# Benchmark class
# ---------------------------------------------------------------------------

class EvidenceGroundingBenchmark:
    """
    Evaluate evidence retrieval and tier grading against CIViC gold
    standard assertions.

    Metrics:
    - Tier accuracy (exact match of evidence tier)
    - Tier macro F1 (per-tier F1 averaged)
    - Evidence recall (fraction of gold items retrieved)
    - Citation precision (fraction of returned citations that are in gold)
    - Direction accuracy (supports vs does_not_support)
    """

    def __init__(
        self,
        gold_standard: Optional[list[GoldEvidenceItem]] = None,
        grounder: Optional[EvidenceGrounder] = None,
        seed: int = 42,
    ) -> None:
        self._gold = gold_standard or _build_gold_standard()
        self._grounder = grounder or HeuristicGrounder(self._gold, seed=seed)
        self._rng = random.Random(seed)

        if len(self._gold) < 2:
            raise InsufficientTestDataError(
                "Evidence grounding benchmark needs at least 2 gold items"
            )

    def run(self) -> list[BenchmarkResult]:
        """Execute the evidence grounding benchmark."""
        tier_labels = sorted(
            {
                g.tier.value if hasattr(g.tier, "value") else str(g.tier)
                for g in self._gold
            }
        )
        confusion = _TierConfusionMatrix(tier_labels)

        evidence_recalls: list[float] = []
        citation_precisions: list[float] = []
        direction_accuracies: list[float] = []
        per_disease: dict[str, dict[str, float]] = {}

        # Group gold by (gene, disease) queries
        queries: dict[tuple[str, str, str], list[GoldEvidenceItem]] = {}
        for g in self._gold:
            key = (g.gene, g.variant, g.disease)
            queries.setdefault(key, []).append(g)

        for (gene, variant, disease), gold_items in queries.items():
            predicted = self._grounder.ground(gene, variant, disease)

            # Tier accuracy
            gold_tier_str = (
                gold_items[0].tier.value
                if hasattr(gold_items[0].tier, "value")
                else str(gold_items[0].tier)
            )
            if predicted:
                pred_tier_str = (
                    predicted[0].tier.value
                    if hasattr(predicted[0].tier, "value")
                    else str(predicted[0].tier)
                )
                confusion.add(gold_tier_str, pred_tier_str)
            else:
                # Miss — count as wrong tier
                other_tier = tier_labels[0] if tier_labels[0] != gold_tier_str else (
                    tier_labels[1] if len(tier_labels) > 1 else tier_labels[0]
                )
                confusion.add(gold_tier_str, other_tier)

            # Evidence recall: how many gold items matched by gene
            gold_genes = {g.gene for g in gold_items}
            pred_genes = {p.gene for p in predicted}
            recall = (
                len(gold_genes & pred_genes) / len(gold_genes)
                if gold_genes else 0.0
            )
            evidence_recalls.append(recall)

            # Citation precision
            gold_pmids = {pm for g in gold_items for pm in g.pmids}
            pred_pmids = {pm for p in predicted for pm in (p.pmids or [])}
            if pred_pmids:
                cit_prec = len(gold_pmids & pred_pmids) / len(pred_pmids)
            else:
                cit_prec = 0.0
            citation_precisions.append(cit_prec)

            # Direction accuracy
            if predicted:
                correct_dir = sum(
                    1 for p in predicted
                    if any(
                        g.direction == p.direction
                        for g in gold_items
                        if g.gene == p.gene
                    )
                )
                direction_accuracies.append(correct_dir / len(predicted))
            else:
                direction_accuracies.append(0.0)

            per_disease.setdefault(disease, {})
            per_disease[disease][gene] = round(recall, 4)

        # Aggregate results
        results: list[BenchmarkResult] = []

        def _agg(name: str, values: list[float]) -> None:
            if not values:
                return
            mean = sum(values) / len(values)
            std = (
                math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))
                if len(values) > 1 else 0.0
            )
            results.append(
                BenchmarkResult(
                    benchmark_name="evidence_grounding",
                    metric_name=name,
                    value=round(mean, 4),
                    std=round(std, 4),
                    n_samples=len(values),
                    details={"per_disease": per_disease},
                )
            )

        results.append(
            BenchmarkResult(
                benchmark_name="evidence_grounding",
                metric_name="tier_accuracy",
                value=round(confusion.accuracy(), 4),
                n_samples=len(queries),
                details={
                    "confusion_matrix": confusion.to_dict(),
                    "per_tier_f1": {
                        k: round(v, 4) for k, v in confusion.per_tier_f1().items()
                    },
                },
            )
        )

        tier_f1_values = list(confusion.per_tier_f1().values())
        if tier_f1_values:
            results.append(
                BenchmarkResult(
                    benchmark_name="evidence_grounding",
                    metric_name="tier_macro_f1",
                    value=round(
                        sum(tier_f1_values) / len(tier_f1_values), 4
                    ),
                    n_samples=len(tier_f1_values),
                )
            )

        _agg("evidence_recall", evidence_recalls)
        _agg("citation_precision", citation_precisions)
        _agg("direction_accuracy", direction_accuracies)

        logger.info(
            "EvidenceGroundingBenchmark completed: %d metrics, %d queries",
            len(results),
            len(queries),
        )
        return results

    def evaluate_by_disease(self) -> dict[str, list[BenchmarkResult]]:
        """Run per-disease stratified evaluation."""
        disease_groups: dict[str, list[GoldEvidenceItem]] = {}
        for g in self._gold:
            disease_groups.setdefault(g.disease, []).append(g)

        out: dict[str, list[BenchmarkResult]] = {}
        for disease, items in disease_groups.items():
            if len(items) < 2:
                continue
            sub = EvidenceGroundingBenchmark(
                gold_standard=items,
                grounder=self._grounder,
            )
            out[disease] = sub.run()
        return out
