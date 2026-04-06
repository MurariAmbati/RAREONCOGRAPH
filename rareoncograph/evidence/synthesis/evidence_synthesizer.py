"""
Evidence synthesizer.

Combines grounded, scored, and retrieved evidence from all sources into
a coherent clinical summary. Groups evidence by therapeutic implication,
ranks by actionability, flags conflicts, and produces a structured
evidence synthesis ready for clinical narrative generation.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional, Sequence

from rareoncograph.constants import (
    AMPTier,
    DataSource,
    EvidenceDirection,
    EvidenceTier,
)
from rareoncograph.types import (
    CaseInput,
    ClinicalTrialInfo,
    ConfidenceScore,
    DiseaseIdentity,
    EvidenceStatement,
    GeneSymbol,
    PaperReference,
    VariantInfo,
)

from rareoncograph.evidence.scoring.tier_calculator import TierCalculator, TierAssignment
from rareoncograph.evidence.scoring.confidence_scorer import ConfidenceScorer, ConfidenceResult
from rareoncograph.evidence.scoring.relevance_scorer import RelevanceScorer, RelevanceResult
from rareoncograph.evidence.scoring.actionability_scorer import (
    ActionabilityScorer,
    ActionabilityResult,
)
from rareoncograph.evidence.synthesis.conflict_resolver import (
    ConflictResolver,
    ConflictReport,
)
from rareoncograph.evidence.synthesis.narrative_generator import (
    NarrativeGenerator,
    ClinicalNarrative,
)

logger = logging.getLogger(__name__)


# ── Tier ordering ────────────────────────────────────────────────────────────

_TIER_RANK: dict[EvidenceTier, int] = {
    EvidenceTier.CURATED_DIRECT: 0,
    EvidenceTier.CURATED_TRANSFERRED: 1,
    EvidenceTier.LITERATURE_DIRECT: 2,
    EvidenceTier.LITERATURE_DONOR: 3,
    EvidenceTier.MECHANISTIC: 4,
    EvidenceTier.PRECLINICAL_DIRECT: 5,
    EvidenceTier.PRECLINICAL_ANALOG: 6,
    EvidenceTier.COMPUTATIONAL: 7,
    EvidenceTier.INSUFFICIENT: 8,
}


# ── Data structures ──────────────────────────────────────────────────────────

@dataclass
class TherapeuticImplication:
    """A grouped set of evidence pointing to a therapeutic option."""
    gene: str
    variant: str
    disease: str
    drugs: list[str] = field(default_factory=list)
    direction: Optional[EvidenceDirection] = None
    statements: list[EvidenceStatement] = field(default_factory=list)
    papers: list[PaperReference] = field(default_factory=list)
    tier_assignment: Optional[TierAssignment] = None
    confidence: Optional[ConfidenceResult] = None
    relevance: Optional[RelevanceResult] = None
    actionability: Optional[ActionabilityResult] = None
    conflict_report: Optional[ConflictReport] = None
    narrative: Optional[ClinicalNarrative] = None
    rank: int = 0


@dataclass
class SynthesisResult:
    """Complete evidence synthesis result."""
    case_id: str
    disease: str
    implications: list[TherapeuticImplication] = field(default_factory=list)
    summary_narrative: str = ""
    total_evidence_items: int = 0
    actionable_count: int = 0
    conflicts_detected: int = 0
    top_drugs: list[str] = field(default_factory=list)
    top_trials: list[str] = field(default_factory=list)
    overall_evidence_strength: str = ""


# ── Main class ───────────────────────────────────────────────────────────────

class EvidenceSynthesizer:
    """Synthesize evidence from all sources into clinical implications.

    Orchestration pipeline:
    1. Group evidence by gene–variant–drug–direction.
    2. Score each group: tier, confidence, relevance, actionability.
    3. Detect and resolve conflicts within each group.
    4. Generate clinical narratives for each implication.
    5. Rank implications by actionability.
    6. Produce a structured synthesis result.
    """

    def __init__(
        self,
        *,
        clinical_trials: Optional[Sequence[ClinicalTrialInfo]] = None,
    ) -> None:
        self._tier_calc = TierCalculator()
        self._confidence_scorer = ConfidenceScorer()
        self._relevance_scorer = RelevanceScorer()
        self._actionability_scorer = ActionabilityScorer(clinical_trials=clinical_trials)
        self._conflict_resolver = ConflictResolver()
        self._narrative_gen = NarrativeGenerator()

    def synthesize(
        self,
        statements: Sequence[EvidenceStatement],
        case: CaseInput,
        *,
        disease_identity: Optional[DiseaseIdentity] = None,
        papers: Optional[Sequence[PaperReference]] = None,
    ) -> SynthesisResult:
        """Run the full synthesis pipeline.

        Parameters
        ----------
        statements:
            All grounded evidence statements.
        case:
            The patient case being analyzed.
        disease_identity:
            Resolved disease identity for the case.
        papers:
            Supporting literature references.

        Returns
        -------
        SynthesisResult
        """
        disease_name = (
            disease_identity.primary_name if disease_identity
            else case.diagnosis or ""
        )

        # 1. Group evidence
        groups = self._group_evidence(statements, papers)

        # 2. Score and build implications
        implications: list[TherapeuticImplication] = []
        for key, (stmts, refs) in groups.items():
            impl = self._build_implication(key, stmts, refs, case, disease_identity)
            implications.append(impl)

        # 3. Rank by actionability
        implications.sort(
            key=lambda i: (
                -(i.actionability.composite_score if i.actionability else 0),
                _TIER_RANK.get(
                    i.tier_assignment.amp_tier if i.tier_assignment else AMPTier.TIER_IV,
                    99,
                ),
            )
        )
        for rank, impl in enumerate(implications, 1):
            impl.rank = rank

        # 4. Generate narratives
        for impl in implications:
            impl.narrative = self._narrative_gen.generate_implication_narrative(impl)

        # 5. Aggregate
        actionable = sum(
            1 for i in implications
            if i.actionability and i.actionability.actionability_category in ("high", "moderate")
        )
        conflicts = sum(
            1 for i in implications
            if i.conflict_report and i.conflict_report.has_conflicts
        )

        all_drugs: list[str] = []
        for i in implications:
            all_drugs.extend(i.drugs)
        # Deduplicate preserving order
        seen_drugs: set[str] = set()
        top_drugs: list[str] = []
        for d in all_drugs:
            dl = d.lower()
            if dl not in seen_drugs:
                seen_drugs.add(dl)
                top_drugs.append(d)

        summary = self._narrative_gen.generate_summary(
            disease_name, implications, actionable, conflicts
        )

        overall_strength = self._assess_overall_strength(implications)

        return SynthesisResult(
            case_id=case.case_id,
            disease=disease_name,
            implications=implications,
            summary_narrative=summary,
            total_evidence_items=len(statements),
            actionable_count=actionable,
            conflicts_detected=conflicts,
            top_drugs=top_drugs[:10],
            overall_evidence_strength=overall_strength,
        )

    # -- Grouping -------------------------------------------------------------

    @staticmethod
    def _group_evidence(
        statements: Sequence[EvidenceStatement],
        papers: Optional[Sequence[PaperReference]],
    ) -> dict[str, tuple[list[EvidenceStatement], list[PaperReference]]]:
        """Group evidence by gene|variant|drug|direction."""
        groups: dict[str, tuple[list[EvidenceStatement], list[PaperReference]]] = {}

        for stmt in statements:
            drugs = stmt.drugs if stmt.drugs else [""]
            for drug in drugs:
                direction = stmt.evidence_direction.value if stmt.evidence_direction else "unknown"
                key = f"{stmt.gene.upper()}|{stmt.variant.upper()}|{drug.lower()}|{direction}"
                if key not in groups:
                    groups[key] = ([], [])
                groups[key][0].append(stmt)

        # Attach papers by gene match
        if papers:
            paper_map: dict[str, list[PaperReference]] = defaultdict(list)
            for p in papers:
                for gene in p.cited_genes:
                    paper_map[gene.upper()].append(p)
            for key, (stmts, refs) in groups.items():
                gene = key.split("|")[0]
                refs.extend(paper_map.get(gene, []))

        return groups

    # -- Implication building -------------------------------------------------

    def _build_implication(
        self,
        key: str,
        stmts: list[EvidenceStatement],
        papers: list[PaperReference],
        case: CaseInput,
        disease_identity: Optional[DiseaseIdentity],
    ) -> TherapeuticImplication:
        """Build a fully scored therapeutic implication."""
        parts = key.split("|")
        gene = parts[0] if len(parts) > 0 else ""
        variant = parts[1] if len(parts) > 1 else ""
        drug = parts[2] if len(parts) > 2 else ""
        direction_str = parts[3] if len(parts) > 3 else ""

        direction: Optional[EvidenceDirection] = None
        try:
            direction = EvidenceDirection(direction_str)
        except ValueError:
            pass

        disease = disease_identity.primary_name if disease_identity else case.diagnosis or ""

        # Tier
        tier_result = self._tier_calc.calculate(stmts)
        tier_assign = tier_result.assignments[0] if tier_result.assignments else None

        # Confidence
        confidence = self._confidence_scorer.score(stmts, primary_direction=direction)

        # Relevance (use first statement as representative)
        relevance = None
        if stmts:
            relevance = self._relevance_scorer.score(
                stmts[0], case, disease_identity=disease_identity
            )

        # Actionability
        actionability = None
        if stmts:
            actionability = self._actionability_scorer.score(
                stmts[0], case_disease=disease
            )

        # Conflicts
        conflict_report = self._conflict_resolver.analyze(stmts)

        drugs = [drug] if drug else []

        return TherapeuticImplication(
            gene=gene,
            variant=variant,
            disease=disease,
            drugs=drugs,
            direction=direction,
            statements=stmts,
            papers=papers,
            tier_assignment=tier_assign,
            confidence=confidence,
            relevance=relevance,
            actionability=actionability,
            conflict_report=conflict_report,
        )

    # -- Strength assessment --------------------------------------------------

    @staticmethod
    def _assess_overall_strength(implications: list[TherapeuticImplication]) -> str:
        """Assess overall evidence strength across all implications."""
        if not implications:
            return "insufficient"

        high_action = sum(
            1 for i in implications
            if i.actionability and i.actionability.actionability_category == "high"
        )
        moderate_action = sum(
            1 for i in implications
            if i.actionability and i.actionability.actionability_category == "moderate"
        )

        if high_action >= 2:
            return "strong"
        if high_action >= 1 or moderate_action >= 3:
            return "moderate"
        if moderate_action >= 1:
            return "limited"
        return "insufficient"
