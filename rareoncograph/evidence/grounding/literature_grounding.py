"""
Literature-level evidence grounding.

Extracts claims from biomedical abstracts using pattern-based NLP, matches
gene–variant–disease–drug tuples in text, and computes literature support
strength from citation counts, recency, and study-type weighting.
"""

from __future__ import annotations

import datetime
import logging
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional, Sequence

from rareoncograph.constants import DataSource, EvidenceDirection, EvidenceTier
from rareoncograph.types import (
    ConfidenceScore,
    EvidenceStatement,
    GeneSymbol,
    PaperReference,
    VariantName,
)

logger = logging.getLogger(__name__)


# ── NLP claim extraction patterns ────────────────────────────────────────────

_SENSITIVITY_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"(?:sensitiv|respond|susceptib)\w*\s+to\s+(\w[\w\s-]{2,30})", re.I),
    re.compile(r"(\w[\w\s-]{2,30})\s+(?:showed|demonstrated|exhibited)\s+(?:anti[-\s]?tumor|efficacy|response)", re.I),
    re.compile(r"(?:treatment\s+with|therapy\s+with)\s+(\w[\w\s-]{2,30})\s+(?:resulted|led)\s+(?:in)?\s*(?:remission|response|regression)", re.I),
]

_RESISTANCE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"(?:resistan|refractor|insensitiv)\w*\s+to\s+(\w[\w\s-]{2,30})", re.I),
    re.compile(r"(\w[\w\s-]{2,30})\s+(?:showed|demonstrated)\s+(?:no|lack\s+of)\s+(?:efficacy|response)", re.I),
    re.compile(r"(?:acquired|intrinsic|de\s+novo)\s+resistance\s+to\s+(\w[\w\s-]{2,30})", re.I),
]

_PROGNOSTIC_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"(?:poor|worse|adverse|unfavorable|inferior)\s+(?:prognos|outcome|survival)", re.I),
    re.compile(r"(?:good|better|favorable|improved|superior)\s+(?:prognos|outcome|survival)", re.I),
    re.compile(r"(?:associated\s+with|correlated\s+with)\s+(?:shorter|longer)\s+(?:overall|progression.free)\s+survival", re.I),
]

_BIOMARKER_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"(\b[A-Z][A-Z0-9]{1,10}\b)\s+(?:mutation|variant|alteration|amplification|deletion|fusion|rearrangement)", re.I),
    re.compile(r"(?:mutation|variant|alteration)\s+(?:in|of)\s+(\b[A-Z][A-Z0-9]{1,10}\b)", re.I),
]

_VARIANT_IN_TEXT_RE = re.compile(
    r"\b([A-Z][a-z]{2}\d{1,5}(?:[A-Z][a-z]{2}|del|ins|fs|dup|\*))\b"
)
_SHORT_VARIANT_RE = re.compile(r"\b([A-Z]\d{2,5}[A-Z*])\b")


# ── Claim types ─────────────────────────────────────────────────────────────

@dataclass
class LiteratureClaim:
    """A claim extracted from a biomedical abstract."""
    paper: PaperReference
    claim_type: str            # sensitivity | resistance | prognostic | biomarker
    direction: EvidenceDirection
    drug: str = ""
    gene: str = ""
    variant: str = ""
    disease: str = ""
    snippet: str = ""
    confidence: float = 0.0


@dataclass
class LiteratureStrength:
    """Composite strength metric for a body of literature evidence."""
    citation_score: float = 0.0     # normalized citation impact
    recency_score: float = 0.0      # newer papers scored higher
    volume_score: float = 0.0       # more papers = stronger
    study_type_score: float = 0.0   # clinical trial > case report
    composite: float = 0.0


@dataclass
class GroundedLiteratureEvidence:
    """A piece of grounded literature evidence."""
    claims: list[LiteratureClaim]
    paper: PaperReference
    strength: LiteratureStrength
    matched_gene: str = ""
    matched_variant: str = ""
    matched_disease: str = ""
    matched_drug: str = ""
    tier: EvidenceTier = EvidenceTier.LITERATURE_DIRECT


@dataclass
class LiteratureGroundingResult:
    """Full result of literature grounding."""
    query_genes: list[str]
    query_variants: list[str]
    query_disease: str
    grounded: list[GroundedLiteratureEvidence] = field(default_factory=list)
    total_papers_scanned: int = 0
    total_claims_extracted: int = 0
    aggregate_strength: LiteratureStrength = field(default_factory=LiteratureStrength)


# ── Claim extractor ─────────────────────────────────────────────────────────

class ClaimExtractor:
    """Extract biomedical claims from paper abstracts."""

    def extract(self, paper: PaperReference) -> list[LiteratureClaim]:
        """Extract all recognizable claims from an abstract."""
        if not paper.abstract:
            return []

        claims: list[LiteratureClaim] = []
        text = paper.abstract

        # Gene mentions
        genes_in_text = self._find_genes(text, paper.cited_genes)
        variants_in_text = self._find_variants(text, paper.cited_variants)
        diseases_in_text = self._find_diseases(text, paper.cited_diseases)

        # Sensitivity claims
        for pattern in _SENSITIVITY_PATTERNS:
            for m in pattern.finditer(text):
                drug = m.group(1).strip().rstrip(".,;")
                for gene in genes_in_text:
                    claims.append(LiteratureClaim(
                        paper=paper,
                        claim_type="sensitivity",
                        direction=EvidenceDirection.SUPPORTS_SENSITIVITY,
                        drug=drug,
                        gene=gene,
                        variant=variants_in_text[0] if variants_in_text else "",
                        disease=diseases_in_text[0] if diseases_in_text else "",
                        snippet=text[max(0, m.start() - 50):m.end() + 50],
                        confidence=0.6,
                    ))

        # Resistance claims
        for pattern in _RESISTANCE_PATTERNS:
            for m in pattern.finditer(text):
                drug = m.group(1).strip().rstrip(".,;")
                for gene in genes_in_text:
                    claims.append(LiteratureClaim(
                        paper=paper,
                        claim_type="resistance",
                        direction=EvidenceDirection.SUPPORTS_RESISTANCE,
                        drug=drug,
                        gene=gene,
                        variant=variants_in_text[0] if variants_in_text else "",
                        disease=diseases_in_text[0] if diseases_in_text else "",
                        snippet=text[max(0, m.start() - 50):m.end() + 50],
                        confidence=0.5,
                    ))

        # Prognostic claims
        for pattern in _PROGNOSTIC_PATTERNS:
            for m in pattern.finditer(text):
                direction = (
                    EvidenceDirection.PROGNOSTIC_POOR
                    if any(w in m.group(0).lower() for w in ("poor", "worse", "adverse", "shorter"))
                    else EvidenceDirection.PROGNOSTIC_GOOD
                )
                for gene in genes_in_text:
                    claims.append(LiteratureClaim(
                        paper=paper,
                        claim_type="prognostic",
                        direction=direction,
                        gene=gene,
                        variant=variants_in_text[0] if variants_in_text else "",
                        disease=diseases_in_text[0] if diseases_in_text else "",
                        snippet=text[max(0, m.start() - 50):m.end() + 50],
                        confidence=0.5,
                    ))

        return claims

    @staticmethod
    def _find_genes(text: str, known_genes: Sequence[GeneSymbol]) -> list[str]:
        found: list[str] = []
        for gene in known_genes:
            if re.search(rf"\b{re.escape(gene)}\b", text, re.IGNORECASE):
                found.append(gene.upper())
        # Also scan for biomarker-pattern genes
        for pat in _BIOMARKER_PATTERNS:
            for m in pat.finditer(text):
                g = m.group(1).upper()
                if g not in found and len(g) >= 2:
                    found.append(g)
        return found

    @staticmethod
    def _find_variants(text: str, known_variants: Sequence[VariantName]) -> list[str]:
        found: list[str] = []
        for v in known_variants:
            if v.lower() in text.lower():
                found.append(v)
        for m in _VARIANT_IN_TEXT_RE.finditer(text):
            vname = m.group(1)
            if vname not in found:
                found.append(vname)
        for m in _SHORT_VARIANT_RE.finditer(text):
            vname = m.group(1)
            if vname not in found:
                found.append(vname)
        return found

    @staticmethod
    def _find_diseases(text: str, known_diseases: Sequence[str]) -> list[str]:
        found: list[str] = []
        text_lower = text.lower()
        for d in known_diseases:
            if d.lower() in text_lower:
                found.append(d)
        return found


# ── Strength calculator ─────────────────────────────────────────────────────

class StrengthCalculator:
    """Calculate literature support strength."""

    _STUDY_TYPE_WEIGHTS: dict[str, float] = {
        "clinical_trial": 1.0,
        "meta_analysis": 0.95,
        "cohort_study": 0.8,
        "case_series": 0.6,
        "case_report": 0.4,
        "review": 0.5,
        "preclinical": 0.35,
        "computational": 0.25,
    }

    def __init__(self, *, current_year: Optional[int] = None) -> None:
        self._current_year = current_year or datetime.datetime.now().year

    def compute(self, papers: Sequence[PaperReference]) -> LiteratureStrength:
        if not papers:
            return LiteratureStrength()

        citation_score = self._citation_score(papers)
        recency_score = self._recency_score(papers)
        volume_score = self._volume_score(len(papers))
        study_type_score = self._study_type_score(papers)

        composite = (
            0.25 * citation_score
            + 0.25 * recency_score
            + 0.20 * volume_score
            + 0.30 * study_type_score
        )

        return LiteratureStrength(
            citation_score=citation_score,
            recency_score=recency_score,
            volume_score=volume_score,
            study_type_score=study_type_score,
            composite=composite,
        )

    def _citation_score(self, papers: Sequence[PaperReference]) -> float:
        if not papers:
            return 0.0
        total = sum(p.citation_count for p in papers)
        max_c = max(p.citation_count for p in papers)
        # Log-scaled so mega-cited papers don't dominate
        return min(1.0, math.log1p(total) / 10.0 + math.log1p(max_c) / 8.0)

    def _recency_score(self, papers: Sequence[PaperReference]) -> float:
        years = [p.year for p in papers if p.year]
        if not years:
            return 0.3
        newest = max(years)
        age = max(0, self._current_year - newest)
        # Exponential decay: half-life of 3 years
        return math.exp(-0.23 * age)

    @staticmethod
    def _volume_score(n: int) -> float:
        # Sigmoid-like: 1 paper=0.2, 5 papers=0.7, 10+=0.9
        return 1.0 - math.exp(-0.25 * n)

    def _study_type_score(self, papers: Sequence[PaperReference]) -> float:
        best = 0.0
        for p in papers:
            st = self._classify_study_type(p)
            w = self._STUDY_TYPE_WEIGHTS.get(st, 0.3)
            best = max(best, w)
        return best

    @staticmethod
    def _classify_study_type(paper: PaperReference) -> str:
        if paper.is_case_report:
            return "case_report"
        if paper.is_review:
            return "review"
        title_lower = (paper.title or "").lower()
        if "phase" in title_lower and "trial" in title_lower:
            return "clinical_trial"
        if "meta-analysis" in title_lower or "meta analysis" in title_lower:
            return "meta_analysis"
        if "cohort" in title_lower:
            return "cohort_study"
        if "case series" in title_lower:
            return "case_series"
        return "cohort_study"


# ── Main class ───────────────────────────────────────────────────────────────

class LiteratureGrounding:
    """Ground evidence from biomedical literature.

    Workflow:
    1. Scan paper abstracts for gene–variant–disease–drug claims.
    2. Match extracted claims against query entities.
    3. Compute literature support strength from citations and recency.
    4. Return grounded literature evidence with confidence.
    """

    def __init__(self, *, current_year: Optional[int] = None) -> None:
        self._extractor = ClaimExtractor()
        self._strength_calc = StrengthCalculator(current_year=current_year)
        self._papers: list[PaperReference] = []

    def register_papers(self, papers: Sequence[PaperReference]) -> int:
        self._papers.extend(papers)
        return len(papers)

    def clear_papers(self) -> None:
        self._papers.clear()

    def ground(
        self,
        query_genes: Sequence[GeneSymbol],
        query_variants: Optional[Sequence[VariantName]] = None,
        query_disease: str = "",
        *,
        min_confidence: float = 0.0,
    ) -> LiteratureGroundingResult:
        """Ground literature evidence for a query."""
        gene_set = {g.upper() for g in query_genes}
        var_set = {v.upper() for v in (query_variants or [])}
        disease_lower = query_disease.lower()

        all_grounded: list[GroundedLiteratureEvidence] = []
        total_claims = 0

        for paper in self._papers:
            claims = self._extractor.extract(paper)
            total_claims += len(claims)

            matched_claims = self._filter_claims(claims, gene_set, var_set, disease_lower)
            if not matched_claims:
                continue

            strength = self._strength_calc.compute([paper])

            # Pick best gene/variant/disease/drug from matched claims
            best = matched_claims[0]
            tier = self._assign_tier(paper, disease_lower)

            ge = GroundedLiteratureEvidence(
                claims=matched_claims,
                paper=paper,
                strength=strength,
                matched_gene=best.gene,
                matched_variant=best.variant,
                matched_disease=best.disease,
                matched_drug=best.drug,
                tier=tier,
            )
            if strength.composite >= min_confidence:
                all_grounded.append(ge)

        all_grounded.sort(key=lambda g: g.strength.composite, reverse=True)

        all_papers_for_strength = [g.paper for g in all_grounded]
        agg_strength = self._strength_calc.compute(all_papers_for_strength)

        return LiteratureGroundingResult(
            query_genes=sorted(gene_set),
            query_variants=sorted(var_set),
            query_disease=query_disease,
            grounded=all_grounded,
            total_papers_scanned=len(self._papers),
            total_claims_extracted=total_claims,
            aggregate_strength=agg_strength,
        )

    @staticmethod
    def _filter_claims(
        claims: list[LiteratureClaim],
        gene_set: set[str],
        var_set: set[str],
        disease_lower: str,
    ) -> list[LiteratureClaim]:
        matched: list[LiteratureClaim] = []
        for c in claims:
            gene_match = c.gene.upper() in gene_set if c.gene else False
            var_match = c.variant.upper() in var_set if (c.variant and var_set) else False
            disease_match = disease_lower and c.disease.lower() in disease_lower if c.disease else False

            if gene_match or var_match:
                # Boost confidence for variant+gene+disease triple match
                if gene_match and var_match and disease_match:
                    c.confidence = min(1.0, c.confidence + 0.3)
                elif gene_match and (var_match or disease_match):
                    c.confidence = min(1.0, c.confidence + 0.15)
                matched.append(c)
        matched.sort(key=lambda c: c.confidence, reverse=True)
        return matched

    @staticmethod
    def _assign_tier(paper: PaperReference, query_disease_lower: str) -> EvidenceTier:
        cited_lower = [d.lower() for d in paper.cited_diseases]
        if query_disease_lower and any(query_disease_lower in d for d in cited_lower):
            return EvidenceTier.LITERATURE_DIRECT
        return EvidenceTier.LITERATURE_DONOR

    @property
    def paper_count(self) -> int:
        return len(self._papers)
