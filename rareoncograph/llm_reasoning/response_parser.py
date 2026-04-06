"""
ResponseParser — structured parsing of LLM outputs.

Extracts treatment recommendations, evidence citations, confidence levels,
and reasoning chains from free-text or JSON-mode LLM responses.  Includes
validation against expected schemas.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from rareoncograph.types import ConfidenceScore

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Parsed structures
# ---------------------------------------------------------------------------

@dataclass
class ParsedCitation:
    """A citation extracted from LLM output."""
    pubmed_id: str = ""
    doi: str = ""
    title: str = ""
    evidence_tier: str = ""
    raw_text: str = ""


@dataclass
class ParsedRecommendation:
    """A treatment recommendation extracted from LLM output."""
    drug_or_regimen: str = ""
    evidence_tier: str = ""
    expected_benefit: str = ""
    risks: str = ""
    citations: list[ParsedCitation] = field(default_factory=list)
    confidence: ConfidenceScore = 0.0


@dataclass
class ParsedDiagnosis:
    """A differential diagnosis entry."""
    rank: int = 0
    diagnosis: str = ""
    supporting_evidence: list[str] = field(default_factory=list)
    contradicting_evidence: list[str] = field(default_factory=list)
    confidence: ConfidenceScore = 0.0


@dataclass
class ParsedReasoningStep:
    """One parsed step from a chain-of-thought response."""
    step_number: int = 0
    content: str = ""
    evidence_ids: list[str] = field(default_factory=list)
    confidence: ConfidenceScore = 0.0


@dataclass
class ParsedResponse:
    """Unified parsed LLM response."""
    reasoning_steps: list[ParsedReasoningStep] = field(default_factory=list)
    conclusion: str = ""
    overall_confidence: ConfidenceScore = 0.0
    recommendations: list[ParsedRecommendation] = field(default_factory=list)
    diagnoses: list[ParsedDiagnosis] = field(default_factory=list)
    citations: list[ParsedCitation] = field(default_factory=list)
    raw_text: str = ""
    parse_warnings: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Regex patterns
# ---------------------------------------------------------------------------

_STEP_PATTERN = re.compile(
    r"(?:^|\n)\s*(?:step\s+)?(\d+)[.):\-]\s*(.*?)(?=\n\s*(?:step\s+)?\d+[.):\-]|\n\s*(?:CONCLUSION|CONFIDENCE)|$)",
    re.IGNORECASE | re.DOTALL,
)

_CONFIDENCE_PATTERN = re.compile(
    r"(?:confidence|confidence\s*score)[:\s]*([01](?:\.\d+)?|\.\d+)",
    re.IGNORECASE,
)

_PUBMED_PATTERN = re.compile(r"PMID[:\s]*(\d{6,9})", re.IGNORECASE)

_DOI_PATTERN = re.compile(r"(10\.\d{4,9}/[^\s,;\"')\]]+)")

_CONCLUSION_PATTERN = re.compile(
    r"(?:^|\n)\s*(?:##?\s*)?CONCLUSION[:\s]*(.*?)(?=\n\s*(?:##?\s*)?CONFIDENCE|$)",
    re.IGNORECASE | re.DOTALL,
)

_DRUG_PATTERN = re.compile(
    r"(?:drug|regimen|treatment|therapy)[:\s]*([^\n]+)",
    re.IGNORECASE,
)

_EVIDENCE_TIER_PATTERN = re.compile(
    r"(?:evidence\s*tier|tier)[:\s]*(curated_direct|curated_transferred|"
    r"literature_direct|literature_donor|preclinical|pathway_inferred|"
    r"computational|insufficient)",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# ResponseParser
# ---------------------------------------------------------------------------

class ResponseParser:
    """Parse structured information from LLM reasoning responses."""

    def __init__(self, *, strict: bool = False) -> None:
        self._strict = strict

    # -- JSON-mode parsing ---------------------------------------------------

    def parse_json_response(self, raw: str) -> dict[str, Any]:
        """Try to parse a JSON response, handling markdown fences."""
        text = raw.strip()
        # Strip markdown code fences
        if text.startswith("```"):
            lines = text.split("\n")
            lines = [l for l in lines if not l.strip().startswith("```")]
            text = "\n".join(lines)

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # Try to find JSON object in text
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group())
                except json.JSONDecodeError:
                    pass
            logger.warning("Failed to parse JSON from LLM response")
            return {"raw_text": raw, "parse_error": True}

    # -- Reasoning chain parsing ---------------------------------------------

    def parse_reasoning_chain(
        self,
        raw: str,
        question: str = "",
    ) -> Any:
        """Parse a chain-of-thought response into a ReasoningChain."""
        from rareoncograph.llm_reasoning.engine import ReasoningChain, ReasoningStep

        steps: list[ReasoningStep] = []
        for match in _STEP_PATTERN.finditer(raw):
            step_num = int(match.group(1))
            content = match.group(2).strip()
            evidence_ids = _PUBMED_PATTERN.findall(content)
            conf_match = _CONFIDENCE_PATTERN.search(content)
            conf = float(conf_match.group(1)) if conf_match else 0.0
            steps.append(ReasoningStep(
                step_number=step_num,
                description=content,
                evidence_ids=evidence_ids,
                confidence=conf,
            ))

        # Conclusion
        conclusion = ""
        conc_match = _CONCLUSION_PATTERN.search(raw)
        if conc_match:
            conclusion = conc_match.group(1).strip()

        # Overall confidence
        overall_conf = 0.0
        all_confs = _CONFIDENCE_PATTERN.findall(raw)
        if all_confs:
            overall_conf = float(all_confs[-1])

        if not steps:
            # Fallback: treat whole text as single step
            steps.append(ReasoningStep(
                step_number=1,
                description=raw.strip()[:2000],
                evidence_ids=_PUBMED_PATTERN.findall(raw),
                confidence=overall_conf,
            ))
            if not conclusion:
                conclusion = raw.strip()[-500:]

        return ReasoningChain(
            question=question,
            steps=steps,
            conclusion=conclusion,
            overall_confidence=overall_conf,
        )

    # -- Recommendation parsing ----------------------------------------------

    def parse_recommendations(self, raw: str) -> list[ParsedRecommendation]:
        """Extract treatment recommendations from LLM text."""
        recs: list[ParsedRecommendation] = []
        blocks = re.split(r"\n(?=\d+[.)]\s)", raw)

        for block in blocks:
            drug_match = _DRUG_PATTERN.search(block)
            tier_match = _EVIDENCE_TIER_PATTERN.search(block)
            pmids = _PUBMED_PATTERN.findall(block)
            dois = _DOI_PATTERN.findall(block)
            conf_match = _CONFIDENCE_PATTERN.search(block)

            if drug_match:
                citations = []
                for pmid in pmids:
                    citations.append(ParsedCitation(pubmed_id=pmid))
                for doi in dois:
                    citations.append(ParsedCitation(doi=doi))

                recs.append(ParsedRecommendation(
                    drug_or_regimen=drug_match.group(1).strip(),
                    evidence_tier=tier_match.group(1) if tier_match else "",
                    expected_benefit=self._extract_section(block, "benefit"),
                    risks=self._extract_section(block, "risk|contraindication"),
                    citations=citations,
                    confidence=float(conf_match.group(1)) if conf_match else 0.0,
                ))

        return recs

    # -- Differential diagnosis parsing --------------------------------------

    def parse_differential_diagnoses(self, raw: str) -> list[ParsedDiagnosis]:
        """Extract ranked differential diagnoses from LLM text."""
        diags: list[ParsedDiagnosis] = []
        pattern = re.compile(
            r"(\d+)[.)]\s*(.*?)(?=\n\d+[.)]|\Z)", re.DOTALL,
        )
        for match in pattern.finditer(raw):
            rank = int(match.group(1))
            block = match.group(2).strip()
            # First line is diagnosis name
            lines = block.split("\n")
            dx_name = lines[0].strip().rstrip(":")
            supporting = self._extract_list(block, "supporting")
            contradicting = self._extract_list(block, "contradicting")
            conf_match = _CONFIDENCE_PATTERN.search(block)
            diags.append(ParsedDiagnosis(
                rank=rank,
                diagnosis=dx_name,
                supporting_evidence=supporting,
                contradicting_evidence=contradicting,
                confidence=float(conf_match.group(1)) if conf_match else 0.0,
            ))
        return diags

    # -- Citation extraction -------------------------------------------------

    def extract_citations(self, raw: str) -> list[ParsedCitation]:
        """Pull all citations (PMIDs, DOIs) from text."""
        citations: list[ParsedCitation] = []
        seen_pmids: set[str] = set()
        seen_dois: set[str] = set()

        for pmid in _PUBMED_PATTERN.findall(raw):
            if pmid not in seen_pmids:
                seen_pmids.add(pmid)
                citations.append(ParsedCitation(pubmed_id=pmid))

        for doi in _DOI_PATTERN.findall(raw):
            if doi not in seen_dois:
                seen_dois.add(doi)
                citations.append(ParsedCitation(doi=doi))

        return citations

    # -- Full parse ----------------------------------------------------------

    def parse_full(self, raw: str) -> ParsedResponse:
        """Full structured parse of an LLM response."""
        chain = self.parse_reasoning_chain(raw)
        recs = self.parse_recommendations(raw)
        diags = self.parse_differential_diagnoses(raw)
        cites = self.extract_citations(raw)

        warnings: list[str] = []
        if not chain.steps or (len(chain.steps) == 1 and chain.steps[0].step_number == 1):
            warnings.append("Could not clearly parse numbered reasoning steps")
        if chain.overall_confidence == 0.0:
            warnings.append("No confidence score detected")

        parsed_steps = [
            ParsedReasoningStep(
                step_number=s.step_number,
                content=s.description,
                evidence_ids=s.evidence_ids,
                confidence=s.confidence,
            )
            for s in chain.steps
        ]

        return ParsedResponse(
            reasoning_steps=parsed_steps,
            conclusion=chain.conclusion,
            overall_confidence=chain.overall_confidence,
            recommendations=recs,
            diagnoses=diags,
            citations=cites,
            raw_text=raw,
            parse_warnings=warnings,
        )

    # -- helpers -------------------------------------------------------------

    @staticmethod
    def _extract_section(text: str, keyword_pattern: str) -> str:
        """Extract a section of text starting with a keyword."""
        m = re.search(
            rf"(?:{keyword_pattern})[:\s]*(.*?)(?=\n\s*(?:drug|regimen|risk|benefit|tier|confidence)|\Z)",
            text,
            re.IGNORECASE | re.DOTALL,
        )
        return m.group(1).strip() if m else ""

    @staticmethod
    def _extract_list(text: str, keyword: str) -> list[str]:
        """Extract a bullet/dash list following a keyword header."""
        m = re.search(
            rf"{keyword}[:\s]*(.*?)(?=\n\s*(?:supporting|contradicting|confidence)|\Z)",
            text,
            re.IGNORECASE | re.DOTALL,
        )
        if not m:
            return []
        block = m.group(1)
        items = re.findall(r"[-•*]\s*(.*)", block)
        return [i.strip() for i in items if i.strip()]
