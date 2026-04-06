"""
LiteratureSummarizer — use LLMs to summarize biomedical papers.

Capabilities:
  * Single-paper summarization with key-finding extraction
  * Multi-document synthesis across a set of related papers
  * Therapeutic-implication extraction
  * Contradiction / gap detection
  * Structured JSON output for downstream graph enrichment
"""

from __future__ import annotations

import logging
import textwrap
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Optional, Sequence

from rareoncograph.types import PaperReference

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class KeyFinding:
    """A single key finding extracted from a paper."""
    statement: str
    genes: list[str] = field(default_factory=list)
    drugs: list[str] = field(default_factory=list)
    evidence_type: str = ""
    confidence: float = 0.0


@dataclass
class TherapeuticImplication:
    """A therapeutic implication derived from literature."""
    drug_or_target: str
    disease_context: str = ""
    mechanism: str = ""
    evidence_tier: str = ""
    supporting_pmids: list[str] = field(default_factory=list)


@dataclass
class PaperSummary:
    """Structured summary of a single paper."""
    pubmed_id: str = ""
    title: str = ""
    tldr: str = ""
    key_findings: list[KeyFinding] = field(default_factory=list)
    therapeutic_implications: list[TherapeuticImplication] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    study_type: str = ""


@dataclass
class SynthesisResult:
    """Combined synthesis across multiple papers."""
    topic: str = ""
    summary: str = ""
    consensus_findings: list[str] = field(default_factory=list)
    contradictions: list[str] = field(default_factory=list)
    knowledge_gaps: list[str] = field(default_factory=list)
    therapeutic_implications: list[TherapeuticImplication] = field(default_factory=list)
    paper_summaries: list[PaperSummary] = field(default_factory=list)
    num_papers: int = 0


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

_SINGLE_PAPER_PROMPT = textwrap.dedent("""\
    Summarize this biomedical research paper. Provide:
    1. A one-sentence TL;DR
    2. Key findings (list each as a concise statement; tag genes and drugs mentioned)
    3. Therapeutic implications for rare / pediatric cancers
    4. Study limitations
    5. Study type (clinical trial, case report, cohort study, review, etc.)

    ## Paper
    Title: {title}
    Authors: {authors}
    Journal: {journal} ({year})
    Abstract: {abstract}
""")

_MULTI_PAPER_PROMPT = textwrap.dedent("""\
    You are given {n} biomedical abstracts related to: {topic}

    Synthesize the findings across all papers. Provide:
    1. An executive summary (2-3 paragraphs)
    2. Consensus findings shared across multiple papers
    3. Contradictory findings
    4. Knowledge gaps
    5. Therapeutic implications for rare cancers

    ## Papers
    {paper_block}
""")


# ---------------------------------------------------------------------------
# LiteratureSummarizer
# ---------------------------------------------------------------------------

class LiteratureSummarizer:
    """Summarize biomedical literature using LLM reasoning."""

    def __init__(
        self,
        llm_backend: Any | None = None,
        *,
        temperature: float = 0.1,
        max_tokens: int = 4096,
    ) -> None:
        self._backend = llm_backend
        self._temperature = temperature
        self._max_tokens = max_tokens

    def _ensure_backend(self) -> Any:
        if self._backend is None:
            from rareoncograph.llm_reasoning.engine import build_backend, LLMProvider
            self._backend = build_backend(LLMProvider.OPENAI)
        return self._backend

    # -- single paper --------------------------------------------------------

    async def summarize_paper(self, paper: PaperReference) -> PaperSummary:
        """Summarize a single paper."""
        backend = self._ensure_backend()
        prompt = _SINGLE_PAPER_PROMPT.format(
            title=paper.title,
            authors=", ".join(paper.authors[:5]),
            journal=paper.journal,
            year=paper.year or "N/A",
            abstract=paper.abstract[:3000],
        )
        messages = [
            {"role": "system", "content": "You are a biomedical research summarisation expert."},
            {"role": "user", "content": prompt},
        ]
        raw = await backend.generate(
            messages, temperature=self._temperature, max_tokens=self._max_tokens,
        )
        return self._parse_paper_summary(raw, paper)

    # -- multi-document synthesis --------------------------------------------

    async def synthesize(
        self,
        papers: list[PaperReference],
        topic: str = "",
    ) -> SynthesisResult:
        """Synthesize findings across multiple papers."""
        backend = self._ensure_backend()

        # Build paper block
        parts: list[str] = []
        for i, p in enumerate(papers[:20], 1):
            parts.append(
                f"### Paper {i} (PMID: {p.pubmed_id or '?'})\n"
                f"**{p.title}**\n{p.abstract[:1500]}"
            )
        paper_block = "\n\n".join(parts)

        prompt = _MULTI_PAPER_PROMPT.format(
            n=len(papers), topic=topic or "rare cancer biology", paper_block=paper_block,
        )
        messages = [
            {"role": "system", "content": "You are a biomedical evidence synthesis expert."},
            {"role": "user", "content": prompt},
        ]
        raw = await backend.generate(
            messages, temperature=self._temperature, max_tokens=self._max_tokens,
        )
        return self._parse_synthesis(raw, papers, topic)

    # -- streaming -----------------------------------------------------------

    async def stream_synthesis(
        self,
        papers: list[PaperReference],
        topic: str = "",
    ) -> AsyncIterator[str]:
        """Stream a multi-paper synthesis token by token."""
        backend = self._ensure_backend()
        parts: list[str] = []
        for i, p in enumerate(papers[:20], 1):
            parts.append(
                f"### Paper {i} (PMID: {p.pubmed_id or '?'})\n"
                f"**{p.title}**\n{p.abstract[:1500]}"
            )
        paper_block = "\n\n".join(parts)
        prompt = _MULTI_PAPER_PROMPT.format(
            n=len(papers), topic=topic or "rare cancer biology", paper_block=paper_block,
        )
        messages = [
            {"role": "system", "content": "You are a biomedical evidence synthesis expert."},
            {"role": "user", "content": prompt},
        ]
        async for token in backend.generate_stream(
            messages, temperature=self._temperature, max_tokens=self._max_tokens,
        ):
            yield token

    # -- batch single-paper summaries ----------------------------------------

    async def batch_summarize(
        self,
        papers: list[PaperReference],
        concurrency: int = 5,
    ) -> list[PaperSummary]:
        """Summarize a batch of papers with bounded concurrency."""
        import asyncio

        semaphore = asyncio.Semaphore(concurrency)

        async def _summarize(p: PaperReference) -> PaperSummary:
            async with semaphore:
                return await self.summarize_paper(p)

        return list(await asyncio.gather(*[_summarize(p) for p in papers]))

    # -- extraction helpers --------------------------------------------------

    async def extract_therapeutic_implications(
        self,
        papers: list[PaperReference],
        disease: str = "",
    ) -> list[TherapeuticImplication]:
        """Focused extraction of therapeutic implications from papers."""
        backend = self._ensure_backend()
        parts: list[str] = []
        for i, p in enumerate(papers[:15], 1):
            parts.append(f"PMID {p.pubmed_id}: {p.title}\n{p.abstract[:800]}")
        prompt = (
            f"Extract all therapeutic implications for {disease or 'rare cancers'} "
            f"from these papers. For each, identify: drug/target, disease context, "
            f"mechanism, and evidence strength.\n\n"
            + "\n\n".join(parts)
        )
        messages = [
            {"role": "system", "content": "You are a precision oncology expert."},
            {"role": "user", "content": prompt},
        ]
        raw = await backend.generate(
            messages, temperature=self._temperature, max_tokens=self._max_tokens,
        )
        return self._parse_implications(raw, papers)

    # -- parsers -------------------------------------------------------------

    def _parse_paper_summary(self, raw: str, paper: PaperReference) -> PaperSummary:
        """Parse LLM output into a PaperSummary."""
        import re

        tldr = ""
        tldr_match = re.search(r"(?:TL;?DR|summary)[:\s]*(.*?)(?:\n|$)", raw, re.IGNORECASE)
        if tldr_match:
            tldr = tldr_match.group(1).strip()

        findings: list[KeyFinding] = []
        finding_pattern = re.compile(r"[-•*]\s*(.*?)(?=\n[-•*]|\n\n|\Z)", re.DOTALL)
        findings_section = re.search(r"(?:key\s*findings?|findings?)[:\s]*(.*?)(?=\n##|\n\d+\.|\Z)", raw, re.IGNORECASE | re.DOTALL)
        if findings_section:
            for fm in finding_pattern.finditer(findings_section.group(1)):
                findings.append(KeyFinding(statement=fm.group(1).strip()))

        limitations: list[str] = []
        lim_section = re.search(r"(?:limitations?)[:\s]*(.*?)(?=\n##|\n\d+\.|\Z)", raw, re.IGNORECASE | re.DOTALL)
        if lim_section:
            for lm in finding_pattern.finditer(lim_section.group(1)):
                limitations.append(lm.group(1).strip())

        study_type = ""
        st_match = re.search(r"(?:study\s*type)[:\s]*(.*?)(?:\n|$)", raw, re.IGNORECASE)
        if st_match:
            study_type = st_match.group(1).strip()

        return PaperSummary(
            pubmed_id=paper.pubmed_id or "",
            title=paper.title,
            tldr=tldr or raw[:200],
            key_findings=findings,
            therapeutic_implications=[],
            limitations=limitations,
            study_type=study_type,
        )

    def _parse_synthesis(
        self, raw: str, papers: list[PaperReference], topic: str,
    ) -> SynthesisResult:
        """Parse multi-document synthesis output."""
        import re

        def _extract_list(header: str) -> list[str]:
            section = re.search(
                rf"(?:{header})[:\s]*(.*?)(?=\n##|\n\d+\.(?:\s*[A-Z])|\Z)",
                raw, re.IGNORECASE | re.DOTALL,
            )
            if not section:
                return []
            items = re.findall(r"[-•*]\s*(.*?)(?=\n[-•*]|\n\n|\Z)", section.group(1), re.DOTALL)
            return [i.strip() for i in items if i.strip()]

        return SynthesisResult(
            topic=topic,
            summary=raw[:2000],
            consensus_findings=_extract_list("consensus"),
            contradictions=_extract_list("contradict"),
            knowledge_gaps=_extract_list("gap"),
            therapeutic_implications=[],
            paper_summaries=[],
            num_papers=len(papers),
        )

    def _parse_implications(
        self, raw: str, papers: list[PaperReference],
    ) -> list[TherapeuticImplication]:
        """Parse therapeutic implication extraction output."""
        import re
        implications: list[TherapeuticImplication] = []
        blocks = re.split(r"\n(?=\d+[.)]\s)", raw)
        for block in blocks:
            drug_match = re.search(r"(?:drug|target)[:\s]*(.*?)(?:\n|$)", block, re.IGNORECASE)
            disease_match = re.search(r"(?:disease|context)[:\s]*(.*?)(?:\n|$)", block, re.IGNORECASE)
            mech_match = re.search(r"(?:mechanism)[:\s]*(.*?)(?:\n|$)", block, re.IGNORECASE)
            if drug_match:
                pmids_in_block = re.findall(r"PMID[:\s]*(\d+)", block, re.IGNORECASE)
                implications.append(TherapeuticImplication(
                    drug_or_target=drug_match.group(1).strip(),
                    disease_context=disease_match.group(1).strip() if disease_match else "",
                    mechanism=mech_match.group(1).strip() if mech_match else "",
                    supporting_pmids=pmids_in_block,
                ))
        return implications
