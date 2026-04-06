"""
PromptBuilder — construct structured clinical-reasoning prompts.

Provides template-based prompt construction for:
  * Evidence synthesis
  * Differential diagnosis
  * Treatment recommendation
  * Analog justification
  * Literature summarization

Handles dynamic context injection from the knowledge graph and respects
token-budget constraints.
"""

from __future__ import annotations

import logging
import textwrap
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

logger = logging.getLogger(__name__)

# We import engine types at module level (no circular issues because
# engine imports PromptBuilder lazily).
from rareoncograph.types import EvidenceStatement

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_SYSTEM_PREAMBLE = textwrap.dedent("""\
    You are RareOncoGraph-Reasoner, an expert biomedical AI assistant
    specializing in rare and pediatric cancers. You reason step-by-step,
    cite evidence tiers, and clearly separate established facts from
    inferences. Always disclose uncertainty. Never fabricate citations.
""")

_EVIDENCE_TIER_LEGEND = textwrap.dedent("""\
    Evidence tier key:
    - curated_direct: Variant-level evidence from CIViC / ClinGen for the exact disease.
    - curated_transferred: CIViC / ClinGen evidence transferred from an analog disease.
    - literature_direct: Published study directly on this disease-variant pair.
    - literature_donor: Published study from a donor / analog cancer.
    - preclinical: Cell-line or model data (DepMap, CCLE).
    - pathway_inferred: Hypothesized from shared pathway biology.
    - computational: Predicted by machine-learning models.
    - insufficient: Below confidence threshold.
""")


@dataclass
class PromptConfig:
    """Tuning knobs for prompt assembly."""
    max_evidence_items: int = 20
    max_literature_snippets: int = 10
    max_similar_diseases: int = 5
    max_trials: int = 5
    max_context_chars: int = 12_000
    include_tier_legend: bool = True
    include_chain_of_thought: bool = True
    language: str = "en"


# ---------------------------------------------------------------------------
# Context formatting helpers
# ---------------------------------------------------------------------------

def _format_evidence(stmts: Sequence[EvidenceStatement], limit: int) -> str:
    """Format evidence statements into a readable block."""
    if not stmts:
        return "No curated evidence statements available."
    lines: list[str] = []
    for idx, ev in enumerate(stmts[:limit], 1):
        drugs = ", ".join(ev.drugs) if ev.drugs else "—"
        lines.append(
            f"  {idx}. [{ev.tier.value}] {ev.gene} {ev.variant} in {ev.disease}: "
            f"{ev.clinical_significance}. Drugs: {drugs}. "
            f"PubMed: {', '.join(ev.pubmed_ids[:3]) if ev.pubmed_ids else '—'}"
        )
    return "\n".join(lines)


def _format_molecular_profile(genes: list[str], variants: list[str], pathways: list[str]) -> str:
    parts: list[str] = []
    if genes:
        parts.append(f"Genes: {', '.join(genes)}")
    if variants:
        parts.append(f"Variants: {', '.join(variants)}")
    if pathways:
        parts.append(f"Pathways: {', '.join(pathways)}")
    return "\n".join(parts) if parts else "No molecular data provided."


def _format_similar_diseases(sims: list[dict[str, Any]], limit: int) -> str:
    if not sims:
        return "No analog/similar diseases identified."
    lines: list[str] = []
    for s in sims[:limit]:
        name = s.get("name", "unknown")
        score = s.get("score", 0.0)
        reason = s.get("reason", "")
        lines.append(f"  - {name} (similarity {score:.2f}): {reason}")
    return "\n".join(lines)


def _format_trials(trials: list[dict[str, Any]], limit: int) -> str:
    if not trials:
        return "No active clinical trials found."
    lines: list[str] = []
    for t in trials[:limit]:
        nct = t.get("nct_id", "")
        title = t.get("title", "")
        phase = t.get("phase", "")
        lines.append(f"  - {nct} ({phase}): {title}")
    return "\n".join(lines)


def _format_literature(snippets: list[str], limit: int) -> str:
    if not snippets:
        return "No literature excerpts available."
    lines = [f"  {i}. {s}" for i, s in enumerate(snippets[:limit], 1)]
    return "\n".join(lines)


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 30] + "\n... [context truncated]"


# ---------------------------------------------------------------------------
# PromptBuilder
# ---------------------------------------------------------------------------

class PromptBuilder:
    """Build structured prompts for clinical reasoning tasks."""

    def __init__(self, config: PromptConfig | None = None) -> None:
        self.cfg = config or PromptConfig()

    # -- helpers -------------------------------------------------------------

    def _system_message(self, extra: str = "") -> dict[str, str]:
        parts = [_SYSTEM_PREAMBLE]
        if self.cfg.include_tier_legend:
            parts.append(_EVIDENCE_TIER_LEGEND)
        if extra:
            parts.append(extra)
        return {"role": "system", "content": "\n".join(parts)}

    def _context_block(self, ctx: Any) -> str:
        """Render the shared context block from a CaseContext."""
        sections: list[str] = [
            f"## Disease\n{ctx.disease_name}",
            f"## Molecular Profile\n{_format_molecular_profile(ctx.genes, ctx.variants, ctx.pathways)}",
            f"## Curated Evidence\n{_format_evidence(ctx.evidence_statements, self.cfg.max_evidence_items)}",
            f"## Similar / Analog Diseases\n{_format_similar_diseases(ctx.similar_diseases, self.cfg.max_similar_diseases)}",
            f"## Active Clinical Trials\n{_format_trials(ctx.clinical_trials, self.cfg.max_trials)}",
            f"## Literature Excerpts\n{_format_literature(ctx.literature_snippets, self.cfg.max_literature_snippets)}",
        ]
        full = "\n\n".join(sections)
        return _truncate(full, self.cfg.max_context_chars)

    def _cot_instruction(self) -> str:
        if not self.cfg.include_chain_of_thought:
            return ""
        return textwrap.dedent("""\
            Think step-by-step. For each step:
            1. State the observation or fact.
            2. Cite the evidence tier and source.
            3. Explain how this informs your conclusion.
            Number your reasoning steps. End with a CONCLUSION section and
            a CONFIDENCE score between 0 and 1.
        """)

    # -- public prompt builders ----------------------------------------------

    def build_evidence_synthesis_prompt(
        self,
        question: str,
        ctx: Any,
    ) -> list[dict[str, str]]:
        """Build a prompt for general evidence-synthesis reasoning."""
        context = self._context_block(ctx)
        user_text = (
            f"## Knowledge-Graph Context\n{context}\n\n"
            f"## Question\n{question}\n\n"
            f"{self._cot_instruction()}"
        )
        return [self._system_message(), {"role": "user", "content": user_text}]

    def build_differential_diagnosis_prompt(
        self,
        ctx: Any,
    ) -> list[dict[str, str]]:
        """Build a prompt for differential-diagnosis generation."""
        context = self._context_block(ctx)
        extra_system = (
            "Your task is differential diagnosis. Rank diagnoses from most "
            "to least likely. For each, state supporting and contradicting evidence."
        )
        user_text = (
            f"## Case Context\n{context}\n\n"
            "Generate a ranked differential diagnosis for this case.\n\n"
            f"{self._cot_instruction()}"
        )
        return [self._system_message(extra_system), {"role": "user", "content": user_text}]

    def build_treatment_recommendation_prompt(
        self,
        ctx: Any,
    ) -> list[dict[str, str]]:
        """Build a prompt for treatment recommendation."""
        context = self._context_block(ctx)
        extra_system = (
            "Your task is treatment recommendation. Prioritize FDA-approved drugs, "
            "then off-label evidence, then clinical trials. Always cite the "
            "evidence tier."
        )
        user_text = (
            f"## Case Context\n{context}\n\n"
            "Recommend treatments for this rare cancer case. For each "
            "recommendation, provide:\n"
            "- Drug / regimen\n- Evidence tier and source\n"
            "- Expected benefit\n- Potential risks / contraindications\n\n"
            f"{self._cot_instruction()}"
        )
        return [self._system_message(extra_system), {"role": "user", "content": user_text}]

    def build_analog_justification_prompt(
        self,
        source_disease: str,
        target_disease: str,
        shared_pathways: list[str],
        shared_genes: list[str],
        ctx: Any,
    ) -> list[dict[str, str]]:
        """Build a prompt to justify an analog/transfer reasoning connection."""
        context = self._context_block(ctx)
        extra_system = (
            "Your task is to justify (or refute) the claim that treatment "
            "evidence from one cancer type can be transferred to another."
        )
        user_text = (
            f"## Source Disease\n{source_disease}\n\n"
            f"## Target Disease\n{target_disease}\n\n"
            f"## Shared Pathways\n{', '.join(shared_pathways) if shared_pathways else 'None identified'}\n\n"
            f"## Shared Genes\n{', '.join(shared_genes) if shared_genes else 'None identified'}\n\n"
            f"## Context\n{context}\n\n"
            "Evaluate whether evidence from the source disease is likely to "
            "apply to the target disease. Assess the biological plausibility, "
            "strength of molecular overlap, and any caveats.\n\n"
            f"{self._cot_instruction()}"
        )
        return [self._system_message(extra_system), {"role": "user", "content": user_text}]

    def build_literature_summarization_prompt(
        self,
        papers: list[dict[str, str]],
        focus: str = "",
    ) -> list[dict[str, str]]:
        """Build a prompt to summarize a set of research papers."""
        extra_system = (
            "You are summarizing biomedical research papers. Extract key "
            "findings, therapeutic implications, and evidence quality."
        )
        paper_block_parts: list[str] = []
        for idx, p in enumerate(papers[:15], 1):
            title = p.get("title", "Untitled")
            abstract = p.get("abstract", "")[:800]
            pmid = p.get("pubmed_id", "")
            paper_block_parts.append(
                f"### Paper {idx} (PMID: {pmid})\n**{title}**\n{abstract}"
            )
        paper_block = "\n\n".join(paper_block_parts)

        user_text = (
            f"## Papers\n{paper_block}\n\n"
            f"{'## Focus: ' + focus if focus else ''}\n\n"
            "Summarize the key findings across these papers. Highlight:\n"
            "1. Therapeutic implications\n"
            "2. Molecular mechanisms discovered\n"
            "3. Contradictory results\n"
            "4. Gaps in knowledge\n\n"
            f"{self._cot_instruction()}"
        )
        return [self._system_message(extra_system), {"role": "user", "content": user_text}]

    def build_custom_prompt(
        self,
        system_extra: str,
        user_content: str,
        ctx: Any | None = None,
    ) -> list[dict[str, str]]:
        """Build a custom prompt with optional context injection."""
        if ctx is not None:
            context = self._context_block(ctx)
            user_content = f"## Context\n{context}\n\n{user_content}"
        return [
            self._system_message(system_extra),
            {"role": "user", "content": user_content},
        ]
