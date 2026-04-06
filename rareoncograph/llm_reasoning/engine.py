"""
LLMReasoningEngine — orchestrate LLM-powered clinical reasoning.

Takes a patient case plus knowledge-graph context and generates clinical
reasoning chains.  Supports OpenAI, Anthropic, and local models via a
unified provider interface.  Chain-of-thought prompting is the default
strategy for evidence synthesis and treatment recommendation.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, AsyncIterator, Optional, Protocol, Sequence

from rareoncograph.exceptions import RareOncoGraphError
from rareoncograph.types import ConfidenceScore, EvidenceStatement, GeneSymbol

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Provider abstraction
# ---------------------------------------------------------------------------

class LLMProvider(str, Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    LOCAL = "local"


class LLMBackend(Protocol):
    """Protocol that every concrete LLM backend must satisfy."""

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        json_mode: bool = False,
    ) -> str: ...

    async def generate_stream(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ) -> AsyncIterator[str]: ...


# ---------------------------------------------------------------------------
# Concrete backends
# ---------------------------------------------------------------------------

class OpenAIBackend:
    """Wrapper around the OpenAI chat-completions API."""

    def __init__(self, model: str = "gpt-4o", api_key: str | None = None) -> None:
        import openai
        self._client = openai.AsyncOpenAI(api_key=api_key)
        self._model = model

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        json_mode: bool = False,
    ) -> str:
        kwargs: dict[str, Any] = dict(
            model=self._model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        resp = await self._client.chat.completions.create(**kwargs)
        return resp.choices[0].message.content or ""

    async def generate_stream(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ) -> AsyncIterator[str]:
        stream = await self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )
        async for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta


class AnthropicBackend:
    """Wrapper around the Anthropic messages API."""

    def __init__(self, model: str = "claude-sonnet-4-20250514", api_key: str | None = None) -> None:
        import anthropic
        self._client = anthropic.AsyncAnthropic(api_key=api_key)
        self._model = model

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        json_mode: bool = False,
    ) -> str:
        system_msg = ""
        filtered: list[dict[str, str]] = []
        for m in messages:
            if m["role"] == "system":
                system_msg = m["content"]
            else:
                filtered.append(m)
        if json_mode:
            system_msg += "\n\nRespond ONLY with valid JSON."

        resp = await self._client.messages.create(
            model=self._model,
            system=system_msg,
            messages=filtered,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return resp.content[0].text

    async def generate_stream(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ) -> AsyncIterator[str]:
        system_msg = ""
        filtered: list[dict[str, str]] = []
        for m in messages:
            if m["role"] == "system":
                system_msg = m["content"]
            else:
                filtered.append(m)

        async with self._client.messages.stream(
            model=self._model,
            system=system_msg,
            messages=filtered,
            temperature=temperature,
            max_tokens=max_tokens,
        ) as stream:
            async for text in stream.text_stream:
                yield text


class LocalModelBackend:
    """Backend for local models served via OpenAI-compatible API (vLLM, Ollama)."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434/v1",
        model: str = "llama3",
        api_key: str = "unused",
    ) -> None:
        import openai
        self._client = openai.AsyncOpenAI(base_url=base_url, api_key=api_key)
        self._model = model

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        json_mode: bool = False,
    ) -> str:
        kwargs: dict[str, Any] = dict(
            model=self._model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        resp = await self._client.chat.completions.create(**kwargs)
        return resp.choices[0].message.content or ""

    async def generate_stream(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ) -> AsyncIterator[str]:
        stream = await self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )
        async for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta


def build_backend(
    provider: LLMProvider,
    *,
    model: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
) -> LLMBackend:
    """Factory to create the correct backend."""
    if provider == LLMProvider.OPENAI:
        return OpenAIBackend(model=model or "gpt-4o", api_key=api_key)
    if provider == LLMProvider.ANTHROPIC:
        return AnthropicBackend(model=model or "claude-sonnet-4-20250514", api_key=api_key)
    if provider == LLMProvider.LOCAL:
        return LocalModelBackend(
            base_url=base_url or "http://localhost:11434/v1",
            model=model or "llama3",
        )
    raise ValueError(f"Unsupported LLM provider: {provider}")


# ---------------------------------------------------------------------------
# Reasoning primitives
# ---------------------------------------------------------------------------

@dataclass
class ReasoningStep:
    """One step in a chain-of-thought reasoning trace."""
    step_number: int
    description: str
    evidence_ids: list[str] = field(default_factory=list)
    confidence: ConfidenceScore = 0.0


@dataclass
class ReasoningChain:
    """Full chain-of-thought result."""
    question: str
    steps: list[ReasoningStep] = field(default_factory=list)
    conclusion: str = ""
    overall_confidence: ConfidenceScore = 0.0
    model_used: str = ""
    latency_seconds: float = 0.0
    token_usage: dict[str, int] = field(default_factory=dict)


@dataclass
class CaseContext:
    """Knowledge-graph context assembled for a patient case."""
    disease_name: str = ""
    disease_codes: dict[str, str] = field(default_factory=dict)
    genes: list[GeneSymbol] = field(default_factory=list)
    variants: list[str] = field(default_factory=list)
    evidence_statements: list[EvidenceStatement] = field(default_factory=list)
    similar_diseases: list[dict[str, Any]] = field(default_factory=list)
    pathways: list[str] = field(default_factory=list)
    clinical_trials: list[dict[str, Any]] = field(default_factory=list)
    literature_snippets: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class LLMReasoningEngine:
    """Orchestrates LLM-powered clinical reasoning over the knowledge graph."""

    def __init__(
        self,
        provider: LLMProvider = LLMProvider.OPENAI,
        *,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        cache_responses: bool = True,
    ) -> None:
        self._backend = build_backend(
            provider, model=model, api_key=api_key, base_url=base_url,
        )
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._cache: dict[str, str] = {} if cache_responses else None  # type: ignore[assignment]
        self._model_name = model or provider.value
        logger.info("LLMReasoningEngine initialised with provider=%s model=%s", provider.value, self._model_name)

    # -- cache helpers -------------------------------------------------------

    def _cache_key(self, messages: list[dict[str, str]]) -> str:
        payload = json.dumps(messages, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()

    def _get_cached(self, key: str) -> str | None:
        if self._cache is not None:
            return self._cache.get(key)
        return None

    def _set_cached(self, key: str, value: str) -> None:
        if self._cache is not None:
            self._cache[key] = value

    # -- core reasoning methods ----------------------------------------------

    async def reason(
        self,
        question: str,
        context: CaseContext,
        *,
        prompt_builder: Any | None = None,
        json_mode: bool = False,
    ) -> ReasoningChain:
        """Run chain-of-thought reasoning for a clinical question.

        Builds a structured prompt from the case context, sends it to the LLM,
        parses the response into a reasoning chain.
        """
        from rareoncograph.llm_reasoning.prompt_builder import PromptBuilder
        from rareoncograph.llm_reasoning.response_parser import ResponseParser

        builder = prompt_builder or PromptBuilder()
        messages = builder.build_evidence_synthesis_prompt(question, context)
        cache_key = self._cache_key(messages)

        cached = self._get_cached(cache_key)
        if cached is not None:
            logger.debug("Cache hit for reasoning question")
            raw = cached
            latency = 0.0
        else:
            t0 = time.monotonic()
            raw = await self._backend.generate(
                messages,
                temperature=self._temperature,
                max_tokens=self._max_tokens,
                json_mode=json_mode,
            )
            latency = time.monotonic() - t0
            self._set_cached(cache_key, raw)

        parser = ResponseParser()
        chain = parser.parse_reasoning_chain(raw, question=question)
        chain.model_used = self._model_name
        chain.latency_seconds = latency
        return chain

    async def differential_diagnosis(
        self,
        case_context: CaseContext,
    ) -> ReasoningChain:
        """Generate a differential-diagnosis reasoning chain."""
        from rareoncograph.llm_reasoning.prompt_builder import PromptBuilder

        builder = PromptBuilder()
        question = (
            f"Given the following case for {case_context.disease_name}, generate a "
            "ranked differential diagnosis with supporting evidence."
        )
        messages = builder.build_differential_diagnosis_prompt(case_context)
        t0 = time.monotonic()
        raw = await self._backend.generate(
            messages, temperature=self._temperature, max_tokens=self._max_tokens,
        )
        latency = time.monotonic() - t0

        from rareoncograph.llm_reasoning.response_parser import ResponseParser
        parser = ResponseParser()
        chain = parser.parse_reasoning_chain(raw, question=question)
        chain.model_used = self._model_name
        chain.latency_seconds = latency
        return chain

    async def treatment_recommendation(
        self,
        case_context: CaseContext,
    ) -> ReasoningChain:
        """Generate evidence-based treatment recommendations."""
        from rareoncograph.llm_reasoning.prompt_builder import PromptBuilder

        builder = PromptBuilder()
        question = (
            f"Recommend treatments for {case_context.disease_name} with the given "
            "molecular profile, citing supporting evidence tiers."
        )
        messages = builder.build_treatment_recommendation_prompt(case_context)
        t0 = time.monotonic()
        raw = await self._backend.generate(
            messages, temperature=self._temperature, max_tokens=self._max_tokens,
        )
        latency = time.monotonic() - t0

        from rareoncograph.llm_reasoning.response_parser import ResponseParser
        parser = ResponseParser()
        chain = parser.parse_reasoning_chain(raw, question=question)
        chain.model_used = self._model_name
        chain.latency_seconds = latency
        return chain

    async def stream_reason(
        self,
        question: str,
        context: CaseContext,
    ) -> AsyncIterator[str]:
        """Stream a free-text reasoning response token-by-token."""
        from rareoncograph.llm_reasoning.prompt_builder import PromptBuilder

        builder = PromptBuilder()
        messages = builder.build_evidence_synthesis_prompt(question, context)
        async for token in self._backend.generate_stream(
            messages, temperature=self._temperature, max_tokens=self._max_tokens,
        ):
            yield token

    def clear_cache(self) -> None:
        """Flush the response cache."""
        if self._cache is not None:
            self._cache.clear()
