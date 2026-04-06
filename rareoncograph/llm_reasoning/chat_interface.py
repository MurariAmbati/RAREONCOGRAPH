"""
ChatInterface — conversational interface for querying RareOncoGraph.

Maintains conversation history, handles follow-up questions, injects
knowledge-graph context, and supports token-streaming responses.
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Optional, Sequence

from rareoncograph.types import ConfidenceScore

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ChatMessage:
    """A single message in a conversation."""
    role: str  # "user", "assistant", "system"
    content: str
    message_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    timestamp: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ConversationTurn:
    """A user question plus its assistant response."""
    user_message: ChatMessage
    assistant_message: ChatMessage | None = None
    context_used: list[str] = field(default_factory=list)
    guardrail_alerts: list[Any] = field(default_factory=list)
    latency_seconds: float = 0.0


@dataclass
class Conversation:
    """Full conversation state."""
    conversation_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    turns: list[ConversationTurn] = field(default_factory=list)
    system_prompt: str = ""
    max_history_turns: int = 20
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def messages(self) -> list[dict[str, str]]:
        """Flatten the conversation into an OpenAI-style messages list."""
        msgs: list[dict[str, str]] = []
        if self.system_prompt:
            msgs.append({"role": "system", "content": self.system_prompt})
        for turn in self.turns[-self.max_history_turns:]:
            msgs.append({"role": "user", "content": turn.user_message.content})
            if turn.assistant_message:
                msgs.append({"role": "assistant", "content": turn.assistant_message.content})
        return msgs


# ---------------------------------------------------------------------------
# Default system prompt
# ---------------------------------------------------------------------------

_DEFAULT_SYSTEM_PROMPT = (
    "You are RareOncoGraph Assistant, a clinical AI specialising in rare and "
    "pediatric cancers. You have access to a heterogeneous knowledge graph "
    "containing genomic, evidence, literature, clinical-trial, and preclinical "
    "data. Answer questions accurately, cite evidence tiers, and clearly state "
    "your uncertainty. Never fabricate citations or statistics. If evidence is "
    "insufficient, say so. When appropriate, suggest follow-up investigations."
)

# ---------------------------------------------------------------------------
# Intent classification
# ---------------------------------------------------------------------------

class _IntentClassifier:
    """Lightweight keyword-based intent classifier for routing."""

    _INTENT_KEYWORDS: dict[str, list[str]] = {
        "diagnosis": ["diagnos", "differential", "what is", "what could"],
        "treatment": ["treat", "therap", "drug", "regimen", "recommend"],
        "evidence": ["evidence", "study", "trial", "literature", "pubmed", "paper"],
        "prognosis": ["prognos", "survival", "outcome", "predict"],
        "genetics": ["gene", "variant", "mutation", "biomarker", "molecular", "fusion"],
        "pathway": ["pathway", "signal", "mechanism"],
        "analog": ["analog", "similar cancer", "transfer", "donor"],
        "general": [],
    }

    def classify(self, query: str) -> str:
        query_lower = query.lower()
        scores: dict[str, int] = {k: 0 for k in self._INTENT_KEYWORDS}
        for intent, keywords in self._INTENT_KEYWORDS.items():
            for kw in keywords:
                if kw in query_lower:
                    scores[intent] += 1
        best = max(scores, key=scores.get)  # type: ignore[arg-type]
        return best if scores[best] > 0 else "general"


# ---------------------------------------------------------------------------
# ChatInterface
# ---------------------------------------------------------------------------

class ChatInterface:
    """Conversational interface for querying RareOncoGraph."""

    def __init__(
        self,
        llm_backend: Any | None = None,
        context_retriever: Any | None = None,
        guardrails: Any | None = None,
        *,
        system_prompt: str = _DEFAULT_SYSTEM_PROMPT,
        max_history_turns: int = 20,
        temperature: float = 0.3,
        max_tokens: int = 4096,
        enable_guardrails: bool = True,
    ) -> None:
        self._backend = llm_backend
        self._retriever = context_retriever
        self._guardrails = guardrails
        self._system_prompt = system_prompt
        self._max_history = max_history_turns
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._enable_guardrails = enable_guardrails
        self._conversations: dict[str, Conversation] = {}
        self._intent_classifier = _IntentClassifier()

    # -- backend lazy init ---------------------------------------------------

    def _ensure_backend(self) -> Any:
        if self._backend is None:
            from rareoncograph.llm_reasoning.engine import build_backend, LLMProvider
            self._backend = build_backend(LLMProvider.OPENAI)
        return self._backend

    # -- conversation management ---------------------------------------------

    def new_conversation(self, *, system_prompt: str | None = None) -> str:
        """Create a new conversation, return its ID."""
        conv = Conversation(
            system_prompt=system_prompt or self._system_prompt,
            max_history_turns=self._max_history,
        )
        self._conversations[conv.conversation_id] = conv
        logger.info("New conversation: %s", conv.conversation_id)
        return conv.conversation_id

    def get_conversation(self, conversation_id: str) -> Conversation | None:
        return self._conversations.get(conversation_id)

    def delete_conversation(self, conversation_id: str) -> bool:
        return self._conversations.pop(conversation_id, None) is not None

    def list_conversations(self) -> list[str]:
        return list(self._conversations.keys())

    # -- context injection ---------------------------------------------------

    def _inject_context(self, query: str, conv: Conversation) -> str:
        """Optionally enrich the user query with relevant KG context."""
        if self._retriever is None:
            return query
        result = self._retriever.retrieve_hybrid(query)
        if not result.chunks:
            return query
        context_str = self._retriever.format_context(result)
        return (
            f"## Relevant Knowledge-Graph Context\n{context_str}\n\n"
            f"## User Question\n{query}"
        )

    # -- main chat -----------------------------------------------------------

    async def chat(
        self,
        query: str,
        conversation_id: str | None = None,
    ) -> ChatMessage:
        """Send a message and get a response.

        If *conversation_id* is ``None``, a new conversation is created.
        """
        backend = self._ensure_backend()

        if conversation_id is None:
            conversation_id = self.new_conversation()
        conv = self._conversations.get(conversation_id)
        if conv is None:
            conversation_id = self.new_conversation()
            conv = self._conversations[conversation_id]

        # Classify intent
        intent = self._intent_classifier.classify(query)
        logger.debug("Classified intent: %s", intent)

        # Inject KG context for knowledge-intensive intents
        enriched_query = query
        if intent != "general":
            enriched_query = self._inject_context(query, conv)

        user_msg = ChatMessage(role="user", content=enriched_query)
        turn = ConversationTurn(user_message=user_msg)
        conv.turns.append(turn)

        messages = conv.messages

        t0 = time.monotonic()
        raw = await backend.generate(
            messages, temperature=self._temperature, max_tokens=self._max_tokens,
        )
        latency = time.monotonic() - t0

        # Guardrails
        alerts: list[Any] = []
        if self._enable_guardrails and self._guardrails is not None:
            result = self._guardrails.check(raw)
            alerts = result.alerts
            if result.critical_count > 0:
                raw += (
                    "\n\n⚠️ **Clinical Safety Note**: This response triggered "
                    f"{result.critical_count} critical guardrail alert(s). "
                    "Please verify all recommendations with a qualified oncologist."
                )

        assistant_msg = ChatMessage(
            role="assistant",
            content=raw,
            metadata={"intent": intent, "latency": latency},
        )
        turn.assistant_message = assistant_msg
        turn.guardrail_alerts = alerts
        turn.latency_seconds = latency

        return assistant_msg

    # -- streaming -----------------------------------------------------------

    async def chat_stream(
        self,
        query: str,
        conversation_id: str | None = None,
    ) -> AsyncIterator[str]:
        """Stream a response token-by-token."""
        backend = self._ensure_backend()

        if conversation_id is None:
            conversation_id = self.new_conversation()
        conv = self._conversations.get(conversation_id)
        if conv is None:
            conversation_id = self.new_conversation()
            conv = self._conversations[conversation_id]

        enriched_query = self._inject_context(query, conv)
        user_msg = ChatMessage(role="user", content=enriched_query)
        turn = ConversationTurn(user_message=user_msg)
        conv.turns.append(turn)

        messages = conv.messages
        collected: list[str] = []

        async for token in backend.generate_stream(
            messages, temperature=self._temperature, max_tokens=self._max_tokens,
        ):
            collected.append(token)
            yield token

        full_response = "".join(collected)
        assistant_msg = ChatMessage(role="assistant", content=full_response)
        turn.assistant_message = assistant_msg

    # -- follow-up helpers ---------------------------------------------------

    async def suggest_followups(
        self,
        conversation_id: str,
        n: int = 3,
    ) -> list[str]:
        """Suggest follow-up questions based on the conversation so far."""
        conv = self._conversations.get(conversation_id)
        if not conv or not conv.turns:
            return []

        backend = self._ensure_backend()
        last_response = ""
        if conv.turns[-1].assistant_message:
            last_response = conv.turns[-1].assistant_message.content[:1000]

        prompt = (
            f"Based on this conversation about rare cancers, suggest {n} "
            f"follow-up questions the user might ask.\n\n"
            f"Last response:\n{last_response}\n\n"
            f"Respond with a numbered list of questions only."
        )
        messages = [
            {"role": "system", "content": "Generate follow-up questions."},
            {"role": "user", "content": prompt},
        ]
        raw = await backend.generate(messages, temperature=0.5, max_tokens=512)
        import re
        questions = re.findall(r"\d+[.)]\s*(.*?)(?:\n|$)", raw)
        return [q.strip() for q in questions[:n] if q.strip()]

    # -- export --------------------------------------------------------------

    def export_conversation(self, conversation_id: str) -> list[dict[str, Any]]:
        """Export a conversation as a list of message dicts."""
        conv = self._conversations.get(conversation_id)
        if not conv:
            return []
        export: list[dict[str, Any]] = []
        for turn in conv.turns:
            export.append({
                "role": "user",
                "content": turn.user_message.content,
                "timestamp": turn.user_message.timestamp,
            })
            if turn.assistant_message:
                export.append({
                    "role": "assistant",
                    "content": turn.assistant_message.content,
                    "timestamp": turn.assistant_message.timestamp,
                    "latency": turn.latency_seconds,
                })
        return export
