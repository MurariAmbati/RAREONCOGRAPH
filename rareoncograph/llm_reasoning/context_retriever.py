"""
ContextRetriever — retrieve relevant knowledge-graph context for RAG.

Supports:
  * Dense vector search over node embeddings (approximate k-NN)
  * BM25 lexical search over text properties
  * Hybrid retrieval (linear combination of scores)
  * Re-ranking by clinical relevance
  * Context-window budget management
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np

from rareoncograph.types import (
    ConfidenceScore,
    EvidenceStatement,
    GeneSymbol,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class RetrievedChunk:
    """A single piece of context retrieved from the knowledge graph."""
    text: str
    node_id: str = ""
    node_type: str = ""
    score: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    char_count: int = 0

    def __post_init__(self) -> None:
        self.char_count = len(self.text)


@dataclass
class RetrievalResult:
    """Container for retrieval results."""
    chunks: list[RetrievedChunk] = field(default_factory=list)
    total_chars: int = 0
    query: str = ""
    method: str = ""


# ---------------------------------------------------------------------------
# BM25 implementation (self-contained)
# ---------------------------------------------------------------------------

class BM25Index:
    """Okapi BM25 index for lexical retrieval."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._docs: list[dict[str, Any]] = []
        self._doc_lens: list[int] = []
        self._avgdl: float = 0.0
        self._df: Counter[str] = Counter()
        self._tf: list[Counter[str]] = []
        self._n: int = 0

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", text.lower())

    def index(self, documents: list[dict[str, Any]], text_field: str = "text") -> None:
        """Build the BM25 index from a list of documents."""
        self._docs = documents
        self._n = len(documents)
        self._tf = []
        self._doc_lens = []
        self._df = Counter()

        for doc in documents:
            tokens = self._tokenize(doc.get(text_field, ""))
            tf = Counter(tokens)
            self._tf.append(tf)
            self._doc_lens.append(len(tokens))
            for t in set(tokens):
                self._df[t] += 1

        self._avgdl = sum(self._doc_lens) / max(self._n, 1)

    def query(self, q: str, top_k: int = 20) -> list[tuple[int, float]]:
        """Return list of (doc_index, score) sorted by score desc."""
        tokens = self._tokenize(q)
        scores: list[float] = [0.0] * self._n
        for t in tokens:
            df = self._df.get(t, 0)
            if df == 0:
                continue
            idf = math.log((self._n - df + 0.5) / (df + 0.5) + 1.0)
            for i in range(self._n):
                tf = self._tf[i].get(t, 0)
                if tf == 0:
                    continue
                dl = self._doc_lens[i]
                num = tf * (self.k1 + 1)
                denom = tf + self.k1 * (1 - self.b + self.b * dl / max(self._avgdl, 1e-9))
                scores[i] += idf * num / denom

        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        return [(i, s) for i, s in ranked[:top_k] if s > 0]


# ---------------------------------------------------------------------------
# Dense (vector) search
# ---------------------------------------------------------------------------

class VectorIndex:
    """Simple dense vector index using brute-force cosine similarity.

    Can be replaced with FAISS / Annoy for production workloads.
    """

    def __init__(self) -> None:
        self._ids: list[str] = []
        self._vectors: np.ndarray | None = None

    def build(self, ids: list[str], vectors: np.ndarray) -> None:
        """Build the index.  vectors: (n, dim) float32."""
        self._ids = ids
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms < 1e-9, 1.0, norms)
        self._vectors = vectors / norms

    def query(self, vec: np.ndarray, top_k: int = 20) -> list[tuple[str, float]]:
        """Return list of (id, cosine_similarity) sorted desc."""
        if self._vectors is None or len(self._ids) == 0:
            return []
        norm = np.linalg.norm(vec)
        if norm < 1e-9:
            return []
        q = vec / norm
        sims = self._vectors @ q
        top_idx = np.argsort(sims)[::-1][:top_k]
        return [(self._ids[i], float(sims[i])) for i in top_idx]


# ---------------------------------------------------------------------------
# Re-ranker
# ---------------------------------------------------------------------------

class ClinicalRelevanceReranker:
    """Re-rank retrieved chunks by clinical relevance heuristics."""

    # Boost factors for various metadata signals
    TIER_BOOSTS: dict[str, float] = {
        "curated_direct": 2.0,
        "curated_transferred": 1.5,
        "literature_direct": 1.3,
        "literature_donor": 1.1,
        "preclinical": 0.9,
        "pathway_inferred": 0.7,
        "computational": 0.5,
        "insufficient": 0.3,
    }

    NODE_TYPE_BOOSTS: dict[str, float] = {
        "evidence_statement": 1.5,
        "drug": 1.4,
        "variant": 1.3,
        "gene": 1.2,
        "disease": 1.1,
        "paper": 1.0,
        "pathway": 0.9,
        "clinical_trial": 1.3,
    }

    def rerank(
        self,
        chunks: list[RetrievedChunk],
        query_genes: list[str] | None = None,
        query_disease: str | None = None,
    ) -> list[RetrievedChunk]:
        """Re-rank chunks in place by clinical relevance, return sorted list."""
        query_genes_lower = {g.lower() for g in (query_genes or [])}
        query_disease_lower = (query_disease or "").lower()

        for chunk in chunks:
            boost = 1.0
            tier = chunk.metadata.get("tier", "")
            boost *= self.TIER_BOOSTS.get(tier, 1.0)
            boost *= self.NODE_TYPE_BOOSTS.get(chunk.node_type, 1.0)

            text_lower = chunk.text.lower()
            if query_disease_lower and query_disease_lower in text_lower:
                boost *= 1.3
            for g in query_genes_lower:
                if g in text_lower:
                    boost *= 1.1
                    break

            chunk.score *= boost

        chunks.sort(key=lambda c: c.score, reverse=True)
        return chunks


# ---------------------------------------------------------------------------
# Context Retriever
# ---------------------------------------------------------------------------

class ContextRetriever:
    """Retrieve knowledge-graph context for RAG pipelines.

    Supports vector search, BM25 lexical search, hybrid retrieval with
    re-ranking, and automatic context-window budget management.
    """

    def __init__(
        self,
        *,
        vector_weight: float = 0.6,
        bm25_weight: float = 0.4,
        max_context_chars: int = 12_000,
        top_k: int = 30,
    ) -> None:
        if not (0 <= vector_weight <= 1 and 0 <= bm25_weight <= 1):
            raise ValueError("Weights must be in [0, 1]")
        self._vector_weight = vector_weight
        self._bm25_weight = bm25_weight
        self._max_chars = max_context_chars
        self._top_k = top_k
        self._bm25 = BM25Index()
        self._dense = VectorIndex()
        self._reranker = ClinicalRelevanceReranker()
        self._documents: list[dict[str, Any]] = []

    # -- indexing ------------------------------------------------------------

    def index_documents(
        self,
        documents: list[dict[str, Any]],
        embeddings: np.ndarray | None = None,
    ) -> None:
        """Index a set of document dicts for retrieval.

        Each dict should contain at least 'text' and 'node_id'.
        embeddings: optional (n, dim) array aligned with documents.
        """
        self._documents = documents
        self._bm25.index(documents, text_field="text")
        if embeddings is not None and len(documents) == len(embeddings):
            ids = [d.get("node_id", str(i)) for i, d in enumerate(documents)]
            self._dense.build(ids, embeddings)
        logger.info("Indexed %d documents for retrieval", len(documents))

    # -- retrieval -----------------------------------------------------------

    def retrieve_bm25(self, query: str, top_k: int | None = None) -> RetrievalResult:
        """Lexical BM25 retrieval."""
        k = top_k or self._top_k
        hits = self._bm25.query(query, top_k=k)
        chunks = []
        for idx, score in hits:
            doc = self._documents[idx]
            chunks.append(RetrievedChunk(
                text=doc.get("text", ""),
                node_id=doc.get("node_id", ""),
                node_type=doc.get("node_type", ""),
                score=score,
                metadata=doc.get("metadata", {}),
            ))
        return RetrievalResult(chunks=chunks, query=query, method="bm25")

    def retrieve_vector(
        self,
        query_embedding: np.ndarray,
        top_k: int | None = None,
        query_text: str = "",
    ) -> RetrievalResult:
        """Dense vector retrieval."""
        k = top_k or self._top_k
        hits = self._dense.query(query_embedding, top_k=k)
        id_to_doc = {d.get("node_id", str(i)): d for i, d in enumerate(self._documents)}
        chunks = []
        for nid, score in hits:
            doc = id_to_doc.get(nid, {})
            chunks.append(RetrievedChunk(
                text=doc.get("text", ""),
                node_id=nid,
                node_type=doc.get("node_type", ""),
                score=score,
                metadata=doc.get("metadata", {}),
            ))
        return RetrievalResult(chunks=chunks, query=query_text, method="vector")

    def retrieve_hybrid(
        self,
        query_text: str,
        query_embedding: np.ndarray | None = None,
        *,
        top_k: int | None = None,
        rerank: bool = True,
        query_genes: list[str] | None = None,
        query_disease: str | None = None,
    ) -> RetrievalResult:
        """Hybrid retrieval: combine BM25 + vector scores, then re-rank."""
        k = top_k or self._top_k
        score_map: dict[str, tuple[float, RetrievedChunk]] = {}

        # BM25 leg
        bm25_result = self.retrieve_bm25(query_text, top_k=k)
        max_bm25 = max((c.score for c in bm25_result.chunks), default=1.0) or 1.0
        for c in bm25_result.chunks:
            norm_score = c.score / max_bm25
            key = c.node_id or c.text[:80]
            score_map[key] = (self._bm25_weight * norm_score, c)

        # Dense leg
        if query_embedding is not None:
            vec_result = self.retrieve_vector(query_embedding, top_k=k, query_text=query_text)
            for c in vec_result.chunks:
                key = c.node_id or c.text[:80]
                existing_score = score_map.get(key, (0.0, c))[0]
                combined = existing_score + self._vector_weight * c.score
                score_map[key] = (combined, c)

        # Merge scores
        chunks = []
        for combined_score, chunk in score_map.values():
            chunk.score = combined_score
            chunks.append(chunk)

        # Rerank
        if rerank:
            chunks = self._reranker.rerank(chunks, query_genes, query_disease)
        else:
            chunks.sort(key=lambda c: c.score, reverse=True)

        # Budget management
        trimmed = self._trim_to_budget(chunks)
        total_chars = sum(c.char_count for c in trimmed)
        return RetrievalResult(chunks=trimmed, total_chars=total_chars, query=query_text, method="hybrid")

    # -- budget trimming -----------------------------------------------------

    def _trim_to_budget(self, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Keep the top-scoring chunks within the character budget."""
        kept: list[RetrievedChunk] = []
        total = 0
        for c in chunks:
            if total + c.char_count > self._max_chars:
                break
            kept.append(c)
            total += c.char_count
        return kept

    # -- convenience ---------------------------------------------------------

    def format_context(self, result: RetrievalResult) -> str:
        """Format retrieval results as a single context string for the LLM."""
        parts: list[str] = []
        for i, c in enumerate(result.chunks, 1):
            header = f"[{c.node_type}:{c.node_id}]" if c.node_id else f"[chunk-{i}]"
            parts.append(f"{header}\n{c.text}")
        return "\n\n".join(parts)
