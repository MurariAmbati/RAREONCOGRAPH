"""
BiomedicalEmbeddings — generate embeddings with PubMedBERT / BioGPT / SciBERT.

Supports batch encoding, on-disk caching, dimensionality reduction (PCA / UMAP),
and node / edge / document embedding for vector search in the RAG pipeline.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

class EmbeddingModel(str, Enum):
    PUBMEDBERT = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
    SCIBERT = "allenai/scibert_scivocab_uncased"
    BIOGPT = "microsoft/biogpt"
    SAPBERT = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"
    MINILM = "sentence-transformers/all-MiniLM-L6-v2"


_DEFAULT_MODEL = EmbeddingModel.PUBMEDBERT
_DEFAULT_DIM = 768
_BATCH_SIZE = 64


# ---------------------------------------------------------------------------
# Disk cache
# ---------------------------------------------------------------------------

class EmbeddingCache:
    """Simple disk-backed key→vector cache stored as .npz files."""

    def __init__(self, cache_dir: str | Path = ".embedding_cache") -> None:
        self._dir = Path(cache_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._index: dict[str, str] = {}
        self._load_index()

    def _index_path(self) -> Path:
        return self._dir / "index.json"

    def _load_index(self) -> None:
        ip = self._index_path()
        if ip.exists():
            with open(ip, "r") as f:
                self._index = json.load(f)

    def _save_index(self) -> None:
        with open(self._index_path(), "w") as f:
            json.dump(self._index, f)

    @staticmethod
    def _key(text: str, model: str) -> str:
        payload = f"{model}::{text}"
        return hashlib.sha256(payload.encode()).hexdigest()

    def get(self, text: str, model: str) -> np.ndarray | None:
        k = self._key(text, model)
        fname = self._index.get(k)
        if fname is None:
            return None
        path = self._dir / fname
        if not path.exists():
            return None
        data = np.load(path)
        return data["vec"]

    def put(self, text: str, model: str, vec: np.ndarray) -> None:
        k = self._key(text, model)
        fname = f"{k}.npz"
        np.savez_compressed(self._dir / fname, vec=vec)
        self._index[k] = fname
        self._save_index()

    def get_batch(self, texts: list[str], model: str) -> dict[int, np.ndarray]:
        """Return {index: vector} for texts that are cached."""
        found: dict[int, np.ndarray] = {}
        for i, t in enumerate(texts):
            v = self.get(t, model)
            if v is not None:
                found[i] = v
        return found

    def put_batch(self, texts: list[str], model: str, vecs: np.ndarray) -> None:
        for i, t in enumerate(texts):
            self.put(t, model, vecs[i])


# ---------------------------------------------------------------------------
# Dimensionality reduction
# ---------------------------------------------------------------------------

class DimensionalityReducer:
    """Reduce embedding dimensionality via PCA or random projection."""

    def __init__(self, target_dim: int = 128, method: str = "pca") -> None:
        self.target_dim = target_dim
        self.method = method
        self._projection: np.ndarray | None = None
        self._mean: np.ndarray | None = None

    def fit(self, vectors: np.ndarray) -> None:
        """Fit reduction on a matrix of shape (n, original_dim)."""
        if self.method == "pca":
            self._mean = vectors.mean(axis=0)
            centered = vectors - self._mean
            cov = np.cov(centered, rowvar=False)
            eigenvalues, eigenvectors = np.linalg.eigh(cov)
            idx = np.argsort(eigenvalues)[::-1][: self.target_dim]
            self._projection = eigenvectors[:, idx]
        elif self.method == "random":
            rng = np.random.default_rng(42)
            d = vectors.shape[1]
            self._projection = rng.standard_normal((d, self.target_dim)).astype(np.float32)
            self._projection /= np.linalg.norm(self._projection, axis=0, keepdims=True)
            self._mean = np.zeros(d, dtype=np.float32)
        else:
            raise ValueError(f"Unknown reduction method: {self.method}")

    def transform(self, vectors: np.ndarray) -> np.ndarray:
        """Project vectors to lower dimension."""
        if self._projection is None or self._mean is None:
            raise RuntimeError("Reducer not fitted")
        centered = vectors - self._mean
        return centered @ self._projection

    def fit_transform(self, vectors: np.ndarray) -> np.ndarray:
        self.fit(vectors)
        return self.transform(vectors)


# ---------------------------------------------------------------------------
# BiomedicalEmbeddings
# ---------------------------------------------------------------------------

class BiomedicalEmbeddings:
    """Generate biomedical text embeddings using transformer models."""

    def __init__(
        self,
        model_name: str | EmbeddingModel = _DEFAULT_MODEL,
        *,
        device: str = "cpu",
        batch_size: int = _BATCH_SIZE,
        cache_dir: str | Path | None = None,
        max_length: int = 512,
    ) -> None:
        if isinstance(model_name, EmbeddingModel):
            model_name = model_name.value
        self._model_name = model_name
        self._device = device
        self._batch_size = batch_size
        self._max_length = max_length
        self._cache = EmbeddingCache(cache_dir) if cache_dir else None
        self._tokenizer: Any = None
        self._model: Any = None
        self._reducer: DimensionalityReducer | None = None

    # -- lazy model loading --------------------------------------------------

    def _load_model(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModel, AutoTokenizer

        logger.info("Loading embedding model: %s", self._model_name)
        self._tokenizer = AutoTokenizer.from_pretrained(self._model_name)
        self._model = AutoModel.from_pretrained(self._model_name).to(self._device).eval()

    # -- core encoding -------------------------------------------------------

    def _encode_batch(self, texts: list[str]) -> np.ndarray:
        """Encode a batch of texts, return (n, dim) float32 array."""
        import torch

        self._load_model()
        encoded = self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self._max_length,
            return_tensors="pt",
        ).to(self._device)

        with torch.no_grad():
            outputs = self._model(**encoded)
        # CLS-token pooling
        embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy().astype(np.float32)
        return embeddings

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode a list of texts with batching and optional caching.

        Returns (n, dim) ndarray.
        """
        n = len(texts)
        dim = _DEFAULT_DIM
        result = np.zeros((n, dim), dtype=np.float32)
        uncached_indices: list[int] = []

        # Check cache
        if self._cache is not None:
            cached = self._cache.get_batch(texts, self._model_name)
            for i, vec in cached.items():
                result[i] = vec
            uncached_indices = [i for i in range(n) if i not in cached]
        else:
            uncached_indices = list(range(n))

        # Encode uncached in batches
        if uncached_indices:
            uncached_texts = [texts[i] for i in uncached_indices]
            for start in range(0, len(uncached_texts), self._batch_size):
                batch_texts = uncached_texts[start: start + self._batch_size]
                batch_vecs = self._encode_batch(batch_texts)
                dim = batch_vecs.shape[1]
                if result.shape[1] != dim:
                    result = np.zeros((n, dim), dtype=np.float32)
                for j, vec in enumerate(batch_vecs):
                    global_idx = uncached_indices[start + j]
                    result[global_idx] = vec

            # Update cache
            if self._cache is not None:
                self._cache.put_batch(
                    uncached_texts, self._model_name,
                    result[uncached_indices],
                )

        # Optionally reduce
        if self._reducer is not None:
            result = self._reducer.transform(result)

        return result

    def encode_single(self, text: str) -> np.ndarray:
        """Encode a single text, return 1-D vector."""
        return self.encode([text])[0]

    # -- node / edge embedding -----------------------------------------------

    def embed_graph_nodes(
        self,
        node_texts: dict[str, str],
    ) -> dict[str, np.ndarray]:
        """Embed graph nodes. node_texts maps node_id → text description."""
        ids = list(node_texts.keys())
        texts = [node_texts[nid] for nid in ids]
        vecs = self.encode(texts)
        return {nid: vecs[i] for i, nid in enumerate(ids)}

    def embed_documents(
        self,
        documents: list[dict[str, str]],
        text_field: str = "text",
    ) -> np.ndarray:
        """Embed a list of document dicts.  Returns (n, dim) array."""
        texts = [d.get(text_field, "") for d in documents]
        return self.encode(texts)

    # -- dimensionality reduction --------------------------------------------

    def fit_reducer(
        self,
        sample_vectors: np.ndarray,
        target_dim: int = 128,
        method: str = "pca",
    ) -> None:
        """Fit a dimensionality reducer on sample vectors."""
        self._reducer = DimensionalityReducer(target_dim=target_dim, method=method)
        self._reducer.fit(sample_vectors)
        logger.info("Fitted %s reducer to %d dims", method, target_dim)

    def reduce(self, vectors: np.ndarray) -> np.ndarray:
        """Apply fitted reducer to new vectors."""
        if self._reducer is None:
            raise RuntimeError("No reducer fitted — call fit_reducer first")
        return self._reducer.transform(vectors)

    # -- similarity ----------------------------------------------------------

    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """Compute cosine similarity between two vectors."""
        na = np.linalg.norm(a)
        nb = np.linalg.norm(b)
        if na < 1e-9 or nb < 1e-9:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    @staticmethod
    def pairwise_cosine(matrix: np.ndarray) -> np.ndarray:
        """Compute pairwise cosine similarity matrix."""
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms = np.where(norms < 1e-9, 1.0, norms)
        normed = matrix / norms
        return normed @ normed.T
