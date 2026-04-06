"""
Feature encoder for converting heterogeneous node properties into
dense tensor representations, including support for categorical features,
numerical normalisation, text embedding via sentence-transformers, and
one-hot / multi-hot encoding.
"""

from __future__ import annotations

import hashlib
import logging
import math
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Sequence

import torch
import torch.nn.functional as F

from rareoncograph.constants import DataSource, EvidenceTier, NodeType

logger = logging.getLogger(__name__)


class EncodingStrategy(str, Enum):
    """Strategy for encoding a single property type."""
    NUMERIC = "numeric"
    CATEGORICAL = "categorical"
    MULTI_HOT = "multi_hot"
    TEXT_EMBEDDING = "text_embedding"
    HASH = "hash"
    BINARY = "binary"


@dataclass
class PropertyEncoder:
    """How to encode one property field."""
    property_name: str
    strategy: EncodingStrategy
    output_dim: int = 16
    categories: list[str] = field(default_factory=list)
    default_value: Any = None


@dataclass
class NodeTypeEncoding:
    """Full encoding specification for one node type."""
    node_type: NodeType
    encoders: list[PropertyEncoder] = field(default_factory=list)


class FeatureEncoder:
    """
    Encodes heterogeneous node properties into fixed-size dense tensors.
    Supports numeric, categorical, multi-hot, hash, and sentence-transformer
    text embeddings.
    """

    def __init__(
        self,
        encoding_specs: dict[NodeType, NodeTypeEncoding] | None = None,
        text_model_name: str = "all-MiniLM-L6-v2",
        text_dim: int = 384,
        hash_dim: int = 32,
        device: str = "cpu",
    ) -> None:
        self._specs = encoding_specs or self._default_specs()
        self._text_model_name = text_model_name
        self._text_dim = text_dim
        self._hash_dim = hash_dim
        self._device = device
        self._text_model: Any = None
        self._numeric_stats: dict[str, dict[str, float]] = {}

    # -- Default encoding specs for RareOncoGraph types -------------------

    @staticmethod
    def _default_specs() -> dict[NodeType, NodeTypeEncoding]:
        tier_cats = [t.value for t in EvidenceTier]
        source_cats = [s.value for s in DataSource]

        return {
            NodeType.DISEASE: NodeTypeEncoding(
                node_type=NodeType.DISEASE,
                encoders=[
                    PropertyEncoder("label", EncodingStrategy.TEXT_EMBEDDING, output_dim=384),
                    PropertyEncoder("prevalence", EncodingStrategy.NUMERIC, output_dim=1),
                    PropertyEncoder("sources", EncodingStrategy.MULTI_HOT,
                                    output_dim=len(source_cats), categories=source_cats),
                ],
            ),
            NodeType.GENE: NodeTypeEncoding(
                node_type=NodeType.GENE,
                encoders=[
                    PropertyEncoder("symbol", EncodingStrategy.TEXT_EMBEDDING, output_dim=384),
                    PropertyEncoder("chromosome", EncodingStrategy.CATEGORICAL, output_dim=24,
                                    categories=[str(i) for i in range(1, 23)] + ["X", "Y"]),
                    PropertyEncoder("gene_type", EncodingStrategy.HASH, output_dim=32),
                ],
            ),
            NodeType.VARIANT: NodeTypeEncoding(
                node_type=NodeType.VARIANT,
                encoders=[
                    PropertyEncoder("hgvs", EncodingStrategy.HASH, output_dim=64),
                    PropertyEncoder("variant_type", EncodingStrategy.CATEGORICAL, output_dim=8,
                                    categories=["missense", "nonsense", "frameshift",
                                                 "splice_site", "inframe_del", "inframe_ins",
                                                 "amplification", "deletion"]),
                    PropertyEncoder("allele_frequency", EncodingStrategy.NUMERIC, output_dim=1),
                ],
            ),
            NodeType.EVIDENCE_STATEMENT: NodeTypeEncoding(
                node_type=NodeType.EVIDENCE_STATEMENT,
                encoders=[
                    PropertyEncoder("evidence_tier", EncodingStrategy.CATEGORICAL,
                                    output_dim=len(tier_cats), categories=tier_cats),
                    PropertyEncoder("description", EncodingStrategy.TEXT_EMBEDDING, output_dim=384),
                    PropertyEncoder("score", EncodingStrategy.NUMERIC, output_dim=1),
                ],
            ),
            NodeType.DRUG: NodeTypeEncoding(
                node_type=NodeType.DRUG,
                encoders=[
                    PropertyEncoder("name", EncodingStrategy.TEXT_EMBEDDING, output_dim=384),
                    PropertyEncoder("is_approved", EncodingStrategy.BINARY, output_dim=1),
                ],
            ),
        }

    # -- Encoding primitives ---------------------------------------------

    def _encode_numeric(self, value: Any, dim: int = 1) -> torch.Tensor:
        if value is None:
            return torch.zeros(dim)
        try:
            v = float(value)
            return torch.tensor([v], dtype=torch.float)
        except (ValueError, TypeError):
            return torch.zeros(dim)

    def _encode_categorical(self, value: Any,
                            categories: list[str], dim: int) -> torch.Tensor:
        vec = torch.zeros(dim)
        val_str = str(value) if value is not None else ""
        if val_str in categories:
            idx = categories.index(val_str)
            if idx < dim:
                vec[idx] = 1.0
        return vec

    def _encode_multi_hot(self, values: Any,
                          categories: list[str], dim: int) -> torch.Tensor:
        vec = torch.zeros(dim)
        if not isinstance(values, (list, tuple, set)):
            values = [values] if values else []
        for v in values:
            val_str = v.value if hasattr(v, "value") else str(v)
            if val_str in categories:
                idx = categories.index(val_str)
                if idx < dim:
                    vec[idx] = 1.0
        return vec

    def _encode_hash(self, value: Any, dim: int) -> torch.Tensor:
        val_str = str(value) if value else ""
        h = hashlib.sha256(val_str.encode()).digest()
        seed = int.from_bytes(h[:4], "big")
        gen = torch.Generator().manual_seed(seed)
        return torch.randn(dim, generator=gen)

    def _encode_binary(self, value: Any, dim: int = 1) -> torch.Tensor:
        if isinstance(value, bool):
            return torch.tensor([1.0 if value else 0.0])
        if isinstance(value, (int, float)):
            return torch.tensor([1.0 if value > 0 else 0.0])
        return torch.zeros(dim)

    def _encode_text(self, text: str, dim: int) -> torch.Tensor:
        """Encode text using sentence-transformers (lazy loaded)."""
        if not text:
            return torch.zeros(dim)

        if self._text_model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._text_model = SentenceTransformer(self._text_model_name)
                logger.info("Loaded sentence-transformer model: %s", self._text_model_name)
            except ImportError:
                logger.warning("sentence-transformers not available, falling back to hash encoding")
                return self._encode_hash(text, dim)

        embedding = self._text_model.encode(text, convert_to_tensor=True)
        if embedding.shape[0] > dim:
            embedding = embedding[:dim]
        elif embedding.shape[0] < dim:
            padding = torch.zeros(dim - embedding.shape[0])
            embedding = torch.cat([embedding, padding])
        return embedding.float()

    # -- Encode one node -------------------------------------------------

    def encode_node(self, node_type: NodeType,
                    properties: dict[str, Any]) -> torch.Tensor:
        """Encode a single node's properties into a feature tensor."""
        spec = self._specs.get(node_type)
        if not spec or not spec.encoders:
            # Fallback: hash-based encoding
            return self._encode_hash(
                str(sorted(properties.items())), self._hash_dim,
            )

        parts: list[torch.Tensor] = []
        for enc in spec.encoders:
            value = properties.get(enc.property_name, enc.default_value)

            if enc.strategy == EncodingStrategy.NUMERIC:
                parts.append(self._encode_numeric(value, enc.output_dim))
            elif enc.strategy == EncodingStrategy.CATEGORICAL:
                parts.append(self._encode_categorical(value, enc.categories, enc.output_dim))
            elif enc.strategy == EncodingStrategy.MULTI_HOT:
                parts.append(self._encode_multi_hot(value, enc.categories, enc.output_dim))
            elif enc.strategy == EncodingStrategy.TEXT_EMBEDDING:
                parts.append(self._encode_text(str(value or ""), enc.output_dim))
            elif enc.strategy == EncodingStrategy.HASH:
                parts.append(self._encode_hash(value, enc.output_dim))
            elif enc.strategy == EncodingStrategy.BINARY:
                parts.append(self._encode_binary(value, enc.output_dim))

        if not parts:
            return self._encode_hash(str(properties), self._hash_dim)

        return torch.cat(parts)

    # -- Batch encode ----------------------------------------------------

    def encode_batch(self, node_type: NodeType,
                     nodes_properties: list[dict[str, Any]]) -> torch.Tensor:
        """Encode a batch of nodes into a stacked tensor."""
        features = [self.encode_node(node_type, props) for props in nodes_properties]
        if not features:
            return torch.empty(0)
        return torch.stack(features)

    # -- Normalisation ---------------------------------------------------

    def fit_numeric_stats(self, node_type: NodeType,
                          property_name: str,
                          values: list[float]) -> None:
        """Fit z-score normalisation statistics from training data."""
        if not values:
            return
        mean = sum(values) / len(values)
        var = sum((v - mean) ** 2 for v in values) / len(values)
        std = math.sqrt(var) if var > 0 else 1.0
        key = f"{node_type.value}:{property_name}"
        self._numeric_stats[key] = {"mean": mean, "std": std}

    def normalize_tensor(self, tensor: torch.Tensor,
                         strategy: str = "z_score") -> torch.Tensor:
        """Normalise a feature tensor."""
        if strategy == "z_score":
            mean = tensor.mean(dim=0, keepdim=True)
            std = tensor.std(dim=0, keepdim=True).clamp(min=1e-8)
            return (tensor - mean) / std
        elif strategy == "min_max":
            mn = tensor.min(dim=0, keepdim=True).values
            mx = tensor.max(dim=0, keepdim=True).values
            rng = (mx - mn).clamp(min=1e-8)
            return (tensor - mn) / rng
        elif strategy == "l2":
            return F.normalize(tensor, p=2, dim=1)
        return tensor

    def output_dim(self, node_type: NodeType) -> int:
        """Compute the total output dimension for a node type."""
        spec = self._specs.get(node_type)
        if not spec:
            return self._hash_dim
        return sum(enc.output_dim for enc in spec.encoders)
