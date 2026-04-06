"""
AnalogConstellation — the core visual metaphor for RareOncoGraph.

Maps cancers to 2D/3D space via t-SNE or UMAP on multi-view similarity
vectors.  The queried rare cancer sits at the centre as the "primary star";
analogs orbit it with:
    * brightness  = overall similarity score
    * color       = AnalogType (lineage / pathway / site / preclinical / …)
    * size        = evidence strength

Output is a JSON-serialisable dict ready for a D3.js frontend.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Sequence

import numpy as np

from rareoncograph.constants import AnalogType, EvidenceTier
from rareoncograph.types import ConfidenceScore, EmbeddingVector
from rareoncograph.visualization.color_schemes import ColorSchemeManager

logger = logging.getLogger(__name__)

# ── helper types ──────────────────────────────────────────────────────────

@dataclass
class AnalogStar:
    """One point in the constellation."""
    disease_name: str
    disease_code: str
    analog_type: AnalogType
    similarity: ConfidenceScore
    evidence_tier: EvidenceTier
    evidence_count: int = 0
    top_shared_genes: list[str] = field(default_factory=list)
    top_shared_pathways: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ConstellationConfig:
    """Rendering parameters."""
    method: Literal["tsne", "umap"] = "umap"
    n_components: int = 2
    perplexity: float = 30.0          # t-SNE only
    n_neighbors: int = 15             # UMAP only
    min_dist: float = 0.1             # UMAP only
    random_state: int = 42
    min_similarity: float = 0.05
    max_stars: int = 60
    brightness_range: tuple[float, float] = (0.15, 1.0)
    size_range: tuple[float, float] = (6.0, 40.0)
    jitter_sigma: float = 0.0


# ── main class ────────────────────────────────────────────────────────────

class AnalogConstellation:
    """Build a 2D / 3D constellation of analog cancers around a rare query."""

    def __init__(self, config: ConstellationConfig | None = None) -> None:
        self._cfg = config or ConstellationConfig()
        self._colors = ColorSchemeManager()

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------

    def build(
        self,
        query_name: str,
        query_code: str,
        query_embedding: EmbeddingVector,
        analogs: Sequence[AnalogStar],
        embeddings: Sequence[EmbeddingVector],
    ) -> dict[str, Any]:
        """Return a full constellation payload (JSON-serialisable).

        Parameters
        ----------
        query_name:
            Display name for the rare cancer at the centre.
        query_code:
            Unique disease code (OncoTree/NCIt).
        query_embedding:
            Feature vector for the query cancer.
        analogs:
            Sequence of :class:`AnalogStar` items (one per analog cancer).
        embeddings:
            Matching feature vectors for each analog, in the same order.
        """
        # filter by minimum similarity
        filtered: list[tuple[AnalogStar, list[float]]] = [
            (a, list(e))
            for a, e in zip(analogs, embeddings)
            if a.similarity >= self._cfg.min_similarity
        ]
        # sort descending by similarity and cap at max_stars
        filtered.sort(key=lambda t: t[0].similarity, reverse=True)
        filtered = filtered[: self._cfg.max_stars]

        if not filtered:
            logger.warning("No analogs passed similarity threshold %.2f", self._cfg.min_similarity)
            return self._empty_payload(query_name, query_code)

        stars, star_embeddings = zip(*filtered)
        coords = self._reduce(list(query_embedding), list(star_embeddings))

        query_coord = coords[0]
        star_coords = coords[1:]

        star_nodes = self._build_star_nodes(list(stars), star_coords)
        links = self._build_links(query_coord, star_nodes)

        return {
            "type": "constellation",
            "dimensions": self._cfg.n_components,
            "method": self._cfg.method,
            "query": {
                "name": query_name,
                "code": query_code,
                "x": float(query_coord[0]),
                "y": float(query_coord[1]),
                "z": float(query_coord[2]) if self._cfg.n_components == 3 else None,
            },
            "stars": star_nodes,
            "links": links,
            "metadata": {
                "total_analogs": len(stars),
                "similarity_range": [
                    float(stars[-1].similarity),
                    float(stars[0].similarity),
                ],
            },
        }

    # ------------------------------------------------------------------
    # dimensionality reduction
    # ------------------------------------------------------------------

    def _reduce(
        self,
        query_vec: list[float],
        star_vecs: Sequence[list[float]],
    ) -> np.ndarray:
        """Run t-SNE or UMAP on combined query + analog vectors."""
        all_vecs = np.array([query_vec, *star_vecs], dtype=np.float32)

        if all_vecs.shape[0] < 4:
            # too few points for a real embedding; just PCA-project
            return self._trivial_reduce(all_vecs)

        if self._cfg.method == "umap":
            return self._run_umap(all_vecs)
        return self._run_tsne(all_vecs)

    def _run_umap(self, data: np.ndarray) -> np.ndarray:
        try:
            import umap  # type: ignore[import-untyped]
        except ImportError:
            logger.warning("umap-learn not installed — falling back to t-SNE")
            return self._run_tsne(data)
        n_neighbors = min(self._cfg.n_neighbors, data.shape[0] - 1)
        reducer = umap.UMAP(
            n_components=self._cfg.n_components,
            n_neighbors=max(n_neighbors, 2),
            min_dist=self._cfg.min_dist,
            random_state=self._cfg.random_state,
            metric="cosine",
        )
        return reducer.fit_transform(data)

    def _run_tsne(self, data: np.ndarray) -> np.ndarray:
        from sklearn.manifold import TSNE  # type: ignore[import-untyped]

        perplexity = min(self._cfg.perplexity, (data.shape[0] - 1) / 3.0)
        reducer = TSNE(
            n_components=min(self._cfg.n_components, 3),
            perplexity=max(perplexity, 2.0),
            random_state=self._cfg.random_state,
            metric="cosine",
            init="pca",
        )
        return reducer.fit_transform(data)

    @staticmethod
    def _trivial_reduce(data: np.ndarray) -> np.ndarray:
        """PCA-based fallback for very small point sets."""
        centred = data - data.mean(axis=0)
        u, s, _ = np.linalg.svd(centred, full_matrices=False)
        k = min(data.shape[1], 3)
        return u[:, :k] * s[:k]

    # ------------------------------------------------------------------
    # node / link construction
    # ------------------------------------------------------------------

    def _build_star_nodes(
        self,
        stars: list[AnalogStar],
        coords: np.ndarray,
    ) -> list[dict[str, Any]]:
        nodes: list[dict[str, Any]] = []
        palette = self._colors.analog_type_palette()

        for i, star in enumerate(stars):
            brightness = self._map_range(
                star.similarity, 0.0, 1.0,
                self._cfg.brightness_range[0], self._cfg.brightness_range[1],
            )
            size = self._map_range(
                self._evidence_strength(star), 0.0, 1.0,
                self._cfg.size_range[0], self._cfg.size_range[1],
            )
            node: dict[str, Any] = {
                "id": star.disease_code,
                "name": star.disease_name,
                "x": float(coords[i][0]),
                "y": float(coords[i][1]),
                "z": float(coords[i][2]) if self._cfg.n_components == 3 else None,
                "analog_type": star.analog_type.value,
                "color": palette.get(star.analog_type, "#888888"),
                "brightness": round(brightness, 3),
                "size": round(size, 2),
                "similarity": round(star.similarity, 4),
                "evidence_tier": star.evidence_tier.value,
                "evidence_count": star.evidence_count,
                "top_shared_genes": star.top_shared_genes[:5],
                "top_shared_pathways": star.top_shared_pathways[:5],
            }
            if star.metadata:
                node["metadata"] = star.metadata
            nodes.append(node)
        return nodes

    def _build_links(
        self,
        query_coord: np.ndarray,
        star_nodes: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        links: list[dict[str, Any]] = []
        for node in star_nodes:
            dx = node["x"] - float(query_coord[0])
            dy = node["y"] - float(query_coord[1])
            dist = math.sqrt(dx * dx + dy * dy) or 1e-9
            links.append({
                "source": "query",
                "target": node["id"],
                "distance": round(dist, 4),
                "similarity": node["similarity"],
                "analog_type": node["analog_type"],
                "stroke_opacity": node["brightness"],
            })
        return links

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _evidence_strength(star: AnalogStar) -> float:
        tier_weights = {
            EvidenceTier.CURATED_DIRECT: 1.0,
            EvidenceTier.CURATED_TRANSFERRED: 0.8,
            EvidenceTier.LITERATURE_DIRECT: 0.6,
            EvidenceTier.LITERATURE_DONOR: 0.4,
        }
        base = tier_weights.get(star.evidence_tier, 0.2)
        count_factor = min(star.evidence_count / 20.0, 1.0)
        return 0.6 * base + 0.4 * count_factor

    @staticmethod
    def _map_range(
        value: float, in_lo: float, in_hi: float, out_lo: float, out_hi: float,
    ) -> float:
        if in_hi == in_lo:
            return (out_lo + out_hi) / 2.0
        t = max(0.0, min(1.0, (value - in_lo) / (in_hi - in_lo)))
        return out_lo + t * (out_hi - out_lo)

    @staticmethod
    def _empty_payload(query_name: str, query_code: str) -> dict[str, Any]:
        return {
            "type": "constellation",
            "dimensions": 2,
            "method": "none",
            "query": {"name": query_name, "code": query_code, "x": 0, "y": 0, "z": None},
            "stars": [],
            "links": [],
            "metadata": {"total_analogs": 0, "similarity_range": [0.0, 0.0]},
        }
