"""
Multi-Omics Graph Projector – projects multi-omics integration results
onto the RareOncoGraph knowledge graph.

Creates multi-omics feature nodes, links omics layers through shared
gene nodes, adds pathway-activity edges, and creates omics-similarity
edges between patients for downstream graph-neural-network reasoning.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.distance import cosine

from rareoncograph.constants import EdgeType, NodeType
from rareoncograph.exceptions import RareOncoGraphError

logger = logging.getLogger(__name__)


class GraphProjectionError(RareOncoGraphError):
    """Error in multi-omics graph projection."""


@dataclass
class ProjectedNode:
    """A node to be added to the knowledge graph."""
    node_id: str
    node_type: str
    label: str
    properties: dict[str, Any] = field(default_factory=dict)


@dataclass
class ProjectedEdge:
    """An edge to be added to the knowledge graph."""
    source_id: str
    target_id: str
    edge_type: str
    properties: dict[str, Any] = field(default_factory=dict)


@dataclass
class ProjectionResult:
    """Bag of nodes and edges from a projection operation."""
    nodes: list[ProjectedNode] = field(default_factory=list)
    edges: list[ProjectedEdge] = field(default_factory=list)

    @property
    def summary(self) -> dict[str, int]:
        return {"nodes": len(self.nodes), "edges": len(self.edges)}


class MultiOmicsGraphProjector:
    """
    Project multi-omics analysis results onto the rare-cancer knowledge graph.

    The projector translates numeric matrices and summary statistics into
    graph nodes and edges compatible with the ``GraphBuilder`` schema.

    Four projection modes are supported:

    1. **MOFA factors** → factor nodes linked to gene nodes via loadings.
    2. **Pathway activities** → pathway-activity edges weighted by score.
    3. **Omics similarity** → inter-patient similarity edges from SNF.
    4. **Case enrichment** → enrich a patient case node with multi-omics
       features (mutations, expression programs, methylation patterns).
    """

    def __init__(
        self,
        *,
        similarity_threshold: float = 0.3,
        top_loadings: int = 50,
        min_pathway_score: float = 0.1,
    ) -> None:
        self._sim_thresh = similarity_threshold
        self._top_loadings = top_loadings
        self._min_pw_score = min_pathway_score

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    @staticmethod
    def _make_id(*parts: str) -> str:
        """Deterministic content-hash node ID."""
        raw = ":".join(str(p) for p in parts)
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    # ------------------------------------------------------------------
    # 1. MOFA factors → graph
    # ------------------------------------------------------------------

    def project_mofa_factors(
        self,
        factors: NDArray,
        graph: Any,
        *,
        loadings: dict[str, NDArray] | None = None,
        gene_names: dict[str, list[str]] | None = None,
        sample_ids: list[str] | None = None,
    ) -> ProjectionResult:
        """
        Project MOFA latent factors onto the graph.

        Creates one ``EXPRESSION_PROGRAM`` node per factor, links it to
        gene nodes via top loadings, and links each sample/case node to
        the factor with the sample's factor score as edge weight.

        Parameters
        ----------
        factors : (n_samples, n_factors)
        graph : GraphBuilder instance (used for ``add_node`` / ``add_edge``).
        loadings : ``{view_name: (n_features, n_factors)}``.
        gene_names : ``{view_name: [gene_symbol, …]}``.
        sample_ids : list of sample node IDs already in the graph.
        """
        F = np.asarray(factors, dtype=np.float64)
        n_samples, n_factors = F.shape
        result = ProjectionResult()

        for k in range(n_factors):
            factor_id = self._make_id("mofa_factor", str(k))
            factor_label = f"MOFA_factor_{k}"
            ev = float(np.var(F[:, k]))
            node = ProjectedNode(
                node_id=factor_id,
                node_type=NodeType.EXPRESSION_PROGRAM.value,
                label=factor_label,
                properties={"factor_index": k, "explained_variance": ev, "source": "MOFA"},
            )
            result.nodes.append(node)

            # Add factor node to graph
            try:
                graph.add_node(
                    NodeType.EXPRESSION_PROGRAM,
                    factor_label,
                    properties=node.properties,
                )
            except Exception:
                logger.debug("Factor node %s may already exist.", factor_id)

            # Link to top-loading genes
            if loadings and gene_names:
                for view, W in loadings.items():
                    g_names = gene_names.get(view, [])
                    if W.shape[1] <= k:
                        continue
                    abs_w = np.abs(W[:, k])
                    top_idx = np.argsort(abs_w)[::-1][: self._top_loadings]
                    for idx in top_idx:
                        if idx < len(g_names):
                            gene_sym = g_names[idx]
                            weight = float(W[idx, k])
                            gene_node_id = self._make_id("gene", gene_sym)
                            edge = ProjectedEdge(
                                source_id=factor_id,
                                target_id=gene_node_id,
                                edge_type=EdgeType.MEMBER_OF.value,
                                properties={"loading": weight, "view": view},
                            )
                            result.edges.append(edge)
                            try:
                                graph.add_node(NodeType.GENE, gene_sym)
                            except Exception:
                                pass

            # Link samples to factor
            if sample_ids:
                for s in range(min(n_samples, len(sample_ids))):
                    score = float(F[s, k])
                    if abs(score) < 1e-6:
                        continue
                    edge = ProjectedEdge(
                        source_id=sample_ids[s],
                        target_id=factor_id,
                        edge_type=EdgeType.HAS_EXPRESSION.value,
                        properties={"factor_score": score},
                    )
                    result.edges.append(edge)

        logger.info(
            "MOFA projection: %d factor nodes, %d edges", len(result.nodes), len(result.edges)
        )
        return result

    # ------------------------------------------------------------------
    # 2. Pathway activities → graph
    # ------------------------------------------------------------------

    def project_pathway_activities(
        self,
        activities: dict[str, NDArray],
        graph: Any,
        *,
        sample_ids: list[str] | None = None,
    ) -> ProjectionResult:
        """
        Add pathway-activity edges to the graph.

        For each pathway, creates / references a ``PATHWAY`` node and
        links each sample to it with the activity score.

        Parameters
        ----------
        activities : ``{pathway_id: array(n_samples)}``
        graph : GraphBuilder instance.
        sample_ids : sample node IDs.
        """
        result = ProjectionResult()
        for pw_id, scores in activities.items():
            scores_arr = np.asarray(scores, dtype=np.float64).ravel()
            pw_node_id = self._make_id("pathway", pw_id)

            node = ProjectedNode(
                node_id=pw_node_id,
                node_type=NodeType.PATHWAY.value,
                label=pw_id,
                properties={"mean_activity": float(scores_arr.mean())},
            )
            result.nodes.append(node)
            try:
                graph.add_node(NodeType.PATHWAY, pw_id, properties=node.properties)
            except Exception:
                pass

            if sample_ids:
                for s in range(min(len(scores_arr), len(sample_ids))):
                    score = float(scores_arr[s])
                    if abs(score) < self._min_pw_score:
                        continue
                    edge_type = EdgeType.ACTIVATES.value if score > 0 else EdgeType.SUPPRESSES.value
                    edge = ProjectedEdge(
                        source_id=sample_ids[s],
                        target_id=pw_node_id,
                        edge_type=edge_type,
                        properties={"activity_score": score},
                    )
                    result.edges.append(edge)

        logger.info(
            "Pathway-activity projection: %d pathway nodes, %d edges",
            len(result.nodes), len(result.edges),
        )
        return result

    # ------------------------------------------------------------------
    # 3. Omics-similarity edges
    # ------------------------------------------------------------------

    def create_omics_similarity_edges(
        self,
        patient_omics: dict[str, NDArray],
        graph: Any,
    ) -> ProjectionResult:
        """
        Create inter-patient similarity edges from multi-omics profiles.

        Each entry in ``patient_omics`` maps a patient node ID to a
        feature vector.  Cosine similarity above the threshold produces
        a ``SIMILAR_TO`` edge.

        Parameters
        ----------
        patient_omics : ``{patient_id: feature_vector}``
        graph : GraphBuilder instance.
        """
        result = ProjectionResult()
        ids = sorted(patient_omics.keys())
        vectors = np.array([patient_omics[pid] for pid in ids], dtype=np.float64)

        # Normalise
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        normed = vectors / norms

        sim_matrix = normed @ normed.T

        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                sim = float(sim_matrix[i, j])
                if sim >= self._sim_thresh:
                    edge = ProjectedEdge(
                        source_id=ids[i],
                        target_id=ids[j],
                        edge_type=EdgeType.SIMILAR_TO.value,
                        properties={
                            "similarity": sim,
                            "method": "multi_omics_cosine",
                        },
                    )
                    result.edges.append(edge)

        logger.info(
            "Omics similarity: %d edges among %d patients (threshold=%.2f)",
            len(result.edges), len(ids), self._sim_thresh,
        )
        return result

    # ------------------------------------------------------------------
    # 4. Case-level multi-omics enrichment
    # ------------------------------------------------------------------

    def multi_omics_case_enrichment(
        self,
        case_node: str,
        omics_data: dict[str, Any],
        graph: Any,
    ) -> ProjectionResult:
        """
        Enrich a single patient/case node with multi-omics features.

        Creates feature sub-nodes (mutations, expression programs,
        methylation phenotype, metabolomic signatures) and links them
        to the case node.

        Parameters
        ----------
        case_node : existing case node ID in the graph.
        omics_data : dict with optional keys
            ``"mutations"`` (list[str]),
            ``"expression_programs"`` (dict[str, float]),
            ``"methylation_phenotype"`` (str),
            ``"metabolic_signatures"`` (dict[str, float]),
            ``"pathway_activities"`` (dict[str, float]),
            ``"mofa_factors"`` (NDArray).
        graph : GraphBuilder instance.
        """
        result = ProjectionResult()

        # Mutations → VARIANT nodes
        mutations: list[str] = omics_data.get("mutations", [])
        for mut in mutations:
            mut_id = self._make_id("variant", mut)
            node = ProjectedNode(
                node_id=mut_id,
                node_type=NodeType.VARIANT.value,
                label=mut,
                properties={"source": "multi_omics"},
            )
            result.nodes.append(node)
            try:
                graph.add_node(NodeType.VARIANT, mut)
            except Exception:
                pass
            result.edges.append(
                ProjectedEdge(
                    source_id=case_node,
                    target_id=mut_id,
                    edge_type=EdgeType.HARBORS.value,
                )
            )

        # Expression programs
        expr_programs: dict[str, float] = omics_data.get("expression_programs", {})
        for prog_name, score in expr_programs.items():
            prog_id = self._make_id("program", prog_name)
            node = ProjectedNode(
                node_id=prog_id,
                node_type=NodeType.EXPRESSION_PROGRAM.value,
                label=prog_name,
                properties={"score": score},
            )
            result.nodes.append(node)
            try:
                graph.add_node(NodeType.EXPRESSION_PROGRAM, prog_name, properties={"score": score})
            except Exception:
                pass
            result.edges.append(
                ProjectedEdge(
                    source_id=case_node,
                    target_id=prog_id,
                    edge_type=EdgeType.HAS_EXPRESSION.value,
                    properties={"score": score},
                )
            )

        # Pathway activities → PATHWAY nodes
        pw_activities: dict[str, float] = omics_data.get("pathway_activities", {})
        for pw_name, score in pw_activities.items():
            if abs(score) < self._min_pw_score:
                continue
            pw_id = self._make_id("pathway", pw_name)
            try:
                graph.add_node(NodeType.PATHWAY, pw_name)
            except Exception:
                pass
            edge_type = EdgeType.ACTIVATES.value if score > 0 else EdgeType.SUPPRESSES.value
            result.edges.append(
                ProjectedEdge(
                    source_id=case_node,
                    target_id=pw_id,
                    edge_type=edge_type,
                    properties={"activity_score": score},
                )
            )

        # MOFA factors
        mofa_factors: NDArray | None = omics_data.get("mofa_factors")
        if mofa_factors is not None:
            fvec = np.asarray(mofa_factors, dtype=np.float64).ravel()
            for k, val in enumerate(fvec):
                if abs(val) < 1e-6:
                    continue
                factor_id = self._make_id("mofa_factor", str(k))
                result.edges.append(
                    ProjectedEdge(
                        source_id=case_node,
                        target_id=factor_id,
                        edge_type=EdgeType.HAS_EXPRESSION.value,
                        properties={"factor_score": float(val)},
                    )
                )

        # Metabolic signatures
        met_sigs: dict[str, float] = omics_data.get("metabolic_signatures", {})
        for met_name, level in met_sigs.items():
            met_id = self._make_id("metabolite", met_name)
            node = ProjectedNode(
                node_id=met_id,
                node_type=NodeType.PROTEIN.value,  # closest available type
                label=met_name,
                properties={"level": level, "entity_type": "metabolite"},
            )
            result.nodes.append(node)
            try:
                graph.add_node(NodeType.PROTEIN, met_name, properties=node.properties)
            except Exception:
                pass
            result.edges.append(
                ProjectedEdge(
                    source_id=case_node,
                    target_id=met_id,
                    edge_type=EdgeType.HAS_BIOMARKER.value,
                    properties={"level": level},
                )
            )

        logger.info(
            "Case enrichment for %s: %d nodes, %d edges",
            case_node, len(result.nodes), len(result.edges),
        )
        return result
