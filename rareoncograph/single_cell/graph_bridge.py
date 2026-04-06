"""
SingleCellGraphBridge — bridge single-cell data to the knowledge graph.

Aggregates cell-level data to patient-level features and creates:
  * Gene program nodes
  * TME composition nodes
  * Cell-state transition edges
  * Links to disease / patient nodes in the RareOncoGraph KG
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class PatientCellFeatures:
    """Patient-level features aggregated from single-cell data."""
    patient_id: str
    sample_id: str = ""
    n_cells: int = 0
    cell_type_fractions: dict[str, float] = field(default_factory=dict)
    program_scores: dict[str, float] = field(default_factory=dict)
    tme_score: float = 0.0
    immune_phenotype: str = "unknown"
    exhaustion_score: float = 0.0
    cytotoxicity_score: float = 0.0
    heterogeneity_index: float = 0.0
    n_clones: int = 0
    driver_programs: list[str] = field(default_factory=list)


@dataclass
class GraphElement:
    """A node or edge to be added to the knowledge graph."""
    element_type: str  # "node" or "edge"
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class BridgeResult:
    """Result of bridging single-cell data to the knowledge graph."""
    patient_features: PatientCellFeatures
    nodes: list[dict[str, Any]] = field(default_factory=list)
    edges: list[dict[str, Any]] = field(default_factory=list)
    n_nodes: int = 0
    n_edges: int = 0


# ---------------------------------------------------------------------------
# SingleCellGraphBridge
# ---------------------------------------------------------------------------

class SingleCellGraphBridge:
    """Bridge single-cell data to the RareOncoGraph knowledge graph."""

    def __init__(
        self,
        *,
        min_cell_type_fraction: float = 0.01,
        min_program_score: float = 0.05,
        top_n_programs: int = 10,
    ) -> None:
        self._min_ct_frac = min_cell_type_fraction
        self._min_prog_score = min_program_score
        self._top_n_programs = top_n_programs

    # -- main bridging -------------------------------------------------------

    def bridge(
        self,
        adata: Any,
        patient_id: str,
        sample_id: str = "",
        disease_node_id: str | None = None,
        tme_profile: Any | None = None,
        programs: Any | None = None,
        cnv_result: Any | None = None,
    ) -> BridgeResult:
        """Aggregate single-cell data into patient-level features and graph elements."""

        features = self._aggregate_features(
            adata, patient_id, sample_id, tme_profile, programs, cnv_result,
        )

        nodes: list[dict[str, Any]] = []
        edges: list[dict[str, Any]] = []

        # Patient sample node
        sample_node_id = f"sc_sample:{patient_id}:{sample_id}"
        nodes.append({
            "node_id": sample_node_id,
            "node_type": "single_cell_sample",
            "label": f"scRNA-seq {sample_id}",
            "properties": {
                "patient_id": patient_id,
                "n_cells": features.n_cells,
                "tme_score": features.tme_score,
                "immune_phenotype": features.immune_phenotype,
            },
        })

        # Link to disease
        if disease_node_id:
            edges.append({
                "source_id": sample_node_id,
                "target_id": disease_node_id,
                "edge_type": "diagnosed_as",
                "properties": {"source": "single_cell"},
            })

        # Cell-type composition nodes
        ct_nodes, ct_edges = self._create_cell_type_nodes(
            features, sample_node_id,
        )
        nodes.extend(ct_nodes)
        edges.extend(ct_edges)

        # Gene program nodes
        prog_nodes, prog_edges = self._create_program_nodes(
            features, sample_node_id,
        )
        nodes.extend(prog_nodes)
        edges.extend(prog_edges)

        # TME profile node
        tme_nodes, tme_edges = self._create_tme_nodes(features, sample_node_id)
        nodes.extend(tme_nodes)
        edges.extend(tme_edges)

        # Clone / CNV nodes
        if cnv_result:
            cnv_nodes, cnv_edges = self._create_cnv_nodes(
                cnv_result, sample_node_id, patient_id,
            )
            nodes.extend(cnv_nodes)
            edges.extend(cnv_edges)

        return BridgeResult(
            patient_features=features,
            nodes=nodes,
            edges=edges,
            n_nodes=len(nodes),
            n_edges=len(edges),
        )

    # -- feature aggregation -------------------------------------------------

    def _aggregate_features(
        self,
        adata: Any,
        patient_id: str,
        sample_id: str,
        tme_profile: Any | None,
        programs: Any | None,
        cnv_result: Any | None,
    ) -> PatientCellFeatures:
        """Aggregate cell-level data to patient-level summary."""
        features = PatientCellFeatures(
            patient_id=patient_id,
            sample_id=sample_id,
            n_cells=adata.n_obs,
        )

        # Cell-type fractions
        if "cell_type" in adata.obs.columns:
            ct_counts = Counter(adata.obs["cell_type"].values)
            total = sum(ct_counts.values()) or 1
            features.cell_type_fractions = {
                str(k): v / total for k, v in ct_counts.items()
            }

        # TME profile
        if tme_profile:
            features.tme_score = getattr(tme_profile, "tme_score", 0.0)
            features.immune_phenotype = getattr(tme_profile, "immune_phenotype", "unknown")
            features.exhaustion_score = getattr(tme_profile, "exhaustion_score", 0.0)
            features.cytotoxicity_score = getattr(tme_profile, "cytotoxicity_score", 0.0)

        # Programs
        if programs and hasattr(programs, "programs"):
            for prog in programs.programs[:self._top_n_programs]:
                features.program_scores[prog.program_id] = prog.usage_mean

        # CNV
        if cnv_result:
            features.n_clones = getattr(cnv_result, "n_clones", 0)

        # Heterogeneity from gene expression
        if "X_pca" in adata.obsm:
            from scipy.spatial.distance import pdist
            pca = adata.obsm["X_pca"]
            if pca.shape[0] > 10:
                dists = pdist(pca[:500], metric="euclidean")  # subsample
                features.heterogeneity_index = float(np.mean(dists))

        return features

    # -- cell-type nodes -----------------------------------------------------

    def _create_cell_type_nodes(
        self,
        features: PatientCellFeatures,
        sample_node_id: str,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        nodes: list[dict[str, Any]] = []
        edges: list[dict[str, Any]] = []

        for ct, frac in features.cell_type_fractions.items():
            if frac < self._min_ct_frac:
                continue
            ct_node_id = f"sc_ct:{features.patient_id}:{ct}"
            nodes.append({
                "node_id": ct_node_id,
                "node_type": "cell_type_composition",
                "label": f"{ct} ({frac:.1%})",
                "properties": {
                    "cell_type": ct,
                    "fraction": frac,
                    "patient_id": features.patient_id,
                },
            })
            edges.append({
                "source_id": sample_node_id,
                "target_id": ct_node_id,
                "edge_type": "has_cell_type",
                "properties": {"fraction": frac},
            })

        return nodes, edges

    # -- program nodes -------------------------------------------------------

    def _create_program_nodes(
        self,
        features: PatientCellFeatures,
        sample_node_id: str,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        nodes: list[dict[str, Any]] = []
        edges: list[dict[str, Any]] = []

        for prog_id, score in features.program_scores.items():
            if score < self._min_prog_score:
                continue
            prog_node_id = f"sc_prog:{features.patient_id}:{prog_id}"
            nodes.append({
                "node_id": prog_node_id,
                "node_type": "expression_program",
                "label": prog_id,
                "properties": {
                    "score": score,
                    "patient_id": features.patient_id,
                },
            })
            edges.append({
                "source_id": sample_node_id,
                "target_id": prog_node_id,
                "edge_type": "has_expression_program",
                "properties": {"score": score},
            })

        return nodes, edges

    # -- TME nodes -----------------------------------------------------------

    def _create_tme_nodes(
        self,
        features: PatientCellFeatures,
        sample_node_id: str,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        nodes: list[dict[str, Any]] = []
        edges: list[dict[str, Any]] = []

        tme_node_id = f"sc_tme:{features.patient_id}"
        nodes.append({
            "node_id": tme_node_id,
            "node_type": "tme_profile",
            "label": f"TME {features.immune_phenotype} ({features.tme_score:.2f})",
            "properties": {
                "tme_score": features.tme_score,
                "immune_phenotype": features.immune_phenotype,
                "exhaustion_score": features.exhaustion_score,
                "cytotoxicity_score": features.cytotoxicity_score,
                "heterogeneity": features.heterogeneity_index,
            },
        })
        edges.append({
            "source_id": sample_node_id,
            "target_id": tme_node_id,
            "edge_type": "has_tme_profile",
            "properties": {"source": "single_cell"},
        })

        return nodes, edges

    # -- CNV nodes -----------------------------------------------------------

    def _create_cnv_nodes(
        self,
        cnv_result: Any,
        sample_node_id: str,
        patient_id: str,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        nodes: list[dict[str, Any]] = []
        edges: list[dict[str, Any]] = []

        n_clones = getattr(cnv_result, "n_clones", 0)
        if n_clones == 0:
            return nodes, edges

        cnv_node_id = f"sc_cnv:{patient_id}"
        nodes.append({
            "node_id": cnv_node_id,
            "node_type": "cnv_profile",
            "label": f"CNV ({n_clones} clones)",
            "properties": {
                "n_clones": n_clones,
                "patient_id": patient_id,
            },
        })
        edges.append({
            "source_id": sample_node_id,
            "target_id": cnv_node_id,
            "edge_type": "has_cnv_profile",
            "properties": {"source": "infer_cnv"},
        })

        # Individual clone nodes
        if hasattr(cnv_result, "cell_profiles"):
            from collections import Counter
            clone_counts = Counter(p.clone_id for p in cnv_result.cell_profiles)
            for clone_id, count in clone_counts.most_common():
                clone_node_id = f"sc_clone:{patient_id}:{clone_id}"
                frac = count / max(len(cnv_result.cell_profiles), 1)
                nodes.append({
                    "node_id": clone_node_id,
                    "node_type": "tumor_clone",
                    "label": f"Clone {clone_id} ({frac:.1%})",
                    "properties": {
                        "clone_id": clone_id,
                        "n_cells": count,
                        "fraction": frac,
                    },
                })
                edges.append({
                    "source_id": cnv_node_id,
                    "target_id": clone_node_id,
                    "edge_type": "contains_clone",
                    "properties": {"fraction": frac},
                })

        return nodes, edges

    # -- batch bridging ------------------------------------------------------

    def bridge_multiple(
        self,
        datasets: list[tuple[Any, str, str]],
        disease_node_id: str | None = None,
    ) -> list[BridgeResult]:
        """Bridge multiple samples. Each tuple: (adata, patient_id, sample_id)."""
        results: list[BridgeResult] = []
        for adata, pid, sid in datasets:
            result = self.bridge(
                adata, patient_id=pid, sample_id=sid,
                disease_node_id=disease_node_id,
            )
            results.append(result)
        logger.info("Bridged %d samples to knowledge graph", len(results))
        return results

    # -- cross-patient comparison --------------------------------------------

    def compare_patients(
        self,
        results: list[BridgeResult],
    ) -> dict[str, Any]:
        """Compare patient-level features across multiple bridged results."""
        patients = [r.patient_features for r in results]
        comparison: dict[str, Any] = {
            "n_patients": len(patients),
            "tme_scores": [p.tme_score for p in patients],
            "phenotypes": Counter(p.immune_phenotype for p in patients),
            "mean_heterogeneity": float(np.mean([p.heterogeneity_index for p in patients])),
        }

        # Shared cell types
        all_cts: set[str] = set()
        for p in patients:
            all_cts.update(p.cell_type_fractions.keys())
        ct_matrix: dict[str, list[float]] = {}
        for ct in sorted(all_cts):
            ct_matrix[ct] = [p.cell_type_fractions.get(ct, 0.0) for p in patients]
        comparison["cell_type_matrix"] = ct_matrix

        return comparison
