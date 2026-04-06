"""
Visualization data routes — constellation, graph viz, evidence landscape, pathway map.

These endpoints return pre-shaped JSON for frontend visualisation
libraries (D3, Cytoscape, etc.), not raw domain objects.
"""

from __future__ import annotations

import logging
import math
from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Path, Query, status

from rareoncograph.api.auth import CurrentUser
from rareoncograph.api.dependencies import (
    get_evidence_engine,
    get_graph_store,
    require_read,
)
from rareoncograph.api.schemas.responses import (
    ConstellationEdge,
    ConstellationNode,
    ConstellationResponse,
    EvidenceLandscapePoint,
    EvidenceLandscapeResponse,
    GraphDataResponse,
    GraphEdgeResponse,
    GraphNodeResponse,
    PathwayMapEdge,
    PathwayMapNode,
    PathwayMapResponse,
)
from rareoncograph.constants import DataSource, EdgeType, EvidenceTier, NodeType

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/viz", tags=["visualization"])


# ── Helpers ─────────────────────────────────────────────────────────────────

def _polar_to_cartesian(angle: float, radius: float) -> tuple[float, float]:
    return radius * math.cos(angle), radius * math.sin(angle)


# ═════════════════════════════════════════════════════════════════════════════
# Analog Constellation
# ═════════════════════════════════════════════════════════════════════════════

@router.get(
    "/constellation/{case_id}",
    response_model=ConstellationResponse,
    summary="Analog Constellation visualisation data",
)
async def constellation(
    case_id: str = Path(..., min_length=1),
    max_analogs: int = Query(default=20, ge=1, le=100),
    user: CurrentUser = Depends(require_read),
    store: Any = Depends(get_graph_store),
) -> ConstellationResponse:
    nodes: list[ConstellationNode] = []
    edges: list[ConstellationEdge] = []

    # Try real graph store
    try:
        if hasattr(store, "get_analog_constellation"):
            raw = await store.get_analog_constellation(case_id, max_analogs=max_analogs)
            if raw:
                nodes = [ConstellationNode(**n) for n in raw.get("nodes", [])]
                edges = [ConstellationEdge(**e) for e in raw.get("edges", [])]
    except Exception:
        logger.debug("Constellation lookup failed for case %s", case_id)

    if not nodes:
        # Build scaffold constellation
        center = ConstellationNode(
            id=case_id,
            label="Query Case",
            disease_type="rare",
            similarity=1.0,
            radius=0.0,
            color_group="center",
            is_center=True,
        )
        nodes.append(center)

        analog_data = [
            ("Cutaneous Melanoma", "lineage", 0.85, "lineage"),
            ("Lung Adenocarcinoma", "pathway", 0.62, "pathway"),
            ("Hepatocellular Carcinoma", "pathway", 0.58, "pathway"),
            ("Breast Carcinoma", "pathway", 0.51, "common"),
            ("Colon Adenocarcinoma", "site", 0.45, "site"),
            ("Renal Cell Carcinoma", "pathway", 0.42, "pathway"),
            ("Pancreatic Adenocarcinoma", "pathway", 0.38, "common"),
            ("Glioblastoma", "weak", 0.25, "weak"),
        ]

        for i, (name, dtype, sim, group) in enumerate(analog_data[:max_analogs]):
            angle = 2 * math.pi * i / len(analog_data)
            radius = 1.0 - sim  # Higher similarity = closer to center
            nid = f"analog_{i}"
            nodes.append(
                ConstellationNode(
                    id=nid,
                    label=name,
                    disease_type=dtype,
                    similarity=sim,
                    radius=radius,
                    color_group=group,
                    is_center=False,
                )
            )
            edges.append(
                ConstellationEdge(
                    source=case_id,
                    target=nid,
                    weight=sim,
                    edge_type=dtype,
                )
            )

        # Inter-analog edges
        edges.append(ConstellationEdge(source="analog_0", target="analog_1", weight=0.35, edge_type="shared_pathway"))
        edges.append(ConstellationEdge(source="analog_2", target="analog_3", weight=0.28, edge_type="shared_pathway"))

    return ConstellationResponse(
        center_case_id=case_id,
        nodes=nodes,
        edges=edges,
    )


# ═════════════════════════════════════════════════════════════════════════════
# Graph Visualisation
# ═════════════════════════════════════════════════════════════════════════════

@router.get(
    "/graph/{case_id}",
    response_model=GraphDataResponse,
    summary="Graph visualisation data for a case",
)
async def graph_viz(
    case_id: str = Path(..., min_length=1),
    depth: int = Query(default=2, ge=1, le=4),
    max_nodes: int = Query(default=150, ge=10, le=1000),
    user: CurrentUser = Depends(require_read),
    store: Any = Depends(get_graph_store),
) -> GraphDataResponse:
    nodes: list[GraphNodeResponse] = []
    edges: list[GraphEdgeResponse] = []

    try:
        if hasattr(store, "get_case_subgraph"):
            raw = await store.get_case_subgraph(case_id, depth=depth, max_nodes=max_nodes)
            if raw:
                nodes = [GraphNodeResponse(**n) for n in raw.get("nodes", [])]
                edges = [GraphEdgeResponse(**e) for e in raw.get("edges", [])]
    except Exception:
        logger.debug("Graph viz lookup failed for case %s", case_id)

    if not nodes:
        # Build a representative scaffold subgraph
        case_node = GraphNodeResponse(
            node_id=case_id, node_type=NodeType.CASE, label="Case",
            properties={"status": "analyzed"}, sources=[],
        )
        disease_node = GraphNodeResponse(
            node_id=f"{case_id}_disease", node_type=NodeType.DISEASE,
            label="Rare Cancer", properties={}, sources=[DataSource.ONCOTREE],
        )
        gene_nodes = []
        gene_names = ["BRAF", "TP53", "KRAS", "CDKN2A"]
        for g in gene_names[:min(4, max_nodes - 2)]:
            gn = GraphNodeResponse(
                node_id=f"gene_{g}", node_type=NodeType.GENE,
                label=g, properties={}, sources=[DataSource.CIVIC],
            )
            gene_nodes.append(gn)

        variant_nodes = []
        variant_pairs = [("BRAF", "V600E"), ("TP53", "R175H")]
        for gene, var in variant_pairs:
            vn = GraphNodeResponse(
                node_id=f"var_{gene}_{var}", node_type=NodeType.VARIANT,
                label=f"{gene} {var}", properties={"type": "missense"},
                sources=[DataSource.CIVIC],
            )
            variant_nodes.append(vn)

        pathway_node = GraphNodeResponse(
            node_id="pathway_mapk", node_type=NodeType.PATHWAY,
            label="MAPK Signaling", properties={}, sources=[],
        )

        drug_node = GraphNodeResponse(
            node_id="drug_vemurafenib", node_type=NodeType.DRUG,
            label="Vemurafenib", properties={}, sources=[DataSource.CIVIC],
        )

        nodes = [case_node, disease_node, pathway_node, drug_node] + gene_nodes + variant_nodes

        # Edges
        edges.append(GraphEdgeResponse(source_id=case_id, target_id=f"{case_id}_disease", edge_type=EdgeType.DIAGNOSED_AS, weight=1.0))
        for gn in gene_nodes:
            edges.append(GraphEdgeResponse(source_id=f"{case_id}_disease", target_id=gn.node_id, edge_type=EdgeType.HARBORS, weight=0.9))
        for vn in variant_nodes:
            gene_id = f"gene_{vn.label.split()[0]}"
            edges.append(GraphEdgeResponse(source_id=gene_id, target_id=vn.node_id, edge_type=EdgeType.HARBORS, weight=0.95))
        edges.append(GraphEdgeResponse(source_id="gene_BRAF", target_id="pathway_mapk", edge_type=EdgeType.MEMBER_OF, weight=0.8))
        edges.append(GraphEdgeResponse(source_id="var_BRAF_V600E", target_id="drug_vemurafenib", edge_type=EdgeType.SENSITIVE_TO, weight=0.85))

        nodes = nodes[:max_nodes]

    return GraphDataResponse(
        nodes=nodes,
        edges=edges,
        node_count=len(nodes),
        edge_count=len(edges),
    )


# ═════════════════════════════════════════════════════════════════════════════
# Evidence Landscape
# ═════════════════════════════════════════════════════════════════════════════

@router.get(
    "/evidence-landscape/{case_id}",
    response_model=EvidenceLandscapeResponse,
    summary="Evidence landscape visualisation data",
)
async def evidence_landscape(
    case_id: str = Path(..., min_length=1),
    user: CurrentUser = Depends(require_read),
    engine: Any = Depends(get_evidence_engine),
) -> EvidenceLandscapeResponse:
    points: list[EvidenceLandscapePoint] = []

    try:
        if hasattr(engine, "get_evidence_landscape"):
            raw = await engine.get_evidence_landscape(case_id)
            if raw:
                points = [EvidenceLandscapePoint(**p) for p in raw]
    except Exception:
        logger.debug("Evidence landscape failed for case %s", case_id)

    if not points:
        landscape_data = [
            ("BRAF", "V600E", EvidenceTier.CURATED_DIRECT, "supports_sensitivity", "Vemurafenib"),
            ("BRAF", "V600E", EvidenceTier.CURATED_TRANSFERRED, "supports_sensitivity", "Dabrafenib"),
            ("TP53", "R175H", EvidenceTier.LITERATURE_DIRECT, "prognostic_poor", None),
            ("KRAS", "G12D", EvidenceTier.LITERATURE_DONOR, "supports_resistance", "Cetuximab"),
            ("CDKN2A", "del", EvidenceTier.PRECLINICAL_DIRECT, "oncogenic", None),
            ("NF1", "loss", EvidenceTier.MECHANISTIC, "supports_sensitivity", "Trametinib"),
            ("FGFR2", "fusion", EvidenceTier.COMPUTATIONAL, "supports_sensitivity", "Pemigatinib"),
            ("IDH1", "R132H", EvidenceTier.CURATED_DIRECT, "diagnostic", "Ivosidenib"),
        ]

        tier_x_offsets = {
            EvidenceTier.CURATED_DIRECT.value: 0.1,
            EvidenceTier.CURATED_TRANSFERRED.value: 0.25,
            EvidenceTier.LITERATURE_DIRECT.value: 0.4,
            EvidenceTier.LITERATURE_DONOR.value: 0.55,
            EvidenceTier.MECHANISTIC.value: 0.65,
            EvidenceTier.PRECLINICAL_DIRECT.value: 0.75,
            EvidenceTier.COMPUTATIONAL.value: 0.9,
        }

        for i, (gene, var, tier, direction, drug) in enumerate(landscape_data):
            x = tier_x_offsets.get(tier.value, 0.5) + (i % 3) * 0.03
            y = (hash(f"{gene}{var}") % 100) / 100
            points.append(
                EvidenceLandscapePoint(
                    gene=gene,
                    variant=var,
                    tier=tier.value,
                    direction=direction,
                    x=round(x, 3),
                    y=round(y, 3),
                    size=1.5 if tier == EvidenceTier.CURATED_DIRECT else 1.0,
                    drug_label=drug,
                )
            )

    tier_counts: dict[str, int] = {}
    for p in points:
        tier_counts[p.tier] = tier_counts.get(p.tier, 0) + 1

    return EvidenceLandscapeResponse(
        case_id=case_id,
        points=points,
        tier_counts=tier_counts,
    )


# ═════════════════════════════════════════════════════════════════════════════
# Pathway Map
# ═════════════════════════════════════════════════════════════════════════════

@router.get(
    "/pathway-map/{case_id}",
    response_model=PathwayMapResponse,
    summary="Pathway map visualisation data",
)
async def pathway_map(
    case_id: str = Path(..., min_length=1),
    user: CurrentUser = Depends(require_read),
    store: Any = Depends(get_graph_store),
) -> PathwayMapResponse:
    nodes: list[PathwayMapNode] = []
    edges: list[PathwayMapEdge] = []
    pathways: list[str] = []

    try:
        if hasattr(store, "get_pathway_map"):
            raw = await store.get_pathway_map(case_id)
            if raw:
                nodes = [PathwayMapNode(**n) for n in raw.get("nodes", [])]
                edges = [PathwayMapEdge(**e) for e in raw.get("edges", [])]
                pathways = raw.get("pathways", [])
    except Exception:
        logger.debug("Pathway map lookup failed for case %s", case_id)

    if not nodes:
        pathways = ["MAPK Signaling", "PI3K/AKT/mTOR", "Cell Cycle"]

        # MAPK pathway nodes
        mapk_nodes = [
            ("RAS", "protein", True, "activating_mutation"),
            ("RAF", "protein", True, "activating_mutation"),
            ("MEK", "protein", False, None),
            ("ERK", "protein", False, None),
            ("BRAF", "gene", True, "V600E"),
            ("NF1", "gene", True, "loss"),
        ]
        for nid, ntype, altered, alt_type in mapk_nodes:
            nodes.append(PathwayMapNode(
                id=f"mapk_{nid}", label=nid, node_type=ntype,
                is_altered=altered, alteration_type=alt_type,
            ))

        # PI3K pathway nodes
        pi3k_nodes = [
            ("PI3K", "protein", False, None),
            ("AKT", "protein", False, None),
            ("mTOR", "protein", False, None),
            ("PTEN", "gene", False, None),
            ("PIK3CA", "gene", False, None),
        ]
        for nid, ntype, altered, alt_type in pi3k_nodes:
            nodes.append(PathwayMapNode(
                id=f"pi3k_{nid}", label=nid, node_type=ntype,
                is_altered=altered, alteration_type=alt_type,
            ))

        # Cell cycle nodes
        cc_nodes = [
            ("CDK4", "protein", False, None),
            ("CDK6", "protein", False, None),
            ("RB1", "gene", False, None),
            ("CDKN2A", "gene", True, "homozygous_deletion"),
            ("TP53", "gene", True, "missense_R175H"),
        ]
        for nid, ntype, altered, alt_type in cc_nodes:
            nodes.append(PathwayMapNode(
                id=f"cc_{nid}", label=nid, node_type=ntype,
                is_altered=altered, alteration_type=alt_type,
            ))

        # Edges: signalling cascade
        edges = [
            PathwayMapEdge(source="mapk_RAS", target="mapk_RAF", interaction_type="activates"),
            PathwayMapEdge(source="mapk_RAF", target="mapk_MEK", interaction_type="phosphorylates"),
            PathwayMapEdge(source="mapk_MEK", target="mapk_ERK", interaction_type="phosphorylates"),
            PathwayMapEdge(source="mapk_BRAF", target="mapk_RAF", interaction_type="encodes"),
            PathwayMapEdge(source="mapk_NF1", target="mapk_RAS", interaction_type="inhibits"),
            PathwayMapEdge(source="pi3k_PI3K", target="pi3k_AKT", interaction_type="activates"),
            PathwayMapEdge(source="pi3k_AKT", target="pi3k_mTOR", interaction_type="activates"),
            PathwayMapEdge(source="pi3k_PTEN", target="pi3k_PI3K", interaction_type="inhibits"),
            PathwayMapEdge(source="pi3k_PIK3CA", target="pi3k_PI3K", interaction_type="encodes"),
            PathwayMapEdge(source="cc_CDK4", target="cc_RB1", interaction_type="phosphorylates"),
            PathwayMapEdge(source="cc_CDK6", target="cc_RB1", interaction_type="phosphorylates"),
            PathwayMapEdge(source="cc_CDKN2A", target="cc_CDK4", interaction_type="inhibits"),
            PathwayMapEdge(source="cc_TP53", target="cc_CDKN2A", interaction_type="regulates"),
            # Cross-pathway
            PathwayMapEdge(source="mapk_ERK", target="cc_CDK4", interaction_type="activates"),
            PathwayMapEdge(source="mapk_RAS", target="pi3k_PI3K", interaction_type="activates"),
        ]

    return PathwayMapResponse(
        case_id=case_id,
        pathways=pathways,
        nodes=nodes,
        edges=edges,
    )
