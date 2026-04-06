"""
GraphProjector — project a patient case onto the RareOncoGraph knowledge graph.

Creates a CASE node, links it to DISEASE / GENE / VARIANT / PATHWAY / DRUG
nodes, computes a neighbourhood embedding, and exposes the graph context for
downstream transfer reasoning.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Any, Optional, Sequence

import numpy as np

from rareoncograph.constants import DataSource, EdgeType, NodeType
from rareoncograph.exceptions import (
    CaseMapperError,
    GraphError,
    MissingRequiredFieldError,
    NodeNotFoundError,
)
from rareoncograph.types import (
    CaseNode,
    ConfidenceScore,
    DiseaseIdentity,
    EmbeddingVector,
    GeneSymbol,
    GraphEdge,
    GraphNode,
    NodeId,
)
from rareoncograph.case_mapper.case_model import CaseModel
from rareoncograph.case_mapper.biomarker_extractor import BiomarkerExtractor, BiomarkerResult
from rareoncograph.case_mapper.utils import normalize_gene_symbol

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Age-group label helpers
# ---------------------------------------------------------------------------

_AGE_GROUPS = [
    (0, 4, "0-4"),
    (5, 9, "5-9"),
    (10, 14, "10-14"),
    (15, 19, "15-19"),
    (20, 29, "20-29"),
    (30, 39, "30-39"),
    (40, 49, "40-49"),
    (50, 59, "50-59"),
    (60, 69, "60-69"),
    (70, 79, "70-79"),
    (80, 120, "80+"),
]


def _age_to_group_label(age: Optional[int]) -> Optional[str]:
    if age is None:
        return None
    for lo, hi, label in _AGE_GROUPS:
        if lo <= age <= hi:
            return label
    return None


# ---------------------------------------------------------------------------
# GraphProjector
# ---------------------------------------------------------------------------

class GraphProjector:
    """Project a CaseModel onto the knowledge graph.

    Steps:
    1. Create (or find) a ``CASE`` node in the graph.
    2. Link to the resolved ``DISEASE`` node via ``DIAGNOSED_AS``.
    3. Link to ``GENE`` / ``VARIANT`` nodes via ``HARBORS``.
    4. Link to ``PATHWAY`` nodes via ``MEMBER_OF``.
    5. Link to ``AGE_GROUP`` node via ``IN_AGE_GROUP``.
    6. Link to ``DRUG`` nodes via ``HAS_TREATMENT``.
    7. Add ``MISSING_DATA`` edges for absent fields.
    8. Compute a neighbourhood embedding for the case.

    Args:
        graph_builder: A GraphBuilder instance.
        biomarker_extractor: Optional BiomarkerExtractor for enrichment.
    """

    def __init__(
        self,
        graph_builder: Any,  # graph_builder.builder.GraphBuilder
        biomarker_extractor: Optional[BiomarkerExtractor] = None,
        *,
        embedding_dim: int = 128,
        neighbourhood_hops: int = 2,
    ) -> None:
        self._graph = graph_builder
        self._biomarker_extractor = biomarker_extractor or BiomarkerExtractor()
        self._embedding_dim = embedding_dim
        self._neighbourhood_hops = neighbourhood_hops

    # ------------------------------------------------------------------
    # Core projection
    # ------------------------------------------------------------------

    def project(self, case: CaseModel) -> CaseNode:
        """Project a CaseModel onto the graph and return the CaseNode.

        Creates all necessary nodes/edges in the graph builder.
        """
        # 1. Case node
        case_node_id = self._add_case_node(case)

        # 2. Disease edge
        disease_node_id = self._link_disease(case, case_node_id)

        # 3. Molecular nodes + edges
        biomarker_ids = self._link_molecular(case, case_node_id)

        # 4. Pathway edges
        pathway_ids = self._link_pathways(case, case_node_id)

        # 5. Age group
        age_group_id = self._link_age_group(case, case_node_id)

        # 6. Treatment nodes
        treatment_ids = self._link_treatments(case, case_node_id)

        # 7. Site
        site_id = self._link_anatomical_site(case, case_node_id)

        # 8. Missing data flags
        missing = self._add_missing_data_flags(case, case_node_id)

        # 9. Neighbourhood embedding
        embedding = self._compute_neighbourhood_embedding(case_node_id)

        # Build CaseNode
        age_label = _age_to_group_label(case.clinical.age_at_diagnosis)
        return CaseNode(
            case_input=self._case_to_input(case),
            resolved_disease=case.resolved_disease,
            resolved_site=case.clinical.anatomical_site,
            age_group=age_label,
            biomarker_nodes=biomarker_ids,
            pathway_nodes=pathway_ids,
            expression_nodes=list(case.molecular.expression_programs),
            treatment_nodes=treatment_ids,
            missing_data_flags=missing,
            embedding=embedding,
        )

    # ------------------------------------------------------------------
    # Node / edge creation helpers
    # ------------------------------------------------------------------

    def _add_case_node(self, case: CaseModel) -> str:
        """Create (or retrieve) the CASE node for this case."""
        props: dict[str, Any] = {
            "case_id": case.case_id,
            "completeness": round(case.completeness_score(), 4),
            "content_hash": case.content_hash(),
        }
        if case.source:
            props["source"] = case.source.value
        sources = [case.source] if case.source else []
        return self._graph.add_node(
            NodeType.CASE, case.case_id, properties=props, sources=sources,
        )

    def _link_disease(self, case: CaseModel, case_node_id: str) -> Optional[str]:
        """Link case to disease node."""
        disease = case.resolved_disease
        if not disease:
            return None

        disease_label = disease.primary_name
        disease_id = f"disease:{disease.oncotree_code or disease.ncit_code or disease.primary_name}"
        props: dict[str, Any] = {"primary_name": disease.primary_name}
        if disease.oncotree_code:
            props["oncotree_code"] = disease.oncotree_code
        if disease.ncit_code:
            props["ncit_code"] = disease.ncit_code
        if disease.orphacode:
            props["orphacode"] = disease.orphacode
        if disease.is_rare:
            props["is_rare"] = True
        if disease.is_pediatric:
            props["is_pediatric"] = True

        disease_node_id = self._graph.add_node(
            NodeType.DISEASE, disease_label, properties=props,
        )
        self._graph.add_edge(
            case_node_id, disease_node_id, EdgeType.DIAGNOSED_AS,
            properties={"confidence": 1.0},
        )
        return disease_node_id

    def _link_molecular(self, case: CaseModel, case_node_id: str) -> list[str]:
        """Link case to gene, variant, and fusion nodes."""
        biomarker_ids: list[str] = []

        # Mutations
        for mut in case.molecular.mutations:
            gene = normalize_gene_symbol(mut.gene)
            gene_nid = self._graph.add_node(
                NodeType.GENE, gene,
                properties={"symbol": gene, "is_oncogene": False, "is_tumor_suppressor": False},
            )
            variant_label = f"{gene} {mut.hgvs_protein or mut.variant_type or mut.name}"
            variant_nid = self._graph.add_node(
                NodeType.VARIANT, variant_label,
                properties={
                    "gene": gene,
                    "hgvs_protein": mut.hgvs_protein or "",
                    "variant_type": mut.variant_type,
                },
            )
            self._graph.add_edge(case_node_id, variant_nid, EdgeType.HARBORS)
            self._graph.add_edge(variant_nid, gene_nid, EdgeType.MEMBER_OF)
            biomarker_ids.append(variant_nid)

        # Fusions
        for fus in case.molecular.fusions:
            gene5 = normalize_gene_symbol(fus.gene_5prime)
            gene3 = normalize_gene_symbol(fus.gene_3prime)
            fusion_label = f"{gene5}--{gene3}"
            fusion_nid = self._graph.add_node(
                NodeType.FUSION, fusion_label,
                properties={"gene_5prime": gene5, "gene_3prime": gene3, "fusion_type": fus.fusion_type},
            )
            self._graph.add_edge(case_node_id, fusion_nid, EdgeType.HARBORS)
            biomarker_ids.append(fusion_nid)

            for gene in (gene5, gene3):
                gene_nid = self._graph.add_node(NodeType.GENE, gene, properties={"symbol": gene})
                self._graph.add_edge(fusion_nid, gene_nid, EdgeType.FUSES_WITH)

        # Copy number events
        for cn in case.molecular.copy_number_events:
            gene = normalize_gene_symbol(cn.gene)
            cn_label = f"{gene} {cn.event_type}"
            cn_nid = self._graph.add_node(
                NodeType.COPY_NUMBER_EVENT, cn_label,
                properties={"gene": gene, "event_type": cn.event_type, "copy_number": cn.copy_number},
            )
            edge_type = EdgeType.AMPLIFIES if cn.event_type in ("amplification", "gain") else EdgeType.DELETES
            self._graph.add_edge(case_node_id, cn_nid, edge_type)
            biomarker_ids.append(cn_nid)

        # TMB / MSI as biomarker attributes on the case node
        if case.molecular.msi_status:
            props = {"msi_status": case.molecular.msi_status}
            self._graph.add_edge(
                case_node_id, case_node_id, EdgeType.HAS_BIOMARKER,
                properties=props,
            )
        if case.molecular.tmb is not None:
            props = {"tmb": case.molecular.tmb}
            self._graph.add_edge(
                case_node_id, case_node_id, EdgeType.HAS_BIOMARKER,
                properties=props,
            )

        return biomarker_ids

    def _link_pathways(self, case: CaseModel, case_node_id: str) -> list[str]:
        """Link case to pathway nodes via activated pathways."""
        biomarkers = self._biomarker_extractor.extract(
            mutations=case.molecular.mutations,
            fusions=case.molecular.fusions,
            copy_number_events=case.molecular.copy_number_events,
        )
        pathway_ids: list[str] = []
        for bm in biomarkers:
            if bm.category == "signature" and bm.status in ("activated", "single_hit"):
                pathway_name = bm.name.replace("Pathway:", "")
                pw_nid = self._graph.add_node(
                    NodeType.PATHWAY, pathway_name,
                    properties={"name": pathway_name, "hit_fraction": bm.value},
                )
                self._graph.add_edge(case_node_id, pw_nid, EdgeType.MEMBER_OF)
                pathway_ids.append(pw_nid)
        return pathway_ids

    def _link_age_group(self, case: CaseModel, case_node_id: str) -> Optional[str]:
        """Link case to an AGE_GROUP node."""
        label = _age_to_group_label(case.clinical.age_at_diagnosis)
        if not label:
            return None
        ag_nid = self._graph.add_node(NodeType.AGE_GROUP, label, properties={"range": label})
        self._graph.add_edge(case_node_id, ag_nid, EdgeType.IN_AGE_GROUP)
        return ag_nid

    def _link_treatments(self, case: CaseModel, case_node_id: str) -> list[str]:
        """Link case to DRUG / TREATMENT_CONTEXT nodes."""
        ids: list[str] = []
        for tx in case.treatments:
            drug_nid = self._graph.add_node(
                NodeType.DRUG, tx.name,
                properties={"category": tx.category, "is_current": tx.is_current},
            )
            self._graph.add_edge(case_node_id, drug_nid, EdgeType.TREATED_WITH)
            ids.append(drug_nid)
        return ids

    def _link_anatomical_site(self, case: CaseModel, case_node_id: str) -> Optional[str]:
        """Link case to an ANATOMICAL_SITE node."""
        site = case.clinical.anatomical_site
        if not site:
            return None
        site_nid = self._graph.add_node(
            NodeType.ANATOMICAL_SITE, site,
            properties={"site": site, "code": case.clinical.site_code or ""},
        )
        self._graph.add_edge(case_node_id, site_nid, EdgeType.LOCATED_AT)
        return site_nid

    def _add_missing_data_flags(self, case: CaseModel, case_node_id: str) -> list[str]:
        """Add MISSING_DATA edges for fields we don't have."""
        missing_fields = case.missing_fields()
        for field_name in missing_fields:
            self._graph.add_edge(
                case_node_id, case_node_id, EdgeType.MISSING_DATA,
                properties={"field": field_name},
            )
        return missing_fields

    # ------------------------------------------------------------------
    # Neighbourhood embedding
    # ------------------------------------------------------------------

    def _compute_neighbourhood_embedding(self, case_node_id: str) -> Optional[EmbeddingVector]:
        """Compute a neighbourhood embedding by averaging connected node embeddings.

        Performs a BFS up to ``neighbourhood_hops`` hops and averages all
        encountered node embeddings.  Falls back to a zero vector when no
        embeddings are available.
        """
        visited: set[str] = set()
        frontier: set[str] = {case_node_id}
        embedding_acc = np.zeros(self._embedding_dim, dtype=np.float64)
        count = 0

        for _ in range(self._neighbourhood_hops):
            next_frontier: set[str] = set()
            for nid in frontier:
                if nid in visited:
                    continue
                visited.add(nid)
                node = self._graph._nodes.get(nid)
                if node and node.embedding:
                    emb = np.array(node.embedding[:self._embedding_dim])
                    if emb.shape[0] < self._embedding_dim:
                        emb = np.pad(emb, (0, self._embedding_dim - emb.shape[0]))
                    embedding_acc += emb
                    count += 1
                # Find neighbours
                for ek, edge in self._graph._edges.items():
                    if edge.source_id == nid and edge.target_id not in visited:
                        next_frontier.add(edge.target_id)
                    elif edge.target_id == nid and edge.source_id not in visited:
                        next_frontier.add(edge.source_id)
            frontier = next_frontier

        if count > 0:
            embedding_acc /= count
            return embedding_acc.tolist()
        return [0.0] * self._embedding_dim

    # ------------------------------------------------------------------
    # Context retrieval
    # ------------------------------------------------------------------

    def get_graph_context(self, case_node_id: str, max_nodes: int = 100) -> dict[str, Any]:
        """Return the subgraph context surrounding a projected case.

        Returns dict with 'nodes', 'edges', 'disease', 'genes', 'pathways'.
        """
        visited: set[str] = set()
        frontier: set[str] = {case_node_id}
        nodes: list[dict[str, Any]] = []
        edges: list[dict[str, Any]] = []
        disease_nodes: list[str] = []
        gene_nodes: list[str] = []
        pathway_nodes: list[str] = []

        for _ in range(self._neighbourhood_hops):
            next_frontier: set[str] = set()
            for nid in frontier:
                if nid in visited or len(nodes) >= max_nodes:
                    continue
                visited.add(nid)
                node = self._graph._nodes.get(nid)
                if node:
                    nodes.append({
                        "node_id": node.node_id,
                        "type": node.node_type.value,
                        "label": node.label,
                    })
                    if node.node_type == NodeType.DISEASE:
                        disease_nodes.append(node.label)
                    elif node.node_type == NodeType.GENE:
                        gene_nodes.append(node.label)
                    elif node.node_type == NodeType.PATHWAY:
                        pathway_nodes.append(node.label)

                for ek, edge in self._graph._edges.items():
                    if edge.source_id == nid and edge.target_id not in visited:
                        next_frontier.add(edge.target_id)
                        edges.append({
                            "source": edge.source_id,
                            "target": edge.target_id,
                            "type": edge.edge_type.value,
                        })
                    elif edge.target_id == nid and edge.source_id not in visited:
                        next_frontier.add(edge.source_id)
                        edges.append({
                            "source": edge.source_id,
                            "target": edge.target_id,
                            "type": edge.edge_type.value,
                        })
            frontier = next_frontier

        return {
            "case_node_id": case_node_id,
            "n_nodes": len(nodes),
            "n_edges": len(edges),
            "nodes": nodes,
            "edges": edges,
            "diseases": disease_nodes,
            "genes": gene_nodes,
            "pathways": pathway_nodes,
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _case_to_input(case: CaseModel) -> Any:
        """Convert CaseModel fields back to a CaseInput for CaseNode storage."""
        from rareoncograph.types import CaseInput
        return CaseInput(
            case_id=case.case_id,
            diagnosis=case.raw_diagnosis,
            diagnosis_code=case.raw_diagnosis_code,
            ontology_source=case.ontology_source,
            histology=case.clinical.histology,
            histology_code=case.clinical.histology_code,
            anatomical_site=case.clinical.anatomical_site,
            site_code=case.clinical.site_code,
            age_at_diagnosis=case.clinical.age_at_diagnosis,
            sex=case.clinical.sex,
            stage=case.clinical.stage,
            grade=case.clinical.grade,
            mutations=list(case.molecular.mutations),
            fusions=list(case.molecular.fusions),
            copy_number_events=list(case.molecular.copy_number_events),
            expression_programs=list(case.molecular.expression_programs),
            tmb=case.molecular.tmb,
            msi_status=case.molecular.msi_status,
            prior_treatments=[t.name for t in case.treatments if not t.is_current],
            current_treatment=next((t.name for t in case.treatments if t.is_current), None),
            pathology_features=list(case.clinical.pathology_features),
            source=case.source,
            is_pediatric=case.clinical.is_pediatric,
            notes=case.notes,
        )
