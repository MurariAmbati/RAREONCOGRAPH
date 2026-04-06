"""
PreclinicalConnector: integrates cell-line, dependency, drug-response,
and proteomics data from DepMap / CCLE / PDC into the knowledge graph as
CellLine, Dependency, and Drug nodes with sensitivity / dependency edges.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from typing import Any

from rareoncograph.constants import DataSource, EdgeType, NodeType
from rareoncograph.types import CellLineInfo, GraphEdge, GraphNode

logger = logging.getLogger(__name__)


def _make_id(prefix: str, *parts: str) -> str:
    raw = ":".join(parts)
    h = hashlib.sha256(raw.encode()).hexdigest()[:16]
    return f"{prefix}_{h}"


@dataclass
class DependencyRecord:
    """Gene dependency score for a cell line."""
    cell_line_id: str
    gene_symbol: str
    score: float           # CERES / Chronos score (negative = dependency)
    source: DataSource = DataSource.DEPMAP
    properties: dict[str, Any] = field(default_factory=dict)


@dataclass
class DrugResponseRecord:
    """Drug response measurement for a cell line."""
    cell_line_id: str
    drug_name: str
    ic50: float | None = None
    auc: float | None = None
    ec50: float | None = None
    source: DataSource = DataSource.DEPMAP
    properties: dict[str, Any] = field(default_factory=dict)


@dataclass
class ProteomicsRecord:
    """Protein expression measurement for a cell line."""
    cell_line_id: str
    protein_id: str
    expression_value: float
    source: DataSource = DataSource.PDC
    properties: dict[str, Any] = field(default_factory=dict)


class PreclinicalConnector:
    """
    Builds the preclinical layer of the knowledge graph:
      - CellLine nodes from DepMap / CCLE
      - Dependency nodes and DEPENDS_ON edges
      - Drug nodes and drug-response edges (SENSITIVE_TO / RESISTANT_TO)
      - Protein expression edges
      - CellLine → Disease links for lineage mapping
    """

    def __init__(self, builder: Any) -> None:
        self._builder = builder
        self._cell_line_nodes: dict[str, str] = {}   # depmap_id → node_id
        self._drug_nodes: dict[str, str] = {}         # drug_name → node_id
        self._dependency_nodes: dict[str, str] = {}
        self._stats: dict[str, int] = {
            "cell_lines": 0,
            "dependencies": 0,
            "drug_responses": 0,
            "protein_links": 0,
            "lineage_links": 0,
        }

    # -- Cell-line node creation -----------------------------------------

    def add_cell_line(self, cell_line: CellLineInfo,
                      source: DataSource = DataSource.DEPMAP) -> str:
        """Create a CellLine node."""
        key = cell_line.depmap_id or cell_line.cell_line_name
        if key in self._cell_line_nodes:
            return self._cell_line_nodes[key]

        node_id = _make_id("CL", key)
        props: dict[str, Any] = {
            "cell_line_name": cell_line.cell_line_name,
        }
        if cell_line.depmap_id:
            props["depmap_id"] = cell_line.depmap_id
        if cell_line.ccle_name:
            props["ccle_name"] = cell_line.ccle_name
        if cell_line.lineage:
            props["lineage"] = cell_line.lineage
        if cell_line.lineage_subtype:
            props["lineage_subtype"] = cell_line.lineage_subtype
        if cell_line.primary_disease:
            props["primary_disease"] = cell_line.primary_disease
        if cell_line.sex:
            props["sex"] = cell_line.sex
        if cell_line.source:
            props["cell_source"] = cell_line.source

        node = GraphNode(
            node_id=node_id,
            node_type=NodeType.CELL_LINE,
            label=cell_line.cell_line_name,
            properties=props,
            sources=[source],
        )
        self._builder.add_node(node)
        self._cell_line_nodes[key] = node_id
        self._stats["cell_lines"] += 1
        return node_id

    def add_cell_lines_batch(self, cell_lines: list[CellLineInfo],
                             source: DataSource = DataSource.DEPMAP) -> list[str]:
        ids = [self.add_cell_line(cl, source) for cl in cell_lines]
        logger.info("Added %d cell line nodes", len(ids))
        return ids

    # -- Drug node creation ----------------------------------------------

    def add_drug(self, drug_name: str,
                 properties: dict[str, Any] | None = None,
                 source: DataSource = DataSource.DEPMAP) -> str:
        """Create a Drug node."""
        name_lower = drug_name.lower().strip()
        if name_lower in self._drug_nodes:
            return self._drug_nodes[name_lower]

        node_id = _make_id("DRG", name_lower)
        props = dict(properties or {})
        props["name"] = drug_name

        node = GraphNode(
            node_id=node_id,
            node_type=NodeType.DRUG,
            label=drug_name,
            properties=props,
            sources=[source],
        )
        self._builder.add_node(node)
        self._drug_nodes[name_lower] = node_id
        return node_id

    # -- Dependency edges ------------------------------------------------

    def add_dependency(self, record: DependencyRecord,
                       dependency_threshold: float = -0.5) -> str | None:
        """
        Add a gene dependency record. Creates a DEPENDS_ON edge from
        the cell line to a Dependency node if score < threshold.
        """
        cl_nid = self._cell_line_nodes.get(record.cell_line_id)
        if not cl_nid:
            return None

        dep_key = f"{record.cell_line_id}:{record.gene_symbol}"
        dep_node_id = _make_id("DEP", dep_key)

        if dep_key not in self._dependency_nodes:
            props: dict[str, Any] = {
                "gene_symbol": record.gene_symbol,
                "score": record.score,
            }
            props.update(record.properties)

            dep_node = GraphNode(
                node_id=dep_node_id,
                node_type=NodeType.DEPENDENCY,
                label=f"{record.gene_symbol} dependency ({record.cell_line_id})",
                properties=props,
                sources=[record.source],
            )
            self._builder.add_node(dep_node)
            self._dependency_nodes[dep_key] = dep_node_id

        # Create DEPENDS_ON edge if score indicates dependency
        is_dependent = record.score < dependency_threshold
        edge_type = EdgeType.DEPENDS_ON if is_dependent else EdgeType.ASSOCIATED_WITH
        weight = abs(record.score)

        edge = GraphEdge(
            edge_id=_make_id("E", cl_nid, "dep", dep_node_id),
            source_id=cl_nid,
            target_id=dep_node_id,
            edge_type=edge_type,
            weight=round(weight, 4),
            properties={
                "score": record.score,
                "is_dependent": is_dependent,
            },
            sources=[record.source],
        )
        self._builder.add_edge(edge)
        self._stats["dependencies"] += 1
        return dep_node_id

    def add_dependencies_batch(self, records: list[DependencyRecord],
                               threshold: float = -0.5) -> list[str]:
        ids = [self.add_dependency(r, threshold) for r in records]
        valid = [i for i in ids if i is not None]
        logger.info("Added %d dependency records (%d valid)", len(records), len(valid))
        return valid

    # -- Drug-response edges --------------------------------------------

    def add_drug_response(self, record: DrugResponseRecord,
                          sensitivity_threshold: float = 1.0) -> str | None:
        """
        Add a drug-response measurement and create SENSITIVE_TO or
        RESISTANT_TO edge based on IC50 / AUC threshold.
        """
        cl_nid = self._cell_line_nodes.get(record.cell_line_id)
        if not cl_nid:
            return None

        drug_nid = self.add_drug(record.drug_name, source=record.source)

        props: dict[str, Any] = dict(record.properties)
        if record.ic50 is not None:
            props["ic50"] = record.ic50
        if record.auc is not None:
            props["auc"] = record.auc
        if record.ec50 is not None:
            props["ec50"] = record.ec50

        # Determine sensitivity from IC50 (lower = more sensitive)
        if record.ic50 is not None:
            is_sensitive = record.ic50 < sensitivity_threshold
        elif record.auc is not None:
            is_sensitive = record.auc > 0.5  # Higher AUC = more sensitive
        else:
            is_sensitive = True

        edge_type = EdgeType.SENSITIVE_TO if is_sensitive else EdgeType.RESISTANT_TO
        weight = 1.0 / max(record.ic50, 0.001) if record.ic50 else record.auc or 0.5

        edge = GraphEdge(
            edge_id=_make_id("E", cl_nid, "drug_response", drug_nid),
            source_id=cl_nid,
            target_id=drug_nid,
            edge_type=edge_type,
            weight=round(min(weight, 10.0), 4),
            properties=props,
            sources=[record.source],
        )
        self._builder.add_edge(edge)
        self._stats["drug_responses"] += 1
        return drug_nid

    def add_drug_responses_batch(self, records: list[DrugResponseRecord],
                                 threshold: float = 1.0) -> int:
        count = 0
        for rec in records:
            if self.add_drug_response(rec, threshold):
                count += 1
        logger.info("Added %d drug response edges", count)
        return count

    # -- Protein expression edges ----------------------------------------

    def add_protein_expression(self, record: ProteomicsRecord,
                               protein_node_id: str | None = None) -> str | None:
        """Link a cell line to a protein expression value."""
        cl_nid = self._cell_line_nodes.get(record.cell_line_id)
        if not cl_nid:
            return None

        if not protein_node_id:
            protein_node_id = _make_id("PROT", record.protein_id)
            prot_exists = self._builder.get_node(protein_node_id)
            if not prot_exists:
                prot_node = GraphNode(
                    node_id=protein_node_id,
                    node_type=NodeType.PROTEIN,
                    label=record.protein_id,
                    properties={"protein_id": record.protein_id},
                    sources=[record.source],
                )
                self._builder.add_node(prot_node)

        edge = GraphEdge(
            edge_id=_make_id("E", cl_nid, "expresses", protein_node_id),
            source_id=cl_nid,
            target_id=protein_node_id,
            edge_type=EdgeType.EXPRESSES,
            weight=round(record.expression_value, 4),
            properties={
                "expression_value": record.expression_value,
                **record.properties,
            },
            sources=[record.source],
        )
        self._builder.add_edge(edge)
        self._stats["protein_links"] += 1
        return protein_node_id

    # -- Lineage ↔ Disease mapping ---------------------------------------

    def link_cell_line_to_disease(self, cell_line_key: str,
                                  disease_node_id: str,
                                  source: DataSource = DataSource.DEPMAP) -> str | None:
        """Link a cell line to the disease it models."""
        cl_nid = self._cell_line_nodes.get(cell_line_key)
        if not cl_nid:
            return None
        edge_id = _make_id("E", cl_nid, "models", disease_node_id)
        edge = GraphEdge(
            edge_id=edge_id,
            source_id=cl_nid,
            target_id=disease_node_id,
            edge_type=EdgeType.MODELS,
            weight=1.0,
            properties={"relation": "cell_line_models_disease"},
            sources=[source],
        )
        self._builder.add_edge(edge)
        self._stats["lineage_links"] += 1
        return edge_id

    def link_lineages_to_diseases(self, lineage_map: dict[str, str],
                                  source: DataSource = DataSource.DEPMAP) -> int:
        """Batch link cell lines to diseases using lineage mapping."""
        count = 0
        for cl_key, disease_nid in lineage_map.items():
            if self.link_cell_line_to_disease(cl_key, disease_nid, source):
                count += 1
        logger.info("Linked %d cell lines to diseases", count)
        return count

    # -- Statistics ------------------------------------------------------

    def statistics(self) -> dict[str, int]:
        return dict(self._stats)
