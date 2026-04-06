"""
GenomicConnector: builds the genomic sub-graph by creating Gene, Variant,
Fusion, CopyNumberEvent, and Pathway nodes, then wiring them to diseases
with HARBORS, ACTIVATES, SUPPRESSES, and PART_OF edges.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from typing import Any

from rareoncograph.constants import DataSource, EdgeType, NodeType
from rareoncograph.types import (
    CopyNumberEvent,
    FusionInfo,
    GeneInfo,
    GraphEdge,
    GraphNode,
    PathwayInfo,
    VariantInfo,
)

logger = logging.getLogger(__name__)


def _make_id(prefix: str, *parts: str) -> str:
    raw = ":".join(parts)
    h = hashlib.sha256(raw.encode()).hexdigest()[:16]
    return f"{prefix}_{h}"


class GenomicConnector:
    """
    Creates the genomic layer of the knowledge graph:
      - Gene nodes
      - Variant nodes (and links to genes via HARBORS)
      - Fusion nodes (and links to partner genes)
      - Copy-number event nodes
      - Pathway nodes (and links to genes via PART_OF)
      - Disease–Gene links (HARBORS)
      - Drug sensitivity/resistance edges
    """

    def __init__(self, builder: Any) -> None:
        self._builder = builder
        self._gene_nodes: dict[str, str] = {}      # symbol → node_id
        self._variant_nodes: dict[str, str] = {}    # hgvs → node_id
        self._fusion_nodes: dict[str, str] = {}
        self._pathway_nodes: dict[str, str] = {}

    # -- Gene nodes ------------------------------------------------------

    def add_gene(self, gene: GeneInfo, sources: list[DataSource] | None = None) -> str:
        """Add a gene node. Deduplicates by symbol."""
        if gene.symbol in self._gene_nodes:
            return self._gene_nodes[gene.symbol]

        node_id = _make_id("GEN", gene.symbol)
        props: dict[str, Any] = {"symbol": gene.symbol}
        if gene.entrez_id:
            props["entrez_id"] = gene.entrez_id
        if gene.ensembl_id:
            props["ensembl_id"] = gene.ensembl_id
        if gene.chromosome:
            props["chromosome"] = gene.chromosome
        if gene.gene_type:
            props["gene_type"] = gene.gene_type
        if gene.aliases:
            props["aliases"] = gene.aliases

        node = GraphNode(
            node_id=node_id,
            node_type=NodeType.GENE,
            label=gene.symbol,
            properties=props,
            sources=sources or [],
        )
        self._builder.add_node(node)
        self._gene_nodes[gene.symbol] = node_id
        return node_id

    def add_genes_batch(self, genes: list[GeneInfo],
                        sources: list[DataSource] | None = None) -> list[str]:
        ids = [self.add_gene(g, sources) for g in genes]
        logger.info("Added %d gene nodes", len(ids))
        return ids

    # -- Variant nodes ---------------------------------------------------

    def add_variant(self, variant: VariantInfo,
                    sources: list[DataSource] | None = None) -> str:
        key = variant.hgvs or f"{variant.gene_symbol}:{variant.variant_type}"
        if key in self._variant_nodes:
            return self._variant_nodes[key]

        node_id = _make_id("VAR", key)
        props: dict[str, Any] = {
            "gene_symbol": variant.gene_symbol,
            "variant_type": variant.variant_type,
        }
        if variant.hgvs:
            props["hgvs"] = variant.hgvs
        if variant.chromosome:
            props["chromosome"] = variant.chromosome
        if variant.position:
            props["position"] = variant.position
        if variant.allele_frequency is not None:
            props["allele_frequency"] = variant.allele_frequency
        if variant.clinical_significance:
            props["clinical_significance"] = variant.clinical_significance

        label = variant.hgvs or f"{variant.gene_symbol} {variant.variant_type}"
        node = GraphNode(
            node_id=node_id,
            node_type=NodeType.VARIANT,
            label=label,
            properties=props,
            sources=sources or [],
        )
        self._builder.add_node(node)
        self._variant_nodes[key] = node_id

        # Link variant → gene
        if variant.gene_symbol and variant.gene_symbol in self._gene_nodes:
            gene_id = self._gene_nodes[variant.gene_symbol]
            edge = GraphEdge(
                edge_id=_make_id("E", gene_id, "harbors", node_id),
                source_id=gene_id,
                target_id=node_id,
                edge_type=EdgeType.HARBORS,
                weight=1.0,
                properties={},
                sources=sources or [],
            )
            self._builder.add_edge(edge)

        return node_id

    def add_variants_batch(self, variants: list[VariantInfo],
                           sources: list[DataSource] | None = None) -> list[str]:
        ids = [self.add_variant(v, sources) for v in variants]
        logger.info("Added %d variant nodes", len(ids))
        return ids

    # -- Fusion nodes ----------------------------------------------------

    def add_fusion(self, fusion: FusionInfo,
                   sources: list[DataSource] | None = None) -> str:
        key = f"{fusion.gene5}::{fusion.gene3}"
        if key in self._fusion_nodes:
            return self._fusion_nodes[key]

        node_id = _make_id("FUS", key)
        props: dict[str, Any] = {
            "gene5": fusion.gene5,
            "gene3": fusion.gene3,
        }
        if fusion.breakpoint5:
            props["breakpoint5"] = fusion.breakpoint5
        if fusion.breakpoint3:
            props["breakpoint3"] = fusion.breakpoint3
        if fusion.frame:
            props["frame"] = fusion.frame

        node = GraphNode(
            node_id=node_id,
            node_type=NodeType.FUSION,
            label=f"{fusion.gene5}::{fusion.gene3}",
            properties=props,
            sources=sources or [],
        )
        self._builder.add_node(node)
        self._fusion_nodes[key] = node_id

        # Link fusion → partner genes
        for symbol in (fusion.gene5, fusion.gene3):
            if symbol and symbol in self._gene_nodes:
                gene_id = self._gene_nodes[symbol]
                edge = GraphEdge(
                    edge_id=_make_id("E", gene_id, "fuses", node_id),
                    source_id=gene_id,
                    target_id=node_id,
                    edge_type=EdgeType.FUSES_WITH,
                    weight=1.0,
                    properties={},
                    sources=sources or [],
                )
                self._builder.add_edge(edge)

        return node_id

    # -- Copy-number event nodes -----------------------------------------

    def add_copy_number_event(self, cne: CopyNumberEvent,
                              sources: list[DataSource] | None = None) -> str:
        key = f"{cne.gene_symbol}:{cne.event_type}"
        node_id = _make_id("CNE", key)
        props: dict[str, Any] = {
            "gene_symbol": cne.gene_symbol,
            "event_type": cne.event_type,
        }
        if cne.copy_number is not None:
            props["copy_number"] = cne.copy_number
        if cne.log2_ratio is not None:
            props["log2_ratio"] = cne.log2_ratio

        node = GraphNode(
            node_id=node_id,
            node_type=NodeType.COPY_NUMBER_EVENT,
            label=f"{cne.gene_symbol} {cne.event_type}",
            properties=props,
            sources=sources or [],
        )
        self._builder.add_node(node)

        # Link to gene
        if cne.gene_symbol in self._gene_nodes:
            gene_id = self._gene_nodes[cne.gene_symbol]
            self._builder.add_edge(GraphEdge(
                edge_id=_make_id("E", gene_id, "cne", node_id),
                source_id=gene_id,
                target_id=node_id,
                edge_type=EdgeType.HARBORS,
                weight=1.0,
                properties={"event_type": cne.event_type},
                sources=sources or [],
            ))

        return node_id

    # -- Pathway nodes ---------------------------------------------------

    def add_pathway(self, pathway: PathwayInfo,
                    sources: list[DataSource] | None = None) -> str:
        if pathway.pathway_id in self._pathway_nodes:
            return self._pathway_nodes[pathway.pathway_id]

        node_id = _make_id("PWY", pathway.pathway_id)
        props: dict[str, Any] = {"pathway_id": pathway.pathway_id}
        if pathway.source_db:
            props["source_db"] = pathway.source_db
        if pathway.url:
            props["url"] = pathway.url

        node = GraphNode(
            node_id=node_id,
            node_type=NodeType.PATHWAY,
            label=pathway.name,
            properties=props,
            sources=sources or [],
        )
        self._builder.add_node(node)
        self._pathway_nodes[pathway.pathway_id] = node_id
        return node_id

    def link_gene_to_pathway(self, gene_symbol: str, pathway_id: str,
                             sources: list[DataSource] | None = None) -> str | None:
        gene_nid = self._gene_nodes.get(gene_symbol)
        pwy_nid = self._pathway_nodes.get(pathway_id)
        if not gene_nid or not pwy_nid:
            return None
        edge_id = _make_id("E", gene_nid, "part_of", pwy_nid)
        edge = GraphEdge(
            edge_id=edge_id,
            source_id=gene_nid,
            target_id=pwy_nid,
            edge_type=EdgeType.PART_OF,
            weight=1.0,
            properties={},
            sources=sources or [],
        )
        self._builder.add_edge(edge)
        return edge_id

    # -- Disease ↔ Gene links -------------------------------------------

    def link_disease_to_gene(self, disease_node_id: str, gene_symbol: str,
                             weight: float = 1.0,
                             sources: list[DataSource] | None = None,
                             properties: dict[str, Any] | None = None) -> str | None:
        gene_nid = self._gene_nodes.get(gene_symbol)
        if not gene_nid:
            return None
        edge_id = _make_id("E", disease_node_id, "harbors", gene_nid)
        edge = GraphEdge(
            edge_id=edge_id,
            source_id=disease_node_id,
            target_id=gene_nid,
            edge_type=EdgeType.HARBORS,
            weight=weight,
            properties=properties or {},
            sources=sources or [],
        )
        self._builder.add_edge(edge)
        return edge_id

    # -- Drug sensitivity/resistance edges -------------------------------

    def link_variant_to_drug(self, variant_key: str, drug_node_id: str,
                             sensitivity: bool = True,
                             weight: float = 1.0,
                             sources: list[DataSource] | None = None) -> str | None:
        var_nid = self._variant_nodes.get(variant_key)
        if not var_nid:
            return None
        edge_type = EdgeType.SENSITIVE_TO if sensitivity else EdgeType.RESISTANT_TO
        edge_id = _make_id("E", var_nid, edge_type.value, drug_node_id)
        edge = GraphEdge(
            edge_id=edge_id,
            source_id=var_nid,
            target_id=drug_node_id,
            edge_type=edge_type,
            weight=weight,
            properties={"sensitivity": sensitivity},
            sources=sources or [],
        )
        self._builder.add_edge(edge)
        return edge_id

    # -- Statistics ------------------------------------------------------

    def statistics(self) -> dict[str, int]:
        return {
            "genes": len(self._gene_nodes),
            "variants": len(self._variant_nodes),
            "fusions": len(self._fusion_nodes),
            "pathways": len(self._pathway_nodes),
        }
