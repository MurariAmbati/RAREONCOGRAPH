"""
LiteratureConnector: ingests PubMed, Europe PMC, and LitVar data
into the knowledge graph as Paper nodes, citation edges, annotation
edges, and text-mined co-occurrence edges.
"""

from __future__ import annotations

import hashlib
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from rareoncograph.constants import DataSource, EdgeType, NodeType
from rareoncograph.types import GraphEdge, GraphNode, PaperReference

logger = logging.getLogger(__name__)


def _make_id(prefix: str, *parts: str) -> str:
    raw = ":".join(parts)
    h = hashlib.sha256(raw.encode()).hexdigest()[:16]
    return f"{prefix}_{h}"


@dataclass
class AnnotationRecord:
    """An annotation linking a paper to a biomedical entity."""
    paper_pmid: str
    entity_type: str       # "disease", "gene", "variant", "drug"
    entity_id: str
    mention_count: int = 1
    section: str | None = None
    confidence: float = 1.0


class LiteratureConnector:
    """
    Builds the literature layer of the knowledge graph:
      - Paper nodes from PubMed / Europe PMC
      - CITED_IN edges between evidence statements and papers
      - Text-mined annotation edges (paper → entity)
      - Co-occurrence edges between entities mentioned in the same paper
    """

    def __init__(self, builder: Any) -> None:
        self._builder = builder
        self._paper_nodes: dict[str, str] = {}    # pmid → node_id
        self._paper_entities: dict[str, list[tuple[str, str]]] = defaultdict(list)
        self._stats: dict[str, int] = {
            "papers": 0,
            "annotations": 0,
            "citations": 0,
            "cooccurrences": 0,
        }

    # -- Paper node creation ---------------------------------------------

    def add_paper(self, paper: PaperReference,
                  source: DataSource = DataSource.PUBMED) -> str:
        """Create a Paper node from a PaperReference."""
        pmid = paper.pmid or paper.doi or ""
        if pmid in self._paper_nodes:
            return self._paper_nodes[pmid]

        node_id = _make_id("PAP", pmid)
        props: dict[str, Any] = {}
        if paper.pmid:
            props["pmid"] = paper.pmid
        if paper.doi:
            props["doi"] = paper.doi
        if paper.journal:
            props["journal"] = paper.journal
        if paper.year:
            props["year"] = paper.year
        if paper.authors:
            props["authors"] = paper.authors[:10]  # first 10 authors
        if paper.citation_count is not None:
            props["citation_count"] = paper.citation_count

        label = paper.title or f"PMID:{pmid}"
        node = GraphNode(
            node_id=node_id,
            node_type=NodeType.PAPER,
            label=label[:300],
            properties=props,
            sources=[source],
        )
        self._builder.add_node(node)
        self._paper_nodes[pmid] = node_id
        self._stats["papers"] += 1
        return node_id

    def add_papers_batch(self, papers: list[PaperReference],
                         source: DataSource = DataSource.PUBMED) -> list[str]:
        ids = [self.add_paper(p, source) for p in papers]
        logger.info("Added %d paper nodes", len(ids))
        return ids

    # -- Citation edges --------------------------------------------------

    def link_evidence_to_paper(self, evidence_node_id: str, pmid: str,
                               source: DataSource = DataSource.PUBMED) -> str | None:
        """Create a CITED_IN edge from evidence statement to paper."""
        paper_nid = self._paper_nodes.get(pmid)
        if not paper_nid:
            # Auto-create minimal paper node
            paper_nid = _make_id("PAP", pmid)
            node = GraphNode(
                node_id=paper_nid,
                node_type=NodeType.PAPER,
                label=f"PMID:{pmid}",
                properties={"pmid": pmid},
                sources=[source],
            )
            self._builder.add_node(node)
            self._paper_nodes[pmid] = paper_nid
            self._stats["papers"] += 1

        edge_id = _make_id("E", evidence_node_id, "cited", paper_nid)
        edge = GraphEdge(
            edge_id=edge_id,
            source_id=evidence_node_id,
            target_id=paper_nid,
            edge_type=EdgeType.CITED_IN,
            weight=1.0,
            properties={},
            sources=[source],
        )
        self._builder.add_edge(edge)
        self._stats["citations"] += 1
        return edge_id

    # -- Annotation edges ------------------------------------------------

    def add_annotation(self, annotation: AnnotationRecord,
                       entity_node_id: str,
                       source: DataSource = DataSource.EUROPE_PMC) -> str | None:
        """Link a paper to an annotated entity (gene, disease, variant, drug)."""
        paper_nid = self._paper_nodes.get(annotation.paper_pmid)
        if not paper_nid:
            return None

        edge_type_map = {
            "disease": EdgeType.MENTIONED_IN,
            "gene": EdgeType.MENTIONED_IN,
            "variant": EdgeType.MENTIONED_IN,
            "drug": EdgeType.MENTIONED_IN,
        }
        et = edge_type_map.get(annotation.entity_type, EdgeType.MENTIONED_IN)

        edge_id = _make_id("E", paper_nid, "annot", entity_node_id)
        props: dict[str, Any] = {
            "entity_type": annotation.entity_type,
            "mention_count": annotation.mention_count,
            "confidence": annotation.confidence,
        }
        if annotation.section:
            props["section"] = annotation.section

        edge = GraphEdge(
            edge_id=edge_id,
            source_id=paper_nid,
            target_id=entity_node_id,
            edge_type=et,
            weight=annotation.confidence,
            properties=props,
            sources=[source],
        )
        self._builder.add_edge(edge)
        self._stats["annotations"] += 1

        # Track for co-occurrence
        self._paper_entities[annotation.paper_pmid].append(
            (annotation.entity_type, entity_node_id),
        )

        return edge_id

    def add_annotations_batch(self, annotations: list[AnnotationRecord],
                              entity_lookup: dict[str, str],
                              source: DataSource = DataSource.EUROPE_PMC) -> int:
        """Process a batch of annotation records."""
        count = 0
        for ann in annotations:
            entity_nid = entity_lookup.get(ann.entity_id)
            if entity_nid:
                eid = self.add_annotation(ann, entity_nid, source)
                if eid:
                    count += 1
        logger.info("Added %d annotation edges", count)
        return count

    # -- Co-occurrence edges --------------------------------------------

    def build_cooccurrence_edges(self, min_cooccurrence: int = 2) -> int:
        """
        Build COOCCURS_WITH edges between entities that co-occur in
        multiple papers.
        """
        pair_counts: dict[tuple[str, str], int] = defaultdict(int)

        for pmid, entities in self._paper_entities.items():
            node_ids = [nid for _, nid in entities]
            unique_ids = list(set(node_ids))
            for i in range(len(unique_ids)):
                for j in range(i + 1, len(unique_ids)):
                    a, b = sorted([unique_ids[i], unique_ids[j]])
                    pair_counts[(a, b)] += 1

        count = 0
        for (a, b), freq in pair_counts.items():
            if freq < min_cooccurrence:
                continue
            edge_id = _make_id("E", a, "cooccur", b)
            edge = GraphEdge(
                edge_id=edge_id,
                source_id=a,
                target_id=b,
                edge_type=EdgeType.COOCCURS_WITH,
                weight=float(freq),
                properties={"cooccurrence_count": freq},
            )
            self._builder.add_edge(edge)
            count += 1

        self._stats["cooccurrences"] = count
        logger.info("Created %d co-occurrence edges (min=%d)", count, min_cooccurrence)
        return count

    # -- LitVar integration ----------------------------------------------

    def add_litvar_association(self, variant_node_id: str, pmid: str,
                               association_score: float = 1.0,
                               source: DataSource = DataSource.LITVAR) -> str | None:
        """Link a variant to a paper via LitVar text-mining."""
        paper_nid = self._paper_nodes.get(pmid)
        if not paper_nid:
            paper_nid = _make_id("PAP", pmid)
            node = GraphNode(
                node_id=paper_nid,
                node_type=NodeType.PAPER,
                label=f"PMID:{pmid}",
                properties={"pmid": pmid},
                sources=[source],
            )
            self._builder.add_node(node)
            self._paper_nodes[pmid] = paper_nid

        edge_id = _make_id("E", variant_node_id, "litvar", paper_nid)
        edge = GraphEdge(
            edge_id=edge_id,
            source_id=variant_node_id,
            target_id=paper_nid,
            edge_type=EdgeType.MENTIONED_IN,
            weight=association_score,
            properties={"source_method": "text_mining"},
            sources=[source],
        )
        self._builder.add_edge(edge)
        return edge_id

    # -- Year-range filtering helper ------------------------------------

    def get_papers_by_year_range(self, start_year: int,
                                 end_year: int) -> list[str]:
        """Return paper node IDs within a year range."""
        result = []
        for pmid, node_id in self._paper_nodes.items():
            node = self._builder.get_node(node_id)
            if node:
                year = node.properties.get("year")
                if year and start_year <= int(year) <= end_year:
                    result.append(node_id)
        return result

    # -- Statistics ------------------------------------------------------

    def statistics(self) -> dict[str, int]:
        return dict(self._stats)
