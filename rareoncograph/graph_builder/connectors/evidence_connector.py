"""
EvidenceConnector: integrates curated evidence statements from CIViC,
ClinGen, ClinVar, and MetaKB into the knowledge graph as EvidenceStatement
nodes linked to diseases, genes, variants, and drugs.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from typing import Any

from rareoncograph.constants import DataSource, EdgeType, EvidenceTier, NodeType
from rareoncograph.types import EvidenceStatement, GraphEdge, GraphNode

logger = logging.getLogger(__name__)


# Mapping from source to evidence tier defaults
_SOURCE_TIER_DEFAULTS: dict[DataSource, EvidenceTier] = {
    DataSource.CIVIC: EvidenceTier.CURATED_DIRECT,
    DataSource.CLINGEN: EvidenceTier.CURATED_DIRECT,
    DataSource.CLINVAR: EvidenceTier.CURATED_DIRECT,
    DataSource.METAKB: EvidenceTier.CURATED_TRANSFERRED,
}


def _make_id(prefix: str, *parts: str) -> str:
    raw = ":".join(parts)
    h = hashlib.sha256(raw.encode()).hexdigest()[:16]
    return f"{prefix}_{h}"


@dataclass
class EvidenceRecord:
    """Normalised evidence record from any curation source."""
    evidence_id: str
    source: DataSource
    description: str
    evidence_tier: EvidenceTier | None = None
    disease_id: str | None = None
    gene_symbol: str | None = None
    variant_key: str | None = None
    drug_name: str | None = None
    direction: str | None = None   # "sensitivity" | "resistance" | None
    score: float | None = None
    level: str | None = None       # e.g. CIViC evidence level
    pubmed_ids: list[str] = field(default_factory=list)
    properties: dict[str, Any] = field(default_factory=dict)


class EvidenceConnector:
    """
    Translates curated evidence from CIViC, ClinGen, ClinVar, and MetaKB
    into EvidenceStatement nodes and connects them to relevant graph entities.
    """

    def __init__(self, builder: Any) -> None:
        self._builder = builder
        self._evidence_nodes: dict[str, str] = {}
        self._stats: dict[str, int] = {
            "evidence_nodes": 0,
            "disease_links": 0,
            "gene_links": 0,
            "variant_links": 0,
            "drug_links": 0,
            "paper_links": 0,
        }

    # -- Evidence node creation ------------------------------------------

    def add_evidence(self, record: EvidenceRecord) -> str:
        """Create an EvidenceStatement node from a record."""
        key = f"{record.source.value}:{record.evidence_id}"
        if key in self._evidence_nodes:
            return self._evidence_nodes[key]

        node_id = _make_id("EVD", key)
        tier = record.evidence_tier or _SOURCE_TIER_DEFAULTS.get(
            record.source, EvidenceTier.CURATED_DIRECT,
        )
        props: dict[str, Any] = {
            "original_id": record.evidence_id,
            "source": record.source.value,
            "evidence_tier": tier.value,
        }
        if record.score is not None:
            props["score"] = record.score
        if record.level:
            props["level"] = record.level
        if record.direction:
            props["direction"] = record.direction
        if record.pubmed_ids:
            props["pubmed_ids"] = record.pubmed_ids
        props.update(record.properties)

        node = GraphNode(
            node_id=node_id,
            node_type=NodeType.EVIDENCE_STATEMENT,
            label=record.description[:200] if record.description else key,
            properties=props,
            sources=[record.source],
        )
        self._builder.add_node(node)
        self._evidence_nodes[key] = node_id
        self._stats["evidence_nodes"] += 1
        return node_id

    def add_evidence_batch(self, records: list[EvidenceRecord]) -> list[str]:
        ids = [self.add_evidence(r) for r in records]
        logger.info("Added %d evidence nodes", len(ids))
        return ids

    # -- Link evidence to entities ---------------------------------------

    def link_to_disease(self, evidence_key: str, disease_node_id: str,
                        source: DataSource | None = None) -> str | None:
        """Link an evidence node to a disease node."""
        evd_id = self._evidence_nodes.get(evidence_key)
        if not evd_id:
            return None
        edge_id = _make_id("E", evd_id, "evd_disease", disease_node_id)
        edge = GraphEdge(
            edge_id=edge_id,
            source_id=evd_id,
            target_id=disease_node_id,
            edge_type=EdgeType.EVIDENCE_FOR,
            weight=1.0,
            properties={"relation": "disease_evidence"},
            sources=[source] if source else [],
        )
        self._builder.add_edge(edge)
        self._stats["disease_links"] += 1
        return edge_id

    def link_to_gene(self, evidence_key: str, gene_node_id: str,
                     source: DataSource | None = None) -> str | None:
        evd_id = self._evidence_nodes.get(evidence_key)
        if not evd_id:
            return None
        edge_id = _make_id("E", evd_id, "evd_gene", gene_node_id)
        edge = GraphEdge(
            edge_id=edge_id,
            source_id=evd_id,
            target_id=gene_node_id,
            edge_type=EdgeType.EVIDENCE_FOR,
            weight=1.0,
            properties={"relation": "gene_evidence"},
            sources=[source] if source else [],
        )
        self._builder.add_edge(edge)
        self._stats["gene_links"] += 1
        return edge_id

    def link_to_variant(self, evidence_key: str, variant_node_id: str,
                        source: DataSource | None = None) -> str | None:
        evd_id = self._evidence_nodes.get(evidence_key)
        if not evd_id:
            return None
        edge_id = _make_id("E", evd_id, "evd_variant", variant_node_id)
        edge = GraphEdge(
            edge_id=edge_id,
            source_id=evd_id,
            target_id=variant_node_id,
            edge_type=EdgeType.EVIDENCE_FOR,
            weight=1.0,
            properties={"relation": "variant_evidence"},
            sources=[source] if source else [],
        )
        self._builder.add_edge(edge)
        self._stats["variant_links"] += 1
        return edge_id

    def link_to_drug(self, evidence_key: str, drug_node_id: str,
                     direction: str | None = None,
                     source: DataSource | None = None) -> str | None:
        """Link evidence to a drug, using directional edge if specified."""
        evd_id = self._evidence_nodes.get(evidence_key)
        if not evd_id:
            return None

        if direction == "sensitivity":
            edge_type = EdgeType.SENSITIVE_TO
        elif direction == "resistance":
            edge_type = EdgeType.RESISTANT_TO
        else:
            edge_type = EdgeType.EVIDENCE_FOR

        edge_id = _make_id("E", evd_id, "evd_drug", drug_node_id)
        edge = GraphEdge(
            edge_id=edge_id,
            source_id=evd_id,
            target_id=drug_node_id,
            edge_type=edge_type,
            weight=1.0,
            properties={"relation": "drug_evidence", "direction": direction or "neutral"},
            sources=[source] if source else [],
        )
        self._builder.add_edge(edge)
        self._stats["drug_links"] += 1
        return edge_id

    # -- Process complete evidence record --------------------------------

    def process_record(self, record: EvidenceRecord,
                       disease_node_id: str | None = None,
                       gene_node_id: str | None = None,
                       variant_node_id: str | None = None,
                       drug_node_id: str | None = None) -> str:
        """
        Create evidence node and link to all relevant entities.
        """
        key = f"{record.source.value}:{record.evidence_id}"
        evd_node_id = self.add_evidence(record)

        if disease_node_id:
            self.link_to_disease(key, disease_node_id, record.source)
        if gene_node_id:
            self.link_to_gene(key, gene_node_id, record.source)
        if variant_node_id:
            self.link_to_variant(key, variant_node_id, record.source)
        if drug_node_id:
            self.link_to_drug(key, drug_node_id, record.direction, record.source)

        # Link to papers via PubMed IDs
        for pmid in record.pubmed_ids:
            paper_node_id = _make_id("PAP", pmid)
            paper_exists = self._builder.get_node(paper_node_id)
            if not paper_exists:
                paper_node = GraphNode(
                    node_id=paper_node_id,
                    node_type=NodeType.PAPER,
                    label=f"PMID:{pmid}",
                    properties={"pmid": pmid},
                    sources=[DataSource.PUBMED],
                )
                self._builder.add_node(paper_node)

            cite_edge = GraphEdge(
                edge_id=_make_id("E", evd_node_id, "cites", paper_node_id),
                source_id=evd_node_id,
                target_id=paper_node_id,
                edge_type=EdgeType.CITED_IN,
                weight=1.0,
                properties={},
                sources=[DataSource.PUBMED],
            )
            self._builder.add_edge(cite_edge)
            self._stats["paper_links"] += 1

        return evd_node_id

    # -- Batch processing ------------------------------------------------

    def process_civic_evidence(self, records: list[EvidenceRecord],
                               disease_lookup: dict[str, str] | None = None,
                               gene_lookup: dict[str, str] | None = None,
                               variant_lookup: dict[str, str] | None = None,
                               drug_lookup: dict[str, str] | None = None) -> list[str]:
        """Process a batch of CIViC evidence records."""
        ids = []
        for rec in records:
            dis_id = disease_lookup.get(rec.disease_id) if disease_lookup and rec.disease_id else None
            gen_id = gene_lookup.get(rec.gene_symbol) if gene_lookup and rec.gene_symbol else None
            var_id = variant_lookup.get(rec.variant_key) if variant_lookup and rec.variant_key else None
            drg_id = drug_lookup.get(rec.drug_name) if drug_lookup and rec.drug_name else None
            ids.append(self.process_record(rec, dis_id, gen_id, var_id, drg_id))
        logger.info("Processed %d CIViC evidence records", len(ids))
        return ids

    # -- Tier-based filtering -------------------------------------------

    def get_evidence_by_tier(self, tier: EvidenceTier) -> list[str]:
        """Return evidence node IDs matching a specific tier."""
        result = []
        for key, node_id in self._evidence_nodes.items():
            node = self._builder.get_node(node_id)
            if node and node.properties.get("evidence_tier") == tier.value:
                result.append(node_id)
        return result

    # -- Statistics ------------------------------------------------------

    def statistics(self) -> dict[str, int]:
        return dict(self._stats)
