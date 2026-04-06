"""
Cypher query templates for all CRUD operations, pattern matching, path finding,
neighborhood retrieval, subgraph extraction, and aggregation queries.
"""

from __future__ import annotations

from typing import Any

from rareoncograph.constants import EdgeType, NodeType


class CypherQueryTemplates:
    """
    Provides parameterized Cypher query templates for the RareOncoGraph
    knowledge graph stored in Neo4j. All queries use parameters to
    prevent injection.
    """

    # =========================================================================
    # Node CRUD
    # =========================================================================

    @staticmethod
    def create_node(node_type: NodeType) -> str:
        label = node_type.value.title().replace("_", "")
        return (
            f"CREATE (n:{label} $props) "
            f"SET n.node_type = $node_type, n.created_at = datetime() "
            f"RETURN n.node_id AS node_id"
        )

    @staticmethod
    def merge_node(node_type: NodeType, id_field: str = "node_id") -> str:
        label = node_type.value.title().replace("_", "")
        return (
            f"MERGE (n:{label} {{{id_field}: ${id_field}}}) "
            f"ON CREATE SET n += $props, n.created_at = datetime() "
            f"ON MATCH SET n += $props, n.updated_at = datetime() "
            f"RETURN n.node_id AS node_id"
        )

    @staticmethod
    def get_node_by_id() -> str:
        return (
            "MATCH (n {node_id: $node_id}) "
            "RETURN n"
        )

    @staticmethod
    def get_nodes_by_type(node_type: NodeType) -> str:
        label = node_type.value.title().replace("_", "")
        return (
            f"MATCH (n:{label}) "
            f"RETURN n "
            f"ORDER BY n.label "
            f"SKIP $skip LIMIT $limit"
        )

    @staticmethod
    def update_node() -> str:
        return (
            "MATCH (n {node_id: $node_id}) "
            "SET n += $props, n.updated_at = datetime() "
            "RETURN n"
        )

    @staticmethod
    def delete_node() -> str:
        return (
            "MATCH (n {node_id: $node_id}) "
            "DETACH DELETE n"
        )

    @staticmethod
    def find_nodes_by_property(node_type: NodeType, property_name: str) -> str:
        label = node_type.value.title().replace("_", "")
        return (
            f"MATCH (n:{label} {{{property_name}: $value}}) "
            f"RETURN n"
        )

    @staticmethod
    def count_nodes_by_type(node_type: NodeType) -> str:
        label = node_type.value.title().replace("_", "")
        return f"MATCH (n:{label}) RETURN count(n) AS count"

    # =========================================================================
    # Edge CRUD
    # =========================================================================

    @staticmethod
    def create_edge(edge_type: EdgeType) -> str:
        rel = edge_type.value.upper()
        return (
            f"MATCH (a {{node_id: $source_id}}), (b {{node_id: $target_id}}) "
            f"CREATE (a)-[r:{rel} $props]->(b) "
            f"SET r.created_at = datetime() "
            f"RETURN type(r) AS edge_type"
        )

    @staticmethod
    def merge_edge(edge_type: EdgeType) -> str:
        rel = edge_type.value.upper()
        return (
            f"MATCH (a {{node_id: $source_id}}), (b {{node_id: $target_id}}) "
            f"MERGE (a)-[r:{rel}]->(b) "
            f"ON CREATE SET r += $props, r.created_at = datetime() "
            f"ON MATCH SET r += $props, r.updated_at = datetime() "
            f"RETURN type(r) AS edge_type"
        )

    @staticmethod
    def delete_edge(edge_type: EdgeType) -> str:
        rel = edge_type.value.upper()
        return (
            f"MATCH (a {{node_id: $source_id}})-[r:{rel}]->(b {{node_id: $target_id}}) "
            f"DELETE r"
        )

    @staticmethod
    def get_edges_from_node(edge_type: EdgeType | None = None) -> str:
        if edge_type:
            rel = edge_type.value.upper()
            return (
                f"MATCH (n {{node_id: $node_id}})-[r:{rel}]->(m) "
                f"RETURN n.node_id AS source, type(r) AS edge_type, "
                f"properties(r) AS props, m.node_id AS target, m.label AS target_label"
            )
        return (
            "MATCH (n {node_id: $node_id})-[r]->(m) "
            "RETURN n.node_id AS source, type(r) AS edge_type, "
            "properties(r) AS props, m.node_id AS target, m.label AS target_label"
        )

    @staticmethod
    def get_edges_to_node(edge_type: EdgeType | None = None) -> str:
        if edge_type:
            rel = edge_type.value.upper()
            return (
                f"MATCH (m)-[r:{rel}]->(n {{node_id: $node_id}}) "
                f"RETURN m.node_id AS source, m.label AS source_label, "
                f"type(r) AS edge_type, properties(r) AS props, n.node_id AS target"
            )
        return (
            "MATCH (m)-[r]->(n {node_id: $node_id}) "
            "RETURN m.node_id AS source, m.label AS source_label, "
            "type(r) AS edge_type, properties(r) AS props, n.node_id AS target"
        )

    # =========================================================================
    # Pattern Matching
    # =========================================================================

    @staticmethod
    def disease_variant_evidence_pattern() -> str:
        """Find evidence linking a disease to variants."""
        return (
            "MATCH (d:Disease {node_id: $disease_id})"
            "-[:HARBORS]->(v:Variant)"
            "<-[:SUPPORTS]-(e:EvidenceStatement) "
            "OPTIONAL MATCH (e)-[:REPORTED_IN]->(p:Paper) "
            "RETURN d.label AS disease, v.label AS variant, "
            "e.evidence_type AS evidence_type, e.tier AS tier, "
            "collect(p.pubmed_id) AS pubmed_ids "
            "ORDER BY e.tier"
        )

    @staticmethod
    def disease_drug_sensitivity_pattern() -> str:
        """Find drugs with sensitivity evidence for a disease."""
        return (
            "MATCH (d:Disease {node_id: $disease_id})"
            "-[:SENSITIVE_TO]->(dr:Drug) "
            "OPTIONAL MATCH (d)-[:HARBORS]->(v:Variant)-[:SENSITIVE_TO]->(dr) "
            "RETURN d.label AS disease, dr.label AS drug, "
            "collect(DISTINCT v.label) AS via_variants "
            "ORDER BY size(collect(DISTINCT v.label)) DESC"
        )

    @staticmethod
    def gene_pathway_pattern() -> str:
        """Find pathways a gene belongs to."""
        return (
            "MATCH (g:Gene {node_id: $gene_id})-[:MEMBER_OF]->(p:Pathway) "
            "RETURN g.label AS gene, p.label AS pathway, p.pathway_id AS pathway_id"
        )

    @staticmethod
    def variant_evidence_chain() -> str:
        """Complete evidence chain for a variant."""
        return (
            "MATCH (v:Variant {node_id: $variant_id}) "
            "OPTIONAL MATCH (v)<-[:SUPPORTS]-(e:EvidenceStatement) "
            "OPTIONAL MATCH (e)-[:REPORTED_IN]->(p:Paper) "
            "OPTIONAL MATCH (v)<-[:HARBORS]-(d:Disease) "
            "OPTIONAL MATCH (v)-[:SENSITIVE_TO]->(dr:Drug) "
            "RETURN v.label AS variant, "
            "collect(DISTINCT d.label) AS diseases, "
            "collect(DISTINCT {type: e.evidence_type, tier: e.tier}) AS evidence, "
            "collect(DISTINCT dr.label) AS drugs, "
            "collect(DISTINCT p.pubmed_id) AS papers"
        )

    # =========================================================================
    # Path Finding
    # =========================================================================

    @staticmethod
    def shortest_path() -> str:
        return (
            "MATCH p = shortestPath("
            "(a {node_id: $source_id})-[*..15]-(b {node_id: $target_id})"
            ") "
            "RETURN [n IN nodes(p) | {id: n.node_id, label: n.label, type: n.node_type}] AS nodes, "
            "[r IN relationships(p) | {type: type(r), weight: r.weight}] AS edges, "
            "length(p) AS path_length"
        )

    @staticmethod
    def all_shortest_paths() -> str:
        return (
            "MATCH p = allShortestPaths("
            "(a {node_id: $source_id})-[*..10]-(b {node_id: $target_id})"
            ") "
            "RETURN [n IN nodes(p) | {id: n.node_id, label: n.label}] AS nodes, "
            "[r IN relationships(p) | type(r)] AS edge_types, "
            "length(p) AS path_length "
            "LIMIT $limit"
        )

    @staticmethod
    def weighted_shortest_path() -> str:
        """Dijkstra shortest path using edge weights (requires GDS)."""
        return (
            "CALL gds.shortestPath.dijkstra.stream($graph_name, {"
            "  sourceNode: $source_id,"
            "  targetNode: $target_id,"
            "  relationshipWeightProperty: 'weight'"
            "}) "
            "YIELD nodeIds, costs, totalCost "
            "RETURN nodeIds, costs, totalCost"
        )

    # =========================================================================
    # Neighborhood Retrieval
    # =========================================================================

    @staticmethod
    def k_hop_neighborhood() -> str:
        return (
            "MATCH (center {node_id: $node_id})-[r*1..$k]-(neighbor) "
            "WITH DISTINCT neighbor, min(length(r)) AS distance "
            "RETURN neighbor.node_id AS node_id, neighbor.label AS label, "
            "neighbor.node_type AS node_type, distance "
            "ORDER BY distance, neighbor.label "
            "LIMIT $limit"
        )

    @staticmethod
    def typed_neighborhood() -> str:
        """Get neighborhood filtered by node type."""
        return (
            "MATCH (center {node_id: $node_id})-[r]-(neighbor) "
            "WHERE neighbor.node_type = $target_type "
            "RETURN neighbor.node_id AS node_id, neighbor.label AS label, "
            "type(r) AS edge_type, r.weight AS weight "
            "ORDER BY r.weight DESC "
            "LIMIT $limit"
        )

    @staticmethod
    def disease_full_context() -> str:
        """Get the full context around a disease node (1-hop)."""
        return (
            "MATCH (d:Disease {node_id: $disease_id})-[r]-(n) "
            "RETURN d.label AS disease, type(r) AS relation, "
            "n.node_type AS neighbor_type, n.label AS neighbor_label, "
            "n.node_id AS neighbor_id, r.weight AS weight "
            "ORDER BY n.node_type, r.weight DESC"
        )

    # =========================================================================
    # Subgraph Extraction
    # =========================================================================

    @staticmethod
    def extract_subgraph_by_types() -> str:
        """Extract a subgraph containing only specified node types."""
        return (
            "MATCH (n)-[r]->(m) "
            "WHERE n.node_type IN $node_types AND m.node_type IN $node_types "
            "RETURN n.node_id AS source, n.label AS source_label, n.node_type AS source_type, "
            "type(r) AS edge_type, properties(r) AS edge_props, "
            "m.node_id AS target, m.label AS target_label, m.node_type AS target_type"
        )

    @staticmethod
    def extract_disease_centered_subgraph() -> str:
        """Extract a 2-hop subgraph centered on a disease."""
        return (
            "MATCH path = (d:Disease {node_id: $disease_id})-[*1..2]-(n) "
            "UNWIND relationships(path) AS r "
            "WITH DISTINCT startNode(r) AS s, r, endNode(r) AS e "
            "RETURN s.node_id AS source, s.label AS source_label, "
            "type(r) AS edge_type, r.weight AS weight, "
            "e.node_id AS target, e.label AS target_label"
        )

    # =========================================================================
    # Aggregation Queries
    # =========================================================================

    @staticmethod
    def node_count_by_type() -> str:
        return (
            "MATCH (n) "
            "RETURN n.node_type AS node_type, count(n) AS count "
            "ORDER BY count DESC"
        )

    @staticmethod
    def edge_count_by_type() -> str:
        return (
            "MATCH ()-[r]->() "
            "RETURN type(r) AS edge_type, count(r) AS count "
            "ORDER BY count DESC"
        )

    @staticmethod
    def degree_distribution() -> str:
        return (
            "MATCH (n) "
            "WITH n, size([(n)-[]-() | 1]) AS degree "
            "RETURN n.node_type AS node_type, "
            "min(degree) AS min_degree, "
            "max(degree) AS max_degree, "
            "avg(degree) AS avg_degree, "
            "percentileCont(degree, 0.5) AS median_degree, "
            "count(n) AS node_count"
        )

    @staticmethod
    def top_connected_nodes(node_type: NodeType | None = None) -> str:
        type_filter = f"WHERE n.node_type = '{node_type.value}'" if node_type else ""
        return (
            f"MATCH (n) {type_filter} "
            f"WITH n, size([(n)-[]-() | 1]) AS degree "
            f"RETURN n.node_id AS node_id, n.label AS label, "
            f"n.node_type AS node_type, degree "
            f"ORDER BY degree DESC "
            f"LIMIT $limit"
        )

    @staticmethod
    def evidence_summary_for_disease() -> str:
        return (
            "MATCH (d:Disease {node_id: $disease_id})-[*1..2]-(e:EvidenceStatement) "
            "WITH e "
            "RETURN e.evidence_type AS evidence_type, e.tier AS tier, "
            "count(e) AS count "
            "ORDER BY count DESC"
        )

    @staticmethod
    def disease_similarity_ranking() -> str:
        return (
            "MATCH (d:Disease {node_id: $disease_id})"
            "-[r:SIMILAR_TO|HISTOLOGY_SIMILAR|PATHWAY_SIMILAR|"
            "LINEAGE_SIMILAR|BIOMARKER_SIMILAR|CELL_STATE_SIMILAR]-"
            "(other:Disease) "
            "RETURN other.node_id AS disease_id, other.label AS disease_label, "
            "type(r) AS similarity_type, r.weight AS score "
            "ORDER BY r.weight DESC "
            "LIMIT $limit"
        )

    @staticmethod
    def data_source_coverage() -> str:
        return (
            "MATCH (n) "
            "UNWIND n.sources AS source "
            "RETURN source, n.node_type AS node_type, count(n) AS count "
            "ORDER BY count DESC"
        )
