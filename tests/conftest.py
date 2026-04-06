"""
Shared test fixtures for the RareOncoGraph test suite.

Provides mock infrastructure (Neo4j, Redis, settings), sample domain objects,
a small NetworkX test graph, temporary directories, and async event loop config.
"""

from __future__ import annotations

import asyncio
import os
import tempfile
from pathlib import Path
from typing import Any, AsyncGenerator, Generator
from unittest.mock import AsyncMock, MagicMock, patch

import networkx as nx
import pytest
import pytest_asyncio

from rareoncograph.constants import (
    AnalogType,
    DataSource,
    EdgeType,
    EvidenceDirection,
    EvidenceTier,
    NodeType,
    OntologySource,
    SEERRareTier,
)
from rareoncograph.types import (
    CaseInput,
    DiseaseIdentity,
    EvidenceStatement,
    GeneInfo,
    GraphEdge,
    GraphNode,
    VariantInfo,
)


# ═══════════════════════════════════════════════════════════════════════════
# Async support
# ═══════════════════════════════════════════════════════════════════════════

@pytest.fixture(scope="session")
def event_loop():
    """Create a session-scoped event loop for all async tests."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


# ═══════════════════════════════════════════════════════════════════════════
# Settings / configuration mocks
# ═══════════════════════════════════════════════════════════════════════════

@pytest.fixture()
def mock_settings():
    """Return a mock Settings object with sensible test defaults."""
    settings = MagicMock()
    settings.environment = "testing"
    settings.project_name = "RareOncoGraph"
    settings.version = "0.1.0-test"
    settings.data_dir = Path(tempfile.mkdtemp())
    settings.cache_dir = Path(tempfile.mkdtemp())
    settings.log_dir = Path(tempfile.mkdtemp())
    settings.export_dir = Path(tempfile.mkdtemp())
    settings.log_level = "DEBUG"
    settings.is_production = False
    settings.is_development = False
    settings.is_testing = True

    # Neo4j sub-settings
    settings.neo4j.uri = "bolt://localhost:7687"
    settings.neo4j.username = "neo4j"
    settings.neo4j.password.get_secret_value.return_value = "test_password"
    settings.neo4j.database = "testdb"
    settings.neo4j.max_connections = 5
    settings.neo4j.connection_timeout = 10
    settings.neo4j.encrypted = False

    # Redis sub-settings
    settings.redis.url = "redis://localhost:6379/15"
    settings.redis.password = None
    settings.redis.max_connections = 5
    settings.redis.socket_timeout = 2
    settings.redis.decode_responses = True

    # API sub-settings
    settings.api.host = "127.0.0.1"
    settings.api.port = 8000
    settings.api.secret_key.get_secret_value.return_value = "test_secret_key_12345"
    settings.api.rate_limit_per_minute = 100
    settings.api.debug = True
    settings.api.api_version = "v1"
    settings.api.cors_origins = ["http://localhost:3000"]

    # Model sub-settings
    settings.model.device = "cpu"
    settings.model.hidden_dim = 64
    settings.model.num_layers = 2
    settings.model.num_heads = 4
    settings.model.dropout = 0.1
    settings.model.learning_rate = 1e-3
    settings.model.batch_size = 16
    settings.model.mc_dropout_samples = 5
    settings.model.abstention_threshold = 0.3

    # Feature flags
    settings.features.preclinical = True
    settings.features.litvar = True
    settings.features.pediatric = True
    settings.features.trials = True
    settings.features.cache = True

    return settings


# ═══════════════════════════════════════════════════════════════════════════
# Infrastructure mocks
# ═══════════════════════════════════════════════════════════════════════════

@pytest.fixture()
def mock_neo4j_driver():
    """Return a mock Neo4j async driver with session/transaction support."""
    driver = AsyncMock()
    session = AsyncMock()
    tx = AsyncMock()

    # A result that returns records
    record1 = MagicMock()
    record1.data.return_value = {"n": {"id": "node1", "label": "TestDisease"}}
    record1.__getitem__ = MagicMock(return_value="node1")

    result = AsyncMock()
    result.single.return_value = record1
    result.data.return_value = [record1.data()]
    result.__aiter__ = AsyncMock(return_value=iter([record1]))

    tx.run.return_value = result
    session.begin_transaction.return_value = tx
    session.run.return_value = result
    session.__aenter__ = AsyncMock(return_value=session)
    session.__aexit__ = AsyncMock(return_value=False)

    driver.session.return_value = session
    driver.close = AsyncMock()
    driver.verify_connectivity = AsyncMock()

    return driver


@pytest.fixture()
def mock_redis():
    """Return a mock async Redis client."""
    redis = AsyncMock()
    redis.get.return_value = None
    redis.set.return_value = True
    redis.delete.return_value = 1
    redis.exists.return_value = 0
    redis.expire.return_value = True
    redis.keys.return_value = []
    redis.ping.return_value = True
    redis.close = AsyncMock()
    redis.flushdb = AsyncMock()
    redis.pipeline.return_value = AsyncMock()
    return redis


# ═══════════════════════════════════════════════════════════════════════════
# Sample domain objects
# ═══════════════════════════════════════════════════════════════════════════

@pytest.fixture()
def sample_disease_identity():
    """Return a sample DiseaseIdentity for adrenocortical carcinoma."""
    return DiseaseIdentity(
        primary_name="Adrenocortical Carcinoma",
        oncotree_code="ACC",
        ncit_code="C9325",
        orphacode="ORPHA:1501",
        seer_tier=SEERRareTier.TIER_1,
        icd_o_3_morphology="8370/3",
        icd_o_3_topography="C74.0",
        icd_10_code="C74.0",
        aliases=["ACC", "Adrenal cortical carcinoma", "adrenal cortex cancer"],
        is_rare=True,
        is_pediatric=False,
        incidence_per_100k=0.72,
        annual_cases_usa=600,
        parent_disease="Adrenal gland cancer",
        description="Rare malignant tumour of the adrenal cortex.",
    )


@pytest.fixture()
def sample_variant_info():
    """Return a sample VariantInfo for BRAF V600E."""
    return VariantInfo(
        name="BRAF V600E",
        gene="BRAF",
        hgvs_protein="p.V600E",
        hgvs_coding="c.1799T>A",
        variant_type="missense",
        consequence="missense_variant",
        chromosome="7",
        position=140453136,
        reference="A",
        alternate="T",
        allele_frequency=0.42,
        cosmic_id="COSM476",
    )


@pytest.fixture()
def sample_gene_info():
    """Return a sample GeneInfo for BRAF."""
    return GeneInfo(
        symbol="BRAF",
        entrez_id=673,
        ensembl_id="ENSG00000157764",
        hgnc_id="HGNC:1097",
        name="B-Raf proto-oncogene, serine/threonine kinase",
        chromosome="7",
        aliases=["BRAF1", "RAFB1", "B-RAF"],
        is_oncogene=True,
        is_tumor_suppressor=False,
    )


@pytest.fixture()
def sample_case_input(sample_variant_info):
    """Return a sample CaseInput for testing."""
    return CaseInput(
        case_id="test-case-001",
        diagnosis="Adrenocortical Carcinoma",
        diagnosis_code="ACC",
        ontology_source=OntologySource.ONCOTREE,
        histology="Adrenocortical carcinoma",
        anatomical_site="Adrenal gland",
        age_at_diagnosis=45,
        sex="female",
        stage="III",
        grade="G3",
        mutations=[sample_variant_info],
        fusions=[],
        copy_number_events=[],
        expression_programs=["EMT", "cell_cycle"],
        tmb=8.5,
        msi_status="MSS",
        prior_treatments=["mitotane"],
        current_treatment="etoposide + doxorubicin + cisplatin",
        source=DataSource.TCGA,
        is_pediatric=False,
        notes="Stage III ACC with BRAF V600E",
    )


@pytest.fixture()
def sample_evidence_statement():
    """Return a sample EvidenceStatement."""
    return EvidenceStatement(
        source=DataSource.CIVIC,
        source_id="EID1234",
        disease="Adrenocortical Carcinoma",
        disease_code="ACC",
        gene="BRAF",
        variant="V600E",
        evidence_type="predictive",
        evidence_direction=EvidenceDirection.SUPPORTS_SENSITIVITY,
        evidence_level="B",
        tier=EvidenceTier.CURATED_DIRECT,
        drugs=["vemurafenib"],
        clinical_significance="Sensitivity",
        description="BRAF V600E predicts sensitivity to vemurafenib.",
        pubmed_ids=["25399551"],
        rating=4,
        status="accepted",
    )


@pytest.fixture()
def sample_graph():
    """Return a small heterogeneous NetworkX test graph.

    Structure:
        disease_ACC --HARBORS--> gene_BRAF --HARBORS--> variant_V600E
        disease_ACC --IS_A--> disease_ADRENAL
        disease_ACC --SIMILAR_TO--> disease_PHEO
        gene_BRAF --MEMBER_OF--> pathway_MAPK
        evidence_1 --SUPPORTS--> gene_BRAF
    """
    G = nx.DiGraph()

    # Disease nodes
    G.add_node("disease_ACC", node_type="disease", label="Adrenocortical Carcinoma",
               oncotree_code="ACC", is_rare=True)
    G.add_node("disease_ADRENAL", node_type="disease", label="Adrenal Gland Cancer",
               is_rare=False)
    G.add_node("disease_PHEO", node_type="disease", label="Pheochromocytoma",
               oncotree_code="PCPG", is_rare=True)

    # Molecular nodes
    G.add_node("gene_BRAF", node_type="gene", label="BRAF", symbol="BRAF",
               entrez_id=673, is_oncogene=True)
    G.add_node("variant_V600E", node_type="variant", label="BRAF V600E",
               gene="BRAF", hgvs_protein="p.V600E")
    G.add_node("pathway_MAPK", node_type="pathway", label="RAS/MAPK Signalling")

    # Evidence node
    G.add_node("evidence_1", node_type="evidence_statement",
               label="BRAF V600E sensitivity", tier="curated_direct")

    # Case node
    G.add_node("case_001", node_type="case", label="Test Case 001")

    # Edges
    G.add_edge("disease_ACC", "gene_BRAF", edge_type="harbors", weight=1.0)
    G.add_edge("gene_BRAF", "variant_V600E", edge_type="harbors", weight=1.0)
    G.add_edge("disease_ACC", "disease_ADRENAL", edge_type="is_a", weight=1.0)
    G.add_edge("disease_ACC", "disease_PHEO", edge_type="similar_to", weight=0.65)
    G.add_edge("gene_BRAF", "pathway_MAPK", edge_type="member_of", weight=1.0)
    G.add_edge("evidence_1", "gene_BRAF", edge_type="supports", weight=0.9)
    G.add_edge("case_001", "disease_ACC", edge_type="diagnosed_as", weight=1.0)
    G.add_edge("case_001", "gene_BRAF", edge_type="has_biomarker", weight=1.0)

    return G


@pytest.fixture()
def tmp_cache_dir(tmp_path):
    """Return a temporary cache directory for tests."""
    cache = tmp_path / "test_cache"
    cache.mkdir(parents=True, exist_ok=True)
    return cache
