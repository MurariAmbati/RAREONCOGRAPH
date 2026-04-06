"""
Tests for rareoncograph.types — Pydantic model validation, serialization, defaults.
"""

from __future__ import annotations

import datetime
from uuid import UUID

import pytest

from rareoncograph.constants import (
    AMPTier,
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
    BenchmarkResult,
    CaseInput,
    CaseNode,
    ClinicalTrialInfo,
    CopyNumberEvent,
    DiseaseIdentity,
    DiseasePackManifest,
    DonorCandidate,
    EvidenceStatement,
    FusionInfo,
    GeneInfo,
    GraphEdge,
    GraphNode,
    GraphStatistics,
    LiteratureQuery,
    NeighborhoodResult,
    OntologyMapping,
    OntologyNode,
    PaperReference,
    PathwayInfo,
    TransferHypothesis,
    VariantInfo,
)


# ═══════════════════════════════════════════════════════════════════════════
# DiseaseIdentity
# ═══════════════════════════════════════════════════════════════════════════

class TestDiseaseIdentity:
    def test_minimal_construction(self):
        d = DiseaseIdentity(primary_name="Test Cancer")
        assert d.primary_name == "Test Cancer"
        assert d.is_rare is True
        assert d.aliases == []
        assert d.mappings == []
        assert isinstance(d.id, UUID)
        assert isinstance(d.created_at, datetime.datetime)

    def test_full_construction(self, sample_disease_identity):
        d = sample_disease_identity
        assert d.primary_name == "Adrenocortical Carcinoma"
        assert d.oncotree_code == "ACC"
        assert d.ncit_code == "C9325"
        assert d.orphacode == "ORPHA:1501"
        assert d.seer_tier == SEERRareTier.TIER_1
        assert d.is_rare is True
        assert d.incidence_per_100k == 0.72

    def test_serialization_roundtrip(self, sample_disease_identity):
        data = sample_disease_identity.model_dump()
        restored = DiseaseIdentity(**data)
        assert restored.primary_name == sample_disease_identity.primary_name
        assert restored.oncotree_code == sample_disease_identity.oncotree_code
        assert restored.aliases == sample_disease_identity.aliases

    def test_json_roundtrip(self, sample_disease_identity):
        json_str = sample_disease_identity.model_dump_json()
        restored = DiseaseIdentity.model_validate_json(json_str)
        assert restored.primary_name == sample_disease_identity.primary_name

    def test_default_values(self):
        d = DiseaseIdentity(primary_name="X")
        assert d.oncotree_code is None
        assert d.ncit_code is None
        assert d.orphacode is None
        assert d.seer_tier is None
        assert d.is_pediatric is False
        assert d.parent_disease is None
        assert d.description == ""

    def test_id_uniqueness(self):
        d1 = DiseaseIdentity(primary_name="A")
        d2 = DiseaseIdentity(primary_name="B")
        assert d1.id != d2.id

    def test_mappings_list(self):
        m = OntologyMapping(
            source_system=OntologySource.ONCOTREE,
            source_code="ACC",
            source_label="ACC",
            target_system=OntologySource.NCIT,
            target_code="C9325",
            target_label="Adrenocortical Carcinoma",
        )
        d = DiseaseIdentity(primary_name="ACC", mappings=[m])
        assert len(d.mappings) == 1
        assert d.mappings[0].confidence == 1.0


# ═══════════════════════════════════════════════════════════════════════════
# VariantInfo
# ═══════════════════════════════════════════════════════════════════════════

class TestVariantInfo:
    def test_construction(self, sample_variant_info):
        v = sample_variant_info
        assert v.name == "BRAF V600E"
        assert v.gene == "BRAF"
        assert v.hgvs_protein == "p.V600E"
        assert v.variant_type == "missense"

    def test_minimal(self):
        v = VariantInfo(name="TP53 R175H", gene="TP53")
        assert v.hgvs_protein is None
        assert v.variant_type == ""
        assert v.allele_frequency is None

    def test_serialization(self, sample_variant_info):
        data = sample_variant_info.model_dump()
        assert data["name"] == "BRAF V600E"
        assert data["gene"] == "BRAF"
        restored = VariantInfo(**data)
        assert restored.name == sample_variant_info.name

    @pytest.mark.parametrize("field,value", [
        ("allele_frequency", 0.0),
        ("allele_frequency", 1.0),
        ("position", 0),
        ("position", 999999999),
    ])
    def test_edge_case_values(self, field, value):
        v = VariantInfo(name="X", gene="Y", **{field: value})
        assert getattr(v, field) == value


# ═══════════════════════════════════════════════════════════════════════════
# GeneInfo
# ═══════════════════════════════════════════════════════════════════════════

class TestGeneInfo:
    def test_construction(self, sample_gene_info):
        g = sample_gene_info
        assert g.symbol == "BRAF"
        assert g.entrez_id == 673
        assert g.is_oncogene is True
        assert g.is_tumor_suppressor is False

    def test_minimal(self):
        g = GeneInfo(symbol="TP53")
        assert g.name == ""
        assert g.aliases == []
        assert g.is_oncogene is False

    def test_serialization(self, sample_gene_info):
        data = sample_gene_info.model_dump()
        restored = GeneInfo(**data)
        assert restored.symbol == "BRAF"
        assert restored.aliases == sample_gene_info.aliases


# ═══════════════════════════════════════════════════════════════════════════
# CaseInput
# ═══════════════════════════════════════════════════════════════════════════

class TestCaseInput:
    def test_construction(self, sample_case_input):
        c = sample_case_input
        assert c.case_id == "test-case-001"
        assert c.diagnosis == "Adrenocortical Carcinoma"
        assert c.age_at_diagnosis == 45
        assert c.sex == "female"
        assert len(c.mutations) == 1
        assert c.tmb == 8.5

    def test_default_case_id(self):
        c = CaseInput()
        assert len(c.case_id) > 0  # uuid-based

    def test_empty_case(self):
        c = CaseInput()
        assert c.diagnosis is None
        assert c.mutations == []
        assert c.fusions == []
        assert c.prior_treatments == []
        assert c.is_pediatric is False

    def test_pediatric_case(self):
        c = CaseInput(
            diagnosis="Neuroblastoma",
            age_at_diagnosis=3,
            is_pediatric=True,
            source=DataSource.TARGET,
        )
        assert c.is_pediatric is True
        assert c.source == DataSource.TARGET

    def test_serialization_with_nested(self, sample_case_input):
        data = sample_case_input.model_dump()
        assert data["mutations"][0]["gene"] == "BRAF"
        restored = CaseInput(**data)
        assert restored.mutations[0].gene == "BRAF"


# ═══════════════════════════════════════════════════════════════════════════
# EvidenceStatement
# ═══════════════════════════════════════════════════════════════════════════

class TestEvidenceStatement:
    def test_construction(self, sample_evidence_statement):
        e = sample_evidence_statement
        assert e.source == DataSource.CIVIC
        assert e.gene == "BRAF"
        assert e.tier == EvidenceTier.CURATED_DIRECT
        assert e.drugs == ["vemurafenib"]

    def test_default_tier(self):
        e = EvidenceStatement(source=DataSource.PUBMED)
        assert e.tier == EvidenceTier.INSUFFICIENT
        assert e.drugs == []
        assert e.pubmed_ids == []

    def test_serialization(self, sample_evidence_statement):
        json_str = sample_evidence_statement.model_dump_json()
        restored = EvidenceStatement.model_validate_json(json_str)
        assert restored.gene == "BRAF"
        assert restored.source == DataSource.CIVIC


# ═══════════════════════════════════════════════════════════════════════════
# FusionInfo & CopyNumberEvent
# ═══════════════════════════════════════════════════════════════════════════

class TestFusionInfo:
    def test_construction(self):
        f = FusionInfo(name="EML4-ALK", gene_5prime="EML4", gene_3prime="ALK", is_driver=True)
        assert f.gene_5prime == "EML4"
        assert f.gene_3prime == "ALK"
        assert f.is_driver is True

    def test_defaults(self):
        f = FusionInfo(name="X-Y", gene_5prime="X", gene_3prime="Y")
        assert f.fusion_type == ""
        assert f.is_driver is False


class TestCopyNumberEvent:
    def test_amplification(self):
        cn = CopyNumberEvent(gene="ERBB2", event_type="amplification", copy_number=14.0, is_focal=True)
        assert cn.gene == "ERBB2"
        assert cn.event_type == "amplification"
        assert cn.is_focal is True

    def test_deletion(self):
        cn = CopyNumberEvent(gene="CDKN2A", event_type="deletion")
        assert cn.copy_number is None


# ═══════════════════════════════════════════════════════════════════════════
# Graph types
# ═══════════════════════════════════════════════════════════════════════════

class TestGraphNode:
    def test_construction(self):
        n = GraphNode(node_id="d1", node_type=NodeType.DISEASE, label="ACC")
        assert n.node_id == "d1"
        assert n.node_type == NodeType.DISEASE
        assert n.embedding is None
        assert n.sources == []

    def test_with_properties(self):
        n = GraphNode(
            node_id="g1", node_type=NodeType.GENE, label="BRAF",
            properties={"symbol": "BRAF", "is_oncogene": True},
            sources=[DataSource.GDC],
        )
        assert n.properties["symbol"] == "BRAF"
        assert DataSource.GDC in n.sources


class TestGraphEdge:
    def test_construction(self):
        e = GraphEdge(source_id="d1", target_id="g1", edge_type=EdgeType.HARBORS)
        assert e.weight == 1.0
        assert e.evidence_count == 0

    def test_with_weight(self):
        e = GraphEdge(source_id="a", target_id="b", edge_type=EdgeType.SIMILAR_TO, weight=0.75)
        assert e.weight == 0.75


class TestGraphStatistics:
    def test_defaults(self):
        s = GraphStatistics()
        assert s.total_nodes == 0
        assert s.density == 0.0
        assert s.data_sources == []


# ═══════════════════════════════════════════════════════════════════════════
# Transfer types
# ═══════════════════════════════════════════════════════════════════════════

class TestDonorCandidate:
    def test_construction(self, sample_disease_identity):
        d = DonorCandidate(
            disease=sample_disease_identity,
            analog_type=AnalogType.PATHWAY,
            composite_score=0.72,
            confidence=0.8,
        )
        assert d.analog_type == AnalogType.PATHWAY
        assert d.composite_score == 0.72
        assert d.shared_pathways == []


class TestTransferHypothesis:
    def test_construction(self):
        h = TransferHypothesis(
            case_id="c1",
            hypothesis_type="biomarker_significance",
            description="BRAF V600E may be actionable",
            evidence_tier=EvidenceTier.CURATED_TRANSFERRED,
            analog_type=AnalogType.PATHWAY,
            confidence=0.65,
        )
        assert h.hypothesis_type == "biomarker_significance"
        assert h.abstention_flag is False
        assert isinstance(h.id, UUID)


# ═══════════════════════════════════════════════════════════════════════════
# Literature & misc types
# ═══════════════════════════════════════════════════════════════════════════

class TestPaperReference:
    def test_construction(self):
        p = PaperReference(pubmed_id="12345", title="Test Paper", year=2024)
        assert p.pubmed_id == "12345"
        assert p.is_review is False
        assert p.citation_count == 0


class TestLiteratureQuery:
    def test_defaults(self):
        q = LiteratureQuery()
        assert q.max_results == 50
        assert q.disease_terms == []

    def test_with_params(self):
        q = LiteratureQuery(
            disease_terms=["ACC"],
            gene_symbols=["BRAF"],
            max_results=100,
        )
        assert len(q.disease_terms) == 1


class TestOntologyMapping:
    def test_construction(self):
        m = OntologyMapping(
            source_system=OntologySource.ONCOTREE,
            source_code="ACC",
            source_label="ACC",
            target_system=OntologySource.NCIT,
            target_code="C9325",
            target_label="Adrenocortical Carcinoma",
        )
        assert m.confidence == 1.0
        assert m.mapping_type == "exact"


class TestOntologyNode:
    def test_construction(self):
        n = OntologyNode(code="ACC", label="Adrenocortical Carcinoma", source=OntologySource.ONCOTREE)
        assert n.depth == 0
        assert n.is_leaf is False
        assert n.children_codes == []


class TestPathwayInfo:
    def test_construction(self):
        p = PathwayInfo(pathway_id="R-HSA-123", name="MAPK Cascade", database="reactome")
        assert p.genes == []


class TestClinicalTrialInfo:
    def test_construction(self):
        t = ClinicalTrialInfo(nct_id="NCT12345678", title="Phase II Trial")
        assert t.phase == ""
        assert t.conditions == []


class TestBenchmarkResult:
    def test_construction(self):
        b = BenchmarkResult(benchmark_name="loo", metric_name="auroc", value=0.85, n_samples=50)
        assert b.value == 0.85
        assert b.std is None
