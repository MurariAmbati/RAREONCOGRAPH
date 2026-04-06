"""
Tests for rareoncograph.constants — all enums, threshold values, and uniqueness.
"""

from __future__ import annotations

import pytest

from rareoncograph.constants import (
    ALL_CHILDHOOD_CANCERS_ARE_RARE,
    AMPTier,
    AnalogType,
    AYA_AGE_RANGE,
    CONSTELLATION_COLORS,
    DataSource,
    DEFAULT_GRAPH_CONFIG,
    DEFAULT_PAGE_SIZE,
    EdgeType,
    EvidenceDirection,
    EvidenceTier,
    MAX_PAGE_SIZE,
    NCI_RARE_ANNUAL_CASES_THRESHOLD,
    NCI_RARE_INCIDENCE_THRESHOLD,
    NodeType,
    OntologySource,
    PathwayDatabase,
    PEDIATRIC_AGE_CUTOFF,
    RARE_CANCER_FRACTION_ALL_CANCERS,
    RARE_CANCER_FRACTION_ALL_DEATHS,
    SEERRareTier,
    TARGET_STUDIES,
    TCGA_COMMON_DONOR_STUDIES,
    TCGA_RARE_STUDIES,
)


# ═══════════════════════════════════════════════════════════════════════════
# NodeType enum
# ═══════════════════════════════════════════════════════════════════════════

class TestNodeType:
    def test_all_members_are_unique(self):
        values = [nt.value for nt in NodeType]
        assert len(values) == len(set(values))

    def test_core_disease_nodes_exist(self):
        assert NodeType.DISEASE.value == "disease"
        assert NodeType.HISTOLOGY.value == "histology"
        assert NodeType.ANATOMICAL_SITE.value == "anatomical_site"
        assert NodeType.AGE_GROUP.value == "age_group"

    def test_molecular_nodes_exist(self):
        assert NodeType.GENE.value == "gene"
        assert NodeType.VARIANT.value == "variant"
        assert NodeType.FUSION.value == "fusion"
        assert NodeType.PATHWAY.value == "pathway"
        assert NodeType.PROTEIN.value == "protein"
        assert NodeType.COPY_NUMBER_EVENT.value == "copy_number_event"
        assert NodeType.EXPRESSION_PROGRAM.value == "expression_program"

    def test_evidence_nodes_exist(self):
        assert NodeType.EVIDENCE_STATEMENT.value == "evidence_statement"
        assert NodeType.PAPER.value == "paper"
        assert NodeType.CLINICAL_TRIAL.value == "clinical_trial"

    def test_preclinical_nodes_exist(self):
        assert NodeType.CELL_LINE.value == "cell_line"
        assert NodeType.DRUG.value == "drug"
        assert NodeType.DEPENDENCY.value == "dependency"

    def test_string_enum(self):
        assert isinstance(NodeType.DISEASE, str)
        assert NodeType.DISEASE == "disease"

    def test_from_value(self):
        assert NodeType("disease") is NodeType.DISEASE
        assert NodeType("gene") is NodeType.GENE

    def test_invalid_raises(self):
        with pytest.raises(ValueError):
            NodeType("nonexistent_node_type")

    def test_minimum_count(self):
        assert len(NodeType) >= 20


# ═══════════════════════════════════════════════════════════════════════════
# EdgeType enum
# ═══════════════════════════════════════════════════════════════════════════

class TestEdgeType:
    def test_all_members_are_unique(self):
        values = [et.value for et in EdgeType]
        assert len(values) == len(set(values))

    def test_ontology_edges_exist(self):
        assert EdgeType.IS_A.value == "is_a"
        assert EdgeType.PART_OF.value == "part_of"
        assert EdgeType.SUBTYPE_OF.value == "subtype_of"
        assert EdgeType.MAPS_TO.value == "maps_to"

    def test_molecular_edges_exist(self):
        assert EdgeType.HARBORS.value == "harbors"
        assert EdgeType.ACTIVATES.value == "activates"
        assert EdgeType.FUSES_WITH.value == "fuses_with"
        assert EdgeType.MEMBER_OF.value == "member_of"

    def test_evidence_edges_exist(self):
        assert EdgeType.SUPPORTS.value == "supports"
        assert EdgeType.CONTRADICTS.value == "contradicts"
        assert EdgeType.REPORTED_IN.value == "reported_in"

    def test_clinical_edges_exist(self):
        assert EdgeType.SENSITIVE_TO.value == "sensitive_to"
        assert EdgeType.RESISTANT_TO.value == "resistant_to"
        assert EdgeType.TREATED_WITH.value == "treated_with"

    def test_similarity_edges_exist(self):
        assert EdgeType.SIMILAR_TO.value == "similar_to"
        assert EdgeType.HISTOLOGY_SIMILAR.value == "histology_similar"
        assert EdgeType.PATHWAY_SIMILAR.value == "pathway_similar"

    def test_transfer_edges_exist(self):
        assert EdgeType.DONOR_FOR.value == "donor_for"
        assert EdgeType.TRANSFERS_TO.value == "transfers_to"

    def test_string_enum(self):
        assert isinstance(EdgeType.IS_A, str)

    def test_minimum_count(self):
        assert len(EdgeType) >= 30


# ═══════════════════════════════════════════════════════════════════════════
# AnalogType enum
# ═══════════════════════════════════════════════════════════════════════════

class TestAnalogType:
    def test_all_members_are_unique(self):
        values = [at.value for at in AnalogType]
        assert len(values) == len(set(values))

    def test_ordered_strength(self):
        expected_order = ["direct", "lineage", "pathway", "site", "weak", "preclinical", "none"]
        actual = [at.value for at in AnalogType]
        assert actual == expected_order

    def test_values(self):
        assert AnalogType.DIRECT.value == "direct"
        assert AnalogType.NONE.value == "none"
        assert AnalogType.PRECLINICAL.value == "preclinical"


# ═══════════════════════════════════════════════════════════════════════════
# EvidenceTier enum
# ═══════════════════════════════════════════════════════════════════════════

class TestEvidenceTier:
    def test_all_members_are_unique(self):
        values = [et.value for et in EvidenceTier]
        assert len(values) == len(set(values))

    def test_tier_hierarchy(self):
        tiers = list(EvidenceTier)
        assert tiers[0] is EvidenceTier.CURATED_DIRECT
        assert tiers[-1] is EvidenceTier.INSUFFICIENT

    def test_curated_tiers(self):
        assert EvidenceTier.CURATED_DIRECT.value == "curated_direct"
        assert EvidenceTier.CURATED_TRANSFERRED.value == "curated_transferred"

    def test_literature_tiers(self):
        assert EvidenceTier.LITERATURE_DIRECT.value == "literature_direct"
        assert EvidenceTier.LITERATURE_DONOR.value == "literature_donor"

    def test_computational_tier(self):
        assert EvidenceTier.COMPUTATIONAL.value == "computational"


# ═══════════════════════════════════════════════════════════════════════════
# DataSource enum
# ═══════════════════════════════════════════════════════════════════════════

class TestDataSource:
    def test_all_members_are_unique(self):
        values = [ds.value for ds in DataSource]
        assert len(values) == len(set(values))

    def test_ontology_sources(self):
        assert DataSource.ONCOTREE.value == "oncotree"
        assert DataSource.NCIT.value == "ncit"
        assert DataSource.SEER.value == "seer"

    def test_genomic_sources(self):
        assert DataSource.GDC.value == "gdc"
        assert DataSource.TCGA.value == "tcga"
        assert DataSource.GENIE.value == "genie"

    def test_pediatric_sources(self):
        assert DataSource.TARGET.value == "target"
        assert DataSource.OPENPBTA.value == "openpbta"

    def test_evidence_sources(self):
        assert DataSource.CIVIC.value == "civic"
        assert DataSource.CLINGEN.value == "clingen"
        assert DataSource.CLINVAR.value == "clinvar"

    def test_literature_sources(self):
        assert DataSource.PUBMED.value == "pubmed"
        assert DataSource.PMC.value == "pmc"
        assert DataSource.EUROPEPMC.value == "europepmc"


# ═══════════════════════════════════════════════════════════════════════════
# Other enums
# ═══════════════════════════════════════════════════════════════════════════

class TestOntologySource:
    def test_all_unique(self):
        values = [os.value for os in OntologySource]
        assert len(values) == len(set(values))

    def test_key_sources(self):
        assert OntologySource.ONCOTREE.value == "oncotree"
        assert OntologySource.NCIT.value == "ncit"
        assert OntologySource.ORPHANET.value == "orphanet"
        assert OntologySource.ICD_O_3.value == "icd_o_3"


class TestSEERRareTier:
    def test_tiers(self):
        assert SEERRareTier.TIER_1 == 1
        assert SEERRareTier.TIER_2 == 2

    def test_is_int(self):
        assert isinstance(SEERRareTier.TIER_1, int)

    def test_comparison(self):
        assert SEERRareTier.TIER_1 < SEERRareTier.TIER_2


class TestAMPTier:
    def test_all_unique(self):
        values = [t.value for t in AMPTier]
        assert len(values) == len(set(values))

    def test_tiers(self):
        assert AMPTier.TIER_IA.value == "tier_ia"
        assert AMPTier.TIER_IV.value == "tier_iv"


class TestEvidenceDirection:
    def test_all_unique(self):
        values = [ed.value for ed in EvidenceDirection]
        assert len(values) == len(set(values))

    def test_sensitivity_resistance(self):
        assert EvidenceDirection.SUPPORTS_SENSITIVITY.value == "supports_sensitivity"
        assert EvidenceDirection.SUPPORTS_RESISTANCE.value == "supports_resistance"


class TestPathwayDatabase:
    def test_all_unique(self):
        values = [pd.value for pd in PathwayDatabase]
        assert len(values) == len(set(values))

    def test_databases(self):
        assert PathwayDatabase.REACTOME.value == "reactome"
        assert PathwayDatabase.HALLMARK.value == "hallmark"


# ═══════════════════════════════════════════════════════════════════════════
# Constant values
# ═══════════════════════════════════════════════════════════════════════════

class TestThresholds:
    def test_nci_incidence_threshold(self):
        assert NCI_RARE_INCIDENCE_THRESHOLD == 15

    def test_nci_annual_cases_threshold(self):
        assert NCI_RARE_ANNUAL_CASES_THRESHOLD == 40_000

    def test_rare_cancer_fractions(self):
        assert 0.0 < RARE_CANCER_FRACTION_ALL_CANCERS < 1.0
        assert 0.0 < RARE_CANCER_FRACTION_ALL_DEATHS < 1.0

    def test_pediatric_cutoff(self):
        assert PEDIATRIC_AGE_CUTOFF == 18

    def test_aya_range_tuple(self):
        assert AYA_AGE_RANGE == (15, 39)
        assert AYA_AGE_RANGE[0] < AYA_AGE_RANGE[1]

    def test_all_childhood_rare(self):
        assert ALL_CHILDHOOD_CANCERS_ARE_RARE is True

    def test_pagination_defaults(self):
        assert DEFAULT_PAGE_SIZE == 50
        assert MAX_PAGE_SIZE == 500
        assert DEFAULT_PAGE_SIZE < MAX_PAGE_SIZE


class TestTCGAStudies:
    def test_rare_studies_nonempty(self):
        assert len(TCGA_RARE_STUDIES) > 0

    def test_rare_studies_contain_acc(self):
        assert "ACC" in TCGA_RARE_STUDIES

    def test_common_donor_studies_nonempty(self):
        assert len(TCGA_COMMON_DONOR_STUDIES) > 0

    def test_no_overlap_rare_common(self):
        rare_keys = set(TCGA_RARE_STUDIES.keys())
        common_keys = set(TCGA_COMMON_DONOR_STUDIES.keys())
        assert rare_keys.isdisjoint(common_keys)

    def test_target_studies(self):
        assert "NBL" in TARGET_STUDIES
        assert "WT" in TARGET_STUDIES


class TestGraphConfig:
    def test_default_config_keys(self):
        expected_keys = {"min_edge_weight", "max_neighbors_per_node",
                         "similarity_top_k", "embedding_dim"}
        assert expected_keys.issubset(DEFAULT_GRAPH_CONFIG.keys())

    def test_embedding_dim(self):
        assert DEFAULT_GRAPH_CONFIG["embedding_dim"] == 256


class TestConstellationColors:
    def test_all_hex_colors(self):
        for name, color in CONSTELLATION_COLORS.items():
            assert color.startswith("#"), f"{name} color must be hex"
            assert len(color) == 7, f"{name} color must be #RRGGBB"
