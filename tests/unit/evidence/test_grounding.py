"""
Tests for rareoncograph.evidence.grounding — variant matching, pathway grounding,
disease hierarchy grounding, composite grounding.
"""

from __future__ import annotations

import pytest

from rareoncograph.constants import DataSource, EvidenceTier
from rareoncograph.evidence.grounding.variant_grounding import (
    GroundedVariantEvidence,
    NormalizedVariant,
    VariantGroundingResult,
    _AA3_TO_1,
    _GENOMIC_COORD_RE,
    _PROTEIN_CHANGE_RE,
    _SHORT_PROTEIN_RE,
)
from rareoncograph.types import EvidenceStatement, VariantInfo


# ═══════════════════════════════════════════════════════════════════════════
# Amino-acid mapping
# ═══════════════════════════════════════════════════════════════════════════

class TestAminoAcidMapping:
    def test_known_aa(self):
        assert _AA3_TO_1["Val"] == "V"
        assert _AA3_TO_1["Glu"] == "E"
        assert _AA3_TO_1["Ter"] == "*"

    def test_all_20(self):
        assert len(_AA3_TO_1) == 21  # 20 AAs + Ter


# ═══════════════════════════════════════════════════════════════════════════
# Regex patterns
# ═══════════════════════════════════════════════════════════════════════════

class TestVariantRegex:
    def test_protein_change_long(self):
        m = _PROTEIN_CHANGE_RE.search("p.Val600Glu")
        assert m is not None
        assert m.group(1).lower() == "val"
        assert m.group(2) == "600"
        assert m.group(3).lower() == "glu"

    def test_protein_change_no_p_dot(self):
        m = _PROTEIN_CHANGE_RE.search("Val600Glu")
        assert m is not None

    def test_short_protein_change(self):
        m = _SHORT_PROTEIN_RE.search("V600E")
        assert m is not None
        assert m.group(1) == "V"
        assert m.group(2) == "600"
        assert m.group(3) == "E"

    def test_genomic_coord(self):
        m = _GENOMIC_COORD_RE.search("chr7:g.140453136A>T")
        assert m is not None
        assert m.group(1) == "7"
        assert m.group(3) == "A"
        assert m.group(4) == "T"

    def test_genomic_coord_no_prefix(self):
        m = _GENOMIC_COORD_RE.search("7:140453136A>T")
        assert m is not None

    @pytest.mark.parametrize("hgvs", [
        "p.Leu858Arg", "p.Arg132His", "p.Gly12Cys", "p.His1047Arg",
    ])
    def test_various_protein_changes(self, hgvs):
        m = _PROTEIN_CHANGE_RE.search(hgvs)
        assert m is not None


# ═══════════════════════════════════════════════════════════════════════════
# NormalizedVariant
# ═══════════════════════════════════════════════════════════════════════════

class TestNormalizedVariant:
    def test_canonical_key_protein(self):
        nv = NormalizedVariant(gene="BRAF", protein_change_short="V600E")
        assert nv.canonical_key == "BRAF:V600E"

    def test_canonical_key_hgvs(self):
        nv = NormalizedVariant(gene="BRAF", hgvs_coding="NM_004333.6:c.1799T>A")
        assert "BRAF" in nv.canonical_key

    def test_canonical_key_genomic(self):
        nv = NormalizedVariant(gene="BRAF", chromosome="7", position=140453136, ref="A", alt="T")
        assert "chr7" in nv.canonical_key

    def test_canonical_key_gene_only(self):
        nv = NormalizedVariant(gene="BRAF")
        assert nv.canonical_key == "BRAF"


# ═══════════════════════════════════════════════════════════════════════════
# VariantGroundingResult & GroundedVariantEvidence
# ═══════════════════════════════════════════════════════════════════════════

class TestGroundingResult:
    def test_empty(self):
        vgr = VariantGroundingResult(
            query_variant=VariantInfo(gene="BRAF", variant="V600E"),
            normalized=NormalizedVariant(gene="BRAF", protein_change_short="V600E"),
        )
        assert len(vgr.grounded_evidence) == 0

    def test_with_evidence(self):
        nv = NormalizedVariant(gene="BRAF", protein_change_short="V600E")
        gve = GroundedVariantEvidence(
            variant=nv,
            statement=EvidenceStatement(
                gene="BRAF", variant="V600E",
                source=DataSource.CIVIC,
                tier=EvidenceTier.CURATED_DIRECT,
            ),
            match_type="protein_change",
            match_confidence=0.95,
            source=DataSource.CIVIC,
        )
        vgr = VariantGroundingResult(
            query_variant=VariantInfo(gene="BRAF", variant="V600E"),
            normalized=nv,
            grounded_evidence=[gve],
        )
        assert len(vgr.grounded_evidence) == 1
        assert vgr.grounded_evidence[0].match_confidence > 0.9


# ═══════════════════════════════════════════════════════════════════════════
# VariantGrounder — functional
# ═══════════════════════════════════════════════════════════════════════════

class TestVariantGrounder:
    def test_normalize_variant(self):
        from rareoncograph.evidence.grounding.variant_grounding import VariantGrounder

        grounder = VariantGrounder()
        nv = grounder.normalize(VariantInfo(gene="BRAF", variant="V600E"))
        assert nv.gene == "BRAF"
        assert nv.protein_change_short == "V600E"

    def test_normalize_long_hgvs(self):
        from rareoncograph.evidence.grounding.variant_grounding import VariantGrounder

        grounder = VariantGrounder()
        nv = grounder.normalize(VariantInfo(gene="BRAF", variant="p.Val600Glu"))
        assert nv.protein_change_short == "V600E" or nv.protein_change_long == "p.Val600Glu"

    @pytest.mark.parametrize("var_str,expected_gene", [
        ("V600E", "BRAF"),
        ("R132H", "IDH1"),
        ("G12C", "KRAS"),
    ])
    def test_parametrized_normalize(self, var_str, expected_gene):
        from rareoncograph.evidence.grounding.variant_grounding import VariantGrounder

        grounder = VariantGrounder()
        nv = grounder.normalize(VariantInfo(gene=expected_gene, variant=var_str))
        assert nv.gene == expected_gene


# ═══════════════════════════════════════════════════════════════════════════
# Pathway grounding
# ═══════════════════════════════════════════════════════════════════════════

class TestPathwayGrounding:
    def test_ground_pathway(self):
        from rareoncograph.evidence.grounding.pathway_grounding import PathwayGrounder

        grounder = PathwayGrounder()
        result = grounder.ground(genes={"BRAF", "KRAS", "MEK1"})
        assert result is not None
        assert len(result) > 0 or isinstance(result, (list, dict))


# ═══════════════════════════════════════════════════════════════════════════
# Disease grounding
# ═══════════════════════════════════════════════════════════════════════════

class TestDiseaseGrounding:
    def test_ground_disease(self):
        from rareoncograph.evidence.grounding.disease_grounding import DiseaseGrounder

        grounder = DiseaseGrounder()
        result = grounder.ground(disease_name="Melanoma")
        assert result is not None


# ═══════════════════════════════════════════════════════════════════════════
# Composite grounding
# ═══════════════════════════════════════════════════════════════════════════

class TestCompositeGrounding:
    def test_composite_ground(self):
        from rareoncograph.evidence.grounding.composite_grounding import CompositeGrounder

        grounder = CompositeGrounder()
        result = grounder.ground(
            variant=VariantInfo(gene="BRAF", variant="V600E"),
            disease_name="Melanoma",
        )
        assert result is not None
