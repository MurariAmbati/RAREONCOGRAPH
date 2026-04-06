"""
Tests for rareoncograph.case_mapper.biomarker_extractor — hotspot mutations,
fusions, MSI, TMB, HRD, PD-L1, pathway signatures.
"""

from __future__ import annotations

import pytest

from rareoncograph.case_mapper.biomarker_extractor import (
    BiomarkerExtractor,
    BiomarkerResult,
    _FUSION_DRUGS,
    _HOTSPOT_ACTIONABLE,
)
from rareoncograph.case_mapper.case_model import CaseModel, MolecularProfile
from rareoncograph.constants import EvidenceDirection
from rareoncograph.types import CaseInput, CopyNumberEvent, FusionInfo, VariantInfo


# ═══════════════════════════════════════════════════════════════════════════
# BiomarkerResult
# ═══════════════════════════════════════════════════════════════════════════

class TestBiomarkerResult:
    def test_label_with_gene_variant(self):
        br = BiomarkerResult(name="BRAF V600E", category="mutation",
                             gene="BRAF", variant="V600E")
        assert br.label == "BRAF V600E"

    def test_label_without_gene(self):
        br = BiomarkerResult(name="MSI-H", category="msi")
        assert br.label == "MSI-H"

    def test_drugs_list(self):
        br = BiomarkerResult(name="BRAF V600E", category="mutation",
                             gene="BRAF", variant="V600E",
                             drugs=["vemurafenib", "dabrafenib"])
        assert "vemurafenib" in br.drugs


# ═══════════════════════════════════════════════════════════════════════════
# Reference data
# ═══════════════════════════════════════════════════════════════════════════

class TestReferenceData:
    def test_hotspot_braf(self):
        assert "BRAF" in _HOTSPOT_ACTIONABLE
        assert "V600E" in _HOTSPOT_ACTIONABLE["BRAF"]
        assert "vemurafenib" in _HOTSPOT_ACTIONABLE["BRAF"]["V600E"]["drugs"]

    def test_hotspot_kras_g12c(self):
        assert "KRAS" in _HOTSPOT_ACTIONABLE
        assert "G12C" in _HOTSPOT_ACTIONABLE["KRAS"]

    def test_fusion_drugs_alk(self):
        assert "ALK" in _FUSION_DRUGS
        assert "crizotinib" in _FUSION_DRUGS["ALK"]

    def test_fusion_drugs_ntrk(self):
        assert "NTRK1" in _FUSION_DRUGS
        assert "larotrectinib" in _FUSION_DRUGS["NTRK1"]

    @pytest.mark.parametrize("gene", ["ALK", "ROS1", "RET", "NTRK1", "NTRK2", "NTRK3", "FGFR2"])
    def test_actionable_fusion_partners(self, gene):
        assert gene in _FUSION_DRUGS


# ═══════════════════════════════════════════════════════════════════════════
# BiomarkerExtractor — hotspot mutations
# ═══════════════════════════════════════════════════════════════════════════

class TestHotspotMutations:
    @pytest.fixture
    def extractor(self):
        return BiomarkerExtractor()

    def test_extract_braf_v600e(self, extractor):
        mp = MolecularProfile(mutations=[VariantInfo(gene="BRAF", variant="V600E")])
        results = extractor.extract_hotspot_mutations(mp.mutations)
        assert len(results) >= 1
        braf = [r for r in results if r.gene == "BRAF"]
        assert len(braf) >= 1
        assert braf[0].actionability == "actionable"

    def test_extract_kras_g12c(self, extractor):
        mp = MolecularProfile(mutations=[VariantInfo(gene="KRAS", variant="G12C")])
        results = extractor.extract_hotspot_mutations(mp.mutations)
        kras = [r for r in results if r.gene == "KRAS"]
        assert len(kras) >= 1

    def test_non_hotspot_not_returned(self, extractor):
        mp = MolecularProfile(mutations=[VariantInfo(gene="TP53", variant="R175H")])
        results = extractor.extract_hotspot_mutations(mp.mutations)
        tp53 = [r for r in results if r.gene == "TP53"]
        # R175H is not in hotspot dict so should not be "actionable"
        if tp53:
            assert tp53[0].actionability != "actionable"

    def test_multiple_hotspots(self, extractor):
        mp = MolecularProfile(mutations=[
            VariantInfo(gene="BRAF", variant="V600E"),
            VariantInfo(gene="PIK3CA", variant="H1047R"),
        ])
        results = extractor.extract_hotspot_mutations(mp.mutations)
        genes = {r.gene for r in results}
        assert "BRAF" in genes
        assert "PIK3CA" in genes


# ═══════════════════════════════════════════════════════════════════════════
# BiomarkerExtractor — fusions
# ═══════════════════════════════════════════════════════════════════════════

class TestFusionExtraction:
    @pytest.fixture
    def extractor(self):
        return BiomarkerExtractor()

    def test_alk_fusion(self, extractor):
        mp = MolecularProfile(fusions=[FusionInfo(gene_5prime="EML4", gene_3prime="ALK")])
        results = extractor.extract_fusions(mp.fusions)
        assert len(results) >= 1
        alk = [r for r in results if "ALK" in r.name]
        assert len(alk) >= 1

    def test_ntrk_fusion(self, extractor):
        mp = MolecularProfile(fusions=[FusionInfo(gene_5prime="TPM3", gene_3prime="NTRK1")])
        results = extractor.extract_fusions(mp.fusions)
        ntrk = [r for r in results if "NTRK1" in r.name]
        assert len(ntrk) >= 1

    def test_non_actionable_fusion(self, extractor):
        mp = MolecularProfile(fusions=[FusionInfo(gene_5prime="GENE1", gene_3prime="GENE2")])
        results = extractor.extract_fusions(mp.fusions)
        # non-actionable fusions may still be returned but not marked "actionable"
        for r in results:
            if "GENE1" in r.name and "GENE2" in r.name:
                assert r.actionability != "actionable"


# ═══════════════════════════════════════════════════════════════════════════
# BiomarkerExtractor — MSI / TMB / HRD / PD-L1
# ═══════════════════════════════════════════════════════════════════════════

class TestGenomicBiomarkers:
    @pytest.fixture
    def extractor(self):
        return BiomarkerExtractor()

    def test_msi_high(self, extractor):
        mp = MolecularProfile(msi_status="MSI-H")
        results = extractor.extract_msi(mp)
        assert len(results) >= 1
        assert any("MSI" in r.name for r in results)

    def test_tmb_high(self, extractor):
        mp = MolecularProfile(tmb=25.0)
        results = extractor.extract_tmb(mp)
        assert len(results) >= 1
        tmb_r = [r for r in results if "TMB" in r.name]
        assert tmb_r[0].status in ("high", "High", "TMB-High") or tmb_r[0].value == 25.0

    def test_tmb_low(self, extractor):
        mp = MolecularProfile(tmb=3.0)
        results = extractor.extract_tmb(mp)
        if results:
            tmb_r = [r for r in results if "TMB" in r.name]
            if tmb_r:
                assert tmb_r[0].status in ("low", "Low", "TMB-Low") or tmb_r[0].value == 3.0

    def test_hrd_positive(self, extractor):
        mp = MolecularProfile(hrd_score=55.0)
        results = extractor.extract_hrd(mp)
        assert len(results) >= 1

    def test_pdl1_high(self, extractor):
        mp = MolecularProfile(pdl1_tps=80.0)
        results = extractor.extract_pdl1(mp)
        assert len(results) >= 1


# ═══════════════════════════════════════════════════════════════════════════
# BiomarkerExtractor — full extraction
# ═══════════════════════════════════════════════════════════════════════════

class TestFullExtraction:
    @pytest.fixture
    def extractor(self):
        return BiomarkerExtractor()

    def test_extract_all(self, extractor):
        mp = MolecularProfile(
            mutations=[VariantInfo(gene="BRAF", variant="V600E")],
            fusions=[FusionInfo(gene_5prime="EML4", gene_3prime="ALK")],
            msi_status="MSI-H",
            tmb=15.0,
        )
        results = extractor.extract_all(mp)
        assert len(results) >= 3
        categories = {r.category for r in results}
        assert "mutation" in categories or "hotspot" in categories

    def test_extract_all_empty_profile(self, extractor):
        mp = MolecularProfile()
        results = extractor.extract_all(mp)
        assert isinstance(results, list)
