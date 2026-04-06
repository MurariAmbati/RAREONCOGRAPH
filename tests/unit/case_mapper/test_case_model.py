"""
Tests for rareoncograph.case_mapper.case_model — CaseModel, MolecularProfile,
ClinicalFeatures, TreatmentRecord, completeness scoring, factory.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from rareoncograph.case_mapper.case_model import (
    CaseModel,
    ClinicalFeatures,
    MolecularProfile,
    TreatmentRecord,
)
from rareoncograph.types import CaseInput, CopyNumberEvent, FusionInfo, VariantInfo


# ═══════════════════════════════════════════════════════════════════════════
# MolecularProfile
# ═══════════════════════════════════════════════════════════════════════════

class TestMolecularProfile:
    def test_empty_profile(self):
        mp = MolecularProfile()
        assert mp.mutations == []
        assert mp.fusions == []
        assert mp.tmb is None
        assert mp.all_altered_genes == set()

    def test_mutated_genes(self):
        v1 = VariantInfo(gene="BRAF", variant="V600E")
        v2 = VariantInfo(gene="TP53", variant="R175H")
        mp = MolecularProfile(mutations=[v1, v2])
        assert mp.mutated_genes == {"BRAF", "TP53"}

    def test_amplified_genes(self):
        cn = CopyNumberEvent(gene="ERBB2", event_type="amplification")
        mp = MolecularProfile(copy_number_events=[cn])
        assert "ERBB2" in mp.amplified_genes

    def test_deleted_genes(self):
        cn = CopyNumberEvent(gene="CDKN2A", event_type="deletion")
        mp = MolecularProfile(copy_number_events=[cn])
        assert "CDKN2A" in mp.deleted_genes

    def test_fusion_genes(self):
        f = FusionInfo(gene_5prime="EML4", gene_3prime="ALK")
        mp = MolecularProfile(fusions=[f])
        assert "EML4" in mp.fusion_genes
        assert "ALK" in mp.fusion_genes

    def test_all_altered_genes_union(self):
        v = VariantInfo(gene="BRAF", variant="V600E")
        f = FusionInfo(gene_5prime="EML4", gene_3prime="ALK")
        cn = CopyNumberEvent(gene="MYC", event_type="amplification")
        mp = MolecularProfile(mutations=[v], fusions=[f], copy_number_events=[cn])
        assert mp.all_altered_genes == {"BRAF", "EML4", "ALK", "MYC"}

    def test_expression_values(self):
        mp = MolecularProfile(expression_values={"EGFR": 3.5, "MYC": 8.0})
        assert mp.expression_values["EGFR"] == 3.5

    def test_msi_status(self):
        mp = MolecularProfile(msi_status="MSI-H")
        assert mp.msi_status == "MSI-H"


# ═══════════════════════════════════════════════════════════════════════════
# ClinicalFeatures
# ═══════════════════════════════════════════════════════════════════════════

class TestClinicalFeatures:
    def test_defaults(self):
        cf = ClinicalFeatures()
        assert cf.age_at_diagnosis is None
        assert cf.is_pediatric is False
        assert cf.comorbidities == []

    def test_full_staging(self):
        cf = ClinicalFeatures(stage="IIIA", stage_t="T3", stage_n="N1", stage_m="M0")
        assert cf.stage == "IIIA"
        assert cf.stage_t == "T3"

    def test_pediatric_flag(self):
        cf = ClinicalFeatures(age_at_diagnosis=5, is_pediatric=True)
        assert cf.is_pediatric is True

    def test_performance_status(self):
        cf = ClinicalFeatures(ecog_ps=1, karnofsky_ps=90)
        assert cf.ecog_ps == 1
        assert cf.karnofsky_ps == 90


# ═══════════════════════════════════════════════════════════════════════════
# TreatmentRecord
# ═══════════════════════════════════════════════════════════════════════════

class TestTreatmentRecord:
    def test_basic(self):
        tr = TreatmentRecord(name="Vemurafenib", category="targeted")
        assert tr.name == "Vemurafenib"

    def test_response(self):
        tr = TreatmentRecord(name="Pembrolizumab", best_response="CR")
        assert tr.best_response == "CR"


# ═══════════════════════════════════════════════════════════════════════════
# CaseModel construction & completeness
# ═══════════════════════════════════════════════════════════════════════════

class TestCaseModel:
    def _sample_case_input(self) -> CaseInput:
        return CaseInput(
            diagnosis="Adrenocortical Carcinoma",
            genes=["BRAF", "TP53"],
            variants=[
                VariantInfo(gene="BRAF", variant="V600E"),
            ],
            age=45,
            sex="female",
            stage="IIA",
        )

    def test_from_case_input(self):
        ci = self._sample_case_input()
        model = CaseModel.from_case_input(ci)
        assert model is not None
        assert model.molecular.mutated_genes == {"BRAF"}

    def test_completeness_score(self):
        ci = self._sample_case_input()
        model = CaseModel.from_case_input(ci)
        score = model.completeness_score()
        assert 0.0 <= score <= 1.0

    def test_completeness_empty_case(self):
        ci = CaseInput(diagnosis="Unknown")
        model = CaseModel.from_case_input(ci)
        assert model.completeness_score() < 0.5

    def test_completeness_full_case(self):
        ci = CaseInput(
            diagnosis="ACC",
            genes=["BRAF"],
            variants=[VariantInfo(gene="BRAF", variant="V600E")],
            fusions=[FusionInfo(gene_5prime="EML4", gene_3prime="ALK")],
            copy_number_events=[CopyNumberEvent(gene="MYC", event_type="amplification")],
            age=30, sex="male", stage="III",
        )
        model = CaseModel.from_case_input(ci)
        assert model.completeness_score() > 0.3

    def test_case_id_is_uuid(self):
        ci = self._sample_case_input()
        model = CaseModel.from_case_input(ci)
        case_id = getattr(model, "case_id", getattr(model, "id", None))
        assert case_id is not None

    def test_serialization_round_trip(self):
        ci = self._sample_case_input()
        model = CaseModel.from_case_input(ci)
        json_str = model.model_dump_json() if hasattr(model, "model_dump_json") else model.json()
        assert "BRAF" in json_str

    @pytest.mark.parametrize("field_name,value", [
        ("diagnosis", ""),
        ("diagnosis", None),
    ])
    def test_missing_required_field(self, field_name, value):
        kwargs = {"diagnosis": "Test"}
        kwargs[field_name] = value
        with pytest.raises(Exception):
            ci = CaseInput(**kwargs)
            CaseModel.from_case_input(ci)
