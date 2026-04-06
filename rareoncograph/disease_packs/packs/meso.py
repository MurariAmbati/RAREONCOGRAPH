"""
Mesothelioma (MESO) disease pack.

Malignant mesothelioma arises from mesothelial cells lining the pleura,
peritoneum, or pericardium. Strongly associated with asbestos exposure.
Key drivers include BAP1, NF2, CDKN2A loss. First-line is now nivolumab +
ipilimumab (CheckMate-743) or platinum/pemetrexed.
"""

from __future__ import annotations

from rareoncograph.constants import AnalogType, EvidenceTier
from rareoncograph.disease_packs.base_pack import (
    AlterationClass,
    BaseDiseasePack,
    DiseaseAnalog,
    DriverGene,
    DriverRole,
    MolecularSubtype,
    ReferenceExpressionProfile,
    StandardOfCare,
    TherapeuticApproach,
    TherapeuticTarget,
)
from rareoncograph.types import DiseaseIdentity, DiseasePackManifest


class MesotheliomaPack(BaseDiseasePack):
    """Curated knowledge pack for Malignant Mesothelioma."""

    PACK_ID = "MESO"
    DISEASE_NAME = "Mesothelioma"
    ONCOTREE_CODE = "MESO"
    VERSION = "1.0.0"
    DESCRIPTION = (
        "Aggressive mesothelial malignancy. ~3,000 cases/year in the US. "
        "BAP1/NF2/CDKN2A loss define the genomic landscape. CheckMate-743 "
        "established nivolumab + ipilimumab as first-line for unresectable "
        "pleural mesothelioma."
    )
    TAGS = ["rare", "thoracic", "mesothelial", "TCGA", "environmental"]

    def get_manifest(self) -> DiseasePackManifest:
        identity = DiseaseIdentity(
            primary_name=self.DISEASE_NAME,
            oncotree_code="MESO",
            ncit_code="C3234",
            orphacode="ORPHA:50251",
            is_rare=True,
            incidence_per_100k=1.0,
            annual_cases_usa=3000,
            description=self.DESCRIPTION,
            aliases=[
                "Malignant mesothelioma",
                "Pleural mesothelioma",
                "Peritoneal mesothelioma",
            ],
        )
        return DiseasePackManifest(
            pack_id=self.PACK_ID,
            disease_name=self.DISEASE_NAME,
            disease_identity=identity,
            version=self.VERSION,
            description=self.DESCRIPTION,
            key_pathways=[
                "Hippo pathway (NF2/Merlin)",
                "p53/Rb cell-cycle control",
                "BAP1/Polycomb epigenetics",
                "PI3K/AKT/mTOR",
                "PD-1/PD-L1 immune checkpoint",
            ],
            key_papers=[
                "29227778",  # Bueno et al. TCGA MESO 2016
                "33012972",  # CheckMate-743
                "26044705",  # Hmeljak et al. integrated analysis
                "30102717",  # BAP1 mesothelioma predisposition
                "32988960",  # DREAM trial durvalumab
            ],
            key_genes=[
                "BAP1", "NF2", "CDKN2A", "TP53", "SETD2", "DDX3X",
                "LATS2", "SETDB1", "WT1", "MTAP", "CUL1",
            ],
            public_datasets=["TCGA-MESO", "MESOMICS"],
            donor_diseases=[
                "Renal Clear Cell Carcinoma",
                "Uveal Melanoma",
            ],
            tags=self.TAGS,
        )

    def get_known_drivers(self) -> list[DriverGene]:
        return [
            DriverGene(
                gene="BAP1",
                role=DriverRole.TUMOR_SUPPRESSOR,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.57,
                description=(
                    "BAP1 loss (mutation + LOH) in ~57% of mesothelioma. "
                    "Deubiquitinase regulating Polycomb-mediated gene silencing. "
                    "Germline BAP1 mutations predispose to mesothelioma."
                ),
                key_variants=["truncating", "splice-site", "deletion", "3p21 LOH"],
                references=["29227778", "30102717"],
            ),
            DriverGene(
                gene="NF2",
                role=DriverRole.TUMOR_SUPPRESSOR,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.46,
                description=(
                    "NF2 (Merlin) loss in ~46%. Key Hippo pathway regulator. "
                    "Merlin loss activates YAP/TAZ transcriptional programs."
                ),
                key_variants=["truncating", "deletion", "22q LOH"],
                references=["29227778"],
            ),
            DriverGene(
                gene="CDKN2A",
                role=DriverRole.TUMOR_SUPPRESSOR,
                alteration_class=AlterationClass.DELETION,
                frequency=0.49,
                description=(
                    "CDKN2A homozygous deletion in ~49%. Detected by FISH in "
                    "diagnostic workup. Co-deletion with MTAP creates "
                    "therapeutic vulnerability."
                ),
                key_variants=["homozygous deletion", "9p21 loss"],
                references=["29227778"],
            ),
            DriverGene(
                gene="TP53",
                role=DriverRole.TUMOR_SUPPRESSOR,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.08,
                description="TP53 mutations in ~8%, relatively uncommon vs other cancers.",
                key_variants=["missense", "truncating"],
                references=["29227778"],
            ),
            DriverGene(
                gene="SETD2",
                role=DriverRole.TUMOR_SUPPRESSOR,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.10,
                description="SETD2 loss in ~10%, H3K36 methyltransferase.",
                key_variants=["truncating"],
                references=["29227778"],
            ),
            DriverGene(
                gene="DDX3X",
                role=DriverRole.TUMOR_SUPPRESSOR,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.06,
                description="DDX3X mutations in ~6%, RNA helicase.",
                key_variants=["missense", "truncating"],
                references=["29227778"],
            ),
            DriverGene(
                gene="LATS2",
                role=DriverRole.TUMOR_SUPPRESSOR,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.11,
                description="LATS2 loss in ~11%, Hippo pathway kinase.",
                key_variants=["truncating", "deletion"],
                references=["29227778"],
            ),
            DriverGene(
                gene="MTAP",
                role=DriverRole.TUMOR_SUPPRESSOR,
                alteration_class=AlterationClass.DELETION,
                frequency=0.45,
                description=(
                    "MTAP co-deleted with CDKN2A (~45%). Creates synthetic "
                    "lethal vulnerability to MAT2A/PRMT5 inhibition."
                ),
                key_variants=["homozygous deletion"],
                references=["29227778"],
            ),
        ]

    def get_therapeutic_targets(self) -> list[TherapeuticTarget]:
        return [
            TherapeuticTarget(
                gene="BAP1",
                biomarker="BAP1 loss / EZH2 dependency",
                drugs=["tazemetostat (EZH2 inhibitor)"],
                approach=TherapeuticApproach.TARGETED_THERAPY,
                fda_approved=False,
                notes=(
                    "BAP1-deficient mesothelioma shows EZH2 dependency. "
                    "Tazemetostat trials ongoing."
                ),
                references=["29227778"],
            ),
            TherapeuticTarget(
                gene="MTAP",
                biomarker="MTAP deletion (PRMT5 dependency)",
                drugs=["AMG 193 (MAT2A inhibitor)", "GSK3326595 (PRMT5)"],
                approach=TherapeuticApproach.TARGETED_THERAPY,
                fda_approved=False,
                notes=(
                    "MTAP-deleted tumors depend on PRMT5/MAT2A for "
                    "methionine salvage. Several trials enrolling."
                ),
                references=["29227778"],
            ),
            TherapeuticTarget(
                gene="NF2",
                biomarker="NF2 loss / mTOR activation",
                drugs=["everolimus", "VS-6766 (dual RAF/MEK)"],
                approach=TherapeuticApproach.TARGETED_THERAPY,
                fda_approved=False,
                notes="Preclinical: Merlin loss sensitizes to mTOR/MAPK inhibition.",
                references=["29227778"],
            ),
            TherapeuticTarget(
                gene="CDKN2A",
                biomarker="CDKN2A deletion / CDK4/6 intact",
                drugs=["abemaciclib", "palbociclib"],
                approach=TherapeuticApproach.TARGETED_THERAPY,
                fda_approved=False,
                notes="CDK4/6 inhibitors under investigation for CDKN2A-deleted MESO.",
                references=["29227778"],
            ),
            TherapeuticTarget(
                gene="TP53",
                biomarker="PD-L1 positive or non-epithelioid histology",
                drugs=["nivolumab", "ipilimumab"],
                approach=TherapeuticApproach.IMMUNOTHERAPY,
                fda_approved=True,
                nccn_recommended=True,
                approval_context=(
                    "CheckMate-743 (2021): nivo+ipi vs pemetrexed/platinum "
                    "as first-line. OS 18.1 vs 14.1 months. Greatest "
                    "benefit in non-epithelioid histology."
                ),
                references=["33012972"],
            ),
        ]

    def get_standard_of_care(self) -> list[StandardOfCare]:
        return [
            StandardOfCare(
                name="Nivolumab + Ipilimumab (CheckMate-743)",
                regimen=["nivolumab", "ipilimumab"],
                approach=TherapeuticApproach.IMMUNOTHERAPY,
                line="first_line",
                setting="advanced",
                median_pfs_months=6.8,
                median_os_months=18.1,
                notes=(
                    "FDA-approved Oct 2020. Greatest benefit in "
                    "non-epithelioid histology (sarcomatoid/biphasic)."
                ),
                references=["33012972"],
            ),
            StandardOfCare(
                name="Cisplatin/Pemetrexed",
                regimen=["cisplatin", "pemetrexed"],
                approach=TherapeuticApproach.CHEMOTHERAPY,
                line="first_line",
                setting="advanced",
                response_rate=0.413,
                median_pfs_months=5.7,
                median_os_months=12.1,
                notes="EMPHACIS trial (2003) established this doublet.",
                references=["12594312"],
            ),
            StandardOfCare(
                name="Carboplatin/Pemetrexed (alternative)",
                regimen=["carboplatin", "pemetrexed"],
                approach=TherapeuticApproach.CHEMOTHERAPY,
                line="first_line",
                setting="advanced",
                median_os_months=12.7,
                notes="Non-inferiority to cisplatin; better tolerated.",
                references=["29227778"],
            ),
            StandardOfCare(
                name="Pleurectomy/Decortication",
                regimen=["pleurectomy/decortication"],
                approach=TherapeuticApproach.SURGERY,
                line="first_line",
                setting="localized",
                notes="For epithelioid histology, good PS. Debated role.",
                references=["29227778"],
            ),
        ]

    def get_molecular_subtypes(self) -> list[MolecularSubtype]:
        return [
            MolecularSubtype(
                name="Epithelioid",
                description=(
                    "Most common histology (~60%). Better prognosis. "
                    "Higher BAP1 mutation rate. More likely to respond "
                    "to chemotherapy."
                ),
                defining_features=[
                    "Epithelioid histology on H&E",
                    "Calretinin+, WT1+, CK5/6+",
                    "Higher BAP1 loss rate",
                    "Lower TMB",
                ],
                frequency=0.60,
                prognosis="intermediate",
                key_genes=["BAP1", "NF2"],
                therapeutic_implications="Responds to pemetrexed/platinum. ICI benefit more modest.",
                references=["29227778"],
            ),
            MolecularSubtype(
                name="Sarcomatoid",
                description=(
                    "Aggressive histology (~15%). Higher TMB, CDKN2A loss. "
                    "Greatest ICI benefit in CheckMate-743."
                ),
                defining_features=[
                    "Sarcomatoid/spindle cell histology",
                    "High TMB",
                    "Higher CDKN2A deletion rate",
                    "EMT gene signature",
                ],
                frequency=0.15,
                prognosis="poor",
                key_genes=["CDKN2A", "LATS2"],
                therapeutic_implications=(
                    "Strong ICI benefit (nivo+ipi). Poor response to chemo."
                ),
                references=["33012972"],
            ),
            MolecularSubtype(
                name="Biphasic",
                description="Mixed epithelioid + sarcomatoid. Intermediate prognosis.",
                defining_features=[
                    "Mixed histology (≥10% each component)",
                    "Variable TMB",
                    "Intermediate molecular profile",
                ],
                frequency=0.25,
                prognosis="intermediate",
                key_genes=["BAP1", "NF2", "CDKN2A"],
                therapeutic_implications="ICI benefit depends on sarcomatoid fraction.",
                references=["29227778"],
            ),
            MolecularSubtype(
                name="Peritoneal mesothelioma",
                description=(
                    "Anatomically distinct. Higher BAP1 germline rate. "
                    "Better prognosis with CRS/HIPEC."
                ),
                defining_features=[
                    "Peritoneal primary",
                    "Higher germline BAP1 rate",
                    "Female predominance (less asbestos link)",
                    "Epithelioid histology common",
                ],
                frequency=0.15,
                prognosis="intermediate",
                key_genes=["BAP1"],
                therapeutic_implications=(
                    "CRS + HIPEC for localized disease. "
                    "Systemic therapy same as pleural."
                ),
                references=["30102717"],
            ),
        ]

    def get_reference_expression_profile(self) -> ReferenceExpressionProfile:
        return ReferenceExpressionProfile(
            source="TCGA-MESO",
            platform="RNA-Seq (Illumina HiSeq)",
            n_samples=87,
            top_overexpressed={
                "MSLN": 6.5,
                "WT1": 5.8,
                "CALB2": 5.5,
                "KRT5": 4.2,
                "VIM": 4.0,
                "UPK3B": 3.8,
                "GPM6A": 3.5,
            },
            top_underexpressed={
                "TTF1": -4.0,
                "NAPSA": -3.5,
                "SFTPB": -3.2,
                "MUC1": -2.8,
            },
            hallmark_enrichments={
                "HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION": 2.5,
                "HALLMARK_COAGULATION": 1.8,
                "HALLMARK_COMPLEMENT": 1.5,
                "HALLMARK_OXIDATIVE_PHOSPHORYLATION": -1.3,
            },
            normalization="TPM",
        )

    def get_known_analogs(self) -> list[DiseaseAnalog]:
        return [
            DiseaseAnalog(
                disease_name="Renal Clear Cell Carcinoma",
                oncotree_code="CCRCC",
                analog_type=AnalogType.PATHWAY,
                shared_pathways=["BAP1/Polycomb epigenetics"],
                shared_drivers=["BAP1", "SETD2"],
                rationale=(
                    "Both have frequent BAP1 loss (~15% ccRCC vs ~57% MESO). "
                    "Shared BAP1-dependent Polycomb biology and EZH2 "
                    "vulnerability. ICI responses in both."
                ),
                references=["29227778"],
            ),
            DiseaseAnalog(
                disease_name="Uveal Melanoma",
                oncotree_code="UVM",
                analog_type=AnalogType.PATHWAY,
                shared_pathways=["BAP1/Polycomb epigenetics"],
                shared_drivers=["BAP1"],
                rationale=(
                    "UVM and MESO are both BAP1-tumor predisposition "
                    "syndrome cancers. BAP1 germline families develop both."
                ),
                references=["30102717"],
            ),
            DiseaseAnalog(
                disease_name="Lung Squamous Cell Carcinoma",
                oncotree_code="LUSC",
                analog_type=AnalogType.SITE,
                shared_pathways=["Cell cycle (CDKN2A)"],
                shared_drivers=["CDKN2A", "TP53"],
                rationale=(
                    "Thoracic malignancy sharing CDKN2A loss. "
                    "ICI efficacy insights from LUSC inform MESO."
                ),
                references=["29227778"],
            ),
        ]
