"""
Uterine Carcinosarcoma (UCS) disease pack.

UCS (malignant mixed Müllerian tumor) is a biphasic neoplasm containing both
malignant epithelial and mesenchymal components. Highly aggressive. TP53,
PTEN, PIK3CA, and FBXW7 are frequent drivers. Now classified as a
metaplastic carcinoma rather than true sarcoma. Molecular overlaps with
high-grade serous ovarian and high-grade endometrial carcinomas.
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


class UterineCarcinosarcomaPack(BaseDiseasePack):
    """Curated knowledge pack for Uterine Carcinosarcoma (UCS)."""

    PACK_ID = "UCS"
    DISEASE_NAME = "Uterine Carcinosarcoma"
    ONCOTREE_CODE = "UCS"
    VERSION = "1.0.0"
    DESCRIPTION = (
        "Rare, aggressive biphasic uterine neoplasm (malignant mixed "
        "Müllerian tumor). ~5% of uterine malignancies but ~16% of deaths. "
        "Molecularly resembles high-grade endometrial carcinoma (TP53/PIK3CA/"
        "PTEN/FBXW7). Carboplatin/paclitaxel is standard first-line."
    )
    TAGS = ["rare", "gynecologic", "uterine", "TCGA", "biphasic"]

    def get_manifest(self) -> DiseasePackManifest:
        identity = DiseaseIdentity(
            primary_name=self.DISEASE_NAME,
            oncotree_code="UCS",
            ncit_code="C42700",
            orphacode="ORPHA:213722",
            is_rare=True,
            incidence_per_100k=0.5,
            annual_cases_usa=3000,
            description=self.DESCRIPTION,
            aliases=[
                "Malignant mixed Müllerian tumor",
                "MMMT",
                "Uterine carcinosarcoma",
                "Metaplastic carcinoma of uterus",
            ],
        )
        return DiseasePackManifest(
            pack_id=self.PACK_ID,
            disease_name=self.DISEASE_NAME,
            disease_identity=identity,
            version=self.VERSION,
            description=self.DESCRIPTION,
            key_pathways=[
                "p53/Rb cell cycle",
                "PI3K/AKT/mTOR",
                "Wnt/Notch",
                "Epithelial-mesenchymal transition",
                "DNA damage repair",
            ],
            key_papers=[
                "28577553",  # Cherniack et al. TCGA UCS 2017
                "22189791",  # GOG-261 carboplatin/paclitaxel
                "24449237",  # UCS molecular classification
                "33115681",  # Lenvatinib+pembrolizumab endometrial
                "30753828",  # UCS genomic landscape
            ],
            key_genes=[
                "TP53", "PTEN", "PIK3CA", "FBXW7", "KRAS", "PPP2R1A",
                "ARID1A", "CHD4", "CSMD3", "RPL22", "ERBB2",
                "MYC", "CCNE1",
            ],
            public_datasets=["TCGA-UCS"],
            donor_diseases=[
                "Ovarian High-Grade Serous Carcinoma",
                "Uterine Corpus Endometrial Carcinoma",
                "Uterine Leiomyosarcoma",
            ],
            tags=self.TAGS,
        )

    def get_known_drivers(self) -> list[DriverGene]:
        return [
            DriverGene(
                gene="TP53",
                role=DriverRole.TUMOR_SUPPRESSOR,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.91,
                description=(
                    "TP53 mutations in ~91% of UCS — nearly universal, "
                    "similar to high-grade serous ovarian. Defines the "
                    "aggressive molecular phenotype."
                ),
                key_variants=["R175H", "R248W", "R273H", "R282W", "Y220C"],
                references=["28577553"],
            ),
            DriverGene(
                gene="PTEN",
                role=DriverRole.TUMOR_SUPPRESSOR,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.19,
                description=(
                    "PTEN loss in ~19%. PI3K pathway activation. "
                    "Overlap with endometrioid endometrial carcinoma."
                ),
                key_variants=["truncating", "deletion", "missense"],
                references=["28577553"],
            ),
            DriverGene(
                gene="PIK3CA",
                role=DriverRole.ONCOGENE,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.19,
                description=(
                    "PIK3CA hotspot mutations in ~19%. Often co-occurs "
                    "with PTEN loss for dual PI3K activation."
                ),
                key_variants=["E545K", "H1047R", "E542K"],
                references=["28577553"],
            ),
            DriverGene(
                gene="FBXW7",
                role=DriverRole.TUMOR_SUPPRESSOR,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.22,
                description=(
                    "FBXW7 mutations in ~22%. Ubiquitin ligase targeting "
                    "cyclin E, MYC, Notch. Characteristic of UCS within "
                    "endometrial cancer spectrum."
                ),
                key_variants=["R465C", "R505C", "R479Q"],
                references=["28577553"],
            ),
            DriverGene(
                gene="KRAS",
                role=DriverRole.ONCOGENE,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.12,
                description="KRAS mutations in ~12%. RAS/MAPK pathway activation.",
                key_variants=["G12D", "G12V", "G12C"],
                references=["28577553"],
            ),
            DriverGene(
                gene="PPP2R1A",
                role=DriverRole.ONCOGENE,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.12,
                description=(
                    "PPP2R1A missense mutations in ~12%. Disrupts PP2A "
                    "phosphatase tumor suppressor complex. Enriched in "
                    "serous-like uterine cancers."
                ),
                key_variants=["P179R", "R183W", "S256F"],
                references=["28577553"],
            ),
            DriverGene(
                gene="ARID1A",
                role=DriverRole.TUMOR_SUPPRESSOR,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.12,
                description="ARID1A loss in ~12%, SWI/SNF chromatin remodeling.",
                key_variants=["truncating"],
                references=["28577553"],
            ),
            DriverGene(
                gene="CHD4",
                role=DriverRole.TUMOR_SUPPRESSOR,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.10,
                description="CHD4 mutations in ~10%, NuRD complex component.",
                key_variants=["missense", "truncating"],
                references=["28577553"],
            ),
            DriverGene(
                gene="CCNE1",
                role=DriverRole.ONCOGENE,
                alteration_class=AlterationClass.AMPLIFICATION,
                frequency=0.14,
                description="CCNE1 amplification in ~14%, cell-cycle driver.",
                key_variants=["amplification"],
                references=["28577553"],
            ),
            DriverGene(
                gene="MYC",
                role=DriverRole.ONCOGENE,
                alteration_class=AlterationClass.AMPLIFICATION,
                frequency=0.12,
                description="MYC amplification in ~12%, transcriptional driver.",
                key_variants=["amplification"],
                references=["28577553"],
            ),
            DriverGene(
                gene="ERBB2",
                role=DriverRole.ONCOGENE,
                alteration_class=AlterationClass.AMPLIFICATION,
                frequency=0.07,
                description="ERBB2 amplification in ~7%, HER2-targeted therapy potential.",
                key_variants=["amplification"],
                references=["28577553"],
            ),
        ]

    def get_therapeutic_targets(self) -> list[TherapeuticTarget]:
        return [
            TherapeuticTarget(
                gene="PIK3CA",
                biomarker="PIK3CA mutation or PTEN loss",
                drugs=["alpelisib", "everolimus"],
                approach=TherapeuticApproach.TARGETED_THERAPY,
                fda_approved=False,
                notes=(
                    "PI3K/mTOR inhibitors under investigation for PI3K-altered "
                    "endometrial/UCS. Alpelisib approved for PIK3CA-mutant breast."
                ),
                references=["28577553"],
            ),
            TherapeuticTarget(
                gene="ERBB2",
                biomarker="HER2 amplification (~7%)",
                drugs=["trastuzumab deruxtecan", "trastuzumab + pertuzumab"],
                approach=TherapeuticApproach.TARGETED_THERAPY,
                fda_approved=False,
                nccn_recommended=True,
                notes="DESTINY-PanTumor02 expanding to HER2+ uterine cancers.",
                references=["28577553"],
            ),
            TherapeuticTarget(
                gene="TP53",
                biomarker="MSI-H / dMMR subset",
                drugs=["pembrolizumab", "dostarlimab"],
                approach=TherapeuticApproach.IMMUNOTHERAPY,
                fda_approved=True,
                nccn_recommended=True,
                approval_context=(
                    "Dostarlimab (GARNET) and pembrolizumab approved for "
                    "dMMR/MSI-H solid tumors. ~5-10% of UCS are MSI-H."
                ),
                references=["28577553"],
            ),
            TherapeuticTarget(
                gene="TP53",
                biomarker="pMMR / non-MSI-H endometrial-like",
                drugs=["lenvatinib", "pembrolizumab"],
                approach=TherapeuticApproach.COMBINATION,
                fda_approved=True,
                nccn_recommended=True,
                approval_context=(
                    "Lenvatinib + pembrolizumab (KEYNOTE-775) FDA-approved "
                    "for non-MSI-H advanced endometrial carcinoma. UCS "
                    "included in trials as uterine cancer."
                ),
                references=["33115681"],
            ),
            TherapeuticTarget(
                gene="CCNE1",
                biomarker="CCNE1 amplification",
                drugs=["berzosertib (ATR inhibitor)", "adavosertib (WEE1 inhibitor)"],
                approach=TherapeuticApproach.TARGETED_THERAPY,
                fda_approved=False,
                notes="CCNE1-amplified tumors may have replication stress vulnerability.",
                references=["28577553"],
            ),
        ]

    def get_standard_of_care(self) -> list[StandardOfCare]:
        return [
            StandardOfCare(
                name="Total abdominal hysterectomy + BSO + staging",
                regimen=["TAH-BSO", "omentectomy", "lymph node dissection"],
                approach=TherapeuticApproach.SURGERY,
                line="first_line",
                setting="localized",
                notes="Primary surgical staging and debulking. Similar to ovarian approach.",
                references=["22189791"],
            ),
            StandardOfCare(
                name="Carboplatin + Paclitaxel (GOG-261)",
                regimen=["carboplatin", "paclitaxel"],
                approach=TherapeuticApproach.CHEMOTHERAPY,
                line="first_line",
                setting="advanced",
                response_rate=0.54,
                median_pfs_months=5.8,
                median_os_months=15.2,
                notes=(
                    "GOG-261 established carbo/tax non-inferior to "
                    "ifosfamide/paclitaxel with better tolerability."
                ),
                references=["22189791"],
            ),
            StandardOfCare(
                name="Ifosfamide + Paclitaxel",
                regimen=["ifosfamide", "paclitaxel"],
                approach=TherapeuticApproach.CHEMOTHERAPY,
                line="first_line",
                setting="advanced",
                response_rate=0.45,
                notes="GOG-161/261 historical regimen. More toxic than carbo/tax.",
                references=["22189791"],
            ),
            StandardOfCare(
                name="Lenvatinib + Pembrolizumab (second-line, pMMR)",
                regimen=["lenvatinib", "pembrolizumab"],
                approach=TherapeuticApproach.COMBINATION,
                line="second_line",
                setting="advanced",
                response_rate=0.32,
                median_pfs_months=7.2,
                median_os_months=17.4,
                notes="For pMMR/non-MSI-H UCS as part of endometrial cancer label.",
                references=["33115681"],
            ),
            StandardOfCare(
                name="Adjuvant radiation",
                regimen=["pelvic EBRT ± vaginal cuff brachytherapy"],
                approach=TherapeuticApproach.RADIATION,
                line="adjuvant",
                setting="localized",
                notes="Reduces local recurrence. OS benefit not clearly proven.",
                references=["28577553"],
            ),
        ]

    def get_molecular_subtypes(self) -> list[MolecularSubtype]:
        return [
            MolecularSubtype(
                name="Serous-like (TP53-mutant, high SCNA)",
                description=(
                    "Resembles high-grade serous ovarian carcinoma. "
                    "Near-universal TP53 mutation, high SCNA, CCNE1/MYC "
                    "amplification. Most common subtype."
                ),
                defining_features=[
                    "TP53 mutation",
                    "High somatic copy number alterations",
                    "CCNE1, MYC amplification",
                    "Low TMB (<5 mut/Mb)",
                    "Homologous recombination deficiency subset",
                ],
                frequency=0.60,
                prognosis="poor",
                key_genes=["TP53", "CCNE1", "MYC", "PPP2R1A"],
                therapeutic_implications=(
                    "Platinum-based chemotherapy. HRD subset may benefit "
                    "from PARP inhibitors."
                ),
                references=["28577553"],
            ),
            MolecularSubtype(
                name="Endometrioid-like (PTEN/PIK3CA/ARID1A)",
                description=(
                    "Molecular overlap with endometrioid endometrial carcinoma. "
                    "PI3K pathway activation, ARID1A loss."
                ),
                defining_features=[
                    "PTEN loss",
                    "PIK3CA hotspot mutation",
                    "ARID1A loss",
                    "Often co-occurring TP53 mutation",
                ],
                frequency=0.20,
                prognosis="intermediate",
                key_genes=["PTEN", "PIK3CA", "ARID1A", "TP53"],
                therapeutic_implications="PI3K/mTOR inhibitor candidates.",
                references=["28577553"],
            ),
            MolecularSubtype(
                name="MSI-H / POLE ultramutated",
                description=(
                    "Hypermutated subset with microsatellite instability or "
                    "POLE exonuclease domain mutations. Best prognosis."
                ),
                defining_features=[
                    "MSI-H / dMMR (MLH1/MSH2/MSH6/PMS2)",
                    "High TMB (>10 mut/Mb)",
                    "POLE exonuclease domain mutation (ultra-rare in UCS)",
                ],
                frequency=0.08,
                prognosis="favorable",
                key_genes=["MLH1", "MSH2", "MSH6", "PMS2", "POLE"],
                therapeutic_implications=(
                    "Immune checkpoint blockade effective. "
                    "Dostarlimab/pembrolizumab approved."
                ),
                references=["28577553"],
            ),
            MolecularSubtype(
                name="Copy-number low (p53 wild-type, no specific features)",
                description="Small subset with no clear molecular classification.",
                defining_features=[
                    "TP53 wild-type (rare in UCS)",
                    "Low SCNA",
                    "No MSI-H",
                    "Variable PTEN/KRAS alterations",
                ],
                frequency=0.12,
                prognosis="intermediate",
                key_genes=["KRAS", "FBXW7"],
                therapeutic_implications="Standard chemotherapy; consider clinical trials.",
                references=["28577553"],
            ),
        ]

    def get_reference_expression_profile(self) -> ReferenceExpressionProfile:
        return ReferenceExpressionProfile(
            source="TCGA-UCS",
            platform="RNA-Seq (Illumina HiSeq)",
            n_samples=57,
            top_overexpressed={
                "VIM": 5.5,
                "S100A4": 5.0,
                "ACTA2": 4.5,
                "ZEB1": 4.0,
                "TWIST1": 3.8,
                "MMP2": 3.5,
                "MMP9": 3.2,
                "SNAI2": 3.0,
                "COL1A1": 2.8,
            },
            top_underexpressed={
                "ESR1": -4.0,
                "PGR": -3.8,
                "PTEN": -3.0,
                "CDH1": -2.5,
            },
            hallmark_enrichments={
                "HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION": 3.0,
                "HALLMARK_E2F_TARGETS": 2.2,
                "HALLMARK_G2M_CHECKPOINT": 2.0,
                "HALLMARK_P53_PATHWAY": 1.8,
                "HALLMARK_ESTROGEN_RESPONSE_EARLY": -2.5,
            },
            normalization="TPM",
        )

    def get_known_analogs(self) -> list[DiseaseAnalog]:
        return [
            DiseaseAnalog(
                disease_name="Ovarian High-Grade Serous Carcinoma",
                oncotree_code="HGSOC",
                analog_type=AnalogType.PATHWAY,
                shared_pathways=["p53/Rb", "Homologous recombination"],
                shared_drivers=["TP53", "CCNE1", "MYC"],
                rationale=(
                    "UCS serous-like subtype is molecularly near-identical "
                    "to HGSOC. Both TP53-universal with high SCNA. "
                    "Platinum-responsive. PARP inhibitor potential in HRD+."
                ),
                evidence_tier=EvidenceTier.CURATED_DIRECT,
                references=["28577553"],
            ),
            DiseaseAnalog(
                disease_name="Uterine Corpus Endometrial Carcinoma",
                oncotree_code="UCEC",
                analog_type=AnalogType.LINEAGE,
                shared_pathways=["PI3K/AKT/mTOR", "Wnt"],
                shared_drivers=["TP53", "PTEN", "PIK3CA", "ARID1A"],
                rationale=(
                    "UCS is now classified as metaplastic endometrial "
                    "carcinoma. Shares uterine origin and many drivers. "
                    "Lenvatinib+pembrolizumab approved for both."
                ),
                evidence_tier=EvidenceTier.CURATED_DIRECT,
                references=["28577553", "33115681"],
            ),
            DiseaseAnalog(
                disease_name="Uterine Leiomyosarcoma",
                oncotree_code="ULMS",
                analog_type=AnalogType.SITE,
                shared_pathways=["p53/Rb cell cycle"],
                shared_drivers=["TP53", "RB1"],
                rationale=(
                    "Both aggressive uterine malignancies. Leiomyosarcoma "
                    "is truly mesenchymal; UCS has mesenchymal component. "
                    "Different management but clinical overlap."
                ),
                references=["28577553"],
            ),
            DiseaseAnalog(
                disease_name="Triple-Negative Breast Cancer",
                oncotree_code="TNBC",
                analog_type=AnalogType.PATHWAY,
                shared_pathways=["p53/Rb", "BRCAness/HRD"],
                shared_drivers=["TP53", "PIK3CA"],
                rationale=(
                    "Both TP53-driven, high SCNA, HRD subset. "
                    "Platinum and immunotherapy response parallels."
                ),
                references=["28577553"],
            ),
        ]
