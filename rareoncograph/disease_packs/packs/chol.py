"""
Cholangiocarcinoma (CHOL) disease pack.

Cholangiocarcinoma encompasses intrahepatic (iCCA), perihilar (pCCA), and
distal (dCCA) bile duct cancers. Incidence ~1-2 per 100,000 in Western
countries. Key actionable alterations include FGFR2 fusions (iCCA-specific),
IDH1/2 mutations, and BRCA/HRD. Pemigatinib and futibatinib are FDA-approved
for FGFR2-rearranged iCCA.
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


class CholangiocarcinomaPack(BaseDiseasePack):
    """Curated knowledge pack for Cholangiocarcinoma."""

    PACK_ID = "CHOL"
    DISEASE_NAME = "Cholangiocarcinoma"
    ONCOTREE_CODE = "CHOL"
    VERSION = "1.0.0"
    DESCRIPTION = (
        "Biliary tract cancer arising from bile duct epithelium. FGFR2 fusions "
        "define an actionable iCCA subset. IDH1/2 hotspot mutations are "
        "targetable with ivosidenib. Gemcitabine/cisplatin + durvalumab is "
        "new first-line standard (TOPAZ-1)."
    )
    TAGS = ["rare", "hepatobiliary", "biliary", "TCGA"]

    def get_manifest(self) -> DiseasePackManifest:
        identity = DiseaseIdentity(
            primary_name=self.DISEASE_NAME,
            oncotree_code="CHOL",
            ncit_code="C4436",
            orphacode="ORPHA:99978",
            is_rare=True,
            incidence_per_100k=1.5,
            annual_cases_usa=8000,
            description=self.DESCRIPTION,
            aliases=[
                "Bile duct cancer",
                "Intrahepatic cholangiocarcinoma",
                "Extrahepatic cholangiocarcinoma",
            ],
        )
        return DiseasePackManifest(
            pack_id=self.PACK_ID,
            disease_name=self.DISEASE_NAME,
            disease_identity=identity,
            version=self.VERSION,
            description=self.DESCRIPTION,
            key_pathways=[
                "FGFR signaling",
                "IDH/2-HG epigenetic reprogramming",
                "RAS/MAPK",
                "PI3K/AKT/mTOR",
                "Notch signaling",
                "DNA damage repair (HRD)",
            ],
            key_papers=[
                "25608663",  # Nakamura et al. iCCA genomics
                "33844638",  # FIGHT-202 pemigatinib approval
                "34551309",  # ClarIDHy ivosidenib
                "36543275",  # TOPAZ-1 durvalumab
                "31999946",  # FOENIX futibatinib
            ],
            key_genes=[
                "FGFR2", "IDH1", "IDH2", "KRAS", "TP53", "ARID1A",
                "BAP1", "PBRM1", "SMAD4", "BRAF", "ERBB2", "BRCA1",
                "BRCA2", "PIK3CA", "NRAS",
            ],
            public_datasets=["TCGA-CHOL", "ICGC-BTCA"],
            donor_diseases=[
                "Hepatocellular Carcinoma",
                "Pancreatic Adenocarcinoma",
                "Gallbladder Cancer",
            ],
            tags=self.TAGS,
        )

    def get_known_drivers(self) -> list[DriverGene]:
        return [
            DriverGene(
                gene="FGFR2",
                role=DriverRole.ONCOGENE,
                alteration_class=AlterationClass.FUSION,
                frequency=0.15,
                description=(
                    "FGFR2 fusions/rearrangements in ~15% of iCCA (rare in "
                    "eCCA). Partners include BICC1, AHCYL1, TACC3, MGEA5. "
                    "Constitutive FGFR2 kinase activation."
                ),
                key_variants=["FGFR2-BICC1", "FGFR2-AHCYL1", "FGFR2-TACC3"],
                references=["25608663", "33844638"],
            ),
            DriverGene(
                gene="IDH1",
                role=DriverRole.ONCOGENE,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.13,
                description=(
                    "IDH1 R132 hotspot mutations in ~13% of iCCA. Produce "
                    "2-hydroxyglutarate causing epigenetic reprogramming and "
                    "differentiation block."
                ),
                key_variants=["R132C", "R132L", "R132G", "R132H"],
                references=["25608663", "34551309"],
            ),
            DriverGene(
                gene="IDH2",
                role=DriverRole.ONCOGENE,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.05,
                description="IDH2 R172 mutations in ~5% of iCCA, similar biology to IDH1.",
                key_variants=["R172K", "R172S"],
                references=["25608663"],
            ),
            DriverGene(
                gene="KRAS",
                role=DriverRole.ONCOGENE,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.22,
                description=(
                    "KRAS mutations in ~22% (more common in eCCA). "
                    "Mutually exclusive with FGFR2 fusions."
                ),
                key_variants=["G12D", "G12V", "G12C"],
                references=["25608663"],
            ),
            DriverGene(
                gene="TP53",
                role=DriverRole.TUMOR_SUPPRESSOR,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.27,
                description="TP53 mutations in ~27%, enriched in eCCA and advanced disease.",
                key_variants=["R175H", "R248W", "R273H"],
                references=["25608663"],
            ),
            DriverGene(
                gene="ARID1A",
                role=DriverRole.TUMOR_SUPPRESSOR,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.18,
                description="ARID1A loss in ~18%, SWI/SNF chromatin remodeling.",
                key_variants=["truncating"],
                references=["25608663"],
            ),
            DriverGene(
                gene="BAP1",
                role=DriverRole.TUMOR_SUPPRESSOR,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.10,
                description="BAP1 loss in ~10% of iCCA, epigenetic regulator.",
                key_variants=["truncating", "deletion"],
                references=["25608663"],
            ),
            DriverGene(
                gene="SMAD4",
                role=DriverRole.TUMOR_SUPPRESSOR,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.08,
                description="SMAD4 loss in ~8%, TGF-beta pathway disruption.",
                key_variants=["truncating", "homozygous deletion"],
                references=["25608663"],
            ),
            DriverGene(
                gene="ERBB2",
                role=DriverRole.ONCOGENE,
                alteration_class=AlterationClass.AMPLIFICATION,
                frequency=0.05,
                description=(
                    "ERBB2 amplification/mutation in ~5% of eCCA. "
                    "Actionable with anti-HER2 therapy."
                ),
                key_variants=["amplification", "S310F", "V842I"],
                references=["25608663"],
            ),
            DriverGene(
                gene="BRAF",
                role=DriverRole.ONCOGENE,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.05,
                description="BRAF V600E in ~5%, potentially actionable.",
                key_variants=["V600E"],
                references=["25608663"],
            ),
        ]

    def get_therapeutic_targets(self) -> list[TherapeuticTarget]:
        return [
            TherapeuticTarget(
                gene="FGFR2",
                biomarker="FGFR2 fusion or rearrangement",
                drugs=["pemigatinib", "futibatinib", "infigratinib"],
                approach=TherapeuticApproach.TARGETED_THERAPY,
                fda_approved=True,
                nccn_recommended=True,
                approval_context=(
                    "Pemigatinib (FIGHT-202, 2020) and futibatinib "
                    "(FOENIX-CCA2, 2022) FDA-approved for previously treated "
                    "FGFR2-rearranged iCCA."
                ),
                notes="ORR ~36-42%; median DOR ~7-9 months.",
                references=["33844638", "31999946"],
            ),
            TherapeuticTarget(
                gene="IDH1",
                biomarker="IDH1 R132 mutation",
                drugs=["ivosidenib"],
                approach=TherapeuticApproach.TARGETED_THERAPY,
                fda_approved=True,
                nccn_recommended=True,
                approval_context="ClarIDHy phase III: PFS 2.7 vs 1.4 months; OS benefit with crossover adjustment.",
                references=["34551309"],
            ),
            TherapeuticTarget(
                gene="ERBB2",
                biomarker="HER2 amplification/overexpression",
                drugs=["trastuzumab deruxtecan", "pertuzumab + trastuzumab"],
                approach=TherapeuticApproach.TARGETED_THERAPY,
                fda_approved=False,
                nccn_recommended=True,
                notes="MyPathway basket trial: ORR ~23% for BTC with HER2.",
                references=["25608663"],
            ),
            TherapeuticTarget(
                gene="BRAF",
                biomarker="BRAF V600E",
                drugs=["dabrafenib + trametinib"],
                approach=TherapeuticApproach.TARGETED_THERAPY,
                fda_approved=True,
                approval_context="ROAR basket (2020): ORR ~51% for BRAF V600E BTC.",
                references=["25608663"],
            ),
            TherapeuticTarget(
                gene="BRCA1",
                biomarker="BRCA1/2 mutation or HRD",
                drugs=["olaparib", "rucaparib"],
                approach=TherapeuticApproach.TARGETED_THERAPY,
                fda_approved=False,
                notes="PARP inhibitors under investigation for HRD+ BTC.",
                references=["25608663"],
            ),
        ]

    def get_standard_of_care(self) -> list[StandardOfCare]:
        return [
            StandardOfCare(
                name="Gemcitabine + Cisplatin + Durvalumab (TOPAZ-1)",
                regimen=["gemcitabine", "cisplatin", "durvalumab"],
                approach=TherapeuticApproach.COMBINATION,
                line="first_line",
                setting="advanced",
                response_rate=0.267,
                median_pfs_months=7.2,
                median_os_months=12.8,
                notes=(
                    "TOPAZ-1 (2022): first positive phase III adding "
                    "immunotherapy to gem/cis in BTC. Now standard first-line."
                ),
                references=["36543275"],
            ),
            StandardOfCare(
                name="Gemcitabine + Cisplatin (ABC-02)",
                regimen=["gemcitabine", "cisplatin"],
                approach=TherapeuticApproach.CHEMOTHERAPY,
                line="first_line",
                setting="advanced",
                response_rate=0.263,
                median_pfs_months=8.0,
                median_os_months=11.7,
                notes="ABC-02 landmark trial (2010) established gem/cis.",
                references=["20071344"],
            ),
            StandardOfCare(
                name="FOLFOX (ABC-06)",
                regimen=["oxaliplatin", "5-fluorouracil", "leucovorin"],
                approach=TherapeuticApproach.CHEMOTHERAPY,
                line="second_line",
                setting="advanced",
                median_os_months=6.2,
                notes="ABC-06: first positive second-line trial in BTC.",
                references=["31530997"],
            ),
            StandardOfCare(
                name="Surgical resection (localized)",
                regimen=["hepatic resection", "Whipple procedure"],
                approach=TherapeuticApproach.SURGERY,
                line="first_line",
                setting="localized",
                notes="Only curative option. R0 rate ~60-80% for iCCA.",
                references=["25608663"],
            ),
        ]

    def get_molecular_subtypes(self) -> list[MolecularSubtype]:
        return [
            MolecularSubtype(
                name="IDH-mutant (hypermethylated)",
                description=(
                    "IDH1/2 mutant iCCA with CpG island hypermethylation. "
                    "Blocks hepatocyte differentiation, creates dependency on "
                    "2-HG. Generally better prognosis."
                ),
                defining_features=[
                    "IDH1 or IDH2 hotspot mutation",
                    "CIMP-high",
                    "Lower KRAS mutation rate",
                    "Mutually exclusive with FGFR2 fusions",
                ],
                frequency=0.15,
                prognosis="intermediate",
                key_genes=["IDH1", "IDH2"],
                therapeutic_implications="Actionable with ivosidenib.",
                references=["25608663", "34551309"],
            ),
            MolecularSubtype(
                name="FGFR2-rearranged",
                description=(
                    "iCCA with FGFR2 fusions or rearrangements, often with "
                    "low mutation burden and young onset."
                ),
                defining_features=[
                    "FGFR2 fusion (BICC1, AHCYL1, TACC3, others)",
                    "Low TMB",
                    "Small duct iCCA histology",
                ],
                frequency=0.13,
                prognosis="intermediate",
                key_genes=["FGFR2"],
                therapeutic_implications=(
                    "FDA-approved FGFR inhibitors: pemigatinib, futibatinib."
                ),
                references=["33844638", "31999946"],
            ),
            MolecularSubtype(
                name="KRAS/TP53-mutant (proliferative)",
                description=(
                    "High proliferative subgroup with KRAS and TP53 co-mutation. "
                    "More common in eCCA. Aggressive biology."
                ),
                defining_features=[
                    "KRAS activating mutation",
                    "TP53 loss of function",
                    "High proliferative index",
                    "RAS/MAPK pathway activation",
                ],
                frequency=0.20,
                prognosis="poor",
                key_genes=["KRAS", "TP53", "SMAD4"],
                therapeutic_implications="Limited targeted options; chemotherapy backbone.",
                references=["25608663"],
            ),
            MolecularSubtype(
                name="Chromatin remodeling-deficient",
                description=(
                    "Tumors with BAP1/ARID1A/PBRM1 loss. Epigenetic "
                    "dysregulation without clear RAS activation."
                ),
                defining_features=[
                    "BAP1 loss",
                    "ARID1A truncating mutation",
                    "PBRM1 loss",
                    "SWI/SNF complex disruption",
                ],
                frequency=0.15,
                prognosis="intermediate",
                key_genes=["BAP1", "ARID1A", "PBRM1"],
                therapeutic_implications=(
                    "Potential sensitivity to EZH2 inhibitors; immune "
                    "checkpoint response under investigation."
                ),
                references=["25608663"],
            ),
        ]

    def get_reference_expression_profile(self) -> ReferenceExpressionProfile:
        return ReferenceExpressionProfile(
            source="TCGA-CHOL",
            platform="RNA-Seq (Illumina HiSeq)",
            n_samples=36,
            top_overexpressed={
                "MUC1": 5.2,
                "EPCAM": 4.8,
                "KRT19": 4.5,
                "KRT7": 4.3,
                "SOX9": 3.9,
                "MUC5AC": 3.5,
                "SPP1": 3.2,
                "S100P": 3.0,
            },
            top_underexpressed={
                "ALB": -5.5,
                "CYP3A4": -4.8,
                "CYP2E1": -4.2,
                "APOB": -3.9,
                "TF": -3.5,
            },
            hallmark_enrichments={
                "HALLMARK_KRAS_SIGNALING_UP": 2.0,
                "HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION": 1.7,
                "HALLMARK_INFLAMMATORY_RESPONSE": 1.5,
                "HALLMARK_BILE_ACID_METABOLISM": -2.5,
            },
            normalization="TPM",
        )

    def get_known_analogs(self) -> list[DiseaseAnalog]:
        return [
            DiseaseAnalog(
                disease_name="Hepatocellular Carcinoma",
                oncotree_code="HCC",
                analog_type=AnalogType.LINEAGE,
                shared_pathways=["Notch", "Wnt/beta-catenin"],
                shared_drivers=["TP53", "ARID1A", "BAP1"],
                rationale=(
                    "Both arise from hepatic progenitor cells. Combined "
                    "HCC-CCA tumors exist. Share hepatic microenvironment "
                    "and biliary differentiation programs."
                ),
                references=["25608663"],
            ),
            DiseaseAnalog(
                disease_name="Pancreatic Adenocarcinoma",
                oncotree_code="PAAD",
                analog_type=AnalogType.PATHWAY,
                shared_pathways=["RAS/MAPK", "TGF-beta"],
                shared_drivers=["KRAS", "TP53", "SMAD4"],
                rationale=(
                    "eCCA shares KRAS/TP53/SMAD4 driver landscape with PDAC "
                    "and responds to similar chemotherapy regimens."
                ),
                references=["25608663"],
            ),
            DiseaseAnalog(
                disease_name="Gallbladder Cancer",
                oncotree_code="GBC",
                analog_type=AnalogType.LINEAGE,
                shared_pathways=["RAS/MAPK", "ERBB signaling"],
                shared_drivers=["KRAS", "TP53", "ERBB2"],
                rationale=(
                    "Part of the biliary tract cancer family. Treated with "
                    "same backbone chemotherapy (gem/cis)."
                ),
                references=["25608663"],
            ),
            DiseaseAnalog(
                disease_name="Acute Myeloid Leukemia",
                oncotree_code="AML",
                analog_type=AnalogType.PATHWAY,
                shared_pathways=["IDH/2-HG epigenetic"],
                shared_drivers=["IDH1", "IDH2"],
                rationale=(
                    "AML IDH1/2 experience informed CCA therapeutics. "
                    "Ivosidenib first approved in AML before CCA."
                ),
                references=["34551309"],
            ),
        ]
