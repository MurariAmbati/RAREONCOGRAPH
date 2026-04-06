"""
Pheochromocytoma and Paraganglioma (PCPG) disease pack.

PCPG are neuroendocrine tumors arising from chromaffin cells (adrenal medulla)
or extra-adrenal paraganglia. ~40% are hereditary with germline mutations in
SDHx, RET, VHL, NF1, MAX, TMEM127, and others. Molecular clusters:
Cluster 1 (pseudohypoxia — SDHx, VHL) vs Cluster 2 (kinase signaling — RET,
NF1, MAX, TMEM127).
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


class PheochromocytomaParagangliomaPack(BaseDiseasePack):
    """Curated knowledge pack for Pheochromocytoma/Paraganglioma (PCPG)."""

    PACK_ID = "PCPG"
    DISEASE_NAME = "Pheochromocytoma and Paraganglioma"
    ONCOTREE_CODE = "PCPG"
    VERSION = "1.0.0"
    DESCRIPTION = (
        "Neuroendocrine tumors of chromaffin cell origin. Incidence "
        "~2-8/million/year. ~40% hereditary. SDHx/VHL define pseudohypoxia "
        "cluster; RET/NF1 define kinase signaling cluster. "
        "131I-MIBG and temozolomide+capecitabine are treatment options."
    )
    TAGS = ["rare", "endocrine", "neuroendocrine", "TCGA", "hereditary"]

    def get_manifest(self) -> DiseasePackManifest:
        identity = DiseaseIdentity(
            primary_name=self.DISEASE_NAME,
            oncotree_code="PCPG",
            ncit_code="C3326",
            orphacode="ORPHA:29072",
            is_rare=True,
            incidence_per_100k=0.6,
            annual_cases_usa=2000,
            description=self.DESCRIPTION,
            aliases=[
                "Pheo/Para",
                "Pheochromocytoma",
                "Paraganglioma",
                "Chromaffin cell tumor",
            ],
        )
        return DiseasePackManifest(
            pack_id=self.PACK_ID,
            disease_name=self.DISEASE_NAME,
            disease_identity=identity,
            version=self.VERSION,
            description=self.DESCRIPTION,
            key_pathways=[
                "Pseudohypoxia (SDHx/VHL/HIF)",
                "RAS/MAPK kinase signaling",
                "PI3K/AKT/mTOR",
                "Wnt signaling",
                "Catecholamine biosynthesis",
            ],
            key_papers=[
                "28162975",  # Fishbein et al. TCGA PCPG
                "25539546",  # Dahia: molecular classification
                "32543792",  # MIBG (Azedra) FDA approval data
                "30327917",  # PCPG consensus treatment guidelines
                "34398003",  # Belzutifan for VHL-associated PCPG
            ],
            key_genes=[
                "SDHB", "SDHC", "SDHD", "SDHA", "SDHAF2", "VHL",
                "RET", "NF1", "MAX", "TMEM127", "HRAS", "EPAS1",
                "ATRX", "CSDE1", "FH", "MDH2", "MAML3",
            ],
            public_datasets=["TCGA-PCPG"],
            donor_diseases=[
                "Renal Clear Cell Carcinoma",
                "Adrenocortical Carcinoma",
                "Gastrointestinal Stromal Tumor",
            ],
            tags=self.TAGS,
        )

    def get_known_drivers(self) -> list[DriverGene]:
        return [
            DriverGene(
                gene="SDHB",
                role=DriverRole.TUMOR_SUPPRESSOR,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.12,
                description=(
                    "SDHB germline mutations in ~12%. Highest malignancy risk "
                    "among SDHx genes (~30-70% metastatic). Cluster 1A."
                ),
                key_variants=["truncating", "missense", "deletion"],
                references=["28162975", "25539546"],
            ),
            DriverGene(
                gene="SDHD",
                role=DriverRole.TUMOR_SUPPRESSOR,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.08,
                description=(
                    "SDHD germline mutations ~8%. Predominantly head/neck "
                    "paragangliomas. Maternally imprinted (paternal transmission)."
                ),
                key_variants=["truncating", "missense"],
                references=["28162975"],
            ),
            DriverGene(
                gene="VHL",
                role=DriverRole.TUMOR_SUPPRESSOR,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.09,
                description=(
                    "VHL mutations in ~9%. Associated with VHL disease "
                    "(bilateral pheo, renal cancer, hemangioblastoma). "
                    "Cluster 1B (VHL/EPAS1)."
                ),
                key_variants=["missense (type 2)", "truncating"],
                references=["28162975"],
            ),
            DriverGene(
                gene="RET",
                role=DriverRole.ONCOGENE,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.06,
                description=(
                    "RET activating mutations in ~6%. MEN2A (C634R) and "
                    "MEN2B (M918T). Cluster 2."
                ),
                key_variants=["C634R", "M918T"],
                references=["28162975"],
            ),
            DriverGene(
                gene="NF1",
                role=DriverRole.TUMOR_SUPPRESSOR,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.13,
                description=(
                    "NF1 loss in ~13% (somatic and germline). RAS pathway "
                    "activation. Cluster 2."
                ),
                key_variants=["truncating", "deletion"],
                references=["28162975"],
            ),
            DriverGene(
                gene="MAX",
                role=DriverRole.TUMOR_SUPPRESSOR,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.03,
                description=(
                    "MAX mutations in ~3%. MYC/MAX/MXD network disruption. "
                    "Associated with bilateral pheo."
                ),
                key_variants=["missense", "truncating"],
                references=["28162975"],
            ),
            DriverGene(
                gene="TMEM127",
                role=DriverRole.TUMOR_SUPPRESSOR,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.02,
                description="TMEM127 germline mutations in ~2%. mTOR pathway regulator.",
                key_variants=["truncating", "missense"],
                references=["28162975"],
            ),
            DriverGene(
                gene="HRAS",
                role=DriverRole.ONCOGENE,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.07,
                description="HRAS mutations in ~7% of sporadic cases. Q61R/K hotspots.",
                key_variants=["Q61R", "Q61K"],
                references=["28162975"],
            ),
            DriverGene(
                gene="EPAS1",
                role=DriverRole.ONCOGENE,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.06,
                description=(
                    "EPAS1 (HIF2A) gain-of-function somatic mutations in ~6%. "
                    "Stabilize HIF2A transcriptional activity. Cluster 1B."
                ),
                key_variants=["gain-of-function missense in ODD domain"],
                references=["28162975"],
            ),
            DriverGene(
                gene="ATRX",
                role=DriverRole.TUMOR_SUPPRESSOR,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.07,
                description="ATRX loss in ~7%. Associated with ALT and aggressive behavior.",
                key_variants=["truncating", "deletion"],
                references=["28162975"],
            ),
            DriverGene(
                gene="MAML3",
                role=DriverRole.ONCOGENE,
                alteration_class=AlterationClass.FUSION,
                frequency=0.05,
                description=(
                    "MAML3 fusion genes in ~5%. Activate Wnt/Hedgehog "
                    "signaling. Define a distinct Cluster 3 (Wnt-altered)."
                ),
                key_variants=["UBTF-MAML3 fusion", "TCF4-MAML3 fusion"],
                references=["28162975"],
            ),
        ]

    def get_therapeutic_targets(self) -> list[TherapeuticTarget]:
        return [
            TherapeuticTarget(
                gene="SDHB",
                biomarker="SDHB-deficient / metastatic PCPG",
                drugs=["iobenguane I-131 (Azedra)"],
                approach=TherapeuticApproach.RADIOPHARMACEUTICAL,
                fda_approved=True,
                nccn_recommended=True,
                approval_context=(
                    "FDA-approved 2018 for MIBG-avid metastatic/recurrent pheo/para. "
                    "ORR ~25%; durable disease control in ~65%."
                ),
                references=["32543792"],
            ),
            TherapeuticTarget(
                gene="VHL",
                biomarker="VHL-associated tumors (HIF2A-dependent)",
                drugs=["belzutifan (HIF-2α inhibitor)"],
                approach=TherapeuticApproach.TARGETED_THERAPY,
                fda_approved=True,
                approval_context=(
                    "FDA 2021 for VHL-associated RCC. Under investigation for "
                    "VHL-associated pheo/para (Study 004 expansion)."
                ),
                references=["34398003"],
            ),
            TherapeuticTarget(
                gene="RET",
                biomarker="RET activating mutation",
                drugs=["selpercatinib", "pralsetinib"],
                approach=TherapeuticApproach.TARGETED_THERAPY,
                fda_approved=False,
                notes="Selective RET inhibitors being evaluated for RET-mutant PCPG.",
                references=["28162975"],
            ),
            TherapeuticTarget(
                gene="SDHB",
                biomarker="SDHx-deficient (DNA methylation/epigenetic)",
                drugs=["temozolomide"],
                approach=TherapeuticApproach.CHEMOTHERAPY,
                fda_approved=False,
                nccn_recommended=True,
                notes=(
                    "SDHB-deficient PCPG have MGMT promoter methylation → "
                    "sensitivity to temozolomide. ORR ~33% in SDHB carriers."
                ),
                references=["30327917"],
            ),
            TherapeuticTarget(
                gene="EPAS1",
                biomarker="HIF2A gain-of-function (Cluster 1B)",
                drugs=["belzutifan"],
                approach=TherapeuticApproach.TARGETED_THERAPY,
                fda_approved=False,
                notes="HIF2A inhibition rational for EPAS1-mutant PCPG.",
                references=["34398003"],
            ),
        ]

    def get_standard_of_care(self) -> list[StandardOfCare]:
        return [
            StandardOfCare(
                name="Surgical resection",
                regimen=["laparoscopic adrenalectomy", "open resection"],
                approach=TherapeuticApproach.SURGERY,
                line="first_line",
                setting="localized",
                notes=(
                    "Complete surgical resection is the only curative treatment. "
                    "Alpha-blockade (phenoxybenzamine/doxazosin) required pre-op."
                ),
                references=["30327917"],
            ),
            StandardOfCare(
                name="131I-MIBG (Azedra)",
                regimen=["iobenguane I-131"],
                approach=TherapeuticApproach.RADIOPHARMACEUTICAL,
                line="first_line",
                setting="metastatic",
                response_rate=0.25,
                notes="For MIBG-avid unresectable/metastatic disease.",
                references=["32543792"],
            ),
            StandardOfCare(
                name="CVD (cyclophosphamide, vincristine, dacarbazine)",
                regimen=["cyclophosphamide", "vincristine", "dacarbazine"],
                approach=TherapeuticApproach.CHEMOTHERAPY,
                line="second_line",
                setting="metastatic",
                response_rate=0.37,
                notes="Averbuch regimen. ORR ~37% but short duration.",
                references=["30327917"],
            ),
            StandardOfCare(
                name="Temozolomide ± capecitabine",
                regimen=["temozolomide", "capecitabine"],
                approach=TherapeuticApproach.CHEMOTHERAPY,
                line="second_line",
                setting="metastatic",
                response_rate=0.33,
                notes="Particularly effective in SDHB-mutant tumors.",
                references=["30327917"],
            ),
            StandardOfCare(
                name="177Lu-DOTATATE (PRRT)",
                regimen=["177Lu-DOTATATE"],
                approach=TherapeuticApproach.RADIOPHARMACEUTICAL,
                line="second_line",
                setting="metastatic",
                notes=(
                    "For SSTR-positive PCPG (68Ga-DOTATATE PET avid). "
                    "Disease control rate ~60-75%."
                ),
                references=["30327917"],
            ),
        ]

    def get_molecular_subtypes(self) -> list[MolecularSubtype]:
        return [
            MolecularSubtype(
                name="Cluster 1A — Pseudohypoxia (SDHx)",
                description=(
                    "SDHx-mutant tumors with succinate accumulation, "
                    "HIF stabilization, global DNA hypermethylation. "
                    "Highest metastatic risk (especially SDHB)."
                ),
                defining_features=[
                    "SDHB/SDHC/SDHD/SDHA germline mutation",
                    "Succinate:fumarate ratio elevated",
                    "Global DNA hypermethylation (CIMP)",
                    "Norepinephrine-secreting predominant",
                    "SDHB IHC loss",
                ],
                frequency=0.30,
                prognosis="poor",
                key_genes=["SDHB", "SDHD", "SDHC", "SDHA", "SDHAF2", "FH", "MDH2"],
                therapeutic_implications=(
                    "MGMT methylation → temozolomide sensitivity. "
                    "HIF2A dependency → belzutifan potential."
                ),
                references=["28162975", "25539546"],
            ),
            MolecularSubtype(
                name="Cluster 1B — Pseudohypoxia (VHL/EPAS1)",
                description=(
                    "VHL/EPAS1-driven HIF2A stabilization without SDH complex "
                    "disruption. Less methylation than 1A."
                ),
                defining_features=[
                    "VHL germline mutation or EPAS1 somatic GOF",
                    "HIF2A target gene overexpression",
                    "Norepinephrine-predominant",
                    "Younger onset (VHL)",
                ],
                frequency=0.15,
                prognosis="intermediate",
                key_genes=["VHL", "EPAS1"],
                therapeutic_implications=(
                    "Belzutifan (HIF-2α inhibitor) is directly rational."
                ),
                references=["28162975", "34398003"],
            ),
            MolecularSubtype(
                name="Cluster 2 — Kinase signaling (RET/NF1/MAX/TMEM127)",
                description=(
                    "Activated kinase signaling without pseudohypoxia. "
                    "RAS/MAPK and mTOR pathway activation."
                ),
                defining_features=[
                    "RET activating mutation (MEN2)",
                    "NF1 loss (somatic or germline)",
                    "MAX/TMEM127 mutations",
                    "Epinephrine-secreting (RET/NF1)",
                    "Low methylation profile",
                ],
                frequency=0.40,
                prognosis="favorable",
                key_genes=["RET", "NF1", "MAX", "TMEM127", "HRAS"],
                therapeutic_implications=(
                    "RET inhibitors (selpercatinib) for RET-mutant. "
                    "mTOR inhibitors for TMEM127/NF1."
                ),
                references=["28162975"],
            ),
            MolecularSubtype(
                name="Cluster 3 — Wnt-altered (MAML3 fusion)",
                description=(
                    "Wnt/Hedgehog-activated via MAML3 fusion genes. "
                    "Cortical admixture phenotype."
                ),
                defining_features=[
                    "MAML3 fusion (UBTF-MAML3, TCF4-MAML3)",
                    "Wnt target gene overexpression",
                    "Cortical admixture on pathology",
                    "Dopamine/methoxytyramine elevation",
                ],
                frequency=0.05,
                prognosis="intermediate",
                key_genes=["MAML3", "CSDE1"],
                therapeutic_implications="Wnt pathway inhibitors under preclinical study.",
                references=["28162975"],
            ),
        ]

    def get_reference_expression_profile(self) -> ReferenceExpressionProfile:
        return ReferenceExpressionProfile(
            source="TCGA-PCPG",
            platform="RNA-Seq (Illumina HiSeq)",
            n_samples=179,
            top_overexpressed={
                "PNMT": 7.0,
                "TH": 6.8,
                "DBH": 6.5,
                "CHGA": 6.0,
                "CHGB": 5.5,
                "SYP": 4.5,
                "CARTPT": 4.2,
                "NPY": 4.0,
            },
            top_underexpressed={
                "KRT19": -4.0,
                "EPCAM": -3.5,
                "MUC1": -3.0,
            },
            hallmark_enrichments={
                "HALLMARK_HYPOXIA": 2.5,
                "HALLMARK_GLYCOLYSIS": 1.8,
                "HALLMARK_ANGIOGENESIS": 1.5,
                "HALLMARK_MYC_TARGETS_V1": -1.2,
            },
            normalization="TPM",
        )

    def get_known_analogs(self) -> list[DiseaseAnalog]:
        return [
            DiseaseAnalog(
                disease_name="Renal Clear Cell Carcinoma",
                oncotree_code="CCRCC",
                analog_type=AnalogType.PATHWAY,
                shared_pathways=["Pseudohypoxia (VHL/HIF)"],
                shared_drivers=["VHL"],
                rationale=(
                    "Both VHL-driven with HIF2A stabilization. Belzutifan "
                    "approved in ccRCC, rational for VHL-pheo. Shared "
                    "metabolic reprogramming."
                ),
                references=["28162975", "34398003"],
            ),
            DiseaseAnalog(
                disease_name="Gastrointestinal Stromal Tumor",
                oncotree_code="GIST",
                analog_type=AnalogType.PATHWAY,
                shared_pathways=["SDH-deficient pseudohypoxia"],
                shared_drivers=["SDHB", "SDHA"],
                rationale=(
                    "SDH-deficient GIST (Carney-Stratakis) shares "
                    "SDHx biology with PCPG. Both in SDH-deficiency "
                    "syndrome."
                ),
                references=["28162975"],
            ),
            DiseaseAnalog(
                disease_name="Adrenocortical Carcinoma",
                oncotree_code="ACC",
                analog_type=AnalogType.LINEAGE,
                shared_pathways=["Adrenal steroidogenesis"],
                shared_drivers=["PRKAR1A"],
                rationale=(
                    "Adjacent adrenal gland tumors (cortex vs medulla). "
                    "Shared adrenal developmental lineage."
                ),
                references=["28162975"],
            ),
            DiseaseAnalog(
                disease_name="Neuroblastoma",
                oncotree_code="NBL",
                analog_type=AnalogType.LINEAGE,
                shared_pathways=["Neural crest differentiation"],
                shared_drivers=["ATRX", "MAX"],
                rationale=(
                    "Both neural crest-derived. Neuroblastoma is pediatric "
                    "sympathetic nervous system tumor. Shared MIBG avidity."
                ),
                references=["28162975"],
            ),
        ]
