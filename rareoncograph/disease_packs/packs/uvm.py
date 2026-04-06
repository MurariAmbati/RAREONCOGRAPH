"""
Uveal Melanoma (UVM) disease pack.

Uveal melanoma is the most common primary intraocular malignancy in adults.
GNAQ/GNA11 mutations occur in >90%. BAP1/SF3B1/EIF1AX define prognostic
groups. Monosomy 3 (with BAP1 loss) predicts metastasis. Tebentafusp
(HLA-A*02:01 bispecific gp100/CD3) is the first systemic therapy to improve
OS in metastatic uveal melanoma.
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


class UvealMelanomaPack(BaseDiseasePack):
    """Curated knowledge pack for Uveal Melanoma (UVM)."""

    PACK_ID = "UVM"
    DISEASE_NAME = "Uveal Melanoma"
    ONCOTREE_CODE = "UVM"
    VERSION = "1.0.0"
    DESCRIPTION = (
        "Primary intraocular melanoma. Incidence ~5/million. Biologically "
        "distinct from cutaneous melanoma: GNAQ/GNA11 mutant (>90%), BRAF/NRAS "
        "wild-type. BAP1 loss → monosomy 3 → metastatic phenotype. "
        "Tebentafusp first OS benefit in metastatic UVM (IMCgp100-202)."
    )
    TAGS = ["rare", "ocular", "melanoma", "TCGA"]

    def get_manifest(self) -> DiseasePackManifest:
        identity = DiseaseIdentity(
            primary_name=self.DISEASE_NAME,
            oncotree_code="UVM",
            ncit_code="C7712",
            orphacode="ORPHA:39044",
            is_rare=True,
            incidence_per_100k=0.5,
            annual_cases_usa=2500,
            description=self.DESCRIPTION,
            aliases=[
                "Ocular melanoma",
                "Choroidal melanoma",
                "Ciliary body melanoma",
                "Iris melanoma",
            ],
        )
        return DiseasePackManifest(
            pack_id=self.PACK_ID,
            disease_name=self.DISEASE_NAME,
            disease_identity=identity,
            version=self.VERSION,
            description=self.DESCRIPTION,
            key_pathways=[
                "Gq/11 MAPK signaling",
                "PKC/ERK/YAP axis",
                "BAP1/Polycomb epigenetics",
                "SF3B1 RNA splicing",
                "PI3K/AKT",
            ],
            key_papers=[
                "28187740",  # Robertson et al. TCGA UVM 2017
                "25399506",  # Van Raamsdonk GNAQ/GNA11
                "35025601",  # Nathan et al. tebentafusp IMCgp100-202
                "30245029",  # GEP classification DecisionDx-UM
                "29736849",  # UVM review nature reviews
            ],
            key_genes=[
                "GNAQ", "GNA11", "BAP1", "SF3B1", "EIF1AX",
                "CYSLTR2", "PLCB4", "SRSF2", "MBD4",
            ],
            public_datasets=["TCGA-UVM"],
            donor_diseases=[
                "Cutaneous Melanoma",
                "Mesothelioma",
            ],
            tags=self.TAGS,
        )

    def get_known_drivers(self) -> list[DriverGene]:
        return [
            DriverGene(
                gene="GNAQ",
                role=DriverRole.ONCOGENE,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.50,
                description=(
                    "GNAQ Q209 hotspot mutations in ~50%. Constitutively "
                    "activates Gαq → PLCβ → PKC → MAPK cascade. Present in "
                    "benign nevi too (necessary but not sufficient for malignancy)."
                ),
                key_variants=["Q209L", "Q209P", "R183Q"],
                references=["28187740", "25399506"],
            ),
            DriverGene(
                gene="GNA11",
                role=DriverRole.ONCOGENE,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.45,
                description=(
                    "GNA11 Q209L in ~45%. Functionally redundant with GNAQ. "
                    "Together account for >90% of UVM. Mutually exclusive "
                    "with GNAQ."
                ),
                key_variants=["Q209L", "R183C"],
                references=["28187740", "25399506"],
            ),
            DriverGene(
                gene="BAP1",
                role=DriverRole.TUMOR_SUPPRESSOR,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.47,
                description=(
                    "BAP1 loss in ~47%. Strongest predictor of metastasis "
                    "(>80% of metastatic UVM are BAP1-deficient). Associated "
                    "with monosomy 3 (3p21 LOH). Deubiquitinase for H2AK119ub."
                ),
                key_variants=["truncating", "splice-site", "3p21 LOH", "monosomy 3"],
                references=["28187740"],
            ),
            DriverGene(
                gene="SF3B1",
                role=DriverRole.ONCOGENE,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.24,
                description=(
                    "SF3B1 R625/K666 hotspot mutations in ~24%. Cause aberrant "
                    "3' splice-site selection. Associated with disomy 3 and "
                    "intermediate/late metastasis risk."
                ),
                key_variants=["R625H", "R625C", "K666T"],
                references=["28187740"],
            ),
            DriverGene(
                gene="EIF1AX",
                role=DriverRole.ONCOGENE,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.18,
                description=(
                    "EIF1AX N-terminal mutations in ~18%. Associated with "
                    "disomy 3 and favorable prognosis. Translation initiation "
                    "factor."
                ),
                key_variants=["N-terminal domain mutations", "splice-site"],
                references=["28187740"],
            ),
            DriverGene(
                gene="CYSLTR2",
                role=DriverRole.ONCOGENE,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.04,
                description=(
                    "CYSLTR2 L129Q in ~4%. Constitutively active GPCR, "
                    "same Gq pathway as GNAQ/GNA11. Alternative driver."
                ),
                key_variants=["L129Q"],
                references=["28187740"],
            ),
            DriverGene(
                gene="PLCB4",
                role=DriverRole.ONCOGENE,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.04,
                description=(
                    "PLCB4 D630 mutations in ~4%. Downstream of Gq, "
                    "constitutively activates PKC. Alternative to GNAQ/GNA11."
                ),
                key_variants=["D630Y", "D630N"],
                references=["28187740"],
            ),
            DriverGene(
                gene="MBD4",
                role=DriverRole.TUMOR_SUPPRESSOR,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.03,
                description=(
                    "MBD4 biallelic loss in ~3%. DNA repair deficiency → "
                    "hypermutated UVM subset with potential ICI sensitivity."
                ),
                key_variants=["biallelic truncating"],
                references=["28187740"],
            ),
        ]

    def get_therapeutic_targets(self) -> list[TherapeuticTarget]:
        return [
            TherapeuticTarget(
                gene="GNAQ",
                biomarker="HLA-A*02:01 + gp100 expression",
                drugs=["tebentafusp"],
                approach=TherapeuticApproach.IMMUNOTHERAPY,
                fda_approved=True,
                nccn_recommended=True,
                approval_context=(
                    "FDA approved Jan 2022 (IMCgp100-202). First OS benefit "
                    "in metastatic UVM. Bispecific gp100/CD3 T-cell engager. "
                    "Restricted to HLA-A*02:01 (~50% of patients)."
                ),
                notes="OS 21.7 vs 16.0 months. CRS-like side effects common.",
                references=["35025601"],
            ),
            TherapeuticTarget(
                gene="GNAQ",
                biomarker="GNAQ/GNA11 Q209 → PKC activation",
                drugs=["darovasertib (IDE196, PKC inhibitor)"],
                approach=TherapeuticApproach.TARGETED_THERAPY,
                fda_approved=False,
                notes="PKC inhibitor ± binimetinib in phase II/III (OCEAN-201).",
                references=["28187740"],
            ),
            TherapeuticTarget(
                gene="GNA11",
                biomarker="GNAQ/GNA11 → MEK activated",
                drugs=["selumetinib", "binimetinib"],
                approach=TherapeuticApproach.TARGETED_THERAPY,
                fda_approved=False,
                notes=(
                    "MEK inhibitors: selumetinib improved PFS in SUMIT "
                    "but no OS benefit. Combination strategies ongoing."
                ),
                references=["28187740"],
            ),
            TherapeuticTarget(
                gene="BAP1",
                biomarker="BAP1 loss / monosomy 3",
                drugs=["tazemetostat (EZH2 inhibitor)"],
                approach=TherapeuticApproach.TARGETED_THERAPY,
                fda_approved=False,
                notes="BAP1-deficient tumors depend on EZH2; preclinical rationale.",
                references=["28187740"],
            ),
            TherapeuticTarget(
                gene="MBD4",
                biomarker="MBD4 biallelic loss (hypermutated)",
                drugs=["pembrolizumab", "nivolumab"],
                approach=TherapeuticApproach.IMMUNOTHERAPY,
                fda_approved=False,
                notes=(
                    "Rare (~3%) MBD4-null hypermutated UVM may respond to "
                    "checkpoint inhibitors, unlike typical low-TMB UVM."
                ),
                references=["28187740"],
            ),
        ]

    def get_standard_of_care(self) -> list[StandardOfCare]:
        return [
            StandardOfCare(
                name="Plaque brachytherapy (localized primary)",
                regimen=["iodine-125 or ruthenium-106 plaque brachytherapy"],
                approach=TherapeuticApproach.RADIATION,
                line="first_line",
                setting="localized",
                notes=(
                    "Globe-preserving treatment for medium tumors. "
                    "COMS trial established non-inferiority to enucleation."
                ),
                references=["29736849"],
            ),
            StandardOfCare(
                name="Enucleation",
                regimen=["enucleation"],
                approach=TherapeuticApproach.SURGERY,
                line="first_line",
                setting="localized",
                notes="For large tumors (>18mm basal diameter, >12mm thick).",
                references=["29736849"],
            ),
            StandardOfCare(
                name="Tebentafusp (metastatic, HLA-A*02:01+)",
                regimen=["tebentafusp"],
                approach=TherapeuticApproach.IMMUNOTHERAPY,
                line="first_line",
                setting="metastatic",
                response_rate=0.09,
                median_os_months=21.7,
                notes=(
                    "First-line for metastatic UVM in HLA-A*02:01 patients. "
                    "Low ORR but OS benefit. Requires weekly IV infusion."
                ),
                references=["35025601"],
            ),
            StandardOfCare(
                name="Hepatic-directed therapy (metastatic)",
                regimen=["hepatic artery infusion (percutaneous hepatic perfusion)"],
                approach=TherapeuticApproach.TARGETED_THERAPY,
                line="first_line",
                setting="metastatic",
                notes="~90% of metastases are hepatic. Liver-directed therapy reasonable.",
                references=["29736849"],
            ),
        ]

    def get_molecular_subtypes(self) -> list[MolecularSubtype]:
        return [
            MolecularSubtype(
                name="Class 1A (EIF1AX, disomy 3, low risk)",
                description=(
                    "Very low metastatic risk (<3% at 5 years). "
                    "EIF1AX mutations, disomy 3, 6p gain."
                ),
                defining_features=[
                    "EIF1AX mutation",
                    "Disomy 3",
                    "Chromosome 6p gain",
                    "Low GEP class 1 (DecisionDx-UM)",
                ],
                frequency=0.20,
                prognosis="favorable",
                key_genes=["EIF1AX", "GNAQ", "GNA11"],
                therapeutic_implications="Surveillance. No adjuvant therapy indicated.",
                references=["28187740", "30245029"],
            ),
            MolecularSubtype(
                name="Class 1B (SF3B1, disomy 3, intermediate risk)",
                description=(
                    "Intermediate metastatic risk (~25% at 5 years). "
                    "SF3B1 hotspot mutations, disomy 3. Late metastasis pattern."
                ),
                defining_features=[
                    "SF3B1 R625/K666 mutation",
                    "Disomy 3 (usually)",
                    "Chromosome 6p gain",
                    "Intermediate GEP class",
                    "Aberrant RNA splicing pattern",
                ],
                frequency=0.25,
                prognosis="intermediate",
                key_genes=["SF3B1", "GNAQ", "GNA11"],
                therapeutic_implications=(
                    "Consider adjuvant trial enrollment. Extended surveillance."
                ),
                references=["28187740"],
            ),
            MolecularSubtype(
                name="Class 2 (BAP1, monosomy 3, high risk)",
                description=(
                    "High metastatic risk (>50% at 5 years). BAP1 loss + "
                    "monosomy 3. Worst prognosis. Liver metastasis dominant."
                ),
                defining_features=[
                    "BAP1 biallelic loss",
                    "Monosomy 3",
                    "Chromosome 8q gain",
                    "GEP class 2 (DecisionDx-UM)",
                    "High PRAME expression",
                ],
                frequency=0.45,
                prognosis="poor",
                key_genes=["BAP1", "GNAQ", "GNA11"],
                therapeutic_implications=(
                    "Adjuvant trial consideration. First-line tebentafusp "
                    "upon metastasis (if HLA-A*02:01+)."
                ),
                references=["28187740", "35025601"],
            ),
            MolecularSubtype(
                name="Hypermutated (MBD4-null)",
                description=(
                    "Rare subset (~3%) with biallelic MBD4 loss causing CpG→TpG "
                    "hypermutation. May respond to immune checkpoint blockade."
                ),
                defining_features=[
                    "MBD4 biallelic loss",
                    "Very high C>T mutation burden at CpG sites",
                    "TMB >10 mut/Mb",
                ],
                frequency=0.03,
                prognosis="intermediate",
                key_genes=["MBD4"],
                therapeutic_implications=(
                    "Potential ICI sensitivity due to high TMB — unlike "
                    "typical UVM."
                ),
                references=["28187740"],
            ),
        ]

    def get_reference_expression_profile(self) -> ReferenceExpressionProfile:
        return ReferenceExpressionProfile(
            source="TCGA-UVM",
            platform="RNA-Seq (Illumina HiSeq)",
            n_samples=80,
            top_overexpressed={
                "MLANA": 7.0,
                "TYR": 6.5,
                "TYRP1": 6.0,
                "PMEL": 5.8,
                "DCT": 5.5,
                "MITF": 4.5,
                "BEST1": 4.0,
                "GPR143": 3.5,
            },
            top_underexpressed={
                "KRT19": -4.0,
                "CDH1": -3.5,
                "EPCAM": -3.0,
                "MUC1": -2.8,
            },
            hallmark_enrichments={
                "HALLMARK_UV_RESPONSE_DN": -2.0,
                "HALLMARK_PI3K_AKT_MTOR_SIGNALING": 1.8,
                "HALLMARK_OXIDATIVE_PHOSPHORYLATION": 1.5,
                "HALLMARK_INTERFERON_GAMMA_RESPONSE": -1.3,
            },
            normalization="TPM",
        )

    def get_known_analogs(self) -> list[DiseaseAnalog]:
        return [
            DiseaseAnalog(
                disease_name="Skin Cutaneous Melanoma",
                oncotree_code="SKCM",
                analog_type=AnalogType.LINEAGE,
                shared_pathways=["Melanocyte differentiation (MITF)"],
                shared_drivers=[],
                rationale=(
                    "Both melanocyte-derived. BUT: UVM and cutaneous melanoma "
                    "are molecularly distinct — UVM is BRAF/NRAS wild-type, "
                    "GNAQ/GNA11-driven. ICI efficacy much lower in UVM. "
                    "Shared lineage but different therapeutic landscape."
                ),
                evidence_tier=EvidenceTier.CURATED_DIRECT,
                references=["28187740", "29736849"],
            ),
            DiseaseAnalog(
                disease_name="Mesothelioma",
                oncotree_code="MESO",
                analog_type=AnalogType.PATHWAY,
                shared_pathways=["BAP1/Polycomb epigenetics"],
                shared_drivers=["BAP1"],
                rationale=(
                    "Both are BAP1-tumor predisposition syndrome cancers. "
                    "Shared BAP1-dependent biology and potential EZH2 "
                    "vulnerability."
                ),
                references=["28187740"],
            ),
            DiseaseAnalog(
                disease_name="Renal Clear Cell Carcinoma",
                oncotree_code="CCRCC",
                analog_type=AnalogType.PATHWAY,
                shared_pathways=["BAP1/Polycomb epigenetics"],
                shared_drivers=["BAP1"],
                rationale=(
                    "ccRCC has ~15% BAP1 loss. BAP1-mutant ccRCC defines "
                    "an aggressive subtype, similar to BAP1-UVM."
                ),
                references=["28187740"],
            ),
            DiseaseAnalog(
                disease_name="Leptomeningeal Melanocytic Neoplasm",
                oncotree_code="LMN",
                analog_type=AnalogType.LINEAGE,
                shared_pathways=["Gq/11 MAPK signaling"],
                shared_drivers=["GNAQ", "GNA11"],
                rationale=(
                    "Rare GNAQ/GNA11-driven melanocytic tumors of the CNS. "
                    "Same initiating oncogene as UVM."
                ),
                references=["25399506"],
            ),
        ]
