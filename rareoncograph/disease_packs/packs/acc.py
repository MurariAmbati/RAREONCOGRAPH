"""
Adrenocortical Carcinoma (ACC) disease pack.

ACC is an extremely rare malignancy of the adrenal cortex with an incidence
of ~0.7–2.0 per million per year. Key molecular features include TP53 and
CTNNB1 mutations, IGF2 overexpression, ZNRF3 loss, and Wnt/beta-catenin
pathway activation. The 2014 TCGA study defined molecular subtypes C1A
(poor prognosis), C1B (intermediate), and C2 (favorable).
"""

from __future__ import annotations

from rareoncograph.constants import AnalogType, EvidenceTier, OntologySource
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


class AdrenocorticalCarcinomaPack(BaseDiseasePack):
    """Curated knowledge pack for Adrenocortical Carcinoma (ACC)."""

    PACK_ID = "ACC"
    DISEASE_NAME = "Adrenocortical Carcinoma"
    ONCOTREE_CODE = "ACC"
    VERSION = "1.0.0"
    DESCRIPTION = (
        "Rare adrenal cortex malignancy. Incidence ~0.7-2.0/million/year. "
        "TCGA characterized 91 cases identifying recurrent TP53, CTNNB1, "
        "ZNRF3, and IGF2 overexpression. Mitotane is the mainstay adjuvant."
    )
    TAGS = ["rare", "endocrine", "adrenal", "TCGA"]

    def get_manifest(self) -> DiseasePackManifest:
        identity = DiseaseIdentity(
            primary_name=self.DISEASE_NAME,
            oncotree_code="ACC",
            ncit_code="C9325",
            orphacode="ORPHA:1501",
            is_rare=True,
            incidence_per_100k=0.1,
            annual_cases_usa=600,
            description=self.DESCRIPTION,
            aliases=["Adrenal cortical carcinoma", "Adrenal cortex cancer"],
        )
        return DiseasePackManifest(
            pack_id=self.PACK_ID,
            disease_name=self.DISEASE_NAME,
            disease_identity=identity,
            version=self.VERSION,
            description=self.DESCRIPTION,
            key_pathways=[
                "Wnt/beta-catenin signaling",
                "IGF2/IGF1R signaling",
                "p53/Rb cell cycle",
                "PKA/cAMP signaling",
                "NF-kB pathway",
            ],
            key_papers=[
                "25795012",  # TCGA ACC 2014 (Zheng et al.)
                "27149842",  # ACC genomic landscape
                "24563480",  # Mitotane mechanism
                "28558128",  # ENSAT staging
                "31462556",  # ACC review Lancet Oncol
            ],
            key_genes=["TP53", "CTNNB1", "IGF2", "ZNRF3", "PRKAR1A", "MEN1",
                        "DAXX", "TERT", "RB1", "CDKN2A", "MED12", "CCNE1"],
            public_datasets=["TCGA-ACC", "ENSAT-registry"],
            donor_diseases=[
                "Hepatocellular Carcinoma",
                "Endometrial Carcinoma",
                "Colorectal Adenocarcinoma",
            ],
            tags=self.TAGS,
        )

    def get_known_drivers(self) -> list[DriverGene]:
        return [
            DriverGene(
                gene="TP53",
                role=DriverRole.TUMOR_SUPPRESSOR,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.21,
                description=(
                    "TP53 mutations in ~21% of ACC, enriched in aggressive "
                    "C1A subtype. Associated with genomic instability and "
                    "poor prognosis."
                ),
                key_variants=["R175H", "R248W", "R273H", "G245S"],
                references=["25795012"],
            ),
            DriverGene(
                gene="CTNNB1",
                role=DriverRole.ONCOGENE,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.16,
                description=(
                    "Activating CTNNB1 mutations in ~16% drive Wnt pathway "
                    "activation. Hotspot in exon 3 (S45, D32-S37 deletions). "
                    "Mutually exclusive with ZNRF3 loss."
                ),
                key_variants=["S45P", "S45F", "D32-S37del", "T41A"],
                references=["25795012"],
            ),
            DriverGene(
                gene="IGF2",
                role=DriverRole.ONCOGENE,
                alteration_class=AlterationClass.OVEREXPRESSION,
                frequency=0.85,
                description=(
                    "IGF2 overexpression (via 11p15 LOI/LOH) in ~85% of ACC. "
                    "Drives proliferation through IGF1R and insulin receptor."
                ),
                key_variants=["11p15 LOI", "11p15 LOH"],
                references=["25795012", "27149842"],
            ),
            DriverGene(
                gene="ZNRF3",
                role=DriverRole.TUMOR_SUPPRESSOR,
                alteration_class=AlterationClass.DELETION,
                frequency=0.21,
                description=(
                    "ZNRF3 homozygous deletions in ~21% activate Wnt signaling. "
                    "ZNRF3 is a negative regulator of Wnt — its loss is "
                    "functionally equivalent to CTNNB1 activation."
                ),
                key_variants=["homozygous deletion", "LOH"],
                references=["25795012"],
            ),
            DriverGene(
                gene="PRKAR1A",
                role=DriverRole.TUMOR_SUPPRESSOR,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.08,
                description=(
                    "PRKAR1A mutations/deletions in ~8%, disrupting "
                    "PKA/cAMP regulation of steroidogenesis."
                ),
                key_variants=["truncating", "deletion"],
                references=["25795012"],
            ),
            DriverGene(
                gene="MEN1",
                role=DriverRole.TUMOR_SUPPRESSOR,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.07,
                description=(
                    "MEN1 loss in ~7%. Associated with MEN1 syndrome but "
                    "also occurs sporadically."
                ),
                key_variants=["truncating", "missense"],
                references=["25795012"],
            ),
            DriverGene(
                gene="DAXX",
                role=DriverRole.TUMOR_SUPPRESSOR,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.06,
                description=(
                    "DAXX mutations in ~6%, associated with alternative "
                    "lengthening of telomeres (ALT)."
                ),
                key_variants=["truncating"],
                references=["25795012"],
            ),
            DriverGene(
                gene="TERT",
                role=DriverRole.ONCOGENE,
                alteration_class=AlterationClass.OVEREXPRESSION,
                frequency=0.07,
                description=(
                    "TERT promoter mutations or structural variants in ~7%, "
                    "associated with telomerase reactivation and worse outcomes."
                ),
                key_variants=["C228T promoter", "C250T promoter"],
                references=["25795012"],
            ),
            DriverGene(
                gene="CCNE1",
                role=DriverRole.ONCOGENE,
                alteration_class=AlterationClass.AMPLIFICATION,
                frequency=0.06,
                description="CCNE1 amplification in ~6% driving cell cycle.",
                key_variants=["amplification"],
                references=["25795012"],
            ),
            DriverGene(
                gene="CDK4",
                role=DriverRole.ONCOGENE,
                alteration_class=AlterationClass.AMPLIFICATION,
                frequency=0.04,
                description="CDK4 amplification in ~4%, cell cycle driver.",
                key_variants=["amplification"],
                references=["25795012"],
            ),
        ]

    def get_therapeutic_targets(self) -> list[TherapeuticTarget]:
        return [
            TherapeuticTarget(
                gene="IGF2",
                biomarker="IGF2 overexpression / IGF1R activation",
                drugs=["linsitinib (OSI-906)", "cixutumumab"],
                approach=TherapeuticApproach.TARGETED_THERAPY,
                fda_approved=False,
                nccn_recommended=False,
                approval_context="Multiple phase II/III trials; linsitinib failed phase III GALACCTIC",
                notes=(
                    "Despite strong biological rationale, IGF1R inhibitors "
                    "have not shown clinical benefit in unselected ACC."
                ),
                references=["25316757", "25795012"],
            ),
            TherapeuticTarget(
                gene="CTNNB1",
                biomarker="Wnt/beta-catenin pathway activation",
                drugs=["PRI-724 (CBP/beta-catenin inhibitor)"],
                approach=TherapeuticApproach.TARGETED_THERAPY,
                fda_approved=False,
                notes="Preclinical rationale; no ACC-specific trial results yet.",
                references=["25795012"],
            ),
            TherapeuticTarget(
                gene="CDK4",
                biomarker="CDK4 amplification / Rb-intact",
                drugs=["palbociclib", "ribociclib", "abemaciclib"],
                approach=TherapeuticApproach.TARGETED_THERAPY,
                fda_approved=False,
                notes="CDK4/6 inhibitors being explored in CDK4-amplified ACC.",
                references=["25795012"],
            ),
            TherapeuticTarget(
                gene="TP53",
                biomarker="TP53 wild-type (MDM2 amplification)",
                drugs=["milademetan", "AMG-232"],
                approach=TherapeuticApproach.TARGETED_THERAPY,
                fda_approved=False,
                notes="MDM2 inhibitor trials ongoing for TP53 wild-type cancers.",
                references=["25795012"],
            ),
            TherapeuticTarget(
                gene="TERT",
                biomarker="MSI-H / TMB-high (rare subset)",
                drugs=["pembrolizumab", "nivolumab"],
                approach=TherapeuticApproach.IMMUNOTHERAPY,
                fda_approved=False,
                nccn_recommended=True,
                approval_context="NCCN recommends PD-1 inhibitors for MSI-H ACC",
                notes="Only ~3-5% of ACC are MSI-H; ICIs show variable response.",
                references=["31462556"],
            ),
        ]

    def get_standard_of_care(self) -> list[StandardOfCare]:
        return [
            StandardOfCare(
                name="Mitotane monotherapy (adjuvant)",
                regimen=["mitotane"],
                approach=TherapeuticApproach.TARGETED_THERAPY,
                line="adjuvant",
                setting="adjuvant",
                notes=(
                    "Mitotane is the only FDA-approved drug for ACC. "
                    "Adrenolytic agent; target serum level 14-20 mg/L. "
                    "Shown to improve RFS in retrospective ADIUVO trial."
                ),
                references=["24563480", "28558128"],
            ),
            StandardOfCare(
                name="EDP-M (etoposide, doxorubicin, cisplatin + mitotane)",
                regimen=["etoposide", "doxorubicin", "cisplatin", "mitotane"],
                approach=TherapeuticApproach.COMBINATION,
                line="first_line",
                setting="advanced",
                response_rate=0.23,
                median_pfs_months=5.0,
                median_os_months=14.8,
                notes=(
                    "FIRM-ACT trial (2012) established EDP-M as standard "
                    "first-line for advanced ACC over Sz-M."
                ),
                references=["22291073"],
            ),
            StandardOfCare(
                name="Streptozocin + Mitotane (Sz-M)",
                regimen=["streptozocin", "mitotane"],
                approach=TherapeuticApproach.COMBINATION,
                line="second_line",
                setting="advanced",
                response_rate=0.094,
                notes="FIRM-ACT second-line arm; modest activity.",
                references=["22291073"],
            ),
            StandardOfCare(
                name="Surgical resection",
                regimen=["en bloc resection"],
                approach=TherapeuticApproach.SURGERY,
                line="first_line",
                setting="localized",
                notes=(
                    "Complete R0 resection is the only curative option. "
                    "Recommended for localized disease (ENSAT I-III)."
                ),
                references=["28558128"],
            ),
        ]

    def get_molecular_subtypes(self) -> list[MolecularSubtype]:
        return [
            MolecularSubtype(
                name="C1A (CoC I — aggressive)",
                description=(
                    "High proliferative index, frequent TP53 mutations, whole-genome "
                    "doubling, high SCNA burden. Worst prognosis (5-yr OS ~15%)."
                ),
                defining_features=[
                    "TP53 mutation or 17p LOH",
                    "Whole-genome doubling",
                    "High SCNA burden",
                    "High Ki-67 (>20%)",
                    "Steroid differentiation score low",
                ],
                frequency=0.38,
                prognosis="poor",
                key_genes=["TP53", "RB1", "CDKN2A", "CCNE1"],
                therapeutic_implications=(
                    "May benefit from mitotane + aggressive chemotherapy. "
                    "Candidates for cell-cycle inhibitor trials."
                ),
                references=["25795012", "31462556"],
            ),
            MolecularSubtype(
                name="C1B (CoC II — intermediate)",
                description=(
                    "CTNNB1/ZNRF3 Wnt-driven subtype. Intermediate prognosis. "
                    "Lower SCNA burden than C1A."
                ),
                defining_features=[
                    "CTNNB1 activating mutation or ZNRF3 deletion",
                    "Nuclear beta-catenin accumulation",
                    "Intermediate SCNA burden",
                    "Wnt target gene overexpression",
                ],
                frequency=0.30,
                prognosis="intermediate",
                key_genes=["CTNNB1", "ZNRF3", "MEN1"],
                therapeutic_implications="Potential target for Wnt pathway inhibitors.",
                references=["25795012"],
            ),
            MolecularSubtype(
                name="C2 (CoC III — indolent)",
                description=(
                    "Low mutation burden, CpG island methylation, steroid "
                    "differentiation retained. Best prognosis (5-yr OS ~70%)."
                ),
                defining_features=[
                    "Low mutation burden",
                    "CIMP-high (CpG island methylator phenotype)",
                    "Steroid differentiation score high",
                    "Chromosome 11p15 LOI only",
                ],
                frequency=0.32,
                prognosis="favorable",
                key_genes=["IGF2", "H19"],
                therapeutic_implications=(
                    "Favorable prognosis; mitotane adjuvant may suffice. "
                    "Surgery alone may be curative in early stage."
                ),
                references=["25795012"],
            ),
        ]

    def get_reference_expression_profile(self) -> ReferenceExpressionProfile:
        return ReferenceExpressionProfile(
            source="TCGA-ACC",
            platform="RNA-Seq (Illumina HiSeq)",
            n_samples=79,
            top_overexpressed={
                "IGF2": 8.5,
                "CYP11B1": 6.2,
                "CYP11B2": 5.8,
                "STAR": 5.5,
                "CYP17A1": 5.1,
                "CYP21A2": 4.8,
                "MC2R": 4.2,
                "DLK1": 3.9,
                "MEG3": 3.7,
                "GATA6": 3.5,
            },
            top_underexpressed={
                "DAPL1": -3.8,
                "VEPH1": -3.2,
                "SHISA3": -2.9,
                "NEFM": -2.7,
                "SLITRK6": -2.5,
            },
            hallmark_enrichments={
                "HALLMARK_WNT_BETA_CATENIN_SIGNALING": 2.1,
                "HALLMARK_PI3K_AKT_MTOR_SIGNALING": 1.8,
                "HALLMARK_E2F_TARGETS": 1.5,
                "HALLMARK_G2M_CHECKPOINT": 1.3,
                "HALLMARK_XENOBIOTIC_METABOLISM": -1.9,
            },
            normalization="TPM",
        )

    def get_known_analogs(self) -> list[DiseaseAnalog]:
        return [
            DiseaseAnalog(
                disease_name="Hepatocellular Carcinoma",
                oncotree_code="HCC",
                analog_type=AnalogType.PATHWAY,
                shared_pathways=["Wnt/beta-catenin", "p53"],
                shared_drivers=["CTNNB1", "TP53", "TERT"],
                rationale=(
                    "HCC shares CTNNB1 activating mutations (~25%) and "
                    "Wnt pathway activation. Both are steroid-metabolising "
                    "tissues with shared developmental lineage."
                ),
                references=["25795012"],
            ),
            DiseaseAnalog(
                disease_name="Uterine Corpus Endometrial Carcinoma",
                oncotree_code="UCEC",
                analog_type=AnalogType.PATHWAY,
                shared_pathways=["Wnt/beta-catenin", "PI3K/AKT"],
                shared_drivers=["CTNNB1", "TP53", "PTEN"],
                rationale=(
                    "UCEC has frequent CTNNB1 exon 3 mutations (endometrioid "
                    "subtype). Shared biology of Wnt-driven hormone-responsive "
                    "tumors."
                ),
                references=["25795012"],
            ),
            DiseaseAnalog(
                disease_name="Colorectal Adenocarcinoma",
                oncotree_code="COAD",
                analog_type=AnalogType.PATHWAY,
                shared_pathways=["Wnt/beta-catenin"],
                shared_drivers=["CTNNB1", "APC", "TP53"],
                rationale=(
                    "COAD is the archetypal Wnt-driven cancer (APC loss). "
                    "Therapeutic strategies targeting Wnt may translate to "
                    "CTNNB1-mutant ACC."
                ),
                references=["25795012"],
            ),
            DiseaseAnalog(
                disease_name="Pheochromocytoma/Paraganglioma",
                oncotree_code="PCPG",
                analog_type=AnalogType.LINEAGE,
                shared_pathways=["PKA/cAMP signaling"],
                shared_drivers=["PRKAR1A"],
                rationale=(
                    "Both arise from adrenal gland (cortex vs medulla). "
                    "Share steroidogenic lineage and PKA signaling."
                ),
                references=["27149842"],
            ),
        ]
