"""
Thymoma (THYM) disease pack.

Thymomas and thymic carcinomas are rare thymic epithelial neoplasms.
Incidence ~1.5 per million. GTF2I mutations are pathognomonic for type A/AB
thymomas. WHO classification (A, AB, B1-B3, thymic carcinoma) is critical.
Strong association with myasthenia gravis (~30-50%). Cisplatin-based
chemotherapy is the mainstay systemic treatment.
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


class ThymomaPack(BaseDiseasePack):
    """Curated knowledge pack for Thymoma / Thymic Carcinoma."""

    PACK_ID = "THYM"
    DISEASE_NAME = "Thymoma"
    ONCOTREE_CODE = "THYM"
    VERSION = "1.0.0"
    DESCRIPTION = (
        "Thymic epithelial neoplasms. GTF2I L424H mutation in >80% of A/AB "
        "thymomas. Low mutation burden. WHO classification (A, AB, B1-B3, "
        "thymic carcinoma) guides treatment. Myasthenia gravis complicates "
        "~30-50% of cases."
    )
    TAGS = ["rare", "thoracic", "thymic", "TCGA", "autoimmune"]

    def get_manifest(self) -> DiseasePackManifest:
        identity = DiseaseIdentity(
            primary_name=self.DISEASE_NAME,
            oncotree_code="THYM",
            ncit_code="C7569",
            orphacode="ORPHA:99867",
            is_rare=True,
            incidence_per_100k=0.15,
            annual_cases_usa=400,
            description=self.DESCRIPTION,
            aliases=[
                "Thymic epithelial tumor",
                "Thymic carcinoma",
                "Thymoma WHO type A",
                "Thymoma WHO type B",
            ],
        )
        return DiseasePackManifest(
            pack_id=self.PACK_ID,
            disease_name=self.DISEASE_NAME,
            disease_identity=identity,
            version=self.VERSION,
            description=self.DESCRIPTION,
            key_pathways=[
                "T-cell receptor signaling",
                "GTF2I transcriptional regulation",
                "PI3K/AKT/mTOR",
                "RAS/MAPK (thymic carcinoma)",
                "Chromatin remodeling",
            ],
            key_papers=[
                "29438696",  # Radovich et al. TCGA THYM 2018
                "26759377",  # GTF2I mutations (Petrini et al.)
                "30061372",  # Suster thymic carcinoma review
                "27022035",  # NCCN thymoma guidelines
                "34133961",  # Lenvatinib in thymic carcinoma (REMORA)
            ],
            key_genes=[
                "GTF2I", "TP53", "KIT", "EGFR", "HRAS", "NRAS",
                "CDKN2A", "BAP1", "SETD2", "CYLD", "TET2",
            ],
            public_datasets=["TCGA-THYM"],
            donor_diseases=[
                "Lung Adenocarcinoma",
                "Squamous Cell Carcinoma of Head and Neck",
            ],
            tags=self.TAGS,
        )

    def get_known_drivers(self) -> list[DriverGene]:
        return [
            DriverGene(
                gene="GTF2I",
                role=DriverRole.ONCOGENE,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.39,
                description=(
                    "GTF2I L424H hotspot in ~82% of type A, ~74% of type AB, "
                    "but rare in B2/B3/thymic carcinoma. Overall ~39% of TCGA "
                    "cohort. Alters TFII-I transcription factor activity."
                ),
                key_variants=["L424H"],
                references=["29438696", "26759377"],
            ),
            DriverGene(
                gene="TP53",
                role=DriverRole.TUMOR_SUPPRESSOR,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.04,
                description="TP53 mutations in ~4%, enriched in thymic carcinoma.",
                key_variants=["missense", "truncating"],
                references=["29438696"],
            ),
            DriverGene(
                gene="HRAS",
                role=DriverRole.ONCOGENE,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.04,
                description="HRAS mutations in ~4%, enriched in B3/thymic carcinoma.",
                key_variants=["Q61R", "Q61K"],
                references=["29438696"],
            ),
            DriverGene(
                gene="NRAS",
                role=DriverRole.ONCOGENE,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.02,
                description="NRAS mutations in ~2%, thymic carcinoma subtype.",
                key_variants=["Q61R", "Q61K"],
                references=["29438696"],
            ),
            DriverGene(
                gene="KIT",
                role=DriverRole.ONCOGENE,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.05,
                description=(
                    "KIT overexpression common (~80% of thymic carcinoma by IHC) "
                    "but activating mutations rare (~5%). Limited response to "
                    "imatinib in unselected patients."
                ),
                key_variants=["exon 11", "exon 17"],
                references=["29438696", "30061372"],
            ),
            DriverGene(
                gene="EGFR",
                role=DriverRole.ONCOGENE,
                alteration_class=AlterationClass.OVEREXPRESSION,
                frequency=0.07,
                description=(
                    "EGFR overexpression in ~70% of thymic carcinoma but "
                    "activating mutations rare (~7%). EGFR TKIs show limited "
                    "activity."
                ),
                key_variants=["overexpression", "rare L858R"],
                references=["29438696"],
            ),
            DriverGene(
                gene="CDKN2A",
                role=DriverRole.TUMOR_SUPPRESSOR,
                alteration_class=AlterationClass.DELETION,
                frequency=0.06,
                description="CDKN2A deletion in ~6%, primarily thymic carcinoma.",
                key_variants=["homozygous deletion", "9p21 loss"],
                references=["29438696"],
            ),
            DriverGene(
                gene="BAP1",
                role=DriverRole.TUMOR_SUPPRESSOR,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.03,
                description="BAP1 mutations in ~3% of thymic carcinoma.",
                key_variants=["truncating"],
                references=["29438696"],
            ),
            DriverGene(
                gene="CYLD",
                role=DriverRole.TUMOR_SUPPRESSOR,
                alteration_class=AlterationClass.MUTATION,
                frequency=0.03,
                description="CYLD deubiquitinase mutations in ~3%, NF-kB regulation.",
                key_variants=["truncating"],
                references=["29438696"],
            ),
        ]

    def get_therapeutic_targets(self) -> list[TherapeuticTarget]:
        return [
            TherapeuticTarget(
                gene="KIT",
                biomarker="KIT exon 11 mutation (rare)",
                drugs=["sunitinib", "imatinib"],
                approach=TherapeuticApproach.TARGETED_THERAPY,
                fda_approved=False,
                notes=(
                    "Sunitinib showed activity in thymic carcinoma (ORR ~26%). "
                    "Benefit may be independent of KIT mutation status."
                ),
                references=["29438696"],
            ),
            TherapeuticTarget(
                gene="EGFR",
                biomarker="EGFR overexpression",
                drugs=["lenvatinib", "sunitinib"],
                approach=TherapeuticApproach.TARGETED_THERAPY,
                fda_approved=False,
                notes=(
                    "Lenvatinib (multi-kinase including VEGFR/FGFR) showed "
                    "ORR 38% in REMORA trial for thymic carcinoma."
                ),
                references=["34133961"],
            ),
            TherapeuticTarget(
                gene="TP53",
                biomarker="PD-L1 expression (thymic carcinoma)",
                drugs=["pembrolizumab"],
                approach=TherapeuticApproach.IMMUNOTHERAPY,
                fda_approved=False,
                nccn_recommended=True,
                notes=(
                    "Pembrolizumab ORR ~23% in thymic carcinoma. CAUTION: "
                    "high rate of immune-related adverse events (~30% severe), "
                    "especially myositis/myocarditis with pre-existing MG."
                ),
                references=["29438696"],
            ),
            TherapeuticTarget(
                gene="CDKN2A",
                biomarker="CDKN2A deletion",
                drugs=["palbociclib"],
                approach=TherapeuticApproach.TARGETED_THERAPY,
                fda_approved=False,
                notes="CDK4/6 inhibitors under study for CDKN2A-deleted thymic carcinoma.",
                references=["29438696"],
            ),
        ]

    def get_standard_of_care(self) -> list[StandardOfCare]:
        return [
            StandardOfCare(
                name="Surgical resection (thymectomy)",
                regimen=["total thymectomy"],
                approach=TherapeuticApproach.SURGERY,
                line="first_line",
                setting="localized",
                notes=(
                    "Complete resection is the single most important "
                    "prognostic factor. En bloc for Masaoka stage I-III. "
                    "MG management pre/peri-operatively critical."
                ),
                references=["27022035"],
            ),
            StandardOfCare(
                name="Cisplatin + Doxorubicin + Cyclophosphamide (CAP)",
                regimen=["cisplatin", "doxorubicin", "cyclophosphamide"],
                approach=TherapeuticApproach.CHEMOTHERAPY,
                line="first_line",
                setting="advanced",
                response_rate=0.50,
                notes="Standard first-line for advanced/unresectable thymoma.",
                references=["27022035"],
            ),
            StandardOfCare(
                name="Carboplatin + Paclitaxel",
                regimen=["carboplatin", "paclitaxel"],
                approach=TherapeuticApproach.CHEMOTHERAPY,
                line="first_line",
                setting="advanced",
                response_rate=0.36,
                notes="Alternative for thymic carcinoma specifically.",
                references=["30061372"],
            ),
            StandardOfCare(
                name="Cisplatin + Etoposide",
                regimen=["cisplatin", "etoposide"],
                approach=TherapeuticApproach.CHEMOTHERAPY,
                line="second_line",
                setting="advanced",
                response_rate=0.25,
                notes="Second-line option.",
                references=["27022035"],
            ),
            StandardOfCare(
                name="Radiation therapy",
                regimen=["definitive RT (50-60 Gy)"],
                approach=TherapeuticApproach.RADIATION,
                line="adjuvant",
                setting="localized",
                notes=(
                    "Adjuvant RT for Masaoka stage III-IV or R1/R2 resection."
                ),
                references=["27022035"],
            ),
        ]

    def get_molecular_subtypes(self) -> list[MolecularSubtype]:
        return [
            MolecularSubtype(
                name="WHO Type A (medullary)",
                description=(
                    "Spindle/oval epithelial cells, few lymphocytes. "
                    "GTF2I L424H in >80%. Most indolent subtype."
                ),
                defining_features=[
                    "GTF2I L424H mutation",
                    "Very low TMB",
                    "Spindle cell morphology",
                    "Rare lymphocytes",
                    "CK19+/CK5+",
                ],
                frequency=0.12,
                prognosis="favorable",
                key_genes=["GTF2I"],
                therapeutic_implications="Surgery often curative. Low recurrence.",
                references=["29438696", "26759377"],
            ),
            MolecularSubtype(
                name="WHO Type AB (mixed)",
                description=(
                    "Mixed lymphocyte-poor and lymphocyte-rich areas. "
                    "GTF2I L424H in ~74%. Favorable prognosis."
                ),
                defining_features=[
                    "GTF2I L424H mutation (slightly lower rate than A)",
                    "Mixed histology",
                    "Low TMB",
                ],
                frequency=0.20,
                prognosis="favorable",
                key_genes=["GTF2I"],
                therapeutic_implications="Surgery + adjuvant RT if stage III.",
                references=["29438696"],
            ),
            MolecularSubtype(
                name="WHO Type B1-B3 (cortical thymoma)",
                description=(
                    "Increasing epithelial atypia B1→B3. Abundant immature "
                    "T-cells. Decreasing GTF2I; increasing RAS/TP53 in B3."
                ),
                defining_features=[
                    "Abundant immature CD4+CD8+ T lymphocytes (B1/B2)",
                    "Epithelial atypia increasing B1→B3",
                    "GTF2I mutation decreasing B1→B3",
                    "MG association highest in B2",
                ],
                frequency=0.45,
                prognosis="intermediate",
                key_genes=["GTF2I", "HRAS"],
                therapeutic_implications=(
                    "Stage-dependent. Chemotherapy for advanced (CAP regimen)."
                ),
                references=["29438696"],
            ),
            MolecularSubtype(
                name="Thymic carcinoma",
                description=(
                    "Overtly malignant thymic epithelial tumor. "
                    "No GTF2I mutations. Higher TMB. KIT/EGFR overexpressed. "
                    "RAS/TP53 mutations more common."
                ),
                defining_features=[
                    "No GTF2I mutation",
                    "KIT overexpression (~80%)",
                    "EGFR overexpression (~70%)",
                    "Higher TMB than thymoma",
                    "Squamous cell morphology common",
                    "CD5+ on IHC",
                ],
                frequency=0.23,
                prognosis="poor",
                key_genes=["KIT", "EGFR", "TP53", "HRAS", "CDKN2A"],
                therapeutic_implications=(
                    "Carboplatin/paclitaxel first-line. Sunitinib/lenvatinib "
                    "active in second line. ICI with caution."
                ),
                references=["29438696", "34133961"],
            ),
        ]

    def get_reference_expression_profile(self) -> ReferenceExpressionProfile:
        return ReferenceExpressionProfile(
            source="TCGA-THYM",
            platform="RNA-Seq (Illumina HiSeq)",
            n_samples=122,
            top_overexpressed={
                "FOXN1": 5.5,
                "KRT19": 4.8,
                "AIRE": 4.0,
                "CD1A": 3.8,
                "DLL4": 3.5,
                "IL7": 3.2,
                "CXCL12": 3.0,
                "CCL25": 2.8,
            },
            top_underexpressed={
                "ALB": -4.0,
                "CYP3A4": -3.5,
                "TTF1": -3.0,
                "SFTPB": -2.5,
            },
            hallmark_enrichments={
                "HALLMARK_MYC_TARGETS_V1": 1.8,
                "HALLMARK_E2F_TARGETS": 1.6,
                "HALLMARK_ALLOGRAFT_REJECTION": 2.2,
                "HALLMARK_INTERFERON_GAMMA_RESPONSE": 1.5,
            },
            normalization="TPM",
        )

    def get_known_analogs(self) -> list[DiseaseAnalog]:
        return [
            DiseaseAnalog(
                disease_name="Lung Adenocarcinoma",
                oncotree_code="LUAD",
                analog_type=AnalogType.SITE,
                shared_pathways=["RAS/MAPK", "EGFR signaling"],
                shared_drivers=["EGFR", "HRAS"],
                rationale=(
                    "Thoracic malignancy sharing anatomic space. Thymic "
                    "carcinoma EGFR overexpression parallels LUAD biology."
                ),
                references=["29438696"],
            ),
            DiseaseAnalog(
                disease_name="Squamous Cell Carcinoma of Head and Neck",
                oncotree_code="HNSC",
                analog_type=AnalogType.PATHWAY,
                shared_pathways=["Cell cycle", "TP53"],
                shared_drivers=["TP53", "CDKN2A"],
                rationale=(
                    "Thymic carcinoma with squamous differentiation shares "
                    "TP53/CDKN2A biology. Cisplatin-based chemo backbone."
                ),
                references=["30061372"],
            ),
            DiseaseAnalog(
                disease_name="Gastrointestinal Stromal Tumor",
                oncotree_code="GIST",
                analog_type=AnalogType.PATHWAY,
                shared_pathways=["KIT signaling"],
                shared_drivers=["KIT"],
                rationale=(
                    "KIT-driven biology. GIST imatinib experience informs "
                    "KIT-targeting in thymic carcinoma (albeit less effective)."
                ),
                references=["29438696"],
            ),
        ]
