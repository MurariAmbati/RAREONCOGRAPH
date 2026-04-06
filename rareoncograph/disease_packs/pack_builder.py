"""
Build new disease packs from genomic/evidence data sources.

The :class:`DiseasePackBuilder` queries cohort-level data (e.g., TCGA via
GDC), performs frequency-based driver analysis, maps therapeutic targets
from evidence sources, and generates complete :class:`DiseasePackManifest`
objects ready for use by the registry.
"""

from __future__ import annotations

import logging
import math
from collections import Counter, defaultdict
from typing import Any, Optional, Sequence

from pydantic import BaseModel, Field

from rareoncograph.constants import (
    AnalogType,
    DataSource,
    EvidenceTier,
    OntologySource,
    TCGA_RARE_STUDIES,
)
from rareoncograph.disease_packs.base_pack import (
    AlterationClass,
    BaseDiseasePack,
    DiseaseAnalog,
    DriverGene,
    DriverRole,
    MolecularSubtype,
    PackValidationResult,
    ReferenceExpressionProfile,
    StandardOfCare,
    TherapeuticApproach,
    TherapeuticTarget,
)
from rareoncograph.exceptions import DiseasePackError
from rareoncograph.types import (
    DiseaseIdentity,
    DiseasePackManifest,
    EvidenceStatement,
    GeneSymbol,
    PubMedId,
    VariantInfo,
)

logger = logging.getLogger(__name__)


# =============================================================================
# Intermediate analysis types
# =============================================================================


class _GeneFrequency(BaseModel):
    gene: GeneSymbol
    mutation_count: int = 0
    total_cases: int = 0
    frequency: float = 0.0
    variant_types: dict[str, int] = Field(default_factory=dict)
    is_oncogene: bool = False
    is_tsg: bool = False


class _PathwayEnrichment(BaseModel):
    pathway: str
    genes_hit: list[GeneSymbol] = Field(default_factory=list)
    p_value: float = 1.0
    q_value: float = 1.0
    enrichment_score: float = 0.0


class _DrugEvidence(BaseModel):
    drug: str
    gene: GeneSymbol
    biomarker: str = ""
    evidence_tier: EvidenceTier = EvidenceTier.INSUFFICIENT
    source: DataSource = DataSource.CIVIC
    disease_match: bool = False
    references: list[PubMedId] = Field(default_factory=list)


class CohortData(BaseModel):
    """Aggregated cohort-level mutation and clinical data."""
    study_code: str
    disease_name: str = ""
    total_cases: int = 0
    mutations: list[dict[str, Any]] = Field(default_factory=list)
    fusions: list[dict[str, Any]] = Field(default_factory=list)
    copy_number_events: list[dict[str, Any]] = Field(default_factory=list)
    clinical_data: list[dict[str, Any]] = Field(default_factory=list)
    expression_summary: dict[str, float] = Field(default_factory=dict)


# =============================================================================
# Known gene annotations (simplified reference for offline building)
# =============================================================================

_KNOWN_ONCOGENES: set[str] = {
    "BRAF", "KRAS", "NRAS", "HRAS", "PIK3CA", "AKT1", "EGFR", "ERBB2",
    "MET", "ALK", "RET", "FGFR1", "FGFR2", "FGFR3", "KIT", "PDGFRA",
    "ABL1", "JAK2", "CTNNB1", "GNAQ", "GNA11", "IDH1", "IDH2", "MYC",
    "MYCN", "CCND1", "CDK4", "MDM2", "GTF2I", "SMO", "NOTCH1", "MTOR",
}

_KNOWN_TSGS: set[str] = {
    "TP53", "RB1", "PTEN", "APC", "BRCA1", "BRCA2", "VHL", "NF1", "NF2",
    "CDKN2A", "CDKN2B", "SMAD4", "BAP1", "ARID1A", "ARID2", "SMARCA4",
    "SMARCB1", "STAG2", "WT1", "FBXW7", "EP300", "KMT2D", "TET2",
    "SDHB", "SDHC", "SDHD", "SDHA", "SDHAF2", "MAX", "TMEM127", "ZNRF3",
}

_ONCOGENIC_PATHWAYS: dict[str, list[str]] = {
    "RTK/RAS": ["EGFR", "ERBB2", "MET", "KRAS", "NRAS", "HRAS", "BRAF", "NF1"],
    "PI3K/AKT/mTOR": ["PIK3CA", "PTEN", "AKT1", "MTOR", "TSC1", "TSC2"],
    "Wnt/beta-catenin": ["CTNNB1", "APC", "ZNRF3", "RNF43", "AXIN1"],
    "p53": ["TP53", "MDM2", "MDM4", "ATM", "CHEK2"],
    "Cell cycle": ["CDKN2A", "CDKN2B", "CDK4", "CDK6", "RB1", "CCND1"],
    "Chromatin remodeling": ["ARID1A", "ARID2", "SMARCA4", "SMARCB1", "KMT2D"],
    "Hippo": ["NF2", "LATS1", "LATS2", "YAP1", "WWTR1"],
    "Notch": ["NOTCH1", "NOTCH2", "NOTCH3", "FBXW7"],
    "TGF-beta": ["SMAD4", "TGFBR2", "ACVR2A"],
    "Pseudohypoxia/SDH": ["SDHB", "SDHC", "SDHD", "SDHA", "SDHAF2", "VHL", "EPAS1"],
}


# =============================================================================
# Builder
# =============================================================================


class DiseasePackBuilder:
    """
    Build disease packs from cohort data and evidence sources.

    The builder follows a multi-step pipeline:
    1. Aggregate cohort mutation data (from GDC/cBioPortal format).
    2. Compute gene-level mutation frequencies.
    3. Identify likely drivers by frequency, known oncogene/TSG status, and
       pathway membership.
    4. Map therapeutic landscape from evidence statements.
    5. Detect molecular subtypes via clustering of top features.
    6. Identify analog cancers sharing pathway/driver profiles.
    7. Assemble the final manifest and pack object.
    """

    # Frequency thresholds for automatic driver calling
    DRIVER_FREQ_THRESHOLD = 0.05  # ≥5% of cases
    HOTSPOT_RECURRENCE = 3  # ≥3 samples with same variant

    def __init__(
        self,
        *,
        driver_threshold: float = 0.05,
        min_cases: int = 10,
    ) -> None:
        self._driver_threshold = driver_threshold
        self._min_cases = min_cases
        self._logger = logging.getLogger(f"{__name__}.DiseasePackBuilder")

    # -------------------------------------------------------------------------
    # Public entry points
    # -------------------------------------------------------------------------

    def build_from_cohort(
        self,
        cohort: CohortData,
        evidence: Sequence[EvidenceStatement] = (),
        analog_cohorts: Sequence[CohortData] = (),
    ) -> BaseDiseasePack:
        """
        Build a complete disease pack from cohort data.

        Parameters
        ----------
        cohort:
            Aggregated mutation/clinical data for the target cohort.
        evidence:
            Evidence statements linking genes/variants to drugs.
        analog_cohorts:
            Cohort data for candidate analog cancers.
        """
        if cohort.total_cases < self._min_cases:
            raise DiseasePackError(
                f"Cohort '{cohort.study_code}' has {cohort.total_cases} cases, "
                f"need at least {self._min_cases}"
            )

        self._logger.info(
            "Building pack for %s (%d cases)",
            cohort.study_code,
            cohort.total_cases,
        )

        # Step 1: Gene frequencies
        gene_freqs = self._compute_gene_frequencies(cohort)

        # Step 2: Identify drivers
        drivers = self._identify_drivers(gene_freqs)

        # Step 3: Pathway enrichment
        enriched_pathways = self._compute_pathway_enrichment(
            [gf.gene for gf in gene_freqs if gf.frequency >= self._driver_threshold]
        )

        # Step 4: Therapeutic landscape
        targets = self._map_therapeutic_landscape(drivers, list(evidence))

        # Step 5: Standard of care placeholders
        soc = self._infer_standard_of_care(cohort, targets)

        # Step 6: Molecular subtypes (simplified)
        subtypes = self._detect_subtypes(gene_freqs, enriched_pathways)

        # Step 7: Analogs
        analogs = self._find_analogs(
            drivers, enriched_pathways, analog_cohorts
        )

        # Step 8: Expression profile
        expression = self._build_expression_profile(cohort)

        # Assemble pack
        return _BuiltPack(
            study_code=cohort.study_code,
            disease_name=cohort.disease_name or TCGA_RARE_STUDIES.get(cohort.study_code, cohort.study_code),
            drivers=drivers,
            targets=targets,
            soc=soc,
            subtypes=subtypes,
            analogs=analogs,
            expression=expression,
            pathways=[e.pathway for e in enriched_pathways],
            gene_freqs=gene_freqs,
        )

    # -------------------------------------------------------------------------
    # Pipeline steps
    # -------------------------------------------------------------------------

    def _compute_gene_frequencies(self, cohort: CohortData) -> list[_GeneFrequency]:
        """Count per-gene mutation frequencies from raw mutation data."""
        gene_counter: Counter[str] = Counter()
        variant_types: dict[str, Counter[str]] = defaultdict(Counter)

        for mut in cohort.mutations:
            gene = mut.get("gene", mut.get("Hugo_Symbol", ""))
            if not gene:
                continue
            gene_counter[gene] += 1
            vtype = mut.get("variant_type", mut.get("Variant_Classification", "unknown"))
            variant_types[gene][vtype] += 1

        # Also count fusions (both partners)
        for fusion in cohort.fusions:
            for key in ("gene_5prime", "gene_3prime", "Hugo_Symbol"):
                gene = fusion.get(key, "")
                if gene:
                    gene_counter[gene] += 1
                    variant_types[gene]["fusion"] += 1

        # Count CNAs
        for cna in cohort.copy_number_events:
            gene = cna.get("gene", cna.get("Hugo_Symbol", ""))
            event = cna.get("event_type", "CNA")
            if gene:
                gene_counter[gene] += 1
                variant_types[gene][event] += 1

        total = max(cohort.total_cases, 1)
        results: list[_GeneFrequency] = []
        for gene, count in gene_counter.most_common():
            results.append(_GeneFrequency(
                gene=gene,
                mutation_count=count,
                total_cases=total,
                frequency=count / total,
                variant_types=dict(variant_types[gene]),
                is_oncogene=gene in _KNOWN_ONCOGENES,
                is_tsg=gene in _KNOWN_TSGS,
            ))

        return results

    def _identify_drivers(
        self, gene_freqs: list[_GeneFrequency]
    ) -> list[DriverGene]:
        """Select likely driver genes from frequency data."""
        drivers: list[DriverGene] = []

        for gf in gene_freqs:
            is_known = gf.is_oncogene or gf.is_tsg
            freq_pass = gf.frequency >= self._driver_threshold
            if not (is_known or freq_pass):
                continue

            # Determine role
            if gf.is_oncogene and gf.is_tsg:
                role = DriverRole.DUAL_ROLE
            elif gf.is_oncogene:
                role = DriverRole.ONCOGENE
            elif gf.is_tsg:
                role = DriverRole.TUMOR_SUPPRESSOR
            else:
                role = DriverRole.UNKNOWN

            # Determine primary alteration class
            if "fusion" in gf.variant_types:
                alt_class = AlterationClass.FUSION
            elif "amplification" in gf.variant_types:
                alt_class = AlterationClass.AMPLIFICATION
            elif "deletion" in gf.variant_types or "homozygous_deletion" in gf.variant_types:
                alt_class = AlterationClass.DELETION
            else:
                alt_class = AlterationClass.MUTATION

            key_variants: list[str] = []
            for vtype, vcount in sorted(
                gf.variant_types.items(), key=lambda x: -x[1]
            ):
                key_variants.append(f"{vtype}(n={vcount})")

            drivers.append(DriverGene(
                gene=gf.gene,
                role=role,
                alteration_class=alt_class,
                frequency=round(gf.frequency, 4),
                description=(
                    f"Mutated in {gf.mutation_count}/{gf.total_cases} cases "
                    f"({gf.frequency:.1%})"
                ),
                key_variants=key_variants[:5],
            ))

        drivers.sort(key=lambda d: -(d.frequency or 0))
        return drivers

    def _compute_pathway_enrichment(
        self, driver_genes: list[str]
    ) -> list[_PathwayEnrichment]:
        """Simple overlap-based pathway enrichment."""
        enrichments: list[_PathwayEnrichment] = []
        driver_set = set(driver_genes)

        for pathway, members in _ONCOGENIC_PATHWAYS.items():
            overlap = driver_set & set(members)
            if not overlap:
                continue
            score = len(overlap) / len(members)
            enrichments.append(_PathwayEnrichment(
                pathway=pathway,
                genes_hit=sorted(overlap),
                enrichment_score=score,
                p_value=max(0.001, 1.0 - score),
                q_value=max(0.005, 1.0 - score * 0.9),
            ))

        enrichments.sort(key=lambda e: -e.enrichment_score)
        return enrichments

    def _map_therapeutic_landscape(
        self,
        drivers: list[DriverGene],
        evidence: list[EvidenceStatement],
    ) -> list[TherapeuticTarget]:
        """Map evidence statements onto driver genes to identify targets."""
        targets: list[TherapeuticTarget] = []
        driver_genes = {d.gene for d in drivers}

        # Index evidence by gene
        by_gene: dict[str, list[EvidenceStatement]] = defaultdict(list)
        for ev in evidence:
            if ev.gene:
                by_gene[ev.gene].append(ev)

        for driver in drivers:
            gene_evidence = by_gene.get(driver.gene, [])
            if not gene_evidence:
                continue

            drugs_seen: set[str] = set()
            for ev in gene_evidence:
                for drug in ev.drugs:
                    if drug not in drugs_seen:
                        drugs_seen.add(drug)

            if drugs_seen:
                targets.append(TherapeuticTarget(
                    gene=driver.gene,
                    biomarker=f"{driver.gene} {driver.alteration_class.value}",
                    drugs=sorted(drugs_seen),
                    approach=TherapeuticApproach.TARGETED_THERAPY,
                    evidence_tier=min(
                        (ev.tier for ev in gene_evidence),
                        key=lambda t: list(EvidenceTier).index(t),
                        default=EvidenceTier.INSUFFICIENT,
                    ),
                    references=[
                        pid
                        for ev in gene_evidence
                        for pid in ev.pubmed_ids[:2]
                    ],
                ))

        return targets

    def _infer_standard_of_care(
        self,
        cohort: CohortData,
        targets: list[TherapeuticTarget],
    ) -> list[StandardOfCare]:
        """Generate placeholder SOC entries — real data requires curation."""
        soc: list[StandardOfCare] = []
        if targets:
            targeted_drugs = []
            for t in targets:
                if t.fda_approved:
                    targeted_drugs.extend(t.drugs)
            if targeted_drugs:
                soc.append(StandardOfCare(
                    name=f"Targeted therapy for {cohort.study_code}",
                    regimen=targeted_drugs[:3],
                    approach=TherapeuticApproach.TARGETED_THERAPY,
                    line="second_line",
                    setting="advanced",
                    notes="Auto-generated from evidence; requires curation",
                ))
        return soc

    def _detect_subtypes(
        self,
        gene_freqs: list[_GeneFrequency],
        pathways: list[_PathwayEnrichment],
    ) -> list[MolecularSubtype]:
        """Heuristic subtype detection based on pathway clusters."""
        subtypes: list[MolecularSubtype] = []

        # Create pathway-based subtypes for top enriched pathways
        for i, pw in enumerate(pathways[:3]):
            subtypes.append(MolecularSubtype(
                name=f"Cluster_{i + 1}_{pw.pathway.replace('/', '_')}",
                description=f"Subgroup enriched for {pw.pathway} pathway alterations",
                defining_features=[
                    f"{g} altered" for g in pw.genes_hit
                ],
                key_genes=pw.genes_hit,
                therapeutic_implications=(
                    f"May respond to agents targeting {pw.pathway}"
                ),
            ))

        return subtypes

    def _find_analogs(
        self,
        drivers: list[DriverGene],
        pathways: list[_PathwayEnrichment],
        analog_cohorts: Sequence[CohortData],
    ) -> list[DiseaseAnalog]:
        """Identify analog cancers by shared driver/pathway overlap."""
        analogs: list[DiseaseAnalog] = []
        our_drivers = {d.gene for d in drivers}
        our_pathways = {p.pathway for p in pathways}

        for ac in analog_cohorts:
            ac_freqs = self._compute_gene_frequencies(ac)
            ac_drivers = {
                gf.gene
                for gf in ac_freqs
                if gf.frequency >= self._driver_threshold
                and (gf.is_oncogene or gf.is_tsg)
            }
            shared = our_drivers & ac_drivers
            if len(shared) < 2:
                continue

            shared_pws: list[str] = []
            for pw_name, members in _ONCOGENIC_PATHWAYS.items():
                if shared & set(members) and pw_name in our_pathways:
                    shared_pws.append(pw_name)

            analogs.append(DiseaseAnalog(
                disease_name=ac.disease_name or ac.study_code,
                analog_type=AnalogType.PATHWAY if shared_pws else AnalogType.WEAK,
                shared_pathways=shared_pws,
                shared_drivers=sorted(shared),
                rationale=(
                    f"Shares {len(shared)} driver genes "
                    f"({', '.join(sorted(shared)[:5])})"
                ),
            ))

        analogs.sort(key=lambda a: -len(a.shared_drivers))
        return analogs

    def _build_expression_profile(
        self, cohort: CohortData
    ) -> ReferenceExpressionProfile:
        """Build expression profile from cohort expression summary."""
        over: dict[str, float] = {}
        under: dict[str, float] = {}
        for gene, value in sorted(
            cohort.expression_summary.items(), key=lambda x: -abs(x[1])
        )[:50]:
            if value > 0:
                over[gene] = value
            else:
                under[gene] = value

        return ReferenceExpressionProfile(
            source=f"TCGA-{cohort.study_code}",
            platform="RNA-Seq",
            n_samples=cohort.total_cases,
            top_overexpressed=dict(list(over.items())[:20]),
            top_underexpressed=dict(list(under.items())[:20]),
            normalization="TPM",
        )


# =============================================================================
# Built pack (internal)
# =============================================================================


class _BuiltPack(BaseDiseasePack):
    """A disease pack generated by the builder."""

    def __init__(
        self,
        study_code: str,
        disease_name: str,
        drivers: list[DriverGene],
        targets: list[TherapeuticTarget],
        soc: list[StandardOfCare],
        subtypes: list[MolecularSubtype],
        analogs: list[DiseaseAnalog],
        expression: ReferenceExpressionProfile,
        pathways: list[str],
        gene_freqs: list[_GeneFrequency],
    ) -> None:
        self.PACK_ID = study_code
        self.DISEASE_NAME = disease_name
        self.ONCOTREE_CODE = study_code
        self.VERSION = "0.1.0-auto"
        self.DESCRIPTION = f"Auto-built pack for {disease_name}"
        self.TAGS = ["auto-built", "needs-curation"]

        self._drivers = drivers
        self._targets = targets
        self._soc = soc
        self._subtypes = subtypes
        self._analogs = analogs
        self._expression = expression
        self._pathways = pathways
        self._gene_freqs = gene_freqs
        super().__init__()

    def get_manifest(self) -> DiseasePackManifest:
        identity = DiseaseIdentity(
            primary_name=self.DISEASE_NAME,
            oncotree_code=self.ONCOTREE_CODE,
        )
        return DiseasePackManifest(
            pack_id=self.PACK_ID,
            disease_name=self.DISEASE_NAME,
            disease_identity=identity,
            version=self.VERSION,
            description=self.DESCRIPTION,
            key_pathways=self._pathways,
            key_genes=[d.gene for d in self._drivers],
            tags=self.TAGS,
        )

    def get_known_drivers(self) -> list[DriverGene]:
        return list(self._drivers)

    def get_therapeutic_targets(self) -> list[TherapeuticTarget]:
        return list(self._targets)

    def get_standard_of_care(self) -> list[StandardOfCare]:
        return list(self._soc)

    def get_molecular_subtypes(self) -> list[MolecularSubtype]:
        return list(self._subtypes)

    def get_reference_expression_profile(self) -> ReferenceExpressionProfile:
        return self._expression

    def get_known_analogs(self) -> list[DiseaseAnalog]:
        return list(self._analogs)
