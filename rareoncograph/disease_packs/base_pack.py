"""
Abstract base class for disease-specific knowledge packs.

Every disease pack (e.g., ACC, CHOL, UVM) inherits from :class:`BaseDiseasePack`
and implements the full interface to supply curated domain knowledge that the
graph builder, transfer reasoner, and evidence engine rely on.
"""

from __future__ import annotations

import hashlib
import logging
from abc import ABC, abstractmethod
from enum import Enum, unique
from typing import Any, Optional, Sequence

from pydantic import BaseModel, Field

from rareoncograph.constants import (
    AnalogType,
    DataSource,
    EvidenceTier,
    OntologySource,
)
from rareoncograph.types import (
    ConfidenceScore,
    DiseaseIdentity,
    DiseasePackManifest,
    EmbeddingVector,
    GeneSymbol,
    PathwayInfo,
    PubMedId,
    VariantInfo,
)

logger = logging.getLogger(__name__)


# =============================================================================
# Supporting types used by disease packs
# =============================================================================


@unique
class DriverRole(str, Enum):
    """Functional role of a driver gene in a cancer type."""
    ONCOGENE = "oncogene"
    TUMOR_SUPPRESSOR = "tumor_suppressor"
    DUAL_ROLE = "dual_role"
    FUSION_PARTNER = "fusion_partner"
    EPIGENETIC_REGULATOR = "epigenetic_regulator"
    UNKNOWN = "unknown"


@unique
class AlterationClass(str, Enum):
    """Class of genomic alteration."""
    MUTATION = "mutation"
    FUSION = "fusion"
    AMPLIFICATION = "amplification"
    DELETION = "deletion"
    OVEREXPRESSION = "overexpression"
    LOSS_OF_EXPRESSION = "loss_of_expression"
    EPIGENETIC_SILENCING = "epigenetic_silencing"
    STRUCTURAL_VARIANT = "structural_variant"


@unique
class TherapeuticApproach(str, Enum):
    """Broad therapeutic approach categories."""
    TARGETED_THERAPY = "targeted_therapy"
    IMMUNOTHERAPY = "immunotherapy"
    CHEMOTHERAPY = "chemotherapy"
    RADIATION = "radiation"
    SURGERY = "surgery"
    HORMONE_THERAPY = "hormone_therapy"
    RADIOPHARMACEUTICAL = "radiopharmaceutical"
    COMBINATION = "combination"
    WATCHFUL_WAITING = "watchful_waiting"
    SUPPORTIVE_CARE = "supportive_care"


class DriverGene(BaseModel):
    """A known driver gene in a specific cancer context."""
    gene: GeneSymbol
    role: DriverRole
    alteration_class: AlterationClass
    frequency: Optional[float] = None  # fraction of cases (0.0-1.0)
    description: str = ""
    evidence_tier: EvidenceTier = EvidenceTier.CURATED_DIRECT
    key_variants: list[str] = Field(default_factory=list)
    references: list[PubMedId] = Field(default_factory=list)


class TherapeuticTarget(BaseModel):
    """A therapeutic target with associated treatments."""
    gene: GeneSymbol
    biomarker: str = ""
    drugs: list[str] = Field(default_factory=list)
    approach: TherapeuticApproach = TherapeuticApproach.TARGETED_THERAPY
    evidence_tier: EvidenceTier = EvidenceTier.CURATED_DIRECT
    fda_approved: bool = False
    nccn_recommended: bool = False
    approval_context: str = ""
    references: list[PubMedId] = Field(default_factory=list)
    notes: str = ""


class StandardOfCare(BaseModel):
    """A standard-of-care treatment regimen."""
    name: str
    regimen: list[str] = Field(default_factory=list)
    approach: TherapeuticApproach = TherapeuticApproach.CHEMOTHERAPY
    line: str = "first_line"  # first_line, second_line, adjuvant, neoadjuvant
    setting: str = "advanced"  # localized, advanced, metastatic, adjuvant
    response_rate: Optional[float] = None
    median_pfs_months: Optional[float] = None
    median_os_months: Optional[float] = None
    references: list[PubMedId] = Field(default_factory=list)
    notes: str = ""


class MolecularSubtype(BaseModel):
    """A molecular subtype within a cancer type."""
    name: str
    description: str = ""
    defining_features: list[str] = Field(default_factory=list)
    frequency: Optional[float] = None  # fraction of cases
    prognosis: str = ""  # favorable, intermediate, poor
    key_genes: list[GeneSymbol] = Field(default_factory=list)
    expression_signature: dict[GeneSymbol, float] = Field(default_factory=dict)
    therapeutic_implications: str = ""
    references: list[PubMedId] = Field(default_factory=list)


class ReferenceExpressionProfile(BaseModel):
    """Reference expression profile for the disease type."""
    source: str = ""  # TCGA, GTEx, etc.
    platform: str = ""  # RNA-Seq, microarray
    n_samples: int = 0
    top_overexpressed: dict[GeneSymbol, float] = Field(default_factory=dict)
    top_underexpressed: dict[GeneSymbol, float] = Field(default_factory=dict)
    hallmark_enrichments: dict[str, float] = Field(default_factory=dict)
    normalization: str = "TPM"


class DiseaseAnalog(BaseModel):
    """A known analog or related cancer type."""
    disease_name: str
    oncotree_code: Optional[str] = None
    analog_type: AnalogType = AnalogType.PATHWAY
    shared_pathways: list[str] = Field(default_factory=list)
    shared_drivers: list[GeneSymbol] = Field(default_factory=list)
    rationale: str = ""
    evidence_tier: EvidenceTier = EvidenceTier.CURATED_DIRECT
    references: list[PubMedId] = Field(default_factory=list)


class PackValidationResult(BaseModel):
    """Result of a disease pack validation check."""
    is_valid: bool = True
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    gene_count: int = 0
    target_count: int = 0
    subtype_count: int = 0
    analog_count: int = 0
    data_completeness: float = 0.0  # 0.0 - 1.0


# =============================================================================
# Abstract Base Class
# =============================================================================


class BaseDiseasePack(ABC):
    """
    Abstract base defining the interface for disease-specific knowledge packs.

    Each concrete pack provides curated, expert-reviewed information about a
    specific rare cancer type. Packs are loaded by the
    :class:`DiseasePackRegistry` and consumed by the graph builder, transfer
    reasoner, and evidence engine.

    Subclasses must implement all abstract methods and set the class-level
    ``PACK_ID``, ``DISEASE_NAME``, and ``ONCOTREE_CODE`` attributes.
    """

    PACK_ID: str = ""
    DISEASE_NAME: str = ""
    ONCOTREE_CODE: str = ""
    VERSION: str = "1.0.0"
    DESCRIPTION: str = ""
    TAGS: list[str] = []

    def __init__(self) -> None:
        if not self.PACK_ID:
            raise ValueError(f"{self.__class__.__name__} must set PACK_ID")
        self._logger = logging.getLogger(
            f"{__name__}.{self.__class__.__name__}"
        )

    # -------------------------------------------------------------------------
    # Abstract interface
    # -------------------------------------------------------------------------

    @abstractmethod
    def get_manifest(self) -> DiseasePackManifest:
        """Return the structured manifest for this disease pack."""
        ...

    @abstractmethod
    def get_known_drivers(self) -> list[DriverGene]:
        """Return all known driver genes with their roles and frequencies."""
        ...

    @abstractmethod
    def get_therapeutic_targets(self) -> list[TherapeuticTarget]:
        """Return actionable therapeutic targets and associated drugs."""
        ...

    @abstractmethod
    def get_standard_of_care(self) -> list[StandardOfCare]:
        """Return current standard-of-care regimens."""
        ...

    @abstractmethod
    def get_molecular_subtypes(self) -> list[MolecularSubtype]:
        """Return recognized molecular subtypes for this disease."""
        ...

    @abstractmethod
    def get_reference_expression_profile(self) -> ReferenceExpressionProfile:
        """Return a reference expression profile from TCGA or equivalent."""
        ...

    @abstractmethod
    def get_known_analogs(self) -> list[DiseaseAnalog]:
        """Return known analog/related cancer types for transfer learning."""
        ...

    # -------------------------------------------------------------------------
    # Common validation (not abstract — shared logic)
    # -------------------------------------------------------------------------

    def validate_data(self) -> PackValidationResult:
        """
        Validate the completeness and internal consistency of pack data.

        Checks:
        - Manifest fields are populated
        - At least one driver gene is defined
        - Driver gene symbols are non-empty
        - Therapeutic targets reference valid genes
        - Subtypes have defining features
        - Analogs have rationale
        - Expression profile has data
        """
        errors: list[str] = []
        warnings: list[str] = []

        # Validate manifest
        try:
            manifest = self.get_manifest()
            if not manifest.disease_name:
                errors.append("Manifest disease_name is empty")
            if not manifest.pack_id:
                errors.append("Manifest pack_id is empty")
        except Exception as exc:
            errors.append(f"get_manifest() raised: {exc}")
            return PackValidationResult(
                is_valid=False, errors=errors, warnings=warnings
            )

        # Validate drivers
        drivers = self.get_known_drivers()
        if not drivers:
            errors.append("No driver genes defined")
        driver_genes: set[str] = set()
        for drv in drivers:
            if not drv.gene:
                errors.append("Driver gene has empty symbol")
            else:
                driver_genes.add(drv.gene)
            if drv.frequency is not None and not 0.0 <= drv.frequency <= 1.0:
                errors.append(
                    f"Driver {drv.gene} frequency {drv.frequency} out of [0,1]"
                )

        # Validate targets
        targets = self.get_therapeutic_targets()
        for tgt in targets:
            if not tgt.drugs:
                warnings.append(f"Target {tgt.gene} has no drugs listed")
            if tgt.gene and tgt.gene not in driver_genes:
                warnings.append(
                    f"Target gene {tgt.gene} not in driver list — may be intentional"
                )

        # Validate subtypes
        subtypes = self.get_molecular_subtypes()
        for sub in subtypes:
            if not sub.defining_features:
                warnings.append(f"Subtype '{sub.name}' has no defining features")

        # Validate analogs
        analogs = self.get_known_analogs()
        for analog in analogs:
            if not analog.rationale:
                warnings.append(
                    f"Analog '{analog.disease_name}' has no rationale"
                )

        # Validate expression profile
        try:
            expr = self.get_reference_expression_profile()
            if expr.n_samples == 0:
                warnings.append("Expression profile has 0 samples")
        except Exception as exc:
            warnings.append(f"get_reference_expression_profile() raised: {exc}")

        # Compute completeness
        sections = [
            bool(drivers),
            bool(targets),
            bool(subtypes),
            bool(analogs),
            bool(manifest.key_pathways),
            bool(manifest.key_papers),
        ]
        completeness = sum(sections) / len(sections) if sections else 0.0

        return PackValidationResult(
            is_valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
            gene_count=len(driver_genes),
            target_count=len(targets),
            subtype_count=len(subtypes),
            analog_count=len(analogs),
            data_completeness=completeness,
        )

    # -------------------------------------------------------------------------
    # Convenience helpers
    # -------------------------------------------------------------------------

    def get_all_genes(self) -> set[GeneSymbol]:
        """Collect all gene symbols referenced anywhere in this pack."""
        genes: set[GeneSymbol] = set()
        for driver in self.get_known_drivers():
            genes.add(driver.gene)
        for target in self.get_therapeutic_targets():
            if target.gene:
                genes.add(target.gene)
        for subtype in self.get_molecular_subtypes():
            genes.update(subtype.key_genes)
        return genes

    def get_all_drugs(self) -> set[str]:
        """Collect all drug names referenced in targets and SOC."""
        drugs: set[str] = set()
        for tgt in self.get_therapeutic_targets():
            drugs.update(tgt.drugs)
        for soc in self.get_standard_of_care():
            drugs.update(soc.regimen)
        return drugs

    def content_hash(self) -> str:
        """Generate a SHA-256 hash of pack content for version tracking."""
        h = hashlib.sha256()
        h.update(self.PACK_ID.encode())
        h.update(self.VERSION.encode())
        for drv in self.get_known_drivers():
            h.update(f"{drv.gene}:{drv.role}".encode())
        for tgt in self.get_therapeutic_targets():
            h.update(f"{tgt.gene}:{','.join(tgt.drugs)}".encode())
        for sub in self.get_molecular_subtypes():
            h.update(sub.name.encode())
        return h.hexdigest()

    def summary(self) -> dict[str, Any]:
        """Return a concise summary dictionary of this pack."""
        return {
            "pack_id": self.PACK_ID,
            "disease_name": self.DISEASE_NAME,
            "oncotree_code": self.ONCOTREE_CODE,
            "version": self.VERSION,
            "n_drivers": len(self.get_known_drivers()),
            "n_targets": len(self.get_therapeutic_targets()),
            "n_subtypes": len(self.get_molecular_subtypes()),
            "n_analogs": len(self.get_known_analogs()),
            "all_genes": sorted(self.get_all_genes()),
            "all_drugs": sorted(self.get_all_drugs()),
            "content_hash": self.content_hash(),
        }

    def __repr__(self) -> str:
        return (
            f"<{self.__class__.__name__} "
            f"pack_id={self.PACK_ID!r} "
            f"version={self.VERSION!r}>"
        )
