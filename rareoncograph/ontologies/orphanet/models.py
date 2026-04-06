"""
Orphanet data models.

The Orphanet nomenclature provides a standardized, multi-hierarchical
rare-disease terminology where each entity has a unique ORPHAcode.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class OrphanetExternalRef(BaseModel):
    """Cross-reference from Orphanet to external databases."""
    source: str  # ICD-10, OMIM, UMLS, MeSH, MedDRA, etc.
    reference: str
    mapping_relation: str = ""  # BTNT, NTBT, E, etc.


class OrphanetEpidemiologyData(BaseModel):
    """Epidemiology data for an Orphanet disease."""
    prevalence_class: str = ""  # Unknown, <1/1000000, 1-9/1000000, etc.
    prevalence_geographic: str = ""
    prevalence_type: str = ""  # Point prevalence, Birth prevalence, etc.
    prevalence_qualification: str = ""
    average_age_of_onset: list[str] = Field(default_factory=list)
    average_age_of_death: list[str] = Field(default_factory=list)
    type_of_inheritance: list[str] = Field(default_factory=list)


class OrphanetGene(BaseModel):
    """Gene associated with an Orphanet disease."""
    symbol: str
    name: str = ""
    gene_type: str = ""  # gene with protein product, Non-coding RNA, etc.
    association_type: str = ""  # Disease-causing germline mutation, etc.
    association_status: str = ""  # Assessed, Not yet assessed


class OrphanetClassification(BaseModel):
    """Classification hierarchy entry."""
    orphacode: str
    name: str
    classification_id: str = ""
    classification_name: str = ""
    parent_orphacode: Optional[str] = None
    children_orphacodes: list[str] = Field(default_factory=list)
    level: int = 0


class OrphanetDisease(BaseModel):
    """A rare disease entry from Orphanet.

    Attributes:
        orphacode: Unique ORPHAcode (e.g., 'ORPHA:97285').
        name: Preferred disease name.
        synonyms: Alternative disease names.
        external_references: Cross-references to ICD-10, OMIM, UMLS, etc.
        epidemiology: Prevalence and onset data.
        genes: Associated genes.
        classifications: Classification hierarchy memberships.
        definition: Disease definition text.
        disease_type: Group of disorders, Disease, Clinical subtype, etc.
        is_group: Whether this is a group of disorders (not a single disease).
    """
    orphacode: str
    name: str
    synonyms: list[str] = Field(default_factory=list)
    external_references: list[OrphanetExternalRef] = Field(default_factory=list)
    epidemiology: Optional[OrphanetEpidemiologyData] = None
    genes: list[OrphanetGene] = Field(default_factory=list)
    classifications: list[OrphanetClassification] = Field(default_factory=list)
    definition: str = ""
    disease_type: str = ""  # Group of disorders, Disease, Clinical subtype, etc.
    is_group: bool = False

    @property
    def clean_orphacode(self) -> str:
        """ORPHAcode without the 'ORPHA:' prefix."""
        return self.orphacode.replace("ORPHA:", "").strip()

    @property
    def icd10_codes(self) -> list[str]:
        """Extract ICD-10 codes from external references."""
        return [r.reference for r in self.external_references if r.source == "ICD-10"]

    @property
    def omim_codes(self) -> list[str]:
        """Extract OMIM codes from external references."""
        return [r.reference for r in self.external_references if r.source == "OMIM"]

    @property
    def umls_codes(self) -> list[str]:
        """Extract UMLS CUI codes from external references."""
        return [r.reference for r in self.external_references if r.source == "UMLS"]

    @property
    def all_names(self) -> list[str]:
        """All known names for this disease."""
        names = [self.name]
        names.extend(self.synonyms)
        return names

    @property
    def gene_symbols(self) -> list[str]:
        """List of associated gene symbols."""
        return [g.symbol for g in self.genes]
