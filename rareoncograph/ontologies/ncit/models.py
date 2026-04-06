"""
NCI Thesaurus data models.

NCIt is NCI's core reference ontology, published monthly with more than
192,000 concepts. It provides deep hierarchical structure for cancer
diseases, anatomical sites, genes, drugs, and biological processes.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class NCItSynonym(BaseModel):
    """A synonym entry in NCIt."""
    term: str
    source: str = ""
    type: str = ""  # FULL_SYN, EXACT_SYN, etc.
    group: str = ""


class NCItDefinition(BaseModel):
    """A definition entry in NCIt."""
    definition: str
    source: str = ""


class NCItRelationship(BaseModel):
    """A named relationship between two NCIt concepts."""
    relationship_type: str  # Is_A, Part_Of, Disease_Has_Finding, etc.
    target_code: str
    target_label: str = ""
    direction: str = "outgoing"  # outgoing, incoming


class NCItProperty(BaseModel):
    """A property-value pair on an NCIt concept."""
    name: str
    value: str
    qualifier: str = ""


class NCItConcept(BaseModel):
    """A single concept in the NCI Thesaurus.

    NCIt concepts span many domains: diseases, anatomy, genes, drugs,
    procedures, and more. For RareOncoGraph, we primarily use the
    Neoplasm branch (C3262) and its children.

    Attributes:
        code: NCIt concept code (e.g., 'C2852' for Adrenocortical Carcinoma).
        preferred_name: Preferred display name.
        display_name: Display name (may differ from preferred).
        semantic_types: UMLS semantic type labels.
        definitions: One or more textual definitions.
        synonyms: Alternative names/aliases.
        parents: Direct parent concept codes (IS_A).
        children: Direct child concept codes.
        relationships: Named relationships to other concepts.
        properties: Concept-level properties.
        is_deprecated: Whether this concept has been retired.
    """
    code: str
    preferred_name: str
    display_name: str = ""
    semantic_types: list[str] = Field(default_factory=list)
    definitions: list[NCItDefinition] = Field(default_factory=list)
    synonyms: list[NCItSynonym] = Field(default_factory=list)
    parents: list[str] = Field(default_factory=list)
    children: list[str] = Field(default_factory=list)
    relationships: list[NCItRelationship] = Field(default_factory=list)
    properties: list[NCItProperty] = Field(default_factory=list)
    is_deprecated: bool = False
    neoplastic_status: Optional[str] = None  # Malignant, Benign, Undetermined
    disease_stage: Optional[str] = None
    disease_grade: Optional[str] = None

    @property
    def all_names(self) -> list[str]:
        """All names/aliases for this concept."""
        names = [self.preferred_name]
        if self.display_name and self.display_name != self.preferred_name:
            names.append(self.display_name)
        for syn in self.synonyms:
            if syn.term not in names:
                names.append(syn.term)
        return names

    @property
    def primary_definition(self) -> str:
        """First available definition text."""
        return self.definitions[0].definition if self.definitions else ""

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0

    @property
    def is_neoplasm(self) -> bool:
        """Check if this concept represents a neoplasm."""
        return any("neoplasm" in st.lower() for st in self.semantic_types)

    def get_relationships_by_type(self, rel_type: str) -> list[NCItRelationship]:
        """Get relationships of a specific type."""
        return [r for r in self.relationships if r.relationship_type == rel_type]
