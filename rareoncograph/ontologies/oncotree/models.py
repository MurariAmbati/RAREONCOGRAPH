"""
OncoTree data models.

OncoTree is an open-source ontology developed at Memorial Sloan Kettering
Cancer Center to standardize cancer type diagnoses using unique codes.
Each node maps to a tissue of origin and has hierarchical parent-child
relationships with other cancer types.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class OncoTreeExternalReference(BaseModel):
    """External reference from OncoTree to another ontology."""
    source: str  # NCIt, UMLS, etc.
    code: str
    label: str = ""


class OncoTreeTissue(BaseModel):
    """OncoTree tissue of origin."""
    code: str
    name: str
    nci_code: Optional[str] = None
    color: str = ""


class OncoTreeNode(BaseModel):
    """A single node in the OncoTree hierarchy.

    Attributes:
        code: Unique OncoTree code (e.g., 'ACC', 'CHOL', 'MESO').
        name: Display name.
        main_type: Broader category name.
        tissue: Tissue of origin.
        parent_code: Parent node code (None for 'TISSUE' root).
        children_codes: Direct descendant codes.
        level: Depth in the tree (0 = root).
        external_references: Mappings to NCIt, UMLS, etc.
        color: Display color hex code.
        history: Version history notes.
        is_primary: Whether this is a primary (not metastatic) type.
    """
    code: str
    name: str
    main_type: str = ""
    tissue: Optional[OncoTreeTissue] = None
    parent_code: Optional[str] = None
    children_codes: list[str] = Field(default_factory=list)
    level: int = 0
    external_references: list[OncoTreeExternalReference] = Field(default_factory=list)
    color: str = ""
    history: list[str] = Field(default_factory=list)
    is_primary: bool = True
    precursors: list[str] = Field(default_factory=list)
    revocations: list[str] = Field(default_factory=list)

    @property
    def ncit_code(self) -> Optional[str]:
        """Extract NCIt code from external references."""
        for ref in self.external_references:
            if ref.source.upper() in ("NCIT", "NCI"):
                return ref.code
        return None

    @property
    def umls_code(self) -> Optional[str]:
        """Extract UMLS code from external references."""
        for ref in self.external_references:
            if ref.source.upper() == "UMLS":
                return ref.code
        return None

    @property
    def is_leaf(self) -> bool:
        return len(self.children_codes) == 0

    @property
    def is_root(self) -> bool:
        return self.parent_code is None
