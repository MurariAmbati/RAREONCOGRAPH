"""
Pydantic v2 models for LitVar 2.0 data.

Structured representations of variant-centric literature results from
the LitVar API, including variant entities, associated publications,
and co-occurrence relationships.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class LitVarVariant(BaseModel):
    """A variant entity returned by LitVar.

    Represents a normalised variant with identifiers, gene context,
    and associated publication counts.
    """

    model_config = ConfigDict(populate_by_name=True)

    litvar_id: str = ""
    rsid: Optional[str] = None
    hgvs: Optional[str] = None
    gene_symbol: Optional[str] = None
    gene_id: Optional[int] = None
    variant_type: str = ""  # SNP, DNV, INS, DEL, etc.
    name: str = ""
    publication_count: int = 0
    clinical_significance: Optional[str] = None
    chromosome: Optional[str] = None
    position: Optional[int] = None
    ref_allele: Optional[str] = None
    alt_allele: Optional[str] = None


class LitVarPublication(BaseModel):
    """A publication associated with a variant in LitVar."""

    model_config = ConfigDict(populate_by_name=True)

    pmid: str
    title: str = ""
    journal: str = ""
    pub_year: Optional[int] = None
    authors: list[str] = Field(default_factory=list)
    abstract: str = ""
    doi: Optional[str] = None
    pmc_id: Optional[str] = None
    mention_count: int = 1
    mention_contexts: list[str] = Field(default_factory=list)
    is_review: bool = False


class LitVarCooccurrence(BaseModel):
    """A co-occurrence relationship between two entities in LitVar.

    Represents variant–gene, variant–disease, variant–drug, or
    variant–variant co-occurrence found across the literature.
    """

    model_config = ConfigDict(populate_by_name=True)

    entity_a_id: str = ""
    entity_a_name: str = ""
    entity_a_type: str = ""  # variant, gene, disease, chemical
    entity_b_id: str = ""
    entity_b_name: str = ""
    entity_b_type: str = ""
    publication_count: int = 0
    pmids: list[str] = Field(default_factory=list)
    score: float = 0.0


class LitVarResult(BaseModel):
    """Container for a complete LitVar query result.

    Aggregates the matched variant, associated publications,
    and discovered co-occurrence relationships.
    """

    model_config = ConfigDict(populate_by_name=True)

    query: str = ""
    variant: Optional[LitVarVariant] = None
    variants: list[LitVarVariant] = Field(default_factory=list)
    publications: list[LitVarPublication] = Field(default_factory=list)
    cooccurrences: list[LitVarCooccurrence] = Field(default_factory=list)
    total_publications: int = 0
    total_variants: int = 0
