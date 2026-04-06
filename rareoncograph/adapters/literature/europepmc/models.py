"""
Pydantic v2 models for Europe PMC data.

Structured representations of Europe PMC search results, article metadata,
text-mined annotations, citation records, and full-text content.
"""

from __future__ import annotations

import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class EPMCAuthor(BaseModel):
    """An author from a Europe PMC article."""

    model_config = ConfigDict(populate_by_name=True)

    full_name: str = ""
    first_name: str = ""
    last_name: str = ""
    initials: str = ""
    orcid: Optional[str] = None
    affiliation: str = ""


class EPMCJournal(BaseModel):
    """Journal metadata from Europe PMC."""

    model_config = ConfigDict(populate_by_name=True)

    title: str = ""
    iso_abbreviation: str = ""
    issn: str = ""
    volume: str = ""
    issue: str = ""
    pub_year: Optional[int] = None
    medline_abbreviation: str = ""


class EPMCAnnotation(BaseModel):
    """A text-mined annotation from Europe PMC SciLite.

    Represents entities extracted from full-text articles, such as
    genes/proteins, diseases, chemicals, organisms, and GO terms.
    """

    model_config = ConfigDict(populate_by_name=True)

    annotation_id: str = ""
    annotation_type: str = ""  # Gene_Proteins, Diseases, Chemicals, Organisms, GO_Terms
    exact_text: str = ""
    section: str = ""  # Title, Abstract, Body, etc.
    prefix: str = ""
    postfix: str = ""
    uri: str = ""
    provider: str = ""
    tags: list[str] = Field(default_factory=list)
    frequency: int = 1


class EPMCCitation(BaseModel):
    """A citation relationship between two articles."""

    model_config = ConfigDict(populate_by_name=True)

    source_id: str = ""
    source_type: str = "MED"  # MED, PMC, PAT, etc.
    cited_by_count: int = 0
    citation_id: str = ""
    citation_source: str = ""
    title: str = ""
    authors: str = ""
    journal: str = ""
    pub_year: Optional[int] = None


class EPMCFullText(BaseModel):
    """Full-text content retrieved from Europe PMC."""

    model_config = ConfigDict(populate_by_name=True)

    pmcid: str = ""
    pmid: Optional[str] = None
    doi: Optional[str] = None
    title: str = ""
    body_text: str = ""
    sections: list[dict[str, str]] = Field(default_factory=list)
    figures: list[dict[str, str]] = Field(default_factory=list)
    tables: list[dict[str, str]] = Field(default_factory=list)
    supplementary_files: list[dict[str, str]] = Field(default_factory=list)


class EPMCArticle(BaseModel):
    """A Europe PMC article record from search results."""

    model_config = ConfigDict(populate_by_name=True)

    pmid: Optional[str] = None
    pmcid: Optional[str] = None
    doi: Optional[str] = None
    title: str = ""
    abstract: str = ""
    authors: list[EPMCAuthor] = Field(default_factory=list)
    journal: Optional[EPMCJournal] = None
    pub_year: Optional[int] = None
    pub_date: Optional[str] = None
    source: str = "MED"  # MED, PMC, PAT, AGR, ETH, etc.
    cited_by_count: int = 0
    has_full_text: bool = False
    is_open_access: bool = False
    in_epmc: bool = False
    in_pmc: bool = False
    publication_types: list[str] = Field(default_factory=list)
    mesh_terms: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    grants: list[dict[str, str]] = Field(default_factory=list)
    annotations: list[EPMCAnnotation] = Field(default_factory=list)
    language: str = "eng"
    first_publication_date: Optional[str] = None

    @property
    def is_review(self) -> bool:
        return any("review" in pt.lower() for pt in self.publication_types)

    @property
    def is_case_report(self) -> bool:
        return any("case" in pt.lower() for pt in self.publication_types)


class EPMCSearchResult(BaseModel):
    """Container for Europe PMC search results."""

    model_config = ConfigDict(populate_by_name=True)

    query: str = ""
    total_count: int = 0
    cursor_mark: str = "*"
    next_cursor_mark: Optional[str] = None
    articles: list[EPMCArticle] = Field(default_factory=list)
    has_more: bool = False
