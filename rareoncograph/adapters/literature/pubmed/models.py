"""
Pydantic v2 models for PubMed article data.

Structured representations of PubMed records parsed from E-utilities
efetch XML, including authors, journal metadata, MeSH descriptors,
grants, and search result containers.
"""

from __future__ import annotations

import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class PubMedAuthor(BaseModel):
    """An author of a PubMed article."""

    model_config = ConfigDict(populate_by_name=True)

    last_name: str = ""
    fore_name: str = ""
    initials: str = ""
    suffix: str = ""
    collective_name: str = ""
    orcid: Optional[str] = None
    affiliations: list[str] = Field(default_factory=list)

    @property
    def full_name(self) -> str:
        if self.collective_name:
            return self.collective_name
        parts = [self.last_name, self.fore_name]
        return " ".join(p for p in parts if p)


class PubMedJournal(BaseModel):
    """Journal metadata for a PubMed article."""

    model_config = ConfigDict(populate_by_name=True)

    title: str = ""
    iso_abbreviation: str = ""
    issn: str = ""
    issn_type: str = ""  # Print, Electronic
    volume: str = ""
    issue: str = ""
    pub_date: Optional[str] = None
    pub_year: Optional[int] = None
    medline_date: str = ""


class PubMedMeSHTerm(BaseModel):
    """A MeSH descriptor/qualifier assigned to a PubMed article."""

    model_config = ConfigDict(populate_by_name=True)

    descriptor_ui: str = ""
    descriptor_name: str = ""
    is_major_topic: bool = False
    qualifiers: list[dict[str, str]] = Field(default_factory=list)

    @property
    def qualified_name(self) -> str:
        parts = [self.descriptor_name]
        for q in self.qualifiers:
            name = q.get("name", "")
            if name:
                parts.append(name)
        return "/".join(parts)


class PubMedGrant(BaseModel):
    """Grant information associated with a PubMed article."""

    model_config = ConfigDict(populate_by_name=True)

    grant_id: str = ""
    acronym: str = ""
    agency: str = ""
    country: str = ""


class PubMedArticle(BaseModel):
    """Full PubMed article record parsed from efetch XML.

    Contains bibliographic metadata, abstract text, MeSH terms,
    author details, grant information, and publication type tags.
    """

    model_config = ConfigDict(populate_by_name=True)

    pmid: str
    title: str = ""
    abstract: str = ""
    abstract_sections: list[dict[str, str]] = Field(default_factory=list)
    authors: list[PubMedAuthor] = Field(default_factory=list)
    journal: Optional[PubMedJournal] = None
    pub_date: Optional[str] = None
    pub_year: Optional[int] = None
    doi: Optional[str] = None
    pmc_id: Optional[str] = None
    mesh_terms: list[PubMedMeSHTerm] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    publication_types: list[str] = Field(default_factory=list)
    grants: list[PubMedGrant] = Field(default_factory=list)
    language: str = "eng"
    country: str = ""
    references: list[str] = Field(default_factory=list)
    vernacular_title: str = ""
    article_date: Optional[datetime.date] = None
    date_completed: Optional[datetime.date] = None
    date_revised: Optional[datetime.date] = None

    @property
    def is_review(self) -> bool:
        return any("Review" in pt for pt in self.publication_types)

    @property
    def is_case_report(self) -> bool:
        return any("Case Reports" in pt for pt in self.publication_types)

    @property
    def is_clinical_trial(self) -> bool:
        return any("Clinical Trial" in pt for pt in self.publication_types)

    @property
    def first_author(self) -> str:
        if self.authors:
            return self.authors[0].full_name
        return ""

    @property
    def citation_string(self) -> str:
        """AMA-style short citation."""
        author = self.first_author
        et_al = " et al." if len(self.authors) > 1 else ""
        journal = self.journal.iso_abbreviation if self.journal else ""
        year = self.pub_year or ""
        return f"{author}{et_al} {journal}. {year};{self.doi or self.pmid}"


class PubMedSearchResult(BaseModel):
    """Container for PubMed search (esearch) results."""

    model_config = ConfigDict(populate_by_name=True)

    query: str = ""
    total_count: int = 0
    ret_start: int = 0
    ret_max: int = 0
    pmids: list[str] = Field(default_factory=list)
    articles: list[PubMedArticle] = Field(default_factory=list)
    query_translation: str = ""
    web_env: Optional[str] = None
    query_key: Optional[str] = None
