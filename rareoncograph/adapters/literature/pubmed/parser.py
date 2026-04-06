"""
PubMed XML parser for efetch responses.

Parses PubMed efetch XML (``<PubmedArticleSet>``) into structured
:class:`PubMedArticle` Pydantic models, handling multiple citation
formats, structured abstracts, MeSH descriptors/qualifiers, author
affiliations, grant data, and article dates.

Reference: https://www.nlm.nih.gov/bsd/licensee/elements_descriptions.html
"""

from __future__ import annotations

import datetime
import logging
from typing import Optional
from xml.etree import ElementTree as ET

from rareoncograph.adapters.literature.pubmed.models import (
    PubMedArticle,
    PubMedAuthor,
    PubMedGrant,
    PubMedJournal,
    PubMedMeSHTerm,
)

logger = logging.getLogger(__name__)


class PubMedXMLParser:
    """Stateless parser that converts PubMed efetch XML into model objects."""

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def parse_articles(self, xml: str) -> list[PubMedArticle]:
        """Parse a full ``<PubmedArticleSet>`` XML string into articles."""
        try:
            root = ET.fromstring(xml)
        except ET.ParseError as exc:
            logger.error("Failed to parse PubMed XML: %s", exc)
            return []

        articles: list[PubMedArticle] = []
        for elem in root:
            if elem.tag == "PubmedArticle":
                article = self._parse_pubmed_article(elem)
                if article:
                    articles.append(article)
            elif elem.tag == "PubmedBookArticle":
                article = self._parse_book_article(elem)
                if article:
                    articles.append(article)
        return articles

    def parse_single(self, xml: str) -> Optional[PubMedArticle]:
        """Parse XML containing a single article."""
        articles = self.parse_articles(xml)
        return articles[0] if articles else None

    # ------------------------------------------------------------------
    # PubmedArticle parsing
    # ------------------------------------------------------------------

    def _parse_pubmed_article(self, elem: ET.Element) -> Optional[PubMedArticle]:
        """Parse a single ``<PubmedArticle>`` element."""
        citation = elem.find("MedlineCitation")
        if citation is None:
            return None

        pmid_el = citation.find("PMID")
        pmid = pmid_el.text if pmid_el is not None and pmid_el.text else ""
        if not pmid:
            return None

        article_el = citation.find("Article")
        if article_el is None:
            return None

        # Title
        title = self._get_text(article_el, "ArticleTitle")

        # Abstract
        abstract, abstract_sections = self._parse_abstract(article_el.find("Abstract"))

        # Authors
        authors = self._parse_author_list(article_el.find("AuthorList"))

        # Journal
        journal = self._parse_journal(article_el.find("Journal"))

        # DOI and PMC
        doi, pmc_id = self._parse_article_ids(elem.find("PubmedData"))
        # Also check ELocationID for DOI
        if not doi:
            for eid in article_el.findall("ELocationID"):
                if eid.get("EIdType") == "doi" and eid.text:
                    doi = eid.text
                    break

        # Publication types
        pub_types = [
            pt.text for pt in article_el.findall("PublicationTypeList/PublicationType")
            if pt.text
        ]

        # Keywords
        keywords = [
            kw.text
            for kw in citation.findall("KeywordList/Keyword")
            if kw.text
        ]

        # MeSH terms
        mesh_terms = self._parse_mesh_headings(citation.find("MeshHeadingList"))

        # Grants
        grants = self._parse_grants(article_el.find("GrantList"))

        # Language
        language = self._get_text(article_el, "Language") or "eng"

        # Dates
        article_date = self._parse_date_element(article_el.find("ArticleDate"))
        date_completed = self._parse_date_element(citation.find("DateCompleted"))
        date_revised = self._parse_date_element(citation.find("DateRevised"))

        # Publication date from journal
        pub_date = journal.pub_date if journal else None
        pub_year = journal.pub_year if journal else None

        # Vernacular title
        vernacular_title = self._get_text(article_el, "VernacularTitle")

        # Country (from MedlineJournalInfo)
        country = self._get_text(citation, "MedlineJournalInfo/Country")

        # References
        references = self._parse_references(elem.find("PubmedData/ReferenceList"))

        return PubMedArticle(
            pmid=pmid,
            title=title,
            abstract=abstract,
            abstract_sections=abstract_sections,
            authors=authors,
            journal=journal,
            pub_date=pub_date,
            pub_year=pub_year,
            doi=doi,
            pmc_id=pmc_id,
            mesh_terms=mesh_terms,
            keywords=keywords,
            publication_types=pub_types,
            grants=grants,
            language=language,
            country=country,
            references=references,
            vernacular_title=vernacular_title,
            article_date=article_date,
            date_completed=date_completed,
            date_revised=date_revised,
        )

    # ------------------------------------------------------------------
    # Book article parsing
    # ------------------------------------------------------------------

    def _parse_book_article(self, elem: ET.Element) -> Optional[PubMedArticle]:
        """Parse a ``<PubmedBookArticle>`` element (books/book chapters)."""
        doc = elem.find("BookDocument")
        if doc is None:
            return None

        pmid_el = doc.find("PMID")
        pmid = pmid_el.text if pmid_el is not None and pmid_el.text else ""
        if not pmid:
            return None

        title_parts = []
        for title_el in doc.findall("ArticleTitle"):
            if title_el.text:
                title_parts.append(title_el.text)
        title = " ".join(title_parts)

        abstract, sections = self._parse_abstract(doc.find("Abstract"))
        authors = self._parse_author_list(doc.find("AuthorList"))

        return PubMedArticle(
            pmid=pmid,
            title=title,
            abstract=abstract,
            abstract_sections=sections,
            authors=authors,
            publication_types=["Book"],
        )

    # ------------------------------------------------------------------
    # Component parsers
    # ------------------------------------------------------------------

    def _parse_abstract(self, abstract_el: Optional[ET.Element]) -> tuple[str, list[dict[str, str]]]:
        """Parse ``<Abstract>`` into full text and structured sections."""
        if abstract_el is None:
            return "", []

        full_parts: list[str] = []
        sections: list[dict[str, str]] = []

        for abs_text in abstract_el.findall("AbstractText"):
            label = abs_text.get("Label", "")
            text = self._element_text(abs_text)
            if text:
                full_parts.append(text)
                sections.append({"label": label or "ABSTRACT", "text": text})

        return " ".join(full_parts), sections

    def _parse_author_list(self, author_list: Optional[ET.Element]) -> list[PubMedAuthor]:
        """Parse ``<AuthorList>`` into structured author records."""
        if author_list is None:
            return []

        authors: list[PubMedAuthor] = []
        for author_el in author_list.findall("Author"):
            last_name = self._get_text(author_el, "LastName")
            fore_name = self._get_text(author_el, "ForeName")
            initials = self._get_text(author_el, "Initials")
            suffix = self._get_text(author_el, "Suffix")
            collective = self._get_text(author_el, "CollectiveName")

            orcid = None
            for ident in author_el.findall("Identifier"):
                if ident.get("Source") == "ORCID" and ident.text:
                    orcid = ident.text.strip()
                    break

            affiliations = [
                aff.text.strip()
                for aff in author_el.findall("AffiliationInfo/Affiliation")
                if aff.text
            ]

            authors.append(PubMedAuthor(
                last_name=last_name,
                fore_name=fore_name,
                initials=initials,
                suffix=suffix,
                collective_name=collective,
                orcid=orcid,
                affiliations=affiliations,
            ))
        return authors

    def _parse_journal(self, journal_el: Optional[ET.Element]) -> Optional[PubMedJournal]:
        """Parse ``<Journal>`` into journal metadata."""
        if journal_el is None:
            return None

        title = self._get_text(journal_el, "Title")
        iso = self._get_text(journal_el, "ISOAbbreviation")

        issn_el = journal_el.find("ISSN")
        issn = issn_el.text if issn_el is not None and issn_el.text else ""
        issn_type = issn_el.get("IssnType", "") if issn_el is not None else ""

        ji = journal_el.find("JournalIssue")
        volume = ""
        issue = ""
        pub_date = None
        pub_year = None
        medline_date = ""

        if ji is not None:
            volume = self._get_text(ji, "Volume")
            issue = self._get_text(ji, "Issue")

            pd = ji.find("PubDate")
            if pd is not None:
                year_el = pd.find("Year")
                month_el = pd.find("Month")
                day_el = pd.find("Day")
                md_el = pd.find("MedlineDate")

                if year_el is not None and year_el.text:
                    pub_year = int(year_el.text)
                    parts = [year_el.text]
                    if month_el is not None and month_el.text:
                        parts.append(month_el.text)
                    if day_el is not None and day_el.text:
                        parts.append(day_el.text)
                    pub_date = " ".join(parts)
                elif md_el is not None and md_el.text:
                    medline_date = md_el.text
                    # Try to extract year from medline date
                    import re
                    year_match = re.search(r"(\d{4})", medline_date)
                    if year_match:
                        pub_year = int(year_match.group(1))
                    pub_date = medline_date

        return PubMedJournal(
            title=title,
            iso_abbreviation=iso,
            issn=issn,
            issn_type=issn_type,
            volume=volume,
            issue=issue,
            pub_date=pub_date,
            pub_year=pub_year,
            medline_date=medline_date,
        )

    def _parse_mesh_headings(self, mesh_list: Optional[ET.Element]) -> list[PubMedMeSHTerm]:
        """Parse ``<MeshHeadingList>`` into structured MeSH terms."""
        if mesh_list is None:
            return []

        terms: list[PubMedMeSHTerm] = []
        for heading in mesh_list.findall("MeshHeading"):
            desc = heading.find("DescriptorName")
            if desc is None:
                continue

            qualifiers: list[dict[str, str]] = []
            for qual in heading.findall("QualifierName"):
                qualifiers.append({
                    "ui": qual.get("UI", ""),
                    "name": qual.text or "",
                    "major_topic": qual.get("MajorTopicYN", "N"),
                })

            terms.append(PubMedMeSHTerm(
                descriptor_ui=desc.get("UI", ""),
                descriptor_name=desc.text or "",
                is_major_topic=desc.get("MajorTopicYN", "N") == "Y",
                qualifiers=qualifiers,
            ))
        return terms

    def _parse_grants(self, grant_list: Optional[ET.Element]) -> list[PubMedGrant]:
        """Parse ``<GrantList>`` into structured grant records."""
        if grant_list is None:
            return []

        grants: list[PubMedGrant] = []
        for grant_el in grant_list.findall("Grant"):
            grants.append(PubMedGrant(
                grant_id=self._get_text(grant_el, "GrantID"),
                acronym=self._get_text(grant_el, "Acronym"),
                agency=self._get_text(grant_el, "Agency"),
                country=self._get_text(grant_el, "Country"),
            ))
        return grants

    def _parse_article_ids(self, pubmed_data: Optional[ET.Element]) -> tuple[Optional[str], Optional[str]]:
        """Extract DOI and PMC ID from ``<PubmedData><ArticleIdList>``."""
        doi: Optional[str] = None
        pmc_id: Optional[str] = None

        if pubmed_data is None:
            return doi, pmc_id

        for aid in pubmed_data.findall("ArticleIdList/ArticleId"):
            id_type = aid.get("IdType", "")
            if id_type == "doi" and aid.text:
                doi = aid.text
            elif id_type == "pmc" and aid.text:
                pmc_id = aid.text
        return doi, pmc_id

    def _parse_references(self, ref_list: Optional[ET.Element]) -> list[str]:
        """Extract reference PMIDs from ``<ReferenceList>``."""
        if ref_list is None:
            return []

        refs: list[str] = []
        for ref in ref_list.findall(".//Reference"):
            for aid in ref.findall("ArticleIdList/ArticleId"):
                if aid.get("IdType") == "pubmed" and aid.text:
                    refs.append(aid.text)
                    break
        return refs

    def _parse_date_element(self, date_el: Optional[ET.Element]) -> Optional[datetime.date]:
        """Parse a PubMed date element (Year/Month/Day) into a date."""
        if date_el is None:
            return None

        year = self._get_text(date_el, "Year")
        month = self._get_text(date_el, "Month")
        day = self._get_text(date_el, "Day")

        if not year:
            return None

        try:
            return datetime.date(
                int(year),
                int(month) if month and month.isdigit() else 1,
                int(day) if day and day.isdigit() else 1,
            )
        except (ValueError, TypeError):
            return None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _get_text(parent: ET.Element, path: str) -> str:
        """Safely extract text from a child element."""
        el = parent.find(path)
        return el.text.strip() if el is not None and el.text else ""

    @staticmethod
    def _element_text(el: ET.Element) -> str:
        """Get all text within an element, including mixed content (tail text)."""
        parts: list[str] = []
        if el.text:
            parts.append(el.text)
        for child in el:
            if child.text:
                parts.append(child.text)
            if child.tail:
                parts.append(child.tail)
        return " ".join(parts).strip()
