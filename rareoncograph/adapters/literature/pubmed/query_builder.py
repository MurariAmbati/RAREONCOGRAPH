"""
PubMed query builder with boolean operators, field tags, and date filters.

Constructs well-formed PubMed search queries using the E-utilities query
syntax, supporting MeSH terms, field-qualified tokens, date ranges,
publication type filters, and boolean composition.

Reference: https://pubmed.ncbi.nlm.nih.gov/help/
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Optional, Sequence

logger = logging.getLogger(__name__)


# ── Field Tag Constants ──────────────────────────────────────────────────────

FIELD_TIAB = "[tiab]"       # Title/Abstract
FIELD_MESH = "[mesh]"       # MeSH Terms
FIELD_MAJR = "[majr]"       # MeSH Major Topic
FIELD_AUTH = "[au]"          # Author
FIELD_FAUT = "[1au]"        # First Author
FIELD_LAUT = "[lastau]"     # Last Author
FIELD_DP = "[dp]"            # Date of Publication
FIELD_PT = "[pt]"            # Publication Type
FIELD_TA = "[ta]"            # Journal Title Abbreviation
FIELD_TI = "[ti]"            # Title only
FIELD_AB = "[ab]"            # Abstract only
FIELD_AD = "[ad]"            # Affiliation
FIELD_AUID = "[auid]"       # Author - Identifier
FIELD_GR = "[gr]"            # Grant Number
FIELD_LA = "[la]"            # Language
FIELD_SB = "[sb]"            # Subset
FIELD_ALL = "[all]"          # All Fields
FIELD_UID = "[uid]"          # PMID

# ── MeSH Qualifier Constants ────────────────────────────────────────────────

MESH_QUALIFIER_SEP = "/"  # e.g., "Neoplasms/genetics"


@dataclass
class QueryClause:
    """A single clause in a PubMed query."""

    term: str
    field_tag: str = ""
    is_mesh: bool = False
    mesh_qualifiers: list[str] = field(default_factory=list)
    is_quoted: bool = False

    def render(self) -> str:
        """Render this clause as a PubMed query fragment."""
        text = self.term

        if self.is_mesh and self.mesh_qualifiers:
            text = MESH_QUALIFIER_SEP.join([text] + self.mesh_qualifiers)

        if self.is_quoted or " " in text:
            text = f'"{text}"'

        if self.field_tag:
            tag = self.field_tag
        elif self.is_mesh:
            tag = FIELD_MESH
        else:
            tag = ""

        return f"{text}{tag}"


class PubMedQueryBuilder:
    """Fluent builder for PubMed search queries.

    Supports boolean composition (AND/OR/NOT), field-qualified terms,
    MeSH headings with qualifiers, date range filters, publication type
    filters, and subquery grouping.

    Example
    -------
    >>> q = (
    ...     PubMedQueryBuilder()
    ...     .add_mesh("Neoplasms", qualifiers=["genetics"])
    ...     .and_term("BRAF", field=FIELD_TIAB)
    ...     .and_term("V600E", field=FIELD_TIAB)
    ...     .date_range("2020/01/01", "2024/12/31")
    ...     .publication_type("Clinical Trial")
    ...     .build()
    ... )
    """

    def __init__(self) -> None:
        self._parts: list[str] = []
        self._date_filter: Optional[str] = None
        self._pub_type_filters: list[str] = []
        self._language_filter: Optional[str] = None
        self._subset_filter: Optional[str] = None

    # ------------------------------------------------------------------
    # Term addition (AND / OR / NOT)
    # ------------------------------------------------------------------

    def add_term(self, term: str, *, field: str = "", quoted: bool = False) -> PubMedQueryBuilder:
        """Add an initial or standalone term."""
        clause = QueryClause(term=term, field_tag=field, is_quoted=quoted)
        self._parts.append(clause.render())
        return self

    def and_term(self, term: str, *, field: str = "", quoted: bool = False) -> PubMedQueryBuilder:
        """AND a term into the query."""
        clause = QueryClause(term=term, field_tag=field, is_quoted=quoted)
        if self._parts:
            self._parts.append("AND")
        self._parts.append(clause.render())
        return self

    def or_term(self, term: str, *, field: str = "", quoted: bool = False) -> PubMedQueryBuilder:
        """OR a term into the query."""
        clause = QueryClause(term=term, field_tag=field, is_quoted=quoted)
        if self._parts:
            self._parts.append("OR")
        self._parts.append(clause.render())
        return self

    def not_term(self, term: str, *, field: str = "", quoted: bool = False) -> PubMedQueryBuilder:
        """NOT (exclude) a term from the query."""
        clause = QueryClause(term=term, field_tag=field, is_quoted=quoted)
        if self._parts:
            self._parts.append("NOT")
        self._parts.append(clause.render())
        return self

    # ------------------------------------------------------------------
    # MeSH term support
    # ------------------------------------------------------------------

    def add_mesh(
        self,
        descriptor: str,
        *,
        qualifiers: Optional[list[str]] = None,
        major_topic: bool = False,
    ) -> PubMedQueryBuilder:
        """Add a MeSH descriptor with optional qualifiers.

        Parameters
        ----------
        descriptor:
            MeSH heading (e.g. ``"Neoplasms"``).
        qualifiers:
            Subheadings (e.g. ``["genetics", "therapy"]``).
        major_topic:
            If True, use the ``[majr]`` tag instead of ``[mesh]``.
        """
        tag = FIELD_MAJR if major_topic else FIELD_MESH
        clause = QueryClause(
            term=descriptor,
            field_tag=tag,
            is_mesh=True,
            mesh_qualifiers=qualifiers or [],
        )
        if self._parts:
            self._parts.append("AND")
        self._parts.append(clause.render())
        return self

    def or_mesh(
        self,
        descriptor: str,
        *,
        qualifiers: Optional[list[str]] = None,
        major_topic: bool = False,
    ) -> PubMedQueryBuilder:
        """OR a MeSH descriptor into the query."""
        tag = FIELD_MAJR if major_topic else FIELD_MESH
        clause = QueryClause(
            term=descriptor,
            field_tag=tag,
            is_mesh=True,
            mesh_qualifiers=qualifiers or [],
        )
        if self._parts:
            self._parts.append("OR")
        self._parts.append(clause.render())
        return self

    # ------------------------------------------------------------------
    # Author queries
    # ------------------------------------------------------------------

    def add_author(self, name: str, *, first_author: bool = False, last_author: bool = False) -> PubMedQueryBuilder:
        """Add an author filter."""
        if first_author:
            tag = FIELD_FAUT
        elif last_author:
            tag = FIELD_LAUT
        else:
            tag = FIELD_AUTH
        clause = QueryClause(term=name, field_tag=tag)
        if self._parts:
            self._parts.append("AND")
        self._parts.append(clause.render())
        return self

    # ------------------------------------------------------------------
    # Date filters
    # ------------------------------------------------------------------

    def date_range(
        self,
        mindate: Optional[str] = None,
        maxdate: Optional[str] = None,
        *,
        date_type: str = "dp",
    ) -> PubMedQueryBuilder:
        """Add a publication date range filter.

        Date format: ``YYYY/MM/DD`` or ``YYYY``.
        """
        if mindate and maxdate:
            self._date_filter = f'("{mindate}"[{date_type}] : "{maxdate}"[{date_type}])'
        elif mindate:
            self._date_filter = f'"{mindate}"[{date_type}] : "3000"[{date_type}]'
        elif maxdate:
            self._date_filter = f'"1900"[{date_type}] : "{maxdate}"[{date_type}]'
        return self

    def since_year(self, year: int) -> PubMedQueryBuilder:
        """Shorthand for date_range filtering from a given year onwards."""
        return self.date_range(mindate=f"{year}/01/01")

    # ------------------------------------------------------------------
    # Publication type / language / subset
    # ------------------------------------------------------------------

    def publication_type(self, pt: str) -> PubMedQueryBuilder:
        """Add a publication type filter (e.g. 'Clinical Trial', 'Review')."""
        self._pub_type_filters.append(f'"{pt}"{FIELD_PT}')
        return self

    def exclude_publication_type(self, pt: str) -> PubMedQueryBuilder:
        """Exclude a publication type."""
        self._pub_type_filters.append(f'NOT "{pt}"{FIELD_PT}')
        return self

    def language(self, lang: str) -> PubMedQueryBuilder:
        """Restrict to a specific language (e.g. 'eng')."""
        self._language_filter = f'"{lang}"{FIELD_LA}'
        return self

    def subset(self, sb: str) -> PubMedQueryBuilder:
        """Restrict to a PubMed subset (e.g. 'medline')."""
        self._subset_filter = f'"{sb}"{FIELD_SB}'
        return self

    # ------------------------------------------------------------------
    # Subquery / grouping
    # ------------------------------------------------------------------

    def group(self, sub: PubMedQueryBuilder) -> PubMedQueryBuilder:
        """Wrap another builder's query in parentheses and AND it in."""
        inner = sub._build_core()
        if inner:
            if self._parts:
                self._parts.append("AND")
            self._parts.append(f"({inner})")
        return self

    def or_group(self, sub: PubMedQueryBuilder) -> PubMedQueryBuilder:
        """Wrap another builder's query in parentheses and OR it in."""
        inner = sub._build_core()
        if inner:
            if self._parts:
                self._parts.append("OR")
            self._parts.append(f"({inner})")
        return self

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def _build_core(self) -> str:
        """Build the core query without filters."""
        return " ".join(self._parts)

    def build(self) -> str:
        """Build the complete PubMed query string."""
        parts: list[str] = []

        core = self._build_core()
        if core:
            parts.append(f"({core})")

        if self._date_filter:
            parts.append(self._date_filter)

        for pt_filter in self._pub_type_filters:
            if pt_filter.startswith("NOT "):
                parts.append(pt_filter)
            else:
                parts.append(pt_filter)

        if self._language_filter:
            parts.append(self._language_filter)

        if self._subset_filter:
            parts.append(self._subset_filter)

        query = " AND ".join(parts)
        logger.debug("Built PubMed query: %s", query)
        return query

    # ------------------------------------------------------------------
    # Convenience factory methods
    # ------------------------------------------------------------------

    @classmethod
    def for_disease_gene(
        cls,
        disease: str,
        gene: str,
        *,
        variant: Optional[str] = None,
        date_from: Optional[str] = None,
    ) -> PubMedQueryBuilder:
        """Build a query for a disease + gene (+ optional variant)."""
        builder = cls()
        builder.add_term(disease, field=FIELD_TIAB, quoted=True)
        builder.and_term(gene, field=FIELD_TIAB)
        if variant:
            builder.and_term(variant, field=FIELD_TIAB)
        if date_from:
            builder.date_range(mindate=date_from)
        return builder

    @classmethod
    def for_mesh_terms(
        cls,
        terms: Sequence[str],
        *,
        operator: str = "AND",
    ) -> PubMedQueryBuilder:
        """Build a query from a list of MeSH terms joined by AND or OR."""
        builder = cls()
        for i, term in enumerate(terms):
            if i == 0:
                builder.add_mesh(term)
            elif operator.upper() == "OR":
                builder.or_mesh(term)
            else:
                builder.add_mesh(term)
        return builder

    @classmethod
    def for_rare_cancer(
        cls,
        cancer_name: str,
        *,
        genes: Optional[Sequence[str]] = None,
        mesh_heading: Optional[str] = None,
        recent_years: int = 10,
    ) -> PubMedQueryBuilder:
        """Build a specialised query for rare cancer literature.

        Combines disease name in title/abstract, optional MeSH heading,
        optional gene symbols, and recency filter.
        """
        import datetime

        builder = cls()
        builder.add_term(cancer_name, field=FIELD_TIAB, quoted=True)

        if mesh_heading:
            builder.add_mesh(mesh_heading)

        if genes:
            gene_sub = cls()
            for i, g in enumerate(genes):
                if i == 0:
                    gene_sub.add_term(g, field=FIELD_TIAB)
                else:
                    gene_sub.or_term(g, field=FIELD_TIAB)
            builder.group(gene_sub)

        cutoff_year = datetime.datetime.now().year - recent_years
        builder.date_range(mindate=f"{cutoff_year}/01/01")

        return builder
