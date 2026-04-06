"""
GDC filter / query builder with composable operators.

The GDC REST API uses a JSON filter DSL with ``op``, ``content`` objects.
This module provides a fluent builder that composes filters safely and
generates the final ``filters`` JSON accepted by ``/cases``, ``/ssms``,
``/projects``, etc.

Reference: https://docs.gdc.cancer.gov/API/Users_Guide/Search_and_Retrieval/
"""

from __future__ import annotations

import json
import logging
from copy import deepcopy
from typing import Any, Optional, Sequence, Union

logger = logging.getLogger(__name__)

FilterValue = Union[str, int, float, bool, list[str], list[int]]


class GDCFilter:
    """Single filter predicate (op + field + value)."""

    def __init__(self, op: str, field: str, value: FilterValue) -> None:
        if op not in _VALID_OPS:
            raise ValueError(f"Invalid GDC filter operator: {op!r}. Valid: {_VALID_OPS}")
        self.op = op
        self.field = field
        self.value = value

    def to_dict(self) -> dict[str, Any]:
        return {
            "op": self.op,
            "content": {
                "field": self.field,
                "value": self.value if isinstance(self.value, list) else [self.value],
            },
        }


_VALID_OPS = frozenset({"=", "!=", "<", "<=", ">", ">=", "in", "exclude", "is", "not"})


class GDCQueryBuilder:
    """Fluent builder for GDC REST API queries.

    Usage
    -----
    >>> qb = GDCQueryBuilder("cases")
    >>> qb.filter_eq("project.project_id", "TCGA-ACC") \\
    ...   .filter_in("demographic.gender", ["male", "female"]) \\
    ...   .fields("case_id", "diagnoses.primary_diagnosis") \\
    ...   .expand("diagnoses", "demographic") \\
    ...   .size(100)
    >>> params = qb.build()
    """

    def __init__(self, endpoint: str = "cases") -> None:
        self._endpoint = endpoint.strip("/")
        self._filters: list[GDCFilter] = []
        self._fields: list[str] = []
        self._expand: list[str] = []
        self._size: int = 100
        self._from: int = 0
        self._sort: Optional[str] = None
        self._facets: list[str] = []
        self._format: str = "json"

    # ── Filter helpers ────────────────────────────────────────────────────

    def add_filter(self, op: str, field: str, value: FilterValue) -> "GDCQueryBuilder":
        """Add a raw filter predicate."""
        self._filters.append(GDCFilter(op=op, field=field, value=value))
        return self

    def filter_eq(self, field: str, value: FilterValue) -> "GDCQueryBuilder":
        """Shorthand for ``op='='``."""
        return self.add_filter("=", field, value)

    def filter_in(self, field: str, values: list[str] | list[int]) -> "GDCQueryBuilder":
        """Shorthand for ``op='in'``."""
        return self.add_filter("in", field, values)

    def filter_ne(self, field: str, value: FilterValue) -> "GDCQueryBuilder":
        """Shorthand for ``op='!='``."""
        return self.add_filter("!=", field, value)

    def filter_gt(self, field: str, value: FilterValue) -> "GDCQueryBuilder":
        return self.add_filter(">", field, value)

    def filter_lt(self, field: str, value: FilterValue) -> "GDCQueryBuilder":
        return self.add_filter("<", field, value)

    def filter_gte(self, field: str, value: FilterValue) -> "GDCQueryBuilder":
        return self.add_filter(">=", field, value)

    def filter_lte(self, field: str, value: FilterValue) -> "GDCQueryBuilder":
        return self.add_filter("<=", field, value)

    def filter_exclude(self, field: str, values: list[str]) -> "GDCQueryBuilder":
        return self.add_filter("exclude", field, values)

    def filter_is_missing(self, field: str) -> "GDCQueryBuilder":
        """Filter where field value is ``MISSING``."""
        return self.add_filter("is", field, "MISSING")

    def filter_not_missing(self, field: str) -> "GDCQueryBuilder":
        return self.add_filter("not", field, "MISSING")

    # ── Field selection ───────────────────────────────────────────────────

    def fields(self, *field_names: str) -> "GDCQueryBuilder":
        """Set the fields to return."""
        self._fields = list(field_names)
        return self

    def add_fields(self, *field_names: str) -> "GDCQueryBuilder":
        """Append additional fields."""
        self._fields.extend(field_names)
        return self

    # ── Expansion (nested entities) ───────────────────────────────────────

    def expand(self, *entities: str) -> "GDCQueryBuilder":
        """Set entities to expand (e.g. ``diagnoses``, ``demographic``)."""
        self._expand = list(entities)
        return self

    # ── Pagination ────────────────────────────────────────────────────────

    def size(self, n: int) -> "GDCQueryBuilder":
        self._size = max(1, min(n, 10_000))
        return self

    def from_offset(self, offset: int) -> "GDCQueryBuilder":
        self._from = max(0, offset)
        return self

    def sort(self, field: str, order: str = "asc") -> "GDCQueryBuilder":
        self._sort = f"{field}:{order}"
        return self

    # ── Facets / aggregations ─────────────────────────────────────────────

    def facets(self, *facet_fields: str) -> "GDCQueryBuilder":
        """Request aggregation facets."""
        self._facets = list(facet_fields)
        return self

    # ── Build ─────────────────────────────────────────────────────────────

    def _build_filters_json(self) -> Optional[str]:
        """Compose all filters into a GDC JSON filter string."""
        if not self._filters:
            return None

        if len(self._filters) == 1:
            return json.dumps(self._filters[0].to_dict())

        return json.dumps({
            "op": "and",
            "content": [f.to_dict() for f in self._filters],
        })

    def build(self) -> dict[str, Any]:
        """Build the query-string parameters dict.

        Returns a dictionary suitable for passing as ``params`` to
        ``httpx.AsyncClient.get(endpoint, params=...)``.
        """
        params: dict[str, Any] = {
            "size": self._size,
            "from": self._from,
            "format": self._format,
        }

        filt = self._build_filters_json()
        if filt is not None:
            params["filters"] = filt

        if self._fields:
            params["fields"] = ",".join(self._fields)

        if self._expand:
            params["expand"] = ",".join(self._expand)

        if self._sort:
            params["sort"] = self._sort

        if self._facets:
            params["facets"] = ",".join(self._facets)

        return params

    @property
    def endpoint(self) -> str:
        return self._endpoint

    def copy(self) -> "GDCQueryBuilder":
        """Return a deep copy of this builder for pagination chaining."""
        return deepcopy(self)

    # ── Pre-built helpers ─────────────────────────────────────────────────

    @classmethod
    def cases_for_project(cls, project_id: str, page_size: int = 500) -> "GDCQueryBuilder":
        """Convenience builder: all cases for a given project."""
        return (
            cls("cases")
            .filter_eq("project.project_id", project_id)
            .expand("diagnoses", "demographic", "treatments", "exposures", "samples")
            .size(page_size)
        )

    @classmethod
    def mutations_for_project(cls, project_id: str, page_size: int = 500) -> "GDCQueryBuilder":
        """Convenience builder: SSM occurrences for a given project."""
        return (
            cls("ssm_occurrences")
            .filter_eq("case.project.project_id", project_id)
            .expand("ssm", "ssm.consequence")
            .size(page_size)
        )

    @classmethod
    def projects_for_program(cls, program_name: str) -> "GDCQueryBuilder":
        """Convenience builder: list projects under a program (TCGA, TARGET)."""
        return (
            cls("projects")
            .filter_eq("program.name", program_name)
            .fields("project_id", "name", "disease_type", "primary_site", "summary.case_count")
            .size(100)
        )

    @classmethod
    def cnv_for_project(cls, project_id: str, page_size: int = 500) -> "GDCQueryBuilder":
        """Convenience builder: CNV data for a given project."""
        return (
            cls("cnv_occurrences")
            .filter_eq("case.project.project_id", project_id)
            .expand("cnv")
            .size(page_size)
        )
