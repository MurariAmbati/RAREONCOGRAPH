"""
ClinicalTrials.gov query builder.

Fluent builder for constructing ClinicalTrials.gov v2 API queries with
condition, intervention, status, phase, location, and date filters.
"""

from __future__ import annotations

import logging
from copy import deepcopy
from datetime import date
from typing import Any, Optional, Sequence

from rareoncograph.adapters.trials.clinicaltrials.models import (
    CTPhase,
    CTStatus,
    CTStudyType,
)

logger = logging.getLogger(__name__)


class CTQueryBuilder:
    """Fluent builder for ClinicalTrials.gov v2 API request parameters.

    Usage
    -----
    >>> qb = CTQueryBuilder()
    >>> qb.with_condition("cholangiocarcinoma") \\
    ...   .with_status(CTStatus.RECRUITING) \\
    ...   .with_phase(CTPhase.PHASE_2) \\
    ...   .with_intervention("pembrolizumab") \\
    ...   .with_location(country="United States")
    >>> params = qb.build()
    """

    def __init__(self) -> None:
        self._conditions: list[str] = []
        self._interventions: list[str] = []
        self._query_terms: list[str] = []
        self._statuses: list[str] = []
        self._phases: list[str] = []
        self._study_types: list[str] = []
        self._sponsor: Optional[str] = None
        self._country: Optional[str] = None
        self._state: Optional[str] = None
        self._city: Optional[str] = None
        self._distance: Optional[str] = None
        self._date_from: Optional[str] = None
        self._date_to: Optional[str] = None
        self._page_size: int = 20
        self._page_token: Optional[str] = None
        self._fields: list[str] = []
        self._sort: Optional[str] = None
        self._min_enrollment: Optional[int] = None
        self._healthy_volunteers: Optional[bool] = None
        self._pediatric_only: bool = False
        self._rare_disease: bool = False

    # ── Condition / disease ───────────────────────────────────────────────

    def with_condition(self, condition: str) -> "CTQueryBuilder":
        """Add a disease/condition filter."""
        self._conditions.append(condition)
        return self

    def with_conditions(self, conditions: Sequence[str]) -> "CTQueryBuilder":
        """Add multiple disease/condition filters."""
        self._conditions.extend(conditions)
        return self

    # ── Intervention ──────────────────────────────────────────────────────

    def with_intervention(self, intervention: str) -> "CTQueryBuilder":
        """Add a drug/intervention filter."""
        self._interventions.append(intervention)
        return self

    def with_interventions(self, interventions: Sequence[str]) -> "CTQueryBuilder":
        """Add multiple intervention filters."""
        self._interventions.extend(interventions)
        return self

    # ── Free-text query ───────────────────────────────────────────────────

    def with_query(self, term: str) -> "CTQueryBuilder":
        """Add a free-text search term."""
        self._query_terms.append(term)
        return self

    # ── Status ────────────────────────────────────────────────────────────

    def with_status(self, status: CTStatus | str) -> "CTQueryBuilder":
        """Add a recruitment status filter."""
        val = status.value if isinstance(status, CTStatus) else status
        self._statuses.append(val)
        return self

    def with_statuses(self, statuses: Sequence[CTStatus | str]) -> "CTQueryBuilder":
        """Add multiple status filters."""
        for s in statuses:
            self.with_status(s)
        return self

    def recruiting_only(self) -> "CTQueryBuilder":
        """Convenience: filter to actively recruiting trials."""
        self._statuses = [
            CTStatus.RECRUITING.value,
            CTStatus.NOT_YET_RECRUITING.value,
            CTStatus.ENROLLING_BY_INVITATION.value,
        ]
        return self

    # ── Phase ─────────────────────────────────────────────────────────────

    def with_phase(self, phase: CTPhase | str) -> "CTQueryBuilder":
        """Add a trial phase filter."""
        val = phase.value if isinstance(phase, CTPhase) else phase
        self._phases.append(val)
        return self

    def with_phases(self, phases: Sequence[CTPhase | str]) -> "CTQueryBuilder":
        """Add multiple phase filters."""
        for p in phases:
            self.with_phase(p)
        return self

    # ── Study type ────────────────────────────────────────────────────────

    def with_study_type(self, study_type: CTStudyType | str) -> "CTQueryBuilder":
        """Filter by study type (interventional, observational)."""
        val = study_type.value if isinstance(study_type, CTStudyType) else study_type
        self._study_types.append(val)
        return self

    # ── Location ──────────────────────────────────────────────────────────

    def with_location(
        self,
        country: Optional[str] = None,
        state: Optional[str] = None,
        city: Optional[str] = None,
        distance: Optional[str] = None,
    ) -> "CTQueryBuilder":
        """Add a geographic location filter."""
        if country:
            self._country = country
        if state:
            self._state = state
        if city:
            self._city = city
        if distance:
            self._distance = distance
        return self

    # ── Date range ────────────────────────────────────────────────────────

    def with_date_range(
        self,
        start: Optional[date | str] = None,
        end: Optional[date | str] = None,
    ) -> "CTQueryBuilder":
        """Filter by study start date range."""
        if start:
            self._date_from = str(start) if isinstance(start, date) else start
        if end:
            self._date_to = str(end) if isinstance(end, date) else end
        return self

    # ── Pagination & sorting ──────────────────────────────────────────────

    def with_page_size(self, size: int) -> "CTQueryBuilder":
        """Set the number of results per page (max 1000)."""
        self._page_size = min(max(1, size), 1000)
        return self

    def with_page_token(self, token: str) -> "CTQueryBuilder":
        """Set the pagination token for the next page."""
        self._page_token = token
        return self

    def sorted_by(self, field: str) -> "CTQueryBuilder":
        """Sort results by a field."""
        self._sort = field
        return self

    # ── Special filters ───────────────────────────────────────────────────

    def with_sponsor(self, sponsor: str) -> "CTQueryBuilder":
        """Filter by sponsor name."""
        self._sponsor = sponsor
        return self

    def with_min_enrollment(self, min_count: int) -> "CTQueryBuilder":
        """Filter by minimum enrollment."""
        self._min_enrollment = min_count
        return self

    def pediatric(self) -> "CTQueryBuilder":
        """Filter to pediatric trials only."""
        self._pediatric_only = True
        return self

    def rare_disease(self) -> "CTQueryBuilder":
        """Add rare disease search qualifiers."""
        self._rare_disease = True
        return self

    def for_healthy_volunteers(self, accepts: bool = True) -> "CTQueryBuilder":
        """Filter by whether the trial accepts healthy volunteers."""
        self._healthy_volunteers = accepts
        return self

    # ── Build ─────────────────────────────────────────────────────────────

    def build(self) -> dict[str, Any]:
        """Build the query parameters dictionary for the CT.gov v2 API."""
        params: dict[str, Any] = {
            "format": "json",
            "pageSize": self._page_size,
        }

        # Condition
        if self._conditions:
            params["query.cond"] = " OR ".join(self._conditions)

        # Intervention
        if self._interventions:
            params["query.intr"] = " OR ".join(self._interventions)

        # Free-text terms
        query_parts = list(self._query_terms)
        if self._rare_disease:
            query_parts.append("rare disease OR orphan")
        if self._pediatric_only:
            query_parts.append("pediatric OR children")
        if query_parts:
            params["query.term"] = " ".join(query_parts)

        # Status
        if self._statuses:
            params["filter.overallStatus"] = "|".join(sorted(set(self._statuses)))

        # Phase
        if self._phases:
            params["filter.phase"] = "|".join(sorted(set(self._phases)))

        # Study type
        if self._study_types:
            # The v2 API uses a different parameter based on study type
            params["query.term"] = params.get("query.term", "") + " " + " OR ".join(self._study_types)
            params["query.term"] = params["query.term"].strip()

        # Location
        if self._country:
            params["query.locn"] = self._country
            if self._state:
                params["query.locn"] += f", {self._state}"
            if self._city:
                params["query.locn"] += f", {self._city}"

        # Distance
        if self._distance:
            params["filter.geo"] = self._distance

        # Date range
        if self._date_from or self._date_to:
            date_str = ""
            if self._date_from:
                date_str += f"MIN:{self._date_from}"
            if self._date_to:
                if date_str:
                    date_str += ","
                date_str += f"MAX:{self._date_to}"
            params["filter.advanced"] = f"AREA[StartDate]{date_str}"

        # Pagination
        if self._page_token:
            params["pageToken"] = self._page_token

        # Sort
        if self._sort:
            params["sort"] = self._sort

        # Enrollment filter
        if self._min_enrollment is not None:
            adv = params.get("filter.advanced", "")
            if adv:
                adv += " AND "
            adv += f"AREA[EnrollmentCount]RANGE[{self._min_enrollment}, MAX]"
            params["filter.advanced"] = adv

        # Healthy volunteers
        if self._healthy_volunteers is not None:
            adv = params.get("filter.advanced", "")
            if adv:
                adv += " AND "
            val = "Yes" if self._healthy_volunteers else "No"
            adv += f"AREA[HealthyVolunteers]{val}"
            params["filter.advanced"] = adv

        return params

    def build_for_disease_and_gene(
        self,
        disease: str,
        gene_symbol: str,
        recruiting_only: bool = True,
    ) -> dict[str, Any]:
        """Convenience: build a query for a specific disease + gene combination."""
        builder = CTQueryBuilder()
        builder.with_condition(disease)
        builder.with_query(gene_symbol)
        if recruiting_only:
            builder.recruiting_only()
        return builder.build()

    def build_basket_trial_query(
        self,
        gene_symbol: str,
        recruiting_only: bool = True,
    ) -> dict[str, Any]:
        """Convenience: build a query for basket/umbrella trials by gene."""
        builder = CTQueryBuilder()
        builder.with_query(f"{gene_symbol} basket OR umbrella OR platform OR histology-agnostic")
        if recruiting_only:
            builder.recruiting_only()
        return builder.build()

    def copy(self) -> "CTQueryBuilder":
        """Return a deep copy of this builder."""
        return deepcopy(self)
