"""
ClinicalTrials.gov v2 API client.

Async client for the ClinicalTrials.gov v2 REST API. Supports study search,
retrieving study details, field value enumeration, and full pagination
through result sets.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Optional, Sequence

from rareoncograph.adapters.base import BaseAdapter
from rareoncograph.adapters.cache_manager import CacheManager
from rareoncograph.adapters.trials.clinicaltrials.models import (
    CTEligibility,
    CTIntervention,
    CTInterventionType,
    CTLocation,
    CTOutcome,
    CTPhase,
    CTSearchResult,
    CTSponsor,
    CTStatus,
    CTStudy,
    CTStudyType,
)
from rareoncograph.constants import DataSource
from rareoncograph.exceptions import AdapterError, APIResponseError

logger = logging.getLogger(__name__)

_DEFAULT_CT_URL = "https://clinicaltrials.gov/api/v2"

# Regex for biomarker / gene mentions in eligibility text
_GENE_PATTERN = re.compile(
    r"\b(?:BRAF|KRAS|NRAS|EGFR|ALK|ROS1|HER2|ERBB2|TP53|PIK3CA|"
    r"BRCA[12]|IDH[12]|FGFR[1-4]|MET|RET|NTRK[1-3]|KIT|PDGFRA|"
    r"CDK[46]|PTEN|APC|MSI-H|TMB-H|PD-L1|MMR|dMMR|MSS)\b",
    re.IGNORECASE,
)


class ClinicalTrialsClient(BaseAdapter):
    """Async client for the ClinicalTrials.gov v2 REST API.

    Parameters
    ----------
    api_url:
        Base URL for the ClinicalTrials.gov v2 API.
    rate_limit:
        Max requests per second (ClinicalTrials.gov recommends ≤3/sec).
    timeout:
        HTTP timeout in seconds.
    max_retries:
        Number of retry attempts.
    """

    def __init__(
        self,
        api_url: str = _DEFAULT_CT_URL,
        rate_limit: float = 3.0,
        timeout: float = 30.0,
        max_retries: int = 3,
        cache_dir: str = "cache/adapters",
        cache_enabled: bool = True,
    ) -> None:
        self._api_url = api_url.rstrip("/")
        super().__init__(
            rate_limit=rate_limit,
            timeout=timeout,
            max_retries=max_retries,
            cache_dir=cache_dir,
            cache_enabled=cache_enabled,
        )

    # ------------------------------------------------------------------
    # BaseAdapter interface
    # ------------------------------------------------------------------

    @property
    def source(self) -> DataSource:
        return DataSource.CLINICALTRIALS

    @property
    def base_url(self) -> str:
        return self._api_url

    async def connect(self) -> None:
        await self._ensure_client()
        logger.info("ClinicalTrialsClient connected to %s", self._api_url)

    async def disconnect(self) -> None:
        await self._close_client()
        logger.info("ClinicalTrialsClient disconnected")

    async def health_check(self) -> bool:
        try:
            data = await self._request(
                "GET", "/studies",
                params={"pageSize": 1, "format": "json"},
            )
            return bool(data)
        except Exception:
            logger.warning("ClinicalTrials.gov health check failed", exc_info=True)
            return False

    # ------------------------------------------------------------------
    # Study search
    # ------------------------------------------------------------------

    async def search_studies(
        self,
        query_term: Optional[str] = None,
        condition: Optional[str] = None,
        intervention: Optional[str] = None,
        status: Optional[list[str]] = None,
        phase: Optional[list[str]] = None,
        page_size: int = 20,
        page_token: Optional[str] = None,
    ) -> CTSearchResult:
        """Search for clinical trials with various filters.

        Parameters
        ----------
        query_term:
            Free-text search across all fields.
        condition:
            Disease or condition filter.
        intervention:
            Drug or intervention name filter.
        status:
            List of recruitment statuses to include.
        phase:
            List of trial phases to include.
        page_size:
            Number of results per page (max 1000).
        page_token:
            Token for fetching the next page.
        """
        params: dict[str, Any] = {
            "format": "json",
            "pageSize": min(page_size, 1000),
        }
        if query_term:
            params["query.term"] = query_term
        if condition:
            params["query.cond"] = condition
        if intervention:
            params["query.intr"] = intervention
        if status:
            params["filter.overallStatus"] = "|".join(status)
        if phase:
            params["filter.phase"] = "|".join(phase)
        if page_token:
            params["pageToken"] = page_token

        query_parts = [p for p in [condition, intervention, query_term] if p]
        cache_key = CacheManager.make_key(
            "ct", "search", q="|".join(query_parts), page=page_token or "0",
        )
        raw = await self._request("GET", "/studies", params=params, cache_key=cache_key)

        studies_raw = raw.get("studies", []) if isinstance(raw, dict) else []
        total = raw.get("totalCount", 0) if isinstance(raw, dict) else 0
        next_token = raw.get("nextPageToken") if isinstance(raw, dict) else None

        studies = [self._parse_study(s) for s in studies_raw]

        return CTSearchResult(
            studies=studies,
            total_count=total,
            next_page_token=next_token,
            query_terms=query_parts,
        )

    async def get_study(self, nct_id: str) -> CTStudy:
        """Fetch full details for a single study by NCT ID."""
        cache_key = CacheManager.make_key("ct", "study", nct=nct_id)
        raw = await self._request(
            "GET", f"/studies/{nct_id}",
            params={"format": "json"},
            cache_key=cache_key,
        )
        return self._parse_study(raw)

    async def get_study_batch(self, nct_ids: Sequence[str]) -> list[CTStudy]:
        """Fetch details for multiple studies."""
        results: list[CTStudy] = []
        for nct_id in nct_ids:
            try:
                study = await self.get_study(nct_id)
                results.append(study)
            except Exception:
                logger.warning("Failed to fetch study %s", nct_id, exc_info=True)
        return results

    # ------------------------------------------------------------------
    # Field enumeration
    # ------------------------------------------------------------------

    async def get_field_values(self, field: str) -> list[str]:
        """Enumerate valid values for a study field."""
        cache_key = CacheManager.make_key("ct", "field_values", field=field)
        raw = await self._request(
            "GET", "/stats/fieldValues",
            params={"field": field, "format": "json"},
            cache_key=cache_key,
        )
        if isinstance(raw, list):
            return [str(v) for v in raw]
        if isinstance(raw, dict):
            return [str(v) for v in raw.get("values", raw.get("fieldValues", []))]
        return []

    # ------------------------------------------------------------------
    # Paginated iteration
    # ------------------------------------------------------------------

    async def iter_all_studies(
        self,
        condition: Optional[str] = None,
        intervention: Optional[str] = None,
        status: Optional[list[str]] = None,
        phase: Optional[list[str]] = None,
        max_results: int = 500,
    ) -> list[CTStudy]:
        """Iterate through all pages of a search, up to max_results."""
        all_studies: list[CTStudy] = []
        page_token: Optional[str] = None
        page_size = min(100, max_results)

        while len(all_studies) < max_results:
            result = await self.search_studies(
                condition=condition,
                intervention=intervention,
                status=status,
                phase=phase,
                page_size=page_size,
                page_token=page_token,
            )
            all_studies.extend(result.studies)

            if not result.next_page_token or not result.studies:
                break
            page_token = result.next_page_token

        return all_studies[:max_results]

    # ------------------------------------------------------------------
    # Response parsing
    # ------------------------------------------------------------------

    def _parse_study(self, raw: dict[str, Any]) -> CTStudy:
        """Parse a raw API response into a CTStudy model."""
        proto = raw.get("protocolSection", raw)
        ident = proto.get("identificationModule", {})
        status_mod = proto.get("statusModule", {})
        desc = proto.get("descriptionModule", {})
        design = proto.get("designModule", {})
        elig_mod = proto.get("eligibilityModule", {})
        arms_mod = proto.get("armsInterventionsModule", {})
        contacts_mod = proto.get("contactsLocationsModule", {})
        sponsor_mod = proto.get("sponsorCollaboratorsModule", {})
        outcomes_mod = proto.get("outcomesModule", {})
        conditions_mod = proto.get("conditionsModule", {})

        # Parse phases
        phases_raw = design.get("phases", [])
        phases: list[CTPhase] = []
        for p in phases_raw:
            p_upper = p.upper().replace(" ", "_").replace("/", "_")
            try:
                phases.append(CTPhase(p_upper))
            except ValueError:
                pass

        # Parse status
        status_str = status_mod.get("overallStatus", "UNKNOWN").upper().replace(" ", "_")
        try:
            status = CTStatus(status_str)
        except ValueError:
            status = CTStatus.UNKNOWN

        # Parse interventions
        interventions_raw = arms_mod.get("interventions", [])
        interventions = [self._parse_intervention(i) for i in interventions_raw]

        # Parse eligibility
        eligibility = self._parse_eligibility(elig_mod)

        # Parse outcomes
        primary_outcomes = [
            CTOutcome(
                measure=o.get("measure", ""),
                description=o.get("description", ""),
                time_frame=o.get("timeFrame", ""),
                is_primary=True,
            )
            for o in outcomes_mod.get("primaryOutcomes", [])
        ]
        secondary_outcomes = [
            CTOutcome(
                measure=o.get("measure", ""),
                description=o.get("description", ""),
                time_frame=o.get("timeFrame", ""),
                is_primary=False,
            )
            for o in outcomes_mod.get("secondaryOutcomes", [])
        ]

        # Parse sponsor
        lead_sponsor_raw = sponsor_mod.get("leadSponsor", {})
        sponsor = CTSponsor(
            name=lead_sponsor_raw.get("name", ""),
            class_type=lead_sponsor_raw.get("class"),
            is_lead=True,
        ) if lead_sponsor_raw else None

        collaborators = [
            CTSponsor(name=c.get("name", ""), class_type=c.get("class"))
            for c in sponsor_mod.get("collaborators", [])
        ]

        # Parse locations
        locations_raw = contacts_mod.get("locations", [])
        locations = [
            CTLocation(
                facility=loc.get("facility", ""),
                city=loc.get("city", ""),
                state=loc.get("state"),
                country=loc.get("country", ""),
                zip_code=loc.get("zip"),
            )
            for loc in locations_raw
        ]

        # Parse conditions and keywords
        conditions = conditions_mod.get("conditions", [])
        keywords = conditions_mod.get("keywords", [])

        # Detect biomarker mentions
        full_text = " ".join([
            desc.get("briefSummary", ""),
            desc.get("detailedDescription", ""),
            elig_mod.get("eligibilityCriteria", ""),
        ])
        biomarkers = sorted(set(m.upper() for m in _GENE_PATTERN.findall(full_text)))
        target_genes = [b for b in biomarkers if not b.startswith(("MSI", "TMB", "PD-", "MMR", "DMMR", "MSS"))]

        nct_id = ident.get("nctId", "")
        return CTStudy(
            nct_id=nct_id,
            org_study_id=ident.get("orgStudyIdInfo", {}).get("id"),
            brief_title=ident.get("briefTitle", ""),
            official_title=ident.get("officialTitle", ""),
            acronym=ident.get("acronym"),
            status=status,
            phase=phases,
            study_type=self._parse_study_type(design.get("studyType", "")),
            brief_summary=desc.get("briefSummary", ""),
            detailed_description=desc.get("detailedDescription", ""),
            conditions=conditions,
            keywords=keywords,
            start_date=status_mod.get("startDateStruct", {}).get("date"),
            completion_date=status_mod.get("completionDateStruct", {}).get("date"),
            first_posted=status_mod.get("studyFirstPostDateStruct", {}).get("date"),
            last_update_posted=status_mod.get("lastUpdatePostDateStruct", {}).get("date"),
            enrollment=design.get("enrollmentInfo", {}).get("count"),
            enrollment_type=design.get("enrollmentInfo", {}).get("type"),
            interventions=interventions,
            primary_outcomes=primary_outcomes,
            secondary_outcomes=secondary_outcomes,
            eligibility=eligibility,
            sponsor=sponsor,
            collaborators=collaborators,
            locations=locations,
            biomarkers_mentioned=biomarkers,
            target_genes=target_genes,
            is_biomarker_driven=len(biomarkers) > 0,
        )

    def _parse_intervention(self, raw: dict[str, Any]) -> CTIntervention:
        """Parse intervention data."""
        type_str = raw.get("type", "OTHER").upper().replace(" ", "_")
        try:
            int_type = CTInterventionType(type_str)
        except ValueError:
            int_type = CTInterventionType.OTHER

        return CTIntervention(
            name=raw.get("name", ""),
            intervention_type=int_type,
            description=raw.get("description", ""),
            arm_group_labels=raw.get("armGroupLabels", []),
            other_names=raw.get("otherNames", []),
        )

    def _parse_eligibility(self, raw: dict[str, Any]) -> CTEligibility:
        """Parse eligibility criteria, splitting into inclusion/exclusion."""
        criteria_text = raw.get("eligibilityCriteria", "")
        inclusion: list[str] = []
        exclusion: list[str] = []

        current_section = "inclusion"
        for line in criteria_text.split("\n"):
            stripped = line.strip()
            if not stripped:
                continue
            lower = stripped.lower()
            if "inclusion" in lower and "criteria" in lower:
                current_section = "inclusion"
                continue
            if "exclusion" in lower and "criteria" in lower:
                current_section = "exclusion"
                continue
            # Remove bullet characters
            clean = stripped.lstrip("•-*·– ").strip()
            if not clean:
                continue
            if current_section == "inclusion":
                inclusion.append(clean)
            else:
                exclusion.append(clean)

        # Detect biomarker requirements from inclusion criteria
        biomarker_reqs: list[str] = []
        for crit in inclusion:
            matches = _GENE_PATTERN.findall(crit)
            if matches:
                biomarker_reqs.append(crit)

        # Parse age limits
        min_age = raw.get("minimumAge")
        max_age = raw.get("maximumAge")
        accepts_pediatric = False
        if min_age:
            try:
                age_val = int(min_age.split()[0])
                if age_val < 18:
                    accepts_pediatric = True
            except (ValueError, IndexError):
                pass

        return CTEligibility(
            criteria_text=criteria_text,
            gender=raw.get("sex", "ALL"),
            minimum_age=min_age,
            maximum_age=max_age,
            healthy_volunteers=raw.get("healthyVolunteers", False),
            inclusion_criteria=inclusion,
            exclusion_criteria=exclusion,
            accepts_pediatric=accepts_pediatric,
            biomarker_requirements=biomarker_reqs,
        )

    @staticmethod
    def _parse_study_type(raw: str) -> Optional[CTStudyType]:
        """Parse study type string."""
        upper = raw.upper().replace(" ", "_")
        try:
            return CTStudyType(upper)
        except ValueError:
            return None
