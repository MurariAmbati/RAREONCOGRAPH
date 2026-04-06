"""
ClinicalTrials.gov v2 API adapter subpackage.

Integrates with ClinicalTrials.gov to search for clinical trials
by disease, biomarker, intervention, and eligibility criteria.
"""

from rareoncograph.adapters.trials.clinicaltrials.adapter import ClinicalTrialsAdapter
from rareoncograph.adapters.trials.clinicaltrials.client import ClinicalTrialsClient
from rareoncograph.adapters.trials.clinicaltrials.models import (
    CTEligibility,
    CTIntervention,
    CTLocation,
    CTOutcome,
    CTSearchResult,
    CTSponsor,
    CTStudy,
)
from rareoncograph.adapters.trials.clinicaltrials.query_builder import CTQueryBuilder

__all__ = [
    "ClinicalTrialsAdapter",
    "ClinicalTrialsClient",
    "CTEligibility",
    "CTIntervention",
    "CTLocation",
    "CTOutcome",
    "CTSearchResult",
    "CTSponsor",
    "CTStudy",
    "CTQueryBuilder",
]
