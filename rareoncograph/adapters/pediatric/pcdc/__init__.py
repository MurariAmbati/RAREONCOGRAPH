"""
Pediatric Cancer Data Commons (PCDC) adapter package.

Provides access to harmonised pediatric cancer data from the PCDC
platform, aggregating clinical, treatment, and outcome data across
multiple consortia: INSTRuCT, INTERACT, MaGIC, and others.
"""

from rareoncograph.adapters.pediatric.pcdc.adapter import PCDCAdapter
from rareoncograph.adapters.pediatric.pcdc.client import PCDCClient
from rareoncograph.adapters.pediatric.pcdc.harmonizer import PCDCHarmonizer
from rareoncograph.adapters.pediatric.pcdc.models import (
    PCDCDiagnosis,
    PCDCOutcome,
    PCDCSubject,
    PCDCTreatment,
)

__all__ = [
    "PCDCAdapter",
    "PCDCClient",
    "PCDCDiagnosis",
    "PCDCHarmonizer",
    "PCDCOutcome",
    "PCDCSubject",
    "PCDCTreatment",
]
