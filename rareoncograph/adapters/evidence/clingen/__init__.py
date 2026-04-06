"""ClinGen (Clinical Genome Resource) adapter."""

from rareoncograph.adapters.evidence.clingen.adapter import ClinGenAdapter
from rareoncograph.adapters.evidence.clingen.client import ClinGenClient
from rareoncograph.adapters.evidence.clingen.models import (
    ClinGenAllele,
    ClinGenDosage,
    ClinGenGeneValidity,
    ClinGenSomaticActionability,
)

__all__ = [
    "ClinGenAdapter",
    "ClinGenClient",
    "ClinGenAllele",
    "ClinGenDosage",
    "ClinGenGeneValidity",
    "ClinGenSomaticActionability",
]
