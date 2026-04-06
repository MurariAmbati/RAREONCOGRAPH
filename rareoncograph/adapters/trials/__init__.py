"""
Clinical trials adapter subpackage for RareOncoGraph.

Provides integration with clinical trial registries, primarily
ClinicalTrials.gov, to discover trials relevant to rare cancers.
"""

from rareoncograph.adapters.trials.clinicaltrials.adapter import ClinicalTrialsAdapter

__all__ = [
    "ClinicalTrialsAdapter",
]
