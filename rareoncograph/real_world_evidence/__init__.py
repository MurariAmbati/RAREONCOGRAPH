"""
Real-World Evidence Engine.

This package implements extraction, parsing, comparison, and synthesis of
real-world clinical evidence for rare cancers. It connects to electronic
health records, cancer registries, and supports synthetic control arm
generation for single-arm rare cancer trials.

Modules
-------
ehr_parser
    Extract structured oncology data from FHIR-based EHR records.
outcome_extractor
    Extract clinical endpoints (PFS, OS, response) from EHR data.
comparator
    Compare treatment outcomes with propensity matching and survival analysis.
registry_connector
    Query cancer registries (SEER, NCDB) for incidence/survival statistics.
synthetic_control
    Generate synthetic control arms via IPTW and dynamic power priors.
"""

from rareoncograph.real_world_evidence.ehr_parser import EHRParser
from rareoncograph.real_world_evidence.outcome_extractor import OutcomeExtractor
from rareoncograph.real_world_evidence.comparator import RealWorldComparator
from rareoncograph.real_world_evidence.registry_connector import RegistryConnector
from rareoncograph.real_world_evidence.synthetic_control import SyntheticControlArm

__all__ = [
    "EHRParser",
    "OutcomeExtractor",
    "RealWorldComparator",
    "RegistryConnector",
    "SyntheticControlArm",
]
