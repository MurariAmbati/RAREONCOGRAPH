"""
DepMap (Dependency Map) adapter subpackage.

Integrates with the DepMap Portal (depmap.org) to fetch CRISPR/RNAi
dependency scores, drug sensitivity, and cell line metadata.
"""

from rareoncograph.adapters.preclinical.depmap.adapter import DepMapAdapter
from rareoncograph.adapters.preclinical.depmap.client import DepMapClient
from rareoncograph.adapters.preclinical.depmap.models import (
    DepMapCellLine,
    DepMapDataset,
    DepMapDependency,
    DepMapDrugSensitivity,
    DepMapGeneEffect,
)

__all__ = [
    "DepMapAdapter",
    "DepMapClient",
    "DepMapCellLine",
    "DepMapDataset",
    "DepMapDependency",
    "DepMapDrugSensitivity",
    "DepMapGeneEffect",
]
