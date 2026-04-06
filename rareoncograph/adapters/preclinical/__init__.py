"""
Preclinical data adapters for RareOncoGraph.

Provides integrations with preclinical data sources including:
    - DepMap (dependency mapping, CRISPR/RNAi screens)
    - CCLE (Cancer Cell Line Encyclopedia)
    - PDC (Proteomic Data Commons)
"""

from rareoncograph.adapters.preclinical.depmap.adapter import DepMapAdapter
from rareoncograph.adapters.preclinical.ccle.adapter import CCLEAdapter
from rareoncograph.adapters.preclinical.pdc.adapter import PDCAdapter

__all__ = [
    "DepMapAdapter",
    "CCLEAdapter",
    "PDCAdapter",
]
