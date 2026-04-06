"""
CCLE (Cancer Cell Line Encyclopedia) adapter subpackage.

Provides integration with CCLE cell line metadata, mutation profiles,
expression data, and drug sensitivity information.
"""

from rareoncograph.adapters.preclinical.ccle.adapter import CCLEAdapter
from rareoncograph.adapters.preclinical.ccle.client import CCLEClient
from rareoncograph.adapters.preclinical.ccle.models import (
    CCLECellLine,
    CCLEDrugResponse,
    CCLEExpression,
    CCLEMutation,
)

__all__ = [
    "CCLEAdapter",
    "CCLEClient",
    "CCLECellLine",
    "CCLEDrugResponse",
    "CCLEExpression",
    "CCLEMutation",
]
