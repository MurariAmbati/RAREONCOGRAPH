"""
PDC (Proteomic Data Commons) adapter subpackage.

Provides integration with the PDC GraphQL API for proteomic studies,
protein expression, and phosphoproteomic data.
"""

from rareoncograph.adapters.preclinical.pdc.adapter import PDCAdapter
from rareoncograph.adapters.preclinical.pdc.client import PDCClient
from rareoncograph.adapters.preclinical.pdc.models import (
    PDCPhosphosite,
    PDCProtein,
    PDCQuantification,
    PDCSample,
    PDCStudy,
)

__all__ = [
    "PDCAdapter",
    "PDCClient",
    "PDCPhosphosite",
    "PDCProtein",
    "PDCQuantification",
    "PDCSample",
    "PDCStudy",
]
