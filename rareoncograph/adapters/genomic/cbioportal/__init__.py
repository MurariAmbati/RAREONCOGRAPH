"""
cBioPortal adapter subpackage.

Provides a REST API client, high-level adapter, Pydantic models, and
query-builder utilities for the cBioPortal genomics platform.
"""

from rareoncograph.adapters.genomic.cbioportal.adapter import CBioPortalAdapter
from rareoncograph.adapters.genomic.cbioportal.client import CBioPortalClient
from rareoncograph.adapters.genomic.cbioportal.models import (
    CBioClinicalAttribute,
    CBioMolecularProfile,
    CBioMutation,
    CBioSample,
    CBioStudy,
)
from rareoncograph.adapters.genomic.cbioportal.query_builder import CBioQueryBuilder

__all__ = [
    "CBioPortalAdapter",
    "CBioPortalClient",
    "CBioClinicalAttribute",
    "CBioMolecularProfile",
    "CBioMutation",
    "CBioSample",
    "CBioStudy",
    "CBioQueryBuilder",
]
