"""
AACR GENIE adapter subpackage.

Provides access to the AACR Project GENIE dataset through the
cBioPortal public API or Synapse ID references.
"""

from rareoncograph.adapters.genomic.genie.adapter import GENIEAdapter
from rareoncograph.adapters.genomic.genie.client import GENIEClient
from rareoncograph.adapters.genomic.genie.models import (
    GENIEClinicalRecord,
    GENIEMutationRecord,
    GENIESample,
)
from rareoncograph.adapters.genomic.genie.transformers import GENIETransformer

__all__ = [
    "GENIEAdapter",
    "GENIEClient",
    "GENIEClinicalRecord",
    "GENIEMutationRecord",
    "GENIESample",
    "GENIETransformer",
]
