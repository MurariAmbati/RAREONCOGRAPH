"""
GDC (Genomic Data Commons) adapter subpackage.

Provides a low-level REST client, high-level TCGA and TARGET adapters,
query-builder utilities, Pydantic response models, and data transformers.
"""

from rareoncograph.adapters.genomic.gdc.client import GDCClient
from rareoncograph.adapters.genomic.gdc.models import (
    GDCCase,
    GDCClinical,
    GDCMutation,
    GDCProject,
)
from rareoncograph.adapters.genomic.gdc.query_builder import GDCQueryBuilder
from rareoncograph.adapters.genomic.gdc.target_adapter import TARGETAdapter
from rareoncograph.adapters.genomic.gdc.tcga_adapter import TCGAAdapter
from rareoncograph.adapters.genomic.gdc.transformers import GDCTransformer

__all__ = [
    "GDCClient",
    "GDCCase",
    "GDCClinical",
    "GDCMutation",
    "GDCProject",
    "GDCQueryBuilder",
    "GDCTransformer",
    "TCGAAdapter",
    "TARGETAdapter",
]
