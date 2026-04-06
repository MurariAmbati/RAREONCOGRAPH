"""
OpenPBTA (Open Pediatric Brain Tumor Atlas) adapter package.

Provides data loading, caching, and transformation for the OpenPBTA
dataset hosted on S3, including somatic mutations (MAF), gene fusions,
copy-number variants, and histology/clinical data.
"""

from rareoncograph.adapters.pediatric.openpbta.adapter import OpenPBTAAdapter
from rareoncograph.adapters.pediatric.openpbta.loader import OpenPBTALoader
from rareoncograph.adapters.pediatric.openpbta.models import (
    OpenPBTACNV,
    OpenPBTAFusion,
    OpenPBTAHistology,
    OpenPBTAMutation,
    OpenPBTASample,
)
from rareoncograph.adapters.pediatric.openpbta.transformers import OpenPBTATransformer

__all__ = [
    "OpenPBTAAdapter",
    "OpenPBTALoader",
    "OpenPBTACNV",
    "OpenPBTAFusion",
    "OpenPBTAHistology",
    "OpenPBTAMutation",
    "OpenPBTASample",
    "OpenPBTATransformer",
]
