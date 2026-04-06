"""
LitVar adapter subpackage.

Provides variant-centric literature search via the LitVar 2.0 API,
supporting rsID, HGVS notation, and gene+variant co-occurrence queries.
"""

from rareoncograph.adapters.literature.litvar.adapter import LitVarAdapter
from rareoncograph.adapters.literature.litvar.client import LitVarClient
from rareoncograph.adapters.literature.litvar.models import (
    LitVarCooccurrence,
    LitVarPublication,
    LitVarResult,
    LitVarVariant,
)

__all__ = [
    "LitVarAdapter",
    "LitVarClient",
    "LitVarCooccurrence",
    "LitVarPublication",
    "LitVarResult",
    "LitVarVariant",
]
