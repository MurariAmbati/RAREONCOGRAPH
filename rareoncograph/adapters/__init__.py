"""
Adapters package for RareOncoGraph.

Provides a unified adapter layer for all external data source integrations.
Each adapter inherits from BaseAdapter and implements connect/disconnect/health_check
along with source-specific query methods.

Subpackages:
    genomic  – GDC (TCGA, TARGET), GENIE, cBioPortal adapters
"""

from rareoncograph.adapters.base import BaseAdapter
from rareoncograph.adapters.cache_manager import CacheManager, CacheEntry
from rareoncograph.adapters.rate_limiter import TokenBucketRateLimiter
from rareoncograph.adapters.retry import RetryPolicy, CircuitBreaker

__all__ = [
    "BaseAdapter",
    "CacheManager",
    "CacheEntry",
    "TokenBucketRateLimiter",
    "RetryPolicy",
    "CircuitBreaker",
]
