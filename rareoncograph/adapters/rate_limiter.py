"""
Token-bucket rate limiter with async support and per-source tracking.

Implements a classic token-bucket algorithm where tokens are replenished at a
fixed rate. Each external data source can have its own independent bucket,
allowing fine-grained control over API call rates.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class _Bucket:
    """Internal state for a single token bucket."""

    capacity: float
    refill_rate: float  # tokens per second
    tokens: float = field(init=False)
    last_refill: float = field(init=False)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)

    def __post_init__(self) -> None:
        self.tokens = self.capacity
        self.last_refill = time.monotonic()

    def _refill(self) -> None:
        """Add tokens accrued since the last refill."""
        now = time.monotonic()
        elapsed = now - self.last_refill
        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate)
        self.last_refill = now

    @property
    def wait_time(self) -> float:
        """Seconds until at least one token is available."""
        if self.tokens >= 1.0:
            return 0.0
        deficit = 1.0 - self.tokens
        return deficit / self.refill_rate


class TokenBucketRateLimiter:
    """Async-aware token-bucket rate limiter with per-source tracking.

    Parameters
    ----------
    default_capacity:
        Maximum burst size (tokens) for any source unless overridden.
    default_rate:
        Steady-state refill rate (tokens/second) unless overridden.

    Usage
    -----
    >>> limiter = TokenBucketRateLimiter(default_capacity=10, default_rate=3)
    >>> limiter.register_source("gdc", capacity=10, rate=5)
    >>> await limiter.acquire("gdc")
    """

    def __init__(
        self,
        default_capacity: float = 10.0,
        default_rate: float = 5.0,
    ) -> None:
        self._default_capacity = default_capacity
        self._default_rate = default_rate
        self._buckets: dict[str, _Bucket] = {}
        self._global_lock = asyncio.Lock()

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------

    def register_source(
        self,
        source: str,
        capacity: Optional[float] = None,
        rate: Optional[float] = None,
    ) -> None:
        """Register a named source with its own token-bucket parameters.

        If the source is already registered its bucket is replaced.
        """
        cap = capacity if capacity is not None else self._default_capacity
        r = rate if rate is not None else self._default_rate
        self._buckets[source] = _Bucket(capacity=cap, refill_rate=r)
        logger.debug("Rate-limiter bucket registered: %s (cap=%s, rate=%s/s)", source, cap, r)

    def _ensure_bucket(self, source: str) -> _Bucket:
        """Return existing bucket or create one with defaults."""
        if source not in self._buckets:
            self.register_source(source)
        return self._buckets[source]

    # ------------------------------------------------------------------
    # Acquisition
    # ------------------------------------------------------------------

    async def acquire(self, source: str, tokens: float = 1.0) -> float:
        """Acquire *tokens* from the bucket for *source*, waiting if needed.

        Returns the number of seconds actually waited (0.0 if none).
        """
        bucket = self._ensure_bucket(source)
        total_waited = 0.0

        async with bucket.lock:
            bucket._refill()

            while bucket.tokens < tokens:
                deficit = tokens - bucket.tokens
                wait = deficit / bucket.refill_rate
                logger.debug(
                    "Rate-limiter for %s: waiting %.3fs (need %.1f tokens, have %.1f)",
                    source, wait, tokens, bucket.tokens,
                )
                # Release the lock while sleeping so other coroutines are not
                # blocked on unrelated work; re-acquire after sleep.
                bucket.lock.release()
                await asyncio.sleep(wait)
                total_waited += wait
                await bucket.lock.acquire()
                bucket._refill()

            bucket.tokens -= tokens

        if total_waited > 0:
            logger.info("Rate-limiter for %s: waited %.3fs total", source, total_waited)
        return total_waited

    def try_acquire(self, source: str, tokens: float = 1.0) -> bool:
        """Non-blocking acquisition attempt.  Returns True on success."""
        bucket = self._ensure_bucket(source)
        bucket._refill()
        if bucket.tokens >= tokens:
            bucket.tokens -= tokens
            return True
        return False

    # ------------------------------------------------------------------
    # Inspection
    # ------------------------------------------------------------------

    def available_tokens(self, source: str) -> float:
        """Return current token count for *source* (after refill)."""
        bucket = self._ensure_bucket(source)
        bucket._refill()
        return bucket.tokens

    def wait_estimate(self, source: str, tokens: float = 1.0) -> float:
        """Estimate seconds to wait before *tokens* are available."""
        bucket = self._ensure_bucket(source)
        bucket._refill()
        if bucket.tokens >= tokens:
            return 0.0
        deficit = tokens - bucket.tokens
        return deficit / bucket.refill_rate

    def reset(self, source: Optional[str] = None) -> None:
        """Reset one or all buckets to full capacity."""
        if source is not None:
            if source in self._buckets:
                b = self._buckets[source]
                b.tokens = b.capacity
                b.last_refill = time.monotonic()
        else:
            for b in self._buckets.values():
                b.tokens = b.capacity
                b.last_refill = time.monotonic()

    @property
    def sources(self) -> list[str]:
        """Return list of registered source names."""
        return list(self._buckets.keys())

    def stats(self) -> dict[str, dict[str, float]]:
        """Return a snapshot of every bucket's state."""
        result: dict[str, dict[str, float]] = {}
        for name, bucket in self._buckets.items():
            bucket._refill()
            result[name] = {
                "capacity": bucket.capacity,
                "refill_rate": bucket.refill_rate,
                "tokens": bucket.tokens,
                "wait_time": bucket.wait_time,
            }
        return result

    def __repr__(self) -> str:
        return (
            f"TokenBucketRateLimiter(sources={list(self._buckets.keys())}, "
            f"default_cap={self._default_capacity}, default_rate={self._default_rate})"
        )
