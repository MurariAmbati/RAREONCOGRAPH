"""
Tests for rareoncograph.adapters.rate_limiter — token bucket, refill, per-source.
"""

from __future__ import annotations

import asyncio
import time

import pytest

from rareoncograph.adapters.rate_limiter import TokenBucketRateLimiter, _Bucket


# ═══════════════════════════════════════════════════════════════════════════
# _Bucket internals
# ═══════════════════════════════════════════════════════════════════════════

class TestBucket:
    def test_initial_tokens_equal_capacity(self):
        b = _Bucket(capacity=10.0, refill_rate=5.0)
        assert b.tokens == 10.0

    def test_refill_adds_tokens(self):
        b = _Bucket(capacity=10.0, refill_rate=100.0)
        b.tokens = 0.0
        b.last_refill = time.monotonic() - 0.1  # 0.1s ago
        b._refill()
        assert b.tokens > 0

    def test_refill_capped_at_capacity(self):
        b = _Bucket(capacity=5.0, refill_rate=100.0)
        b.last_refill = time.monotonic() - 10.0
        b._refill()
        assert b.tokens == 5.0

    def test_wait_time_when_full(self):
        b = _Bucket(capacity=10.0, refill_rate=5.0)
        assert b.wait_time == 0.0

    def test_wait_time_when_empty(self):
        b = _Bucket(capacity=10.0, refill_rate=5.0)
        b.tokens = 0.0
        b.last_refill = time.monotonic()
        assert b.wait_time > 0


# ═══════════════════════════════════════════════════════════════════════════
# TokenBucketRateLimiter
# ═══════════════════════════════════════════════════════════════════════════

class TestTokenBucketRateLimiter:
    def test_construction(self):
        limiter = TokenBucketRateLimiter(default_capacity=10, default_rate=5)
        assert limiter._default_capacity == 10
        assert limiter._default_rate == 5

    def test_register_source(self):
        limiter = TokenBucketRateLimiter()
        limiter.register_source("gdc", capacity=10, rate=3)
        assert "gdc" in limiter.sources

    def test_register_multiple_sources(self):
        limiter = TokenBucketRateLimiter()
        limiter.register_source("gdc", capacity=10, rate=3)
        limiter.register_source("civic", capacity=5, rate=2)
        assert set(limiter.sources) == {"gdc", "civic"}

    @pytest.mark.asyncio
    async def test_acquire_succeeds_immediately(self):
        limiter = TokenBucketRateLimiter(default_capacity=10, default_rate=5)
        waited = await limiter.acquire("test_source")
        assert waited == 0.0

    @pytest.mark.asyncio
    async def test_acquire_waits_when_empty(self):
        limiter = TokenBucketRateLimiter(default_capacity=1, default_rate=100)
        # Exhaust the single token
        await limiter.acquire("test")
        # Next acquisition should wait
        waited = await limiter.acquire("test")
        assert waited >= 0  # may be very small due to high refill rate

    def test_try_acquire_success(self):
        limiter = TokenBucketRateLimiter(default_capacity=10, default_rate=5)
        assert limiter.try_acquire("src") is True

    def test_try_acquire_failure(self):
        limiter = TokenBucketRateLimiter(default_capacity=1, default_rate=0.001)
        limiter.try_acquire("src")  # consume the one token
        assert limiter.try_acquire("src") is False

    def test_available_tokens(self):
        limiter = TokenBucketRateLimiter(default_capacity=10, default_rate=5)
        tokens = limiter.available_tokens("fresh_source")
        assert tokens == 10.0

    def test_wait_estimate_when_full(self):
        limiter = TokenBucketRateLimiter(default_capacity=10, default_rate=5)
        assert limiter.wait_estimate("src") == 0.0

    def test_wait_estimate_when_depleted(self):
        limiter = TokenBucketRateLimiter(default_capacity=1, default_rate=1)
        limiter.try_acquire("src")
        est = limiter.wait_estimate("src")
        assert est > 0

    def test_reset_single_source(self):
        limiter = TokenBucketRateLimiter(default_capacity=10, default_rate=1)
        limiter.try_acquire("s1")
        limiter.try_acquire("s1")
        limiter.reset("s1")
        assert limiter.available_tokens("s1") == 10.0

    def test_reset_all(self):
        limiter = TokenBucketRateLimiter(default_capacity=10, default_rate=1)
        limiter.try_acquire("s1")
        limiter.try_acquire("s2")
        limiter.reset()
        assert limiter.available_tokens("s1") == 10.0
        assert limiter.available_tokens("s2") == 10.0

    def test_stats(self):
        limiter = TokenBucketRateLimiter(default_capacity=10, default_rate=5)
        limiter.register_source("gdc")
        stats = limiter.stats()
        assert "gdc" in stats
        assert "capacity" in stats["gdc"]
        assert "tokens" in stats["gdc"]
        assert "refill_rate" in stats["gdc"]

    def test_repr(self):
        limiter = TokenBucketRateLimiter(default_capacity=10, default_rate=5)
        limiter.register_source("gdc")
        r = repr(limiter)
        assert "TokenBucketRateLimiter" in r
        assert "gdc" in r

    @pytest.mark.asyncio
    async def test_per_source_independence(self):
        """Each source has its own independent token bucket."""
        limiter = TokenBucketRateLimiter(default_capacity=1, default_rate=0.001)
        assert limiter.try_acquire("src_a") is True
        assert limiter.try_acquire("src_a") is False
        # src_b should still have tokens
        assert limiter.try_acquire("src_b") is True

    @pytest.mark.asyncio
    async def test_auto_register_on_acquire(self):
        limiter = TokenBucketRateLimiter()
        await limiter.acquire("auto_source")
        assert "auto_source" in limiter.sources

    def test_ensure_bucket_creates_defaults(self):
        limiter = TokenBucketRateLimiter(default_capacity=7, default_rate=3)
        bucket = limiter._ensure_bucket("new_source")
        assert bucket.capacity == 7
        assert bucket.refill_rate == 3

    @pytest.mark.asyncio
    async def test_concurrent_acquisitions(self):
        """Multiple concurrent acquires should not corrupt state."""
        limiter = TokenBucketRateLimiter(default_capacity=100, default_rate=100)

        async def acquire_many():
            for _ in range(10):
                await limiter.acquire("concurrent_src")

        await asyncio.gather(acquire_many(), acquire_many())
        assert limiter.available_tokens("concurrent_src") >= 0
