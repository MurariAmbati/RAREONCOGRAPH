"""
Tests for rareoncograph.adapters.cache_manager — L1 memory, L2 disk, TTL, key gen.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from rareoncograph.adapters.cache_manager import (
    CacheEntry,
    CacheManager,
    _DiskCache,
    _MemoryCache,
)


# ═══════════════════════════════════════════════════════════════════════════
# CacheEntry
# ═══════════════════════════════════════════════════════════════════════════

class TestCacheEntry:
    def test_creation(self):
        entry = CacheEntry(key="test", value={"data": 1})
        assert entry.key == "test"
        assert entry.value == {"data": 1}
        assert entry.access_count == 0

    def test_not_expired_initially(self):
        entry = CacheEntry(key="k", value="v", ttl=300.0)
        assert entry.is_expired is False

    def test_expired_after_ttl(self):
        entry = CacheEntry(key="k", value="v", ttl=0.0)
        # ttl=0 means immediately expired (monotonic time check)
        time.sleep(0.001)
        assert entry.is_expired is True

    def test_touch_increments_count(self):
        entry = CacheEntry(key="k", value="v")
        assert entry.access_count == 0
        entry.touch()
        assert entry.access_count == 1
        entry.touch()
        assert entry.access_count == 2

    def test_touch_updates_last_accessed(self):
        entry = CacheEntry(key="k", value="v")
        t1 = entry.last_accessed
        time.sleep(0.01)
        entry.touch()
        assert entry.last_accessed >= t1


# ═══════════════════════════════════════════════════════════════════════════
# L1 Memory Cache
# ═══════════════════════════════════════════════════════════════════════════

class TestMemoryCache:
    @pytest.mark.asyncio
    async def test_put_and_get(self):
        cache = _MemoryCache(max_size=100, default_ttl=60.0)
        await cache.put("key1", {"value": 42})
        entry = await cache.get("key1")
        assert entry is not None
        assert entry.value == {"value": 42}

    @pytest.mark.asyncio
    async def test_miss_returns_none(self):
        cache = _MemoryCache()
        entry = await cache.get("nonexistent")
        assert entry is None

    @pytest.mark.asyncio
    async def test_ttl_expiry(self):
        cache = _MemoryCache(default_ttl=0.0)
        await cache.put("key", "val")
        await asyncio.sleep(0.01)
        entry = await cache.get("key")
        assert entry is None

    @pytest.mark.asyncio
    async def test_custom_ttl(self):
        cache = _MemoryCache(default_ttl=300.0)
        await cache.put("key", "val", ttl=0.0)
        await asyncio.sleep(0.01)
        entry = await cache.get("key")
        assert entry is None

    @pytest.mark.asyncio
    async def test_lru_eviction(self):
        cache = _MemoryCache(max_size=3)
        await cache.put("a", 1)
        await cache.put("b", 2)
        await cache.put("c", 3)
        await cache.put("d", 4)  # should evict "a"
        assert await cache.get("a") is None
        assert (await cache.get("d")).value == 4

    @pytest.mark.asyncio
    async def test_size_property(self):
        cache = _MemoryCache()
        assert cache.size == 0
        await cache.put("k", "v")
        assert cache.size == 1

    @pytest.mark.asyncio
    async def test_delete(self):
        cache = _MemoryCache()
        await cache.put("k", "v")
        assert await cache.delete("k") is True
        assert await cache.get("k") is None

    @pytest.mark.asyncio
    async def test_delete_nonexistent(self):
        cache = _MemoryCache()
        assert await cache.delete("nope") is False

    @pytest.mark.asyncio
    async def test_clear(self):
        cache = _MemoryCache()
        await cache.put("a", 1)
        await cache.put("b", 2)
        count = await cache.clear()
        assert count == 2
        assert cache.size == 0

    @pytest.mark.asyncio
    async def test_evict_expired(self):
        cache = _MemoryCache(default_ttl=0.0)
        await cache.put("a", 1)
        await cache.put("b", 2)
        await asyncio.sleep(0.01)
        evicted = await cache.evict_expired()
        assert evicted == 2

    @pytest.mark.asyncio
    async def test_hit_rate(self):
        cache = _MemoryCache()
        await cache.put("k", "v")
        await cache.get("k")  # hit
        await cache.get("miss")  # miss
        assert 0.0 < cache.hit_rate < 1.0

    @pytest.mark.asyncio
    async def test_move_to_end_on_access(self):
        cache = _MemoryCache(max_size=3)
        await cache.put("a", 1)
        await cache.put("b", 2)
        await cache.put("c", 3)
        await cache.get("a")  # promote a to end
        await cache.put("d", 4)  # should evict b, not a
        assert (await cache.get("a")).value == 1
        assert await cache.get("b") is None


# ═══════════════════════════════════════════════════════════════════════════
# L2 Disk Cache
# ═══════════════════════════════════════════════════════════════════════════

class TestDiskCache:
    @pytest.mark.asyncio
    async def test_put_and_get(self, tmp_cache_dir):
        cache = _DiskCache(cache_dir=tmp_cache_dir, default_ttl=60.0)
        await cache.put("dk1", {"data": "disk_value"})
        entry = await cache.get("dk1")
        assert entry is not None
        assert entry.value == {"data": "disk_value"}

    @pytest.mark.asyncio
    async def test_miss_returns_none(self, tmp_cache_dir):
        cache = _DiskCache(cache_dir=tmp_cache_dir)
        entry = await cache.get("nokey")
        assert entry is None

    @pytest.mark.asyncio
    async def test_delete(self, tmp_cache_dir):
        cache = _DiskCache(cache_dir=tmp_cache_dir)
        await cache.put("dk_del", "val")
        deleted = await cache.delete("dk_del")
        assert deleted is True
        assert await cache.get("dk_del") is None

    @pytest.mark.asyncio
    async def test_ttl_expiry(self, tmp_cache_dir):
        cache = _DiskCache(cache_dir=tmp_cache_dir, default_ttl=0.0)
        await cache.put("dk_ttl", "val")
        await asyncio.sleep(0.01)
        entry = await cache.get("dk_ttl")
        assert entry is None


# ═══════════════════════════════════════════════════════════════════════════
# CacheManager (L1 + L2)
# ═══════════════════════════════════════════════════════════════════════════

class TestCacheManager:
    @pytest.mark.asyncio
    async def test_put_and_get(self, tmp_cache_dir):
        cm = CacheManager(cache_dir=tmp_cache_dir, l1_default_ttl=60.0, l2_default_ttl=120.0)
        await cm.put("cm_key", {"result": "ok"})
        val = await cm.get("cm_key")
        assert val == {"result": "ok"}

    @pytest.mark.asyncio
    async def test_miss(self, tmp_cache_dir):
        cm = CacheManager(cache_dir=tmp_cache_dir)
        val = await cm.get("nowhere")
        assert val is None

    @pytest.mark.asyncio
    async def test_l2_promotion_on_l1_miss(self, tmp_cache_dir):
        cm = CacheManager(cache_dir=tmp_cache_dir, l1_default_ttl=0.0, l2_default_ttl=120.0)
        await cm.put("promo", "data", l1_ttl=0.0, l2_ttl=120.0)
        await asyncio.sleep(0.01)  # L1 expires
        val = await cm.get("promo")
        # Should fall through to L2 and promote back
        assert val == "data"

    @pytest.mark.asyncio
    async def test_disabled_cache(self, tmp_cache_dir):
        cm = CacheManager(cache_dir=tmp_cache_dir, enabled=False)
        await cm.put("k", "v")
        val = await cm.get("k")
        assert val is None
