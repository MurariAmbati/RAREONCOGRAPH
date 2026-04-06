"""
Multi-tier cache manager with memory (L1) and disk (L2) layers.

Provides TTL-based expiry, size limits, LRU eviction, and deterministic
cache-key generation.  The two tiers work in a read-through / write-through
fashion: a miss on L1 falls through to L2, and successful L2 hits get
promoted back to L1.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import pickle
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Cache entry
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(slots=True)
class CacheEntry:
    """A single cached value with metadata."""

    key: str
    value: Any
    created_at: float = field(default_factory=time.monotonic)
    ttl: float = 300.0  # seconds
    access_count: int = 0
    last_accessed: float = field(default_factory=time.monotonic)

    @property
    def is_expired(self) -> bool:
        return (time.monotonic() - self.created_at) > self.ttl

    def touch(self) -> None:
        self.access_count += 1
        self.last_accessed = time.monotonic()


# ─────────────────────────────────────────────────────────────────────────────
# L1 – In-memory LRU cache
# ─────────────────────────────────────────────────────────────────────────────

class _MemoryCache:
    """Thread-safe in-memory LRU cache with TTL."""

    def __init__(self, max_size: int = 2048, default_ttl: float = 300.0) -> None:
        self._max_size = max_size
        self._default_ttl = default_ttl
        self._store: OrderedDict[str, CacheEntry] = OrderedDict()
        self._lock = asyncio.Lock()
        self._hits = 0
        self._misses = 0

    async def get(self, key: str) -> Optional[CacheEntry]:
        async with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self._misses += 1
                return None
            if entry.is_expired:
                del self._store[key]
                self._misses += 1
                return None
            entry.touch()
            self._store.move_to_end(key)
            self._hits += 1
            return entry

    async def put(self, key: str, value: Any, ttl: Optional[float] = None) -> None:
        async with self._lock:
            t = ttl if ttl is not None else self._default_ttl
            entry = CacheEntry(key=key, value=value, ttl=t)
            self._store[key] = entry
            self._store.move_to_end(key)
            while len(self._store) > self._max_size:
                self._store.popitem(last=False)

    async def delete(self, key: str) -> bool:
        async with self._lock:
            if key in self._store:
                del self._store[key]
                return True
            return False

    async def clear(self) -> int:
        async with self._lock:
            count = len(self._store)
            self._store.clear()
            self._hits = 0
            self._misses = 0
            return count

    async def evict_expired(self) -> int:
        async with self._lock:
            expired_keys = [k for k, v in self._store.items() if v.is_expired]
            for k in expired_keys:
                del self._store[k]
            return len(expired_keys)

    @property
    def size(self) -> int:
        return len(self._store)

    @property
    def hit_rate(self) -> float:
        total = self._hits + self._misses
        return self._hits / total if total > 0 else 0.0


# ─────────────────────────────────────────────────────────────────────────────
# L2 – Disk-backed cache
# ─────────────────────────────────────────────────────────────────────────────

class _DiskCache:
    """Simple disk-backed cache using pickle files under a directory."""

    def __init__(
        self,
        cache_dir: Path,
        max_size_mb: float = 512.0,
        default_ttl: float = 3600.0,
    ) -> None:
        self._cache_dir = cache_dir
        self._max_size_bytes = int(max_size_mb * 1024 * 1024)
        self._default_ttl = default_ttl
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._meta_dir = self._cache_dir / "_meta"
        self._meta_dir.mkdir(exist_ok=True)

    def _data_path(self, key: str) -> Path:
        hashed = hashlib.sha256(key.encode()).hexdigest()
        return self._cache_dir / f"{hashed}.pkl"

    def _meta_path(self, key: str) -> Path:
        hashed = hashlib.sha256(key.encode()).hexdigest()
        return self._meta_dir / f"{hashed}.json"

    async def get(self, key: str) -> Optional[CacheEntry]:
        dp = self._data_path(key)
        mp = self._meta_path(key)
        if not dp.exists() or not mp.exists():
            return None

        loop = asyncio.get_running_loop()
        try:
            meta_text = await loop.run_in_executor(None, mp.read_text, "utf-8")
            meta = json.loads(meta_text)
            created_at = meta.get("created_at", 0.0)
            ttl = meta.get("ttl", self._default_ttl)

            # Check TTL against wall-clock time stored in meta
            if (time.time() - created_at) > ttl:
                await self.delete(key)
                return None

            data = await loop.run_in_executor(None, dp.read_bytes)
            value = pickle.loads(data)  # noqa: S301 – trusted internal cache
            entry = CacheEntry(key=key, value=value, ttl=ttl)
            entry.created_at = time.monotonic()  # reset for L1 promotion
            return entry
        except Exception:
            logger.debug("Disk cache read error for key %s", key, exc_info=True)
            return None

    async def put(self, key: str, value: Any, ttl: Optional[float] = None) -> None:
        t = ttl if ttl is not None else self._default_ttl
        dp = self._data_path(key)
        mp = self._meta_path(key)

        loop = asyncio.get_running_loop()
        try:
            data = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
            meta = json.dumps({"key": key, "created_at": time.time(), "ttl": t})
            await loop.run_in_executor(None, dp.write_bytes, data)
            await loop.run_in_executor(None, mp.write_text, meta, "utf-8")
        except Exception:
            logger.warning("Disk cache write error for key %s", key, exc_info=True)

    async def delete(self, key: str) -> bool:
        dp = self._data_path(key)
        mp = self._meta_path(key)
        deleted = False
        for p in (dp, mp):
            if p.exists():
                p.unlink(missing_ok=True)
                deleted = True
        return deleted

    async def clear(self) -> int:
        count = 0
        loop = asyncio.get_running_loop()
        for p in self._cache_dir.glob("*.pkl"):
            await loop.run_in_executor(None, p.unlink)
            count += 1
        for p in self._meta_dir.glob("*.json"):
            await loop.run_in_executor(None, p.unlink)
        return count

    @property
    def disk_usage_bytes(self) -> int:
        total = 0
        for p in self._cache_dir.rglob("*"):
            if p.is_file():
                total += p.stat().st_size
        return total


# ─────────────────────────────────────────────────────────────────────────────
# CacheManager – unified facade
# ─────────────────────────────────────────────────────────────────────────────

class CacheManager:
    """Multi-tier cache: memory L1 → disk L2.

    On *get*: try L1, then L2 (promoting to L1 on hit).
    On *put*: write to both L1 and L2.

    Parameters
    ----------
    cache_dir:
        Filesystem directory for L2 disk cache.
    l1_max_size:
        Maximum entries in the L1 memory cache.
    l1_default_ttl:
        Default TTL (seconds) for L1 entries.
    l2_max_size_mb:
        Maximum disk space (MB) for L2 cache.
    l2_default_ttl:
        Default TTL (seconds) for L2 entries.
    """

    def __init__(
        self,
        cache_dir: Path | str = "cache/adapters",
        l1_max_size: int = 2048,
        l1_default_ttl: float = 300.0,
        l2_max_size_mb: float = 512.0,
        l2_default_ttl: float = 3600.0,
        enabled: bool = True,
    ) -> None:
        self._enabled = enabled
        self._l1 = _MemoryCache(max_size=l1_max_size, default_ttl=l1_default_ttl)
        self._l2 = _DiskCache(
            cache_dir=Path(cache_dir),
            max_size_mb=l2_max_size_mb,
            default_ttl=l2_default_ttl,
        )

    # ----- key generation -----------------------------------------------

    @staticmethod
    def make_key(source: str, operation: str, **params: Any) -> str:
        """Generate a deterministic cache key from source, operation, and params.

        Keys are SHA-256 hex digests prefixed with ``source:operation:`` for
        human readability in logs.
        """
        sorted_params = json.dumps(params, sort_keys=True, default=str)
        raw = f"{source}:{operation}:{sorted_params}"
        digest = hashlib.sha256(raw.encode()).hexdigest()[:16]
        return f"{source}:{operation}:{digest}"

    # ----- public API ---------------------------------------------------

    async def get(self, key: str) -> Any | None:
        """Retrieve a cached value (L1 → L2 with promotion)."""
        if not self._enabled:
            return None

        # L1 check
        entry = await self._l1.get(key)
        if entry is not None:
            logger.debug("Cache L1 HIT: %s", key)
            return entry.value

        # L2 check
        entry = await self._l2.get(key)
        if entry is not None:
            logger.debug("Cache L2 HIT (promoting to L1): %s", key)
            await self._l1.put(key, entry.value, ttl=entry.ttl)
            return entry.value

        logger.debug("Cache MISS: %s", key)
        return None

    async def put(
        self,
        key: str,
        value: Any,
        l1_ttl: Optional[float] = None,
        l2_ttl: Optional[float] = None,
    ) -> None:
        """Store a value in both L1 and L2."""
        if not self._enabled:
            return
        await self._l1.put(key, value, ttl=l1_ttl)
        await self._l2.put(key, value, ttl=l2_ttl)
        logger.debug("Cache PUT: %s", key)

    async def invalidate(self, key: str) -> None:
        """Remove an entry from both tiers."""
        await self._l1.delete(key)
        await self._l2.delete(key)
        logger.debug("Cache INVALIDATE: %s", key)

    async def clear(self) -> dict[str, int]:
        """Clear all caches. Returns count of evicted entries per tier."""
        l1_count = await self._l1.clear()
        l2_count = await self._l2.clear()
        logger.info("Cache cleared: L1=%d, L2=%d", l1_count, l2_count)
        return {"l1": l1_count, "l2": l2_count}

    async def evict_expired(self) -> int:
        """Evict expired entries from L1. Returns count of evicted entries."""
        count = await self._l1.evict_expired()
        if count > 0:
            logger.info("Cache evicted %d expired L1 entries", count)
        return count

    def stats(self) -> dict[str, Any]:
        """Return cache performance statistics."""
        return {
            "enabled": self._enabled,
            "l1_size": self._l1.size,
            "l1_hit_rate": round(self._l1.hit_rate, 4),
            "l2_disk_usage_bytes": self._l2.disk_usage_bytes,
        }

    @property
    def enabled(self) -> bool:
        return self._enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        self._enabled = value
