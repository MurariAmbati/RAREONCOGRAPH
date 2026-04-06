"""
OncoTree cache management.

Handles local caching of OncoTree API responses with TTL-based invalidation,
version-aware cache keys, and atomic file writes to prevent corruption.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

DEFAULT_TTL_SECONDS = 7 * 24 * 3600  # 1 week


class OncoTreeCache:
    """File-based cache for OncoTree data with TTL management.

    Stores OncoTree API responses as JSON files keyed by version identifier.
    Each cached entry includes a timestamp to support TTL-based invalidation.
    """

    def __init__(
        self,
        cache_dir: Path,
        ttl_seconds: int = DEFAULT_TTL_SECONDS,
    ) -> None:
        self._cache_dir = cache_dir
        self._ttl = ttl_seconds
        self._cache_dir.mkdir(parents=True, exist_ok=True)

    def get(self, version: str) -> Optional[list[dict[str, Any]]]:
        """Retrieve cached data for a version, or None if expired/missing."""
        cache_file = self._cache_path(version)
        if not cache_file.exists():
            return None

        try:
            raw = json.loads(cache_file.read_text(encoding="utf-8"))
            cached_at = raw.get("_cached_at", 0)
            if time.time() - cached_at > self._ttl:
                logger.info("Cache expired for OncoTree version %s", version)
                cache_file.unlink(missing_ok=True)
                return None
            logger.debug("Cache hit for OncoTree version %s", version)
            return raw.get("data", [])
        except (json.JSONDecodeError, KeyError) as exc:
            logger.warning("Corrupt cache file %s: %s", cache_file, exc)
            cache_file.unlink(missing_ok=True)
            return None

    def put(self, version: str, data: list[dict[str, Any]]) -> None:
        """Store data in cache for a version. Uses atomic write."""
        cache_file = self._cache_path(version)
        tmp_file = cache_file.with_suffix(".tmp")
        payload = {
            "_cached_at": time.time(),
            "_version": version,
            "data": data,
        }
        try:
            tmp_file.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            tmp_file.replace(cache_file)
            logger.debug("Cached OncoTree version %s (%d entries)", version, len(data))
        except OSError as exc:
            logger.error("Failed to write cache: %s", exc)
            tmp_file.unlink(missing_ok=True)

    def invalidate(self, version: str) -> None:
        """Remove cached data for a specific version."""
        cache_file = self._cache_path(version)
        cache_file.unlink(missing_ok=True)

    def invalidate_all(self) -> None:
        """Remove all cached OncoTree data."""
        for f in self._cache_dir.glob("oncotree_*.json"):
            f.unlink(missing_ok=True)

    def list_cached_versions(self) -> list[str]:
        """Return list of cached version IDs."""
        versions = []
        for f in self._cache_dir.glob("oncotree_*.json"):
            name = f.stem.replace("oncotree_", "")
            versions.append(name)
        return versions

    def _cache_path(self, version: str) -> Path:
        safe_version = hashlib.sha256(version.encode()).hexdigest()[:16]
        return self._cache_dir / f"oncotree_{safe_version}.json"
