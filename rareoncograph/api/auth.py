"""
API key authentication for RareOncoGraph.

Supports API key via header (X-API-Key) or query parameter (?api_key=…).
Keys are scoped (read / write / admin), support rotation, and carry
per-key rate-limit metadata.

Keys are HMAC-SHA256 based, prefixed with ``rog_`` for easy grep.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import secrets
import time
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Optional

from fastapi import Header, HTTPException, Query, Request, status
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# ── Constants ───────────────────────────────────────────────────────────────

_KEY_PREFIX = "rog_"
_KEY_BYTE_LENGTH = 32
_HMAC_DIGEST = "sha256"

# In production these would live in a database / secrets manager.
# This module keeps an in-process store so the rest of the API layer
# can function without an external dependency.
_KEY_STORE: dict[str, APIKeyRecord] = {}


# ── Enums / Models ─────────────────────────────────────────────────────────

class KeyScope(str, Enum):
    READ = "read"
    WRITE = "write"
    ADMIN = "admin"


_SCOPE_HIERARCHY: dict[KeyScope, set[KeyScope]] = {
    KeyScope.ADMIN: {KeyScope.ADMIN, KeyScope.WRITE, KeyScope.READ},
    KeyScope.WRITE: {KeyScope.WRITE, KeyScope.READ},
    KeyScope.READ: {KeyScope.READ},
}


class APIKeyRecord(BaseModel):
    """Internal representation of an issued API key."""

    key_hash: str
    owner: str
    scopes: list[KeyScope] = Field(default_factory=lambda: [KeyScope.READ])
    rate_limit_per_minute: int = 60
    created_at: datetime = Field(default_factory=datetime.utcnow)
    expires_at: Optional[datetime] = None
    rotated_from: Optional[str] = None
    is_active: bool = True
    last_used: Optional[datetime] = None
    usage_count: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class APIKeyInfo(BaseModel):
    """Public-facing key info (no secrets)."""

    owner: str
    scopes: list[KeyScope]
    rate_limit_per_minute: int
    created_at: datetime
    expires_at: Optional[datetime] = None
    is_active: bool = True


class CurrentUser(BaseModel):
    """Represents the authenticated caller for dependency injection."""

    owner: str
    scopes: list[KeyScope]
    rate_limit_per_minute: int
    key_id: str  # truncated hash for logging

    def has_scope(self, scope: KeyScope) -> bool:
        for s in self.scopes:
            if scope in _SCOPE_HIERARCHY.get(s, set()):
                return True
        return False


# ── Rate-limit tracking (per key, sliding window) ──────────────────────────

class _SlidingWindowCounter:
    """Simple in-memory sliding-window rate limiter per key hash."""

    def __init__(self) -> None:
        self._windows: dict[str, list[float]] = {}

    def is_allowed(self, key_hash: str, limit: int, window_seconds: int = 60) -> bool:
        now = time.monotonic()
        bucket = self._windows.setdefault(key_hash, [])
        # Prune expired entries
        cutoff = now - window_seconds
        bucket[:] = [t for t in bucket if t > cutoff]
        if len(bucket) >= limit:
            return False
        bucket.append(now)
        return True

    def remaining(self, key_hash: str, limit: int, window_seconds: int = 60) -> int:
        now = time.monotonic()
        bucket = self._windows.get(key_hash, [])
        cutoff = now - window_seconds
        active = [t for t in bucket if t > cutoff]
        return max(0, limit - len(active))


_rate_limiter = _SlidingWindowCounter()


# ── Key generation / hashing ────────────────────────────────────────────────

def _hash_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode()).hexdigest()


def generate_api_key(
    owner: str,
    scopes: list[KeyScope] | None = None,
    rate_limit_per_minute: int = 60,
    expires_in_days: int | None = None,
    signing_secret: str = "",
) -> tuple[str, APIKeyRecord]:
    """Generate an HMAC-based API key and register it internally.

    Returns ``(raw_key, record)`` — the raw key is shown once to the
    caller and never stored.
    """
    random_bytes = secrets.token_bytes(_KEY_BYTE_LENGTH)
    if signing_secret:
        sig = hmac.new(
            signing_secret.encode(),
            random_bytes,
            _HMAC_DIGEST,
        ).hexdigest()
    else:
        sig = hashlib.sha256(random_bytes).hexdigest()

    raw_key = f"{_KEY_PREFIX}{sig}"
    key_hash = _hash_key(raw_key)

    expires_at = None
    if expires_in_days is not None:
        expires_at = datetime.utcnow() + timedelta(days=expires_in_days)

    record = APIKeyRecord(
        key_hash=key_hash,
        owner=owner,
        scopes=scopes or [KeyScope.READ],
        rate_limit_per_minute=rate_limit_per_minute,
        expires_at=expires_at,
    )
    _KEY_STORE[key_hash] = record
    logger.info("API key created for owner=%s scopes=%s", owner, record.scopes)
    return raw_key, record


def rotate_api_key(
    old_raw_key: str,
    signing_secret: str = "",
) -> tuple[str, APIKeyRecord]:
    """Rotate an existing key: deactivate old, create new with same scopes."""
    old_hash = _hash_key(old_raw_key)
    old_record = _KEY_STORE.get(old_hash)
    if old_record is None:
        raise ValueError("Key not found")
    old_record.is_active = False

    new_raw, new_record = generate_api_key(
        owner=old_record.owner,
        scopes=old_record.scopes,
        rate_limit_per_minute=old_record.rate_limit_per_minute,
        signing_secret=signing_secret,
    )
    new_record.rotated_from = old_hash[:12]
    return new_raw, new_record


def revoke_api_key(raw_key: str) -> bool:
    key_hash = _hash_key(raw_key)
    record = _KEY_STORE.get(key_hash)
    if record is None:
        return False
    record.is_active = False
    logger.info("API key revoked owner=%s", record.owner)
    return True


def register_key_direct(raw_key: str, record: APIKeyRecord) -> None:
    """Register an externally-created key (e.g. loaded from DB at startup)."""
    key_hash = _hash_key(raw_key)
    record.key_hash = key_hash
    _KEY_STORE[key_hash] = record


# ── Lookup / validation ────────────────────────────────────────────────────

def _lookup_key(raw_key: str) -> APIKeyRecord | None:
    key_hash = _hash_key(raw_key)
    return _KEY_STORE.get(key_hash)


def validate_api_key(raw_key: str) -> CurrentUser:
    """Validate a raw API key and return the authenticated user context.

    Raises ``HTTPException`` on every failure path so callers can use
    this directly in a FastAPI dependency.
    """
    if not raw_key or not raw_key.startswith(_KEY_PREFIX):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key format",
        )

    record = _lookup_key(raw_key)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unknown API key",
        )

    if not record.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API key has been revoked",
        )

    if record.expires_at and datetime.utcnow() > record.expires_at:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API key has expired",
        )

    # Per-key rate limit
    if not _rate_limiter.is_allowed(record.key_hash, record.rate_limit_per_minute):
        remaining = 0
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded for this API key",
            headers={
                "X-RateLimit-Limit": str(record.rate_limit_per_minute),
                "X-RateLimit-Remaining": str(remaining),
                "Retry-After": "60",
            },
        )

    record.last_used = datetime.utcnow()
    record.usage_count += 1

    return CurrentUser(
        owner=record.owner,
        scopes=record.scopes,
        rate_limit_per_minute=record.rate_limit_per_minute,
        key_id=record.key_hash[:12],
    )


# ── FastAPI dependency ──────────────────────────────────────────────────────

async def get_current_user(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    api_key: str | None = Query(default=None, alias="api_key"),
) -> CurrentUser:
    """FastAPI dependency that resolves the current user from an API key.

    The key can be provided via the ``X-API-Key`` header **or** the
    ``api_key`` query parameter (header takes precedence).
    """
    raw_key = x_api_key or api_key
    if raw_key is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API key required (X-API-Key header or api_key query param)",
        )
    return validate_api_key(raw_key)


def require_scope(scope: KeyScope):
    """Returns a dependency that checks the caller has *scope*."""

    async def _checker(user: CurrentUser = None) -> CurrentUser:
        # user is injected manually via Depends chain in routes
        if user is None:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED)
        if not user.has_scope(scope):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Scope '{scope.value}' required",
            )
        return user

    return _checker


# ── Bootstrap: ensure a default dev key exists ──────────────────────────────

def ensure_default_dev_key(signing_secret: str = "") -> str:
    """Create a default admin key for development if the store is empty."""
    if _KEY_STORE:
        return ""
    raw, _ = generate_api_key(
        owner="dev-admin",
        scopes=[KeyScope.ADMIN],
        rate_limit_per_minute=300,
        signing_secret=signing_secret,
    )
    logger.warning("Default dev API key created: %s", raw)
    return raw
