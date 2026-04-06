"""
Pagination utilities for the RareOncoGraph API.

Provides offset-based and cursor-based pagination with consistent
response wrapping for all list endpoints.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
from datetime import datetime
from enum import Enum
from typing import Any, Generic, Optional, TypeVar

from pydantic import BaseModel, ConfigDict, Field, field_validator

T = TypeVar("T")

# Shared secret for cursor HMAC — derived from settings at runtime if needed
_CURSOR_SECRET = b"rareoncograph-cursor-v1"


# ── Sort order ──────────────────────────────────────────────────────────────

class SortOrder(str, Enum):
    ASC = "asc"
    DESC = "desc"


# ── Offset-based pagination ────────────────────────────────────────────────

class PaginationParams(BaseModel):
    """Standard offset-based pagination parameters."""

    model_config = ConfigDict(frozen=True)

    page: int = Field(default=1, ge=1, description="1-indexed page number")
    size: int = Field(default=20, ge=1, le=200, description="Items per page")
    sort: str = Field(default="created_at", description="Field to sort by")
    order: SortOrder = Field(default=SortOrder.DESC, description="Sort direction")

    @property
    def offset(self) -> int:
        return (self.page - 1) * self.size

    @property
    def limit(self) -> int:
        return self.size

    def sql_order(self) -> str:
        """Return SQL-safe ORDER BY clause fragment (field already validated)."""
        return f"{self.sort} {self.order.value}"


class PageMeta(BaseModel):
    """Metadata describing the current page."""

    page: int
    size: int
    total_items: int
    total_pages: int
    has_next: bool
    has_prev: bool

    @classmethod
    def from_params(cls, params: PaginationParams, total_items: int) -> PageMeta:
        total_pages = max(1, -(-total_items // params.size))  # ceiling division
        return cls(
            page=params.page,
            size=params.size,
            total_items=total_items,
            total_pages=total_pages,
            has_next=params.page < total_pages,
            has_prev=params.page > 1,
        )


class PaginatedResponse(BaseModel, Generic[T]):
    """Generic paginated response wrapper."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    items: list[T]
    meta: PageMeta

    @classmethod
    def build(
        cls,
        items: list[T],
        total_items: int,
        params: PaginationParams,
    ) -> PaginatedResponse[T]:
        return cls(
            items=items,
            meta=PageMeta.from_params(params, total_items),
        )

    @classmethod
    def empty(cls, params: PaginationParams) -> PaginatedResponse[T]:
        return cls.build(items=[], total_items=0, params=params)


# ── Cursor-based pagination ────────────────────────────────────────────────

class CursorParams(BaseModel):
    """Cursor-based pagination for large or real-time result sets."""

    model_config = ConfigDict(frozen=True)

    cursor: Optional[str] = Field(
        default=None,
        description="Opaque cursor from previous response",
    )
    limit: int = Field(default=50, ge=1, le=500, description="Max items to return")
    direction: SortOrder = Field(default=SortOrder.DESC)

    @field_validator("cursor")
    @classmethod
    def validate_cursor(cls, v: Optional[str]) -> Optional[str]:
        if v is not None:
            try:
                _decode_cursor(v)
            except Exception:
                raise ValueError("Invalid cursor format")
        return v


class CursorMeta(BaseModel):
    """Metadata for cursor-based pagination."""

    next_cursor: Optional[str] = None
    prev_cursor: Optional[str] = None
    has_more: bool = False
    returned_count: int = 0


class CursorPaginatedResponse(BaseModel, Generic[T]):
    """Cursor-based paginated response."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    items: list[T]
    cursor_meta: CursorMeta


# ── Cursor encoding helpers ────────────────────────────────────────────────

def encode_cursor(
    sort_field: str,
    sort_value: Any,
    record_id: str,
) -> str:
    """Encode pagination state into an opaque, HMAC-signed cursor string."""
    payload = json.dumps(
        {
            "f": sort_field,
            "v": str(sort_value),
            "id": record_id,
            "ts": datetime.utcnow().isoformat(),
        },
        separators=(",", ":"),
    )
    raw = base64.urlsafe_b64encode(payload.encode()).decode()
    sig = _sign_cursor(raw)
    return f"{raw}.{sig}"


def _decode_cursor(cursor: str) -> dict[str, str]:
    """Decode and verify a cursor string."""
    parts = cursor.rsplit(".", 1)
    if len(parts) != 2:
        raise ValueError("Malformed cursor")
    raw, sig = parts
    if not hmac.compare_digest(sig, _sign_cursor(raw)):
        raise ValueError("Cursor signature mismatch")
    payload = base64.urlsafe_b64decode(raw.encode()).decode()
    return json.loads(payload)


def decode_cursor(cursor: str) -> dict[str, str]:
    """Public interface for cursor decoding."""
    return _decode_cursor(cursor)


def _sign_cursor(data: str) -> str:
    """HMAC-SHA256 signature for cursor integrity."""
    return hmac.new(_CURSOR_SECRET, data.encode(), hashlib.sha256).hexdigest()[:16]


def build_cursor_response(
    items: list[T],
    sort_field: str,
    get_sort_value: Any,
    get_id: Any,
    has_more: bool,
    prev_cursor: Optional[str] = None,
) -> CursorPaginatedResponse[T]:
    """Build a CursorPaginatedResponse from a list of items."""
    next_cursor = None
    if has_more and items:
        last = items[-1]
        next_cursor = encode_cursor(
            sort_field,
            get_sort_value(last),
            get_id(last),
        )

    return CursorPaginatedResponse(
        items=items,
        cursor_meta=CursorMeta(
            next_cursor=next_cursor,
            prev_cursor=prev_cursor,
            has_more=has_more,
            returned_count=len(items),
        ),
    )
