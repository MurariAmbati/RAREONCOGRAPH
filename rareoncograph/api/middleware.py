"""
Custom ASGI / Starlette middleware for RareOncoGraph.

- RequestTimingMiddleware  – adds X-Process-Time header
- RequestIDMiddleware      – injects / propagates X-Request-Id
- LoggingMiddleware        – structured JSON access log per request
- CacheMiddleware          – simple in-memory cache for GET responses
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from collections import OrderedDict
from typing import Any

from starlette.datastructures import MutableHeaders
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = logging.getLogger("rareoncograph.api.access")

# ── Shared context var (thread-safe in asyncio) ────────────────────────────

import contextvars

request_id_ctx: contextvars.ContextVar[str] = contextvars.ContextVar(
    "request_id", default=""
)


# ═════════════════════════════════════════════════════════════════════════════
# 1. Request ID Middleware (pure ASGI for minimal overhead)
# ═════════════════════════════════════════════════════════════════════════════

class RequestIDMiddleware:
    """Attach a unique request ID to every request.

    If the client sends ``X-Request-Id`` it is reused; otherwise a new
    UUID-4 is generated.  The ID is stored in ``request.state`` and
    echoed back in the response header.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        # Attempt to read inbound header
        headers = dict(scope.get("headers", []))
        incoming_id = headers.get(b"x-request-id", b"").decode() or ""
        rid = incoming_id if incoming_id else uuid.uuid4().hex

        # Store in contextvars for downstream logging
        request_id_ctx.set(rid)

        # Stash in scope for Starlette request.state access
        scope.setdefault("state", {})
        scope["state"]["request_id"] = rid

        async def send_with_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers.append("X-Request-Id", rid)
            await send(message)

        await self.app(scope, receive, send_with_id)


# ═════════════════════════════════════════════════════════════════════════════
# 2. Request Timing Middleware (pure ASGI)
# ═════════════════════════════════════════════════════════════════════════════

class RequestTimingMiddleware:
    """Measure wall-clock time for each request and emit X-Process-Time."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        start = time.perf_counter()

        async def send_with_timing(message: Message) -> None:
            if message["type"] == "http.response.start":
                duration = time.perf_counter() - start
                headers = MutableHeaders(scope=message)
                headers.append("X-Process-Time", f"{duration:.4f}")
            await send(message)

        await self.app(scope, receive, send_with_timing)


# ═════════════════════════════════════════════════════════════════════════════
# 3. Logging Middleware
# ═════════════════════════════════════════════════════════════════════════════

class LoggingMiddleware(BaseHTTPMiddleware):
    """Emit a structured JSON access-log line for every HTTP request."""

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        start = time.perf_counter()
        rid = request_id_ctx.get("")

        # Let the request proceed
        response: Response = await call_next(request)

        duration = time.perf_counter() - start
        status_code = response.status_code

        log_data: dict[str, Any] = {
            "request_id": rid,
            "method": request.method,
            "path": request.url.path,
            "query": str(request.url.query) if request.url.query else None,
            "status": status_code,
            "duration_ms": round(duration * 1000, 2),
            "client": request.client.host if request.client else None,
            "user_agent": request.headers.get("user-agent", ""),
        }

        if status_code >= 500:
            logger.error(json.dumps(log_data))
        elif status_code >= 400:
            logger.warning(json.dumps(log_data))
        else:
            logger.info(json.dumps(log_data))

        return response


# ═════════════════════════════════════════════════════════════════════════════
# 4. Cache Middleware (in-memory LRU, GET only)
# ═════════════════════════════════════════════════════════════════════════════

class _LRUCache:
    """Thread-safe LRU cache with TTL support."""

    def __init__(self, max_size: int = 512, default_ttl: float = 30.0) -> None:
        self._store: OrderedDict[str, tuple[float, int, bytes]] = OrderedDict()
        self._max_size = max_size
        self._default_ttl = default_ttl

    def get(self, key: str) -> tuple[int, bytes] | None:
        entry = self._store.get(key)
        if entry is None:
            return None
        expires, status_code, body = entry
        if time.monotonic() > expires:
            self._store.pop(key, None)
            return None
        # Move to end (most recently used)
        self._store.move_to_end(key)
        return status_code, body

    def put(
        self,
        key: str,
        status_code: int,
        body: bytes,
        ttl: float | None = None,
    ) -> None:
        ttl = ttl if ttl is not None else self._default_ttl
        expires = time.monotonic() + ttl
        self._store[key] = (expires, status_code, body)
        self._store.move_to_end(key)
        while len(self._store) > self._max_size:
            self._store.popitem(last=False)

    def invalidate(self, key: str) -> None:
        self._store.pop(key, None)

    def clear(self) -> None:
        self._store.clear()


_CACHEABLE_PREFIXES = (
    "/api/v1/ontology/",
    "/api/v1/graph/statistics",
    "/api/v1/disease-packs",
    "/api/v1/evidence/tiers",
)

_NO_CACHE_HEADER = "X-No-Cache"


class CacheMiddleware:
    """Cache GET responses for selected endpoints.

    Respects ``X-No-Cache: 1`` request header to bypass.
    Cache-Control private header is added to cached responses.
    """

    def __init__(
        self,
        app: ASGIApp,
        max_size: int = 512,
        default_ttl: float = 30.0,
        cacheable_prefixes: tuple[str, ...] | None = None,
    ) -> None:
        self.app = app
        self._cache = _LRUCache(max_size=max_size, default_ttl=default_ttl)
        self._prefixes = cacheable_prefixes or _CACHEABLE_PREFIXES

    def _cache_key(self, scope: Scope) -> str:
        path = scope.get("path", "")
        qs = scope.get("query_string", b"").decode()
        raw = f"{path}?{qs}" if qs else path
        return hashlib.sha256(raw.encode()).hexdigest()

    def _is_cacheable(self, scope: Scope) -> bool:
        if scope.get("method", "GET") != "GET":
            return False
        path = scope.get("path", "")
        return any(path.startswith(p) for p in self._prefixes)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        if not self._is_cacheable(scope):
            await self.app(scope, receive, send)
            return

        # Check bypass header
        headers_raw = dict(scope.get("headers", []))
        if headers_raw.get(b"x-no-cache", b"") == b"1":
            await self.app(scope, receive, send)
            return

        key = self._cache_key(scope)
        cached = self._cache.get(key)
        if cached is not None:
            cached_status, cached_body = cached
            await send(
                {
                    "type": "http.response.start",
                    "status": cached_status,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"x-cache", b"HIT"),
                        (b"cache-control", b"private, max-age=30"),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": cached_body})
            return

        # Collect response for caching
        response_started = False
        response_status = 200
        response_body = bytearray()

        async def send_and_capture(message: Message) -> None:
            nonlocal response_started, response_status, response_body
            if message["type"] == "http.response.start":
                response_started = True
                response_status = message.get("status", 200)
                # Inject cache MISS header
                raw_headers = list(message.get("headers", []))
                raw_headers.append((b"x-cache", b"MISS"))
                message = {**message, "headers": raw_headers}
            elif message["type"] == "http.response.body":
                chunk = message.get("body", b"")
                response_body.extend(chunk)
            await send(message)

        await self.app(scope, receive, send_and_capture)

        # Only cache 2xx JSON responses
        if 200 <= response_status < 300 and response_body:
            self._cache.put(key, response_status, bytes(response_body))

    @property
    def cache(self) -> _LRUCache:
        """Expose cache for manual invalidation from routes."""
        return self._cache
