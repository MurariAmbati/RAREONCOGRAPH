"""
Abstract BaseAdapter class for all external data-source integrations.

Provides:
* Lifecycle management (``connect``, ``disconnect``, ``health_check``)
* Built-in rate limiting via :class:`TokenBucketRateLimiter`
* Built-in multi-tier caching via :class:`CacheManager`
* Built-in retry / circuit-breaker via :class:`RetryPolicy`
* A shared ``httpx.AsyncClient`` with sensible defaults

Every concrete adapter (GDC, cBioPortal, GENIE, …) inherits from
``BaseAdapter`` and only has to implement the abstract hooks.
"""

from __future__ import annotations

import abc
import logging
from pathlib import Path
from typing import Any, Optional

import httpx

from rareoncograph.adapters.cache_manager import CacheManager
from rareoncograph.adapters.rate_limiter import TokenBucketRateLimiter
from rareoncograph.adapters.retry import CircuitBreaker, RetryPolicy
from rareoncograph.constants import DataSource
from rareoncograph.exceptions import (
    APIConnectionError,
    APIRateLimitError,
    APIResponseError,
)

logger = logging.getLogger(__name__)


class BaseAdapter(abc.ABC):
    """Abstract base adapter for all external data sources.

    Subclasses must implement:
        * ``source`` (property) – the :class:`DataSource` enum member.
        * ``base_url`` (property) – root URL of the upstream API.
        * ``connect``  – any one-time async initialisation.
        * ``disconnect`` – teardown / cleanup.
        * ``health_check`` – lightweight probe to verify connectivity.
    """

    def __init__(
        self,
        *,
        rate_limit: float = 10.0,
        rate_capacity: float = 10.0,
        timeout: float = 30.0,
        max_retries: int = 3,
        cache_dir: str | Path = "cache/adapters",
        cache_enabled: bool = True,
        l1_ttl: float = 300.0,
        l2_ttl: float = 3600.0,
        circuit_failure_threshold: int = 5,
        circuit_recovery_timeout: float = 60.0,
    ) -> None:
        # ── Rate limiter ─────────────────────────────────────────────────
        self._rate_limiter = TokenBucketRateLimiter(
            default_capacity=rate_capacity,
            default_rate=rate_limit,
        )

        # ── Cache ────────────────────────────────────────────────────────
        self._cache = CacheManager(
            cache_dir=Path(cache_dir) / self.source.value,
            l1_default_ttl=l1_ttl,
            l2_default_ttl=l2_ttl,
            enabled=cache_enabled,
        )
        self._l1_ttl = l1_ttl
        self._l2_ttl = l2_ttl

        # ── Circuit breaker + retry ──────────────────────────────────────
        self._circuit_breaker = CircuitBreaker(
            failure_threshold=circuit_failure_threshold,
            recovery_timeout=circuit_recovery_timeout,
        )
        self._retry_policy = RetryPolicy(
            max_retries=max_retries,
            circuit_breaker=self._circuit_breaker,
        )

        # ── HTTP client ──────────────────────────────────────────────────
        self._timeout = timeout
        self._client: Optional[httpx.AsyncClient] = None

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @property
    @abc.abstractmethod
    def source(self) -> DataSource:
        """DataSource enumeration member identifying this adapter."""

    @property
    @abc.abstractmethod
    def base_url(self) -> str:
        """Root URL of the upstream REST API."""

    @abc.abstractmethod
    async def connect(self) -> None:
        """Perform one-time async initialisation (open client, auth, etc.)."""

    @abc.abstractmethod
    async def disconnect(self) -> None:
        """Tear down connections and release resources."""

    @abc.abstractmethod
    async def health_check(self) -> bool:
        """Return True if the upstream service is reachable."""

    # ------------------------------------------------------------------
    # HTTP helpers
    # ------------------------------------------------------------------

    async def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=httpx.Timeout(self._timeout, connect=10.0),
                headers={
                    "Accept": "application/json",
                    "User-Agent": "RareOncoGraph/0.1",
                },
                follow_redirects=True,
            )
        return self._client

    async def _close_client(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: Optional[dict[str, Any]] = None,
        json_body: Optional[dict[str, Any]] = None,
        headers: Optional[dict[str, str]] = None,
        cache_key: Optional[str] = None,
    ) -> Any:
        """Execute an HTTP request with rate-limiting, caching, and retries.

        Parameters
        ----------
        method:
            HTTP method (GET, POST, …).
        path:
            URL path relative to ``base_url``.
        params:
            Query-string parameters.
        json_body:
            JSON body for POST/PUT.
        headers:
            Extra headers merged with defaults.
        cache_key:
            If provided and method is GET, results will be cached under this key.
        """
        # Check cache first (only for GET-like reads)
        if cache_key and method.upper() == "GET":
            cached = await self._cache.get(cache_key)
            if cached is not None:
                return cached

        # Rate limiting
        await self._rate_limiter.acquire(self.source.value)

        # Perform request with retry
        async def _do_request() -> Any:
            client = await self._ensure_client()
            response = await client.request(
                method,
                path,
                params=params,
                json=json_body,
                headers=headers,
            )
            return self._handle_response(response)

        result = await self._retry_policy.execute(_do_request)

        # Populate cache on success
        if cache_key:
            await self._cache.put(cache_key, result, l1_ttl=self._l1_ttl, l2_ttl=self._l2_ttl)

        return result

    def _handle_response(self, response: httpx.Response) -> Any:
        """Translate HTTP status codes into domain exceptions or return JSON."""
        if response.status_code == 429:
            retry_after = response.headers.get("Retry-After")
            raise APIRateLimitError(
                source=self.source.value,
                retry_after=float(retry_after) if retry_after else None,
            )

        if response.status_code >= 500:
            raise APIConnectionError(
                f"{self.source.value} server error",
                details={"status": response.status_code, "body": response.text[:500]},
            )

        if response.status_code >= 400:
            raise APIResponseError(
                source=self.source.value,
                status_code=response.status_code,
                body=response.text[:500],
            )

        if not response.content:
            return {}

        return response.json()

    # ------------------------------------------------------------------
    # Lifecycle helpers
    # ------------------------------------------------------------------

    async def __aenter__(self) -> "BaseAdapter":
        await self.connect()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.disconnect()

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def diagnostics(self) -> dict[str, Any]:
        """Return a diagnostics snapshot of rate-limiter, cache, and circuit breaker."""
        return {
            "source": self.source.value,
            "base_url": self.base_url,
            "rate_limiter": self._rate_limiter.stats(),
            "cache": self._cache.stats(),
            "circuit_breaker": self._circuit_breaker.stats(),
        }
