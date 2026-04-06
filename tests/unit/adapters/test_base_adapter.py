"""
Tests for rareoncograph.adapters.base — lifecycle, rate limiting, retry, circuit breaker.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch, PropertyMock

import httpx
import pytest

from rareoncograph.adapters.base import BaseAdapter
from rareoncograph.adapters.rate_limiter import TokenBucketRateLimiter
from rareoncograph.adapters.retry import CircuitBreaker, CircuitState
from rareoncograph.constants import DataSource
from rareoncograph.exceptions import (
    APIConnectionError,
    APIRateLimitError,
    APIResponseError,
)


# ── Concrete test adapter ─────────────────────────────────────────────────

class _TestAdapter(BaseAdapter):
    """Minimal concrete adapter for testing BaseAdapter."""

    @property
    def source(self) -> DataSource:
        return DataSource.GDC

    @property
    def base_url(self) -> str:
        return "https://api.test.example.com"

    async def connect(self) -> None:
        self._connected = True

    async def disconnect(self) -> None:
        await self._close_client()
        self._connected = False

    async def health_check(self) -> bool:
        return getattr(self, "_connected", False)


# ═══════════════════════════════════════════════════════════════════════════
# Lifecycle
# ═══════════════════════════════════════════════════════════════════════════

class TestBaseAdapterLifecycle:
    @pytest.mark.asyncio
    async def test_connect_sets_state(self):
        adapter = _TestAdapter()
        await adapter.connect()
        assert adapter._connected is True

    @pytest.mark.asyncio
    async def test_disconnect_clears_state(self):
        adapter = _TestAdapter()
        await adapter.connect()
        await adapter.disconnect()
        assert adapter._connected is False

    @pytest.mark.asyncio
    async def test_health_check_before_connect(self):
        adapter = _TestAdapter()
        assert await adapter.health_check() is False

    @pytest.mark.asyncio
    async def test_health_check_after_connect(self):
        adapter = _TestAdapter()
        await adapter.connect()
        assert await adapter.health_check() is True

    def test_source_property(self):
        adapter = _TestAdapter()
        assert adapter.source == DataSource.GDC

    def test_base_url_property(self):
        adapter = _TestAdapter()
        assert "api.test.example.com" in adapter.base_url


# ═══════════════════════════════════════════════════════════════════════════
# HTTP Client
# ═══════════════════════════════════════════════════════════════════════════

class TestBaseAdapterHTTPClient:
    @pytest.mark.asyncio
    async def test_ensure_client_creates_httpx(self):
        adapter = _TestAdapter()
        client = await adapter._ensure_client()
        assert isinstance(client, httpx.AsyncClient)
        await adapter.disconnect()

    @pytest.mark.asyncio
    async def test_ensure_client_reuses(self):
        adapter = _TestAdapter()
        c1 = await adapter._ensure_client()
        c2 = await adapter._ensure_client()
        assert c1 is c2
        await adapter.disconnect()

    @pytest.mark.asyncio
    async def test_close_client(self):
        adapter = _TestAdapter()
        await adapter._ensure_client()
        await adapter._close_client()
        assert adapter._client is None


# ═══════════════════════════════════════════════════════════════════════════
# Rate Limiting integration
# ═══════════════════════════════════════════════════════════════════════════

class TestBaseAdapterRateLimiting:
    def test_adapter_has_rate_limiter(self):
        adapter = _TestAdapter(rate_limit=5.0, rate_capacity=10.0)
        assert isinstance(adapter._rate_limiter, TokenBucketRateLimiter)

    @pytest.mark.asyncio
    async def test_request_calls_rate_limiter(self):
        adapter = _TestAdapter()
        await adapter.connect()

        with patch.object(adapter._rate_limiter, "acquire", new_callable=AsyncMock, return_value=0.0) as mock_acq:
            with patch.object(adapter, "_ensure_client") as mock_client:
                mock_resp = MagicMock(spec=httpx.Response)
                mock_resp.status_code = 200
                mock_resp.json.return_value = {"data": []}
                mock_resp.headers = {}

                client_instance = AsyncMock()
                client_instance.request.return_value = mock_resp
                mock_client.return_value = client_instance

                with patch.object(adapter._retry_policy, "execute", new_callable=AsyncMock) as mock_retry:
                    mock_retry.side_effect = lambda fn: fn()
                    result = await adapter._request("GET", "/test")

                mock_acq.assert_called_once()

        await adapter.disconnect()


# ═══════════════════════════════════════════════════════════════════════════
# Circuit Breaker integration
# ═══════════════════════════════════════════════════════════════════════════

class TestBaseAdapterCircuitBreaker:
    def test_adapter_has_circuit_breaker(self):
        adapter = _TestAdapter(circuit_failure_threshold=3, circuit_recovery_timeout=10.0)
        assert isinstance(adapter._circuit_breaker, CircuitBreaker)

    def test_circuit_starts_closed(self):
        adapter = _TestAdapter()
        assert adapter._circuit_breaker.state == CircuitState.CLOSED

    @pytest.mark.asyncio
    async def test_circuit_opens_after_failures(self):
        adapter = _TestAdapter(circuit_failure_threshold=2, circuit_recovery_timeout=60.0)
        cb = adapter._circuit_breaker

        for _ in range(2):
            await cb.record_failure()

        assert cb.state == CircuitState.OPEN

    @pytest.mark.asyncio
    async def test_circuit_allows_when_closed(self):
        adapter = _TestAdapter()
        assert await adapter._circuit_breaker.allow_request() is True


# ═══════════════════════════════════════════════════════════════════════════
# Cache integration
# ═══════════════════════════════════════════════════════════════════════════

class TestBaseAdapterCache:
    def test_adapter_has_cache(self):
        adapter = _TestAdapter(cache_enabled=True)
        assert adapter._cache is not None

    @pytest.mark.asyncio
    async def test_cache_miss_then_hit(self):
        adapter = _TestAdapter()

        # Simulate cache miss
        result = await adapter._cache.get("test_key")
        assert result is None

        # Put into cache
        await adapter._cache.put("test_key", {"data": "value"})

        # Now should hit
        result = await adapter._cache.get("test_key")
        assert result is not None


# ═══════════════════════════════════════════════════════════════════════════
# Response handling
# ═══════════════════════════════════════════════════════════════════════════

class TestBaseAdapterResponseHandling:
    def test_handle_200(self):
        adapter = _TestAdapter()
        resp = MagicMock(spec=httpx.Response)
        resp.status_code = 200
        resp.json.return_value = {"results": []}
        resp.headers = {}
        result = adapter._handle_response(resp)
        assert result == {"results": []}

    def test_handle_429_raises_rate_limit(self):
        adapter = _TestAdapter()
        resp = MagicMock(spec=httpx.Response)
        resp.status_code = 429
        resp.headers = {"Retry-After": "30"}
        resp.text = "Too Many Requests"

        with pytest.raises(APIRateLimitError):
            adapter._handle_response(resp)

    def test_handle_500_raises_response_error(self):
        adapter = _TestAdapter()
        resp = MagicMock(spec=httpx.Response)
        resp.status_code = 500
        resp.headers = {}
        resp.text = "Internal Server Error"

        with pytest.raises(APIResponseError):
            adapter._handle_response(resp)

    def test_handle_404_raises_response_error(self):
        adapter = _TestAdapter()
        resp = MagicMock(spec=httpx.Response)
        resp.status_code = 404
        resp.headers = {}
        resp.text = "Not Found"

        with pytest.raises(APIResponseError):
            adapter._handle_response(resp)
