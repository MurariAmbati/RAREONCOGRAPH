"""
Retry logic with exponential backoff, jitter, and circuit breaker pattern.

Provides two main components:

* **RetryPolicy** – configurable retry decorator / context-manager that applies
  exponential back-off with optional full-jitter and respects a per-source
  circuit breaker.
* **CircuitBreaker** – tracks consecutive failures and opens the circuit to
  prevent cascading requests against an unhealthy service.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import random
import time
from dataclasses import dataclass, field
from enum import Enum, unique
from typing import Any, Callable, Optional, Sequence, Type, TypeVar

from rareoncograph.exceptions import (
    AdapterError,
    APIConnectionError,
    APIRateLimitError,
    SourceUnavailableError,
)

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])


# ─────────────────────────────────────────────────────────────────────────────
# Circuit Breaker
# ─────────────────────────────────────────────────────────────────────────────

@unique
class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class CircuitBreaker:
    """Per-source circuit breaker.

    * **CLOSED** – requests flow through; failures are counted.
    * **OPEN** – requests are rejected immediately for ``recovery_timeout`` seconds.
    * **HALF_OPEN** – a single probe request is allowed; success resets the
      breaker, failure re-opens it.

    Parameters
    ----------
    failure_threshold:
        Consecutive failures before the circuit opens.
    recovery_timeout:
        Seconds to wait in OPEN state before transitioning to HALF_OPEN.
    success_threshold:
        Consecutive successes in HALF_OPEN state before returning to CLOSED.
    """

    failure_threshold: int = 5
    recovery_timeout: float = 60.0
    success_threshold: int = 2

    _state: CircuitState = field(default=CircuitState.CLOSED, init=False)
    _failure_count: int = field(default=0, init=False)
    _success_count: int = field(default=0, init=False)
    _last_failure_time: float = field(default=0.0, init=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False)

    @property
    def state(self) -> CircuitState:
        if self._state == CircuitState.OPEN:
            if (time.monotonic() - self._last_failure_time) >= self.recovery_timeout:
                self._state = CircuitState.HALF_OPEN
                self._success_count = 0
                logger.info("Circuit breaker → HALF_OPEN (recovery timeout elapsed)")
        return self._state

    async def allow_request(self) -> bool:
        """Return True if the circuit allows a request to proceed."""
        async with self._lock:
            state = self.state
            if state == CircuitState.CLOSED:
                return True
            if state == CircuitState.HALF_OPEN:
                return True
            # OPEN
            return False

    async def record_success(self) -> None:
        """Record a successful request."""
        async with self._lock:
            if self._state == CircuitState.HALF_OPEN:
                self._success_count += 1
                if self._success_count >= self.success_threshold:
                    self._state = CircuitState.CLOSED
                    self._failure_count = 0
                    self._success_count = 0
                    logger.info("Circuit breaker → CLOSED (recovered)")
            else:
                self._failure_count = 0

    async def record_failure(self) -> None:
        """Record a failed request."""
        async with self._lock:
            self._failure_count += 1
            self._last_failure_time = time.monotonic()
            if self._state == CircuitState.HALF_OPEN:
                self._state = CircuitState.OPEN
                logger.warning("Circuit breaker → OPEN (probe failed)")
            elif self._failure_count >= self.failure_threshold:
                self._state = CircuitState.OPEN
                logger.warning(
                    "Circuit breaker → OPEN (%d consecutive failures)",
                    self._failure_count,
                )

    async def reset(self) -> None:
        """Force-reset to CLOSED state."""
        async with self._lock:
            self._state = CircuitState.CLOSED
            self._failure_count = 0
            self._success_count = 0
            logger.info("Circuit breaker force-reset → CLOSED")

    def stats(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "failure_count": self._failure_count,
            "success_count": self._success_count,
            "last_failure_age_s": round(time.monotonic() - self._last_failure_time, 1)
            if self._last_failure_time > 0
            else None,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Retry Policy
# ─────────────────────────────────────────────────────────────────────────────

# Default set of exceptions that are considered retryable
_DEFAULT_RETRYABLE: tuple[Type[Exception], ...] = (
    APIConnectionError,
    APIRateLimitError,
    SourceUnavailableError,
    ConnectionError,
    TimeoutError,
    asyncio.TimeoutError,
)


@dataclass
class RetryPolicy:
    """Configurable retry policy with exponential back-off and jitter.

    Parameters
    ----------
    max_retries:
        Maximum number of retry attempts (0 = no retries).
    base_delay:
        Initial delay in seconds before the first retry.
    max_delay:
        Upper bound on the computed delay.
    exponential_base:
        Multiplier applied on each successive retry.
    jitter:
        If True, apply full jitter (uniform random between 0 and computed delay).
    retryable_exceptions:
        Tuple of exception types that should trigger a retry.
    circuit_breaker:
        Optional circuit breaker; if open, retries are skipped entirely.
    """

    max_retries: int = 3
    base_delay: float = 1.0
    max_delay: float = 60.0
    exponential_base: float = 2.0
    jitter: bool = True
    retryable_exceptions: tuple[Type[Exception], ...] = _DEFAULT_RETRYABLE
    circuit_breaker: Optional[CircuitBreaker] = None

    def _compute_delay(self, attempt: int) -> float:
        """Compute delay for the given attempt number (0-based)."""
        delay = self.base_delay * (self.exponential_base ** attempt)
        delay = min(delay, self.max_delay)
        if self.jitter:
            delay = random.uniform(0, delay)  # noqa: S311 – non-crypto use
        return delay

    async def execute(self, func: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Execute *func* with retry logic.

        ``func`` should be an async callable.  On each retryable failure the
        policy sleeps with exponential back-off (optionally jittered) before
        the next attempt.  If a circuit breaker is attached and open, the call
        is rejected immediately with `SourceUnavailableError`.
        """
        last_exception: Optional[Exception] = None

        for attempt in range(self.max_retries + 1):
            # Circuit-breaker gate
            if self.circuit_breaker is not None:
                if not await self.circuit_breaker.allow_request():
                    raise SourceUnavailableError(
                        "Circuit breaker is OPEN – request rejected",
                        details=self.circuit_breaker.stats(),
                    )

            try:
                result = await func(*args, **kwargs)
                # Success – inform circuit breaker
                if self.circuit_breaker is not None:
                    await self.circuit_breaker.record_success()
                return result

            except self.retryable_exceptions as exc:
                last_exception = exc
                if self.circuit_breaker is not None:
                    await self.circuit_breaker.record_failure()

                if attempt >= self.max_retries:
                    break

                delay = self._compute_delay(attempt)

                # Respect Retry-After header if present on rate-limit errors
                if isinstance(exc, APIRateLimitError) and exc.retry_after is not None:
                    delay = max(delay, exc.retry_after)

                logger.warning(
                    "Retry %d/%d after %.2fs – %s: %s",
                    attempt + 1,
                    self.max_retries,
                    delay,
                    type(exc).__name__,
                    exc,
                )
                await asyncio.sleep(delay)

            except Exception:
                # Non-retryable exception – propagate immediately
                if self.circuit_breaker is not None:
                    await self.circuit_breaker.record_failure()
                raise

        # Exhausted retries
        raise AdapterError(
            f"All {self.max_retries} retries exhausted",
            details={"last_error": str(last_exception)},
        ) from last_exception

    def as_decorator(self) -> Callable[[F], F]:
        """Return a decorator that wraps an async function with this policy."""
        policy = self

        def decorator(func: F) -> F:
            @functools.wraps(func)
            async def wrapper(*args: Any, **kwargs: Any) -> Any:
                return await policy.execute(func, *args, **kwargs)

            return wrapper  # type: ignore[return-value]

        return decorator
