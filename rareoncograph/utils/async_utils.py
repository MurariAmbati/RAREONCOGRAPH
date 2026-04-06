"""
Async utilities — concurrency helpers for RareOncoGraph.

Provides:
- run_concurrent    — bounded parallel coroutine execution
- gather_with_errors — asyncio.gather that collects errors instead of raising
- async_retry       — decorator for retrying async functions
- async_timeout     — decorator for adding timeouts
- rate_limited_gather — gather with per-second rate limiting
- async_cache       — simple async LRU-ish cache decorator
"""

from __future__ import annotations

import asyncio
import functools
import logging
import time
from typing import Any, Awaitable, Callable, TypeVar

T = TypeVar("T")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# run_concurrent
# ---------------------------------------------------------------------------

async def run_concurrent(
    coros: list[Awaitable[T]],
    *,
    max_concurrency: int = 10,
    return_exceptions: bool = False,
) -> list[T | BaseException]:
    """Run awaitables with bounded concurrency via a semaphore.

    Parameters
    ----------
    coros:
        List of awaitable objects to execute.
    max_concurrency:
        Maximum number of concurrent tasks.
    return_exceptions:
        If *True*, exceptions are returned in the result list instead of raised.
    """
    semaphore = asyncio.Semaphore(max_concurrency)
    results: list[T | BaseException] = [None] * len(coros)  # type: ignore[list-item]

    async def _wrap(idx: int, coro: Awaitable[T]) -> None:
        async with semaphore:
            try:
                results[idx] = await coro
            except BaseException as exc:
                if return_exceptions:
                    results[idx] = exc
                else:
                    raise

    tasks = [asyncio.create_task(_wrap(i, c)) for i, c in enumerate(coros)]
    await asyncio.gather(*tasks, return_exceptions=return_exceptions)
    return results


# ---------------------------------------------------------------------------
# gather_with_errors
# ---------------------------------------------------------------------------

class GatherResult:
    """Result container for gather_with_errors."""

    __slots__ = ("successes", "errors")

    def __init__(self) -> None:
        self.successes: list[tuple[int, Any]] = []
        self.errors: list[tuple[int, BaseException]] = []

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0


async def gather_with_errors(
    coros: list[Awaitable[T]],
    *,
    max_concurrency: int = 10,
) -> GatherResult:
    """Like asyncio.gather but collects errors instead of raising."""
    result = GatherResult()
    semaphore = asyncio.Semaphore(max_concurrency)

    async def _wrap(idx: int, coro: Awaitable[T]) -> None:
        async with semaphore:
            try:
                val = await coro
                result.successes.append((idx, val))
            except BaseException as exc:
                result.errors.append((idx, exc))

    tasks = [asyncio.create_task(_wrap(i, c)) for i, c in enumerate(coros)]
    await asyncio.gather(*tasks, return_exceptions=True)
    return result


# ---------------------------------------------------------------------------
# async_retry
# ---------------------------------------------------------------------------

def async_retry(
    *,
    max_attempts: int = 3,
    delay: float = 1.0,
    backoff: float = 2.0,
    exceptions: tuple[type[BaseException], ...] = (Exception,),
) -> Callable:
    """Decorator: retry an async function on transient failures.

    Parameters
    ----------
    max_attempts:
        Maximum number of attempts (including the first call).
    delay:
        Initial delay in seconds between retries.
    backoff:
        Multiplier applied to the delay after each retry.
    exceptions:
        Tuple of exception types to catch and retry on.
    """

    def decorator(fn: Callable[..., Awaitable[T]]) -> Callable[..., Awaitable[T]]:
        @functools.wraps(fn)
        async def wrapper(*args: Any, **kwargs: Any) -> T:
            current_delay = delay
            last_exc: BaseException | None = None
            for attempt in range(1, max_attempts + 1):
                try:
                    return await fn(*args, **kwargs)
                except exceptions as exc:
                    last_exc = exc
                    if attempt < max_attempts:
                        logger.warning(
                            "%s attempt %d/%d failed: %s — retrying in %.1fs",
                            fn.__name__, attempt, max_attempts, exc, current_delay,
                        )
                        await asyncio.sleep(current_delay)
                        current_delay *= backoff
            raise last_exc  # type: ignore[misc]

        return wrapper

    return decorator


# ---------------------------------------------------------------------------
# async_timeout
# ---------------------------------------------------------------------------

def async_timeout(seconds: float) -> Callable:
    """Decorator: cancel an async function if it exceeds *seconds*."""

    def decorator(fn: Callable[..., Awaitable[T]]) -> Callable[..., Awaitable[T]]:
        @functools.wraps(fn)
        async def wrapper(*args: Any, **kwargs: Any) -> T:
            return await asyncio.wait_for(fn(*args, **kwargs), timeout=seconds)

        return wrapper

    return decorator


# ---------------------------------------------------------------------------
# rate_limited_gather
# ---------------------------------------------------------------------------

async def rate_limited_gather(
    coros: list[Awaitable[T]],
    *,
    rate_per_second: float = 5.0,
    max_concurrency: int = 10,
    return_exceptions: bool = False,
) -> list[T | BaseException]:
    """Execute awaitables with both concurrency and rate limits.

    Uses a token-bucket approach: the semaphore bounds concurrency, and a
    minimum inter-launch delay enforces the rate limit.
    """
    semaphore = asyncio.Semaphore(max_concurrency)
    interval = 1.0 / rate_per_second
    results: list[T | BaseException] = [None] * len(coros)  # type: ignore[list-item]
    lock = asyncio.Lock()
    last_launch = 0.0

    async def _wrap(idx: int, coro: Awaitable[T]) -> None:
        nonlocal last_launch
        async with lock:
            now = time.monotonic()
            wait = max(0.0, last_launch + interval - now)
            if wait > 0:
                await asyncio.sleep(wait)
            last_launch = time.monotonic()
        async with semaphore:
            try:
                results[idx] = await coro
            except BaseException as exc:
                if return_exceptions:
                    results[idx] = exc
                else:
                    raise

    tasks = [asyncio.create_task(_wrap(i, c)) for i, c in enumerate(coros)]
    await asyncio.gather(*tasks, return_exceptions=return_exceptions)
    return results


# ---------------------------------------------------------------------------
# async_cache
# ---------------------------------------------------------------------------

def async_cache(maxsize: int = 128) -> Callable:
    """Simple async cache decorator keyed on ``(*args, **sorted-kwargs)``."""

    def decorator(fn: Callable[..., Awaitable[T]]) -> Callable[..., Awaitable[T]]:
        cache: dict[str, T] = {}
        order: list[str] = []

        @functools.wraps(fn)
        async def wrapper(*args: Any, **kwargs: Any) -> T:
            key = repr((args, sorted(kwargs.items())))
            if key in cache:
                return cache[key]
            val = await fn(*args, **kwargs)
            cache[key] = val
            order.append(key)
            while len(order) > maxsize:
                evicted = order.pop(0)
                cache.pop(evicted, None)
            return val

        wrapper.cache_clear = lambda: (cache.clear(), order.clear())  # type: ignore[attr-defined]
        return wrapper

    return decorator
