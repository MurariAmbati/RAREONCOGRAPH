"""
Profiling utilities for RareOncoGraph.

Provides:
- timed           — decorator that logs execution time
- memory_usage    — measure current or peak process memory
- query_timer     — context manager for timing code blocks
- profile_report  — aggregate profiling data into a report
"""

from __future__ import annotations

import functools
import logging
import os
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Generator, TypeVar

T = TypeVar("T")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# @timed decorator
# ---------------------------------------------------------------------------


def timed(
    fn: Callable[..., T] | None = None,
    *,
    label: str | None = None,
    log_level: int = logging.DEBUG,
) -> Callable:
    """Decorator that logs wall-clock execution time.

    Works on both sync and async functions.

    Usage::

        @timed
        def my_func(): ...

        @timed(label="custom label")
        async def my_async_func(): ...
    """

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        name = label or func.__qualname__

        if _is_coroutine_fn(func):
            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> T:
                start = time.perf_counter()
                try:
                    return await func(*args, **kwargs)  # type: ignore[misc]
                finally:
                    elapsed = time.perf_counter() - start
                    logger.log(log_level, "%s: %.4fs", name, elapsed)
                    _PROFILING_DATA[name].append(elapsed)
            return async_wrapper  # type: ignore[return-value]

        @functools.wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> T:
            start = time.perf_counter()
            try:
                return func(*args, **kwargs)
            finally:
                elapsed = time.perf_counter() - start
                logger.log(log_level, "%s: %.4fs", name, elapsed)
                _PROFILING_DATA[name].append(elapsed)
        return sync_wrapper

    if fn is not None:
        return decorator(fn)
    return decorator


def _is_coroutine_fn(fn: Callable) -> bool:
    import asyncio
    return asyncio.iscoroutinefunction(fn)


# ---------------------------------------------------------------------------
# Profiling data store
# ---------------------------------------------------------------------------

_PROFILING_DATA: dict[str, list[float]] = defaultdict(list)


def reset_profiling_data() -> None:
    """Clear all accumulated profiling data."""
    _PROFILING_DATA.clear()


def get_profiling_data() -> dict[str, list[float]]:
    """Return a copy of all profiling data."""
    return dict(_PROFILING_DATA)


# ---------------------------------------------------------------------------
# memory_usage
# ---------------------------------------------------------------------------


def memory_usage(*, peak: bool = False) -> float:
    """Return current (or peak) process memory in megabytes.

    Uses ``resource`` on Unix and ``psutil`` on Windows (with fallback).
    """
    try:
        import resource
        usage = resource.getrusage(resource.RUSAGE_SELF)
        # maxrss is in KB on Linux, bytes on macOS
        import sys
        if sys.platform == "darwin":
            return usage.ru_maxrss / (1024 * 1024)
        return usage.ru_maxrss / 1024
    except ImportError:
        pass

    try:
        import psutil
        proc = psutil.Process(os.getpid())
        info = proc.memory_info()
        if peak:
            return info.peak_wset / (1024 * 1024) if hasattr(info, "peak_wset") else info.rss / (1024 * 1024)
        return info.rss / (1024 * 1024)
    except ImportError:
        pass

    logger.warning("Cannot determine memory usage (install psutil)")
    return 0.0


# ---------------------------------------------------------------------------
# query_timer context manager
# ---------------------------------------------------------------------------


@contextmanager
def query_timer(label: str) -> Generator[dict[str, float], None, None]:
    """Context manager that measures wall-clock time of a code block.

    Usage::

        with query_timer("my_query") as t:
            do_work()
        print(t["elapsed"])
    """
    info: dict[str, float] = {"elapsed": 0.0}
    start = time.perf_counter()
    try:
        yield info
    finally:
        info["elapsed"] = time.perf_counter() - start
        _PROFILING_DATA[label].append(info["elapsed"])
        logger.debug("%s: %.4fs", label, info["elapsed"])


# ---------------------------------------------------------------------------
# Bottleneck detection
# ---------------------------------------------------------------------------


@dataclass
class BottleneckInfo:
    """Summary of a performance bottleneck."""
    name: str
    total_time: float
    call_count: int
    avg_time: float
    max_time: float
    pct_of_total: float


def detect_bottlenecks(
    *,
    top_n: int = 10,
    min_calls: int = 1,
) -> list[BottleneckInfo]:
    """Identify the top-N time-consuming functions from profiling data."""
    entries: list[BottleneckInfo] = []
    grand_total = sum(sum(v) for v in _PROFILING_DATA.values()) or 1e-9

    for name, times in _PROFILING_DATA.items():
        if len(times) < min_calls:
            continue
        total = sum(times)
        entries.append(BottleneckInfo(
            name=name,
            total_time=round(total, 4),
            call_count=len(times),
            avg_time=round(total / len(times), 6),
            max_time=round(max(times), 6),
            pct_of_total=round(total / grand_total * 100, 2),
        ))

    entries.sort(key=lambda b: b.total_time, reverse=True)
    return entries[:top_n]


# ---------------------------------------------------------------------------
# Profile report
# ---------------------------------------------------------------------------


def profile_report(*, include_memory: bool = True) -> dict[str, Any]:
    """Generate a profiling report from accumulated data.

    Returns a dictionary with per-function stats, bottlenecks, and
    optional memory usage.
    """
    functions: dict[str, dict[str, Any]] = {}
    for name, times in _PROFILING_DATA.items():
        if not times:
            continue
        functions[name] = {
            "call_count": len(times),
            "total_seconds": round(sum(times), 4),
            "avg_seconds": round(sum(times) / len(times), 6),
            "min_seconds": round(min(times), 6),
            "max_seconds": round(max(times), 6),
        }

    report: dict[str, Any] = {
        "functions": functions,
        "bottlenecks": [
            {"name": b.name, "total": b.total_time, "pct": b.pct_of_total}
            for b in detect_bottlenecks()
        ],
        "total_profiled_time": round(sum(sum(v) for v in _PROFILING_DATA.values()), 4),
    }

    if include_memory:
        report["memory_mb"] = round(memory_usage(), 2)

    return report
