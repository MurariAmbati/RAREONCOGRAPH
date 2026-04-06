"""
FastAPI dependency injection for RareOncoGraph.

All heavy subsystem singletons are initialized at startup and exposed
here as ``Depends()``-compatible callables.  Route functions declare
the dependencies they need and FastAPI resolves them automatically.
"""

from __future__ import annotations

import logging
import time
from functools import lru_cache
from typing import Any, AsyncGenerator

from fastapi import Depends, HTTPException, Request, status

from config.settings import Settings, get_settings
from rareoncograph.api.auth import CurrentUser, KeyScope, get_current_user

logger = logging.getLogger(__name__)


# ═════════════════════════════════════════════════════════════════════════════
# Settings
# ═════════════════════════════════════════════════════════════════════════════

def dep_get_settings() -> Settings:
    """Return the cached application settings singleton."""
    return get_settings()


# ═════════════════════════════════════════════════════════════════════════════
# Subsystem registries (populated during app startup)
# ═════════════════════════════════════════════════════════════════════════════

class _SubsystemRegistry:
    """Holds lazily-initialised subsystem singletons.

    The FastAPI startup event populates these; dependencies below read
    from them.  This avoids import-time initialisation, which would
    break testing.
    """

    def __init__(self) -> None:
        self.graph_store: Any = None
        self.case_mapper: Any = None
        self.transfer_reasoner: Any = None
        self.evidence_engine: Any = None
        self.literature_engine: Any = None
        self.ontology_service: Any = None
        self.disease_pack_registry: Any = None
        self.benchmark_runner: Any = None
        self.neo4j_driver: Any = None
        self.redis_pool: Any = None
        self.websocket_manager: Any = None

    # ── Initialisation helpers called during startup ────────────────────

    async def init_neo4j(self, settings: Settings) -> None:
        """Connect to Neo4j (real driver imported lazily)."""
        try:
            from neo4j import AsyncGraphDatabase  # type: ignore[import-untyped]

            self.neo4j_driver = AsyncGraphDatabase.driver(
                settings.neo4j.uri,
                auth=(
                    settings.neo4j.username,
                    settings.neo4j.password.get_secret_value(),
                ),
                max_connection_pool_size=settings.neo4j.max_connections,
                connection_timeout=settings.neo4j.connection_timeout,
            )
            logger.info("Neo4j driver initialised (%s)", settings.neo4j.uri)
        except Exception:
            logger.warning("Neo4j unavailable — graph features will be degraded")

    async def init_redis(self, settings: Settings) -> None:
        """Connect to Redis (real pool imported lazily)."""
        try:
            import redis.asyncio as aioredis  # type: ignore[import-untyped]

            self.redis_pool = aioredis.from_url(
                settings.redis.url,
                password=(
                    settings.redis.password.get_secret_value()
                    if settings.redis.password
                    else None
                ),
                max_connections=settings.redis.max_connections,
                socket_timeout=settings.redis.socket_timeout,
                decode_responses=settings.redis.decode_responses,
            )
            logger.info("Redis pool initialised (%s)", settings.redis.url)
        except Exception:
            logger.warning("Redis unavailable — caching disabled")

    async def init_subsystems(self, settings: Settings) -> None:
        """Wire up domain subsystems after infra is ready."""
        try:
            from rareoncograph.graph_builder.builder import GraphBuilder

            self.graph_store = GraphBuilder()
            logger.info("GraphBuilder ready")
        except Exception:
            logger.warning("GraphBuilder not available")

        try:
            from rareoncograph.case_mapper.cohort_finder import CohortFinder

            self.case_mapper = CohortFinder()
            logger.info("CaseMapper ready")
        except Exception:
            logger.warning("CaseMapper not available")

        try:
            from rareoncograph.transfer.reasoner import Reasoner

            self.transfer_reasoner = Reasoner()
            logger.info("TransferReasoner ready")
        except Exception:
            logger.warning("TransferReasoner not available")

        try:
            from rareoncograph.evidence.retrieval import EvidenceRetriever  # type: ignore[import-untyped]

            self.evidence_engine = EvidenceRetriever()
            logger.info("EvidenceEngine ready")
        except Exception:
            logger.warning("EvidenceEngine not available")

        try:
            from rareoncograph.disease_packs.pack_registry import PackRegistry

            self.disease_pack_registry = PackRegistry()
            logger.info("DiseasePackRegistry ready")
        except Exception:
            logger.warning("DiseasePackRegistry not available")

        try:
            from rareoncograph.api.websocket.manager import ConnectionManager

            self.websocket_manager = ConnectionManager()
            logger.info("WebSocket manager ready")
        except Exception:
            logger.warning("WebSocket manager not available")

    async def shutdown(self) -> None:
        """Clean up connections."""
        if self.neo4j_driver is not None:
            await self.neo4j_driver.close()
            logger.info("Neo4j driver closed")
        if self.redis_pool is not None:
            await self.redis_pool.close()
            logger.info("Redis pool closed")


_registry = _SubsystemRegistry()


def get_registry() -> _SubsystemRegistry:
    return _registry


# ═════════════════════════════════════════════════════════════════════════════
# Individual subsystem dependencies
# ═════════════════════════════════════════════════════════════════════════════

async def get_graph_store(
    _settings: Settings = Depends(dep_get_settings),
) -> Any:
    if _registry.graph_store is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Graph store is not available",
        )
    return _registry.graph_store


async def get_case_mapper(
    _settings: Settings = Depends(dep_get_settings),
) -> Any:
    if _registry.case_mapper is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Case mapper is not available",
        )
    return _registry.case_mapper


async def get_transfer_reasoner(
    _settings: Settings = Depends(dep_get_settings),
) -> Any:
    if _registry.transfer_reasoner is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Transfer reasoner is not available",
        )
    return _registry.transfer_reasoner


async def get_evidence_engine(
    _settings: Settings = Depends(dep_get_settings),
) -> Any:
    if _registry.evidence_engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Evidence engine is not available",
        )
    return _registry.evidence_engine


async def get_disease_pack_registry(
    _settings: Settings = Depends(dep_get_settings),
) -> Any:
    if _registry.disease_pack_registry is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Disease pack registry is not available",
        )
    return _registry.disease_pack_registry


async def get_websocket_manager() -> Any:
    if _registry.websocket_manager is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="WebSocket manager is not available",
        )
    return _registry.websocket_manager


async def get_neo4j_driver() -> Any:
    if _registry.neo4j_driver is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Neo4j is not available",
        )
    return _registry.neo4j_driver


async def get_redis(request: Request) -> Any:
    if _registry.redis_pool is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Redis is not available",
        )
    return _registry.redis_pool


# ═════════════════════════════════════════════════════════════════════════════
# Auth convenience wrappers
# ═════════════════════════════════════════════════════════════════════════════

async def require_read(
    user: CurrentUser = Depends(get_current_user),
) -> CurrentUser:
    if not user.has_scope(KeyScope.READ):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Read scope required")
    return user


async def require_write(
    user: CurrentUser = Depends(get_current_user),
) -> CurrentUser:
    if not user.has_scope(KeyScope.WRITE):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Write scope required")
    return user


async def require_admin(
    user: CurrentUser = Depends(get_current_user),
) -> CurrentUser:
    if not user.has_scope(KeyScope.ADMIN):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Admin scope required")
    return user


# ═════════════════════════════════════════════════════════════════════════════
# Rate limiter dependency (global, in addition to per-key)
# ═════════════════════════════════════════════════════════════════════════════

class _GlobalRateLimiter:
    """Sliding-window rate limiter across all callers."""

    def __init__(self) -> None:
        self._timestamps: list[float] = []

    def check(self, limit: int, window_seconds: int = 60) -> bool:
        now = time.monotonic()
        cutoff = now - window_seconds
        self._timestamps = [t for t in self._timestamps if t > cutoff]
        if len(self._timestamps) >= limit:
            return False
        self._timestamps.append(now)
        return True


_global_limiter = _GlobalRateLimiter()


async def global_rate_limit(
    settings: Settings = Depends(dep_get_settings),
) -> None:
    """Dependency that enforces a global per-minute request limit."""
    limit = settings.api.rate_limit_per_minute
    if not _global_limiter.check(limit):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Global rate limit exceeded",
            headers={"Retry-After": "60"},
        )
