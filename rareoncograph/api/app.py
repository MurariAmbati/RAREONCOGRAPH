"""
FastAPI application factory for RareOncoGraph.

``create_app()`` is the single entry-point: it wires middleware,
exception handlers, lifecycle events, and all route modules into a
configured FastAPI instance ready for ``uvicorn.run()``.
"""

from __future__ import annotations

import datetime
import logging
import traceback
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator

from fastapi import FastAPI, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from config.settings import Settings, get_settings
from rareoncograph.exceptions import (
    CaseMapperError,
    DiseasePackNotFoundError,
    EvidenceError,
    GraphError,
    NodeNotFoundError,
    RareOncoGraphError,
    TransferError,
)
from rareoncograph.version import __version__

logger = logging.getLogger(__name__)


# ═════════════════════════════════════════════════════════════════════════════
# Lifespan (startup / shutdown)
# ═════════════════════════════════════════════════════════════════════════════

@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan manager.

    Startup:
      1. Initialise Neo4j async driver
      2. Initialise Redis async pool
      3. Wire domain subsystems (graph store, case mapper, etc.)
      4. Seed a default dev API key when in development mode

    Shutdown:
      1. Close Neo4j driver
      2. Close Redis pool
    """
    settings: Settings = get_settings()

    from rareoncograph.api.dependencies import get_registry

    registry = get_registry()

    logger.info(
        "RareOncoGraph %s starting (env=%s)", __version__, settings.environment.value
    )

    # 1. Infrastructure
    await registry.init_neo4j(settings)
    await registry.init_redis(settings)

    # 2. Domain subsystems
    await registry.init_subsystems(settings)

    # 3. Dev API key
    if settings.is_development:
        from rareoncograph.api.auth import ensure_default_dev_key

        dev_key = ensure_default_dev_key(
            signing_secret=settings.api.secret_key.get_secret_value()
        )
        if dev_key:
            logger.info("Dev API key: %s", dev_key)

    logger.info("Startup complete")
    yield

    # Shutdown
    logger.info("Shutting down…")
    await registry.shutdown()
    logger.info("Shutdown complete")


# ═════════════════════════════════════════════════════════════════════════════
# Exception handlers
# ═════════════════════════════════════════════════════════════════════════════

def _error_json(
    request_id: str,
    error: str,
    detail: str,
    status_code: int,
    errors: list[dict[str, Any]] | None = None,
) -> JSONResponse:
    body: dict[str, Any] = {
        "error": error,
        "detail": detail,
        "request_id": request_id,
    }
    if errors:
        body["errors"] = errors
    return JSONResponse(status_code=status_code, content=body)


def _rid(request: Request) -> str:
    return getattr(request.state, "request_id", "")


async def _handle_validation_error(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    errors = [
        {"loc": list(map(str, e["loc"])), "msg": e["msg"], "type": e["type"]}
        for e in exc.errors()
    ]
    return _error_json(
        _rid(request),
        "Validation Error",
        "Request body/params failed validation",
        status.HTTP_422_UNPROCESSABLE_ENTITY,
        errors=errors,
    )


async def _handle_http_exception(
    request: Request, exc: StarletteHTTPException
) -> JSONResponse:
    return _error_json(
        _rid(request),
        exc.detail if isinstance(exc.detail, str) else "HTTP Error",
        str(exc.detail),
        exc.status_code,
    )


async def _handle_node_not_found(
    request: Request, exc: NodeNotFoundError
) -> JSONResponse:
    return _error_json(_rid(request), "Not Found", exc.message, status.HTTP_404_NOT_FOUND)


async def _handle_pack_not_found(
    request: Request, exc: DiseasePackNotFoundError
) -> JSONResponse:
    return _error_json(_rid(request), "Not Found", exc.message, status.HTTP_404_NOT_FOUND)


async def _handle_case_error(
    request: Request, exc: CaseMapperError
) -> JSONResponse:
    return _error_json(
        _rid(request), "Case Mapping Error", exc.message, status.HTTP_400_BAD_REQUEST
    )


async def _handle_graph_error(
    request: Request, exc: GraphError
) -> JSONResponse:
    return _error_json(
        _rid(request),
        "Graph Error",
        exc.message,
        status.HTTP_500_INTERNAL_SERVER_ERROR,
    )


async def _handle_transfer_error(
    request: Request, exc: TransferError
) -> JSONResponse:
    return _error_json(
        _rid(request), "Transfer Error", exc.message, status.HTTP_400_BAD_REQUEST
    )


async def _handle_evidence_error(
    request: Request, exc: EvidenceError
) -> JSONResponse:
    return _error_json(
        _rid(request), "Evidence Error", exc.message, status.HTTP_400_BAD_REQUEST
    )


async def _handle_domain_error(
    request: Request, exc: RareOncoGraphError
) -> JSONResponse:
    logger.error("Domain error: %s", exc.message, extra={"details": exc.details})
    return _error_json(
        _rid(request),
        "Internal Error",
        exc.message,
        status.HTTP_500_INTERNAL_SERVER_ERROR,
    )


async def _handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled exception on %s %s", request.method, request.url.path)
    return _error_json(
        _rid(request),
        "Internal Server Error",
        "An unexpected error occurred",
        status.HTTP_500_INTERNAL_SERVER_ERROR,
    )


# ═════════════════════════════════════════════════════════════════════════════
# Factory
# ═════════════════════════════════════════════════════════════════════════════

def create_app(settings: Settings | None = None) -> FastAPI:
    """Build and return a fully-configured FastAPI application."""

    settings = settings or get_settings()

    app = FastAPI(
        title=settings.api.title,
        description=settings.api.description,
        version=__version__,
        docs_url="/docs" if not settings.is_production else None,
        redoc_url="/redoc" if not settings.is_production else None,
        openapi_url="/openapi.json" if not settings.is_production else None,
        lifespan=_lifespan,
        openapi_tags=[
            {"name": "cases", "description": "Case submission & analysis"},
            {"name": "transfer", "description": "Transfer reasoning"},
            {"name": "evidence", "description": "Evidence retrieval & grounding"},
            {"name": "graph", "description": "Knowledge graph queries"},
            {"name": "ontology", "description": "Disease ontology lookup"},
            {"name": "literature", "description": "Biomedical literature search"},
            {"name": "disease-packs", "description": "Disease-specific data packs"},
            {"name": "benchmarks", "description": "Evaluation & benchmarking"},
            {"name": "visualization", "description": "Visualization data endpoints"},
            {"name": "health", "description": "Health & readiness probes"},
        ],
    )

    # ── Middleware (outermost first) ────────────────────────────────────
    from rareoncograph.api.middleware import (
        CacheMiddleware,
        LoggingMiddleware,
        RequestIDMiddleware,
        RequestTimingMiddleware,
    )

    app.add_middleware(CORSMiddleware,
        allow_origins=settings.api.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Process-Time", "X-Request-Id", "X-Cache"],
    )

    # Starlette-style ASGI middleware (added bottom-up; outermost wraps first)
    app.add_middleware(LoggingMiddleware)
    # Pure ASGI middlewares
    app = RequestTimingMiddleware(app)  # type: ignore[assignment]
    app = CacheMiddleware(app)  # type: ignore[assignment]
    app = RequestIDMiddleware(app)  # type: ignore[assignment]

    # Recover the FastAPI for further setup after wrapping
    # Starlette chains the pure ASGI wrappers around the app.
    # We keep a reference to the inner FastAPI for route registration.
    inner_app: FastAPI = _unwrap_to_fastapi(app)

    # ── Exception handlers ──────────────────────────────────────────────
    inner_app.add_exception_handler(RequestValidationError, _handle_validation_error)  # type: ignore[arg-type]
    inner_app.add_exception_handler(StarletteHTTPException, _handle_http_exception)  # type: ignore[arg-type]
    inner_app.add_exception_handler(NodeNotFoundError, _handle_node_not_found)  # type: ignore[arg-type]
    inner_app.add_exception_handler(DiseasePackNotFoundError, _handle_pack_not_found)  # type: ignore[arg-type]
    inner_app.add_exception_handler(CaseMapperError, _handle_case_error)  # type: ignore[arg-type]
    inner_app.add_exception_handler(GraphError, _handle_graph_error)  # type: ignore[arg-type]
    inner_app.add_exception_handler(TransferError, _handle_transfer_error)  # type: ignore[arg-type]
    inner_app.add_exception_handler(EvidenceError, _handle_evidence_error)  # type: ignore[arg-type]
    inner_app.add_exception_handler(RareOncoGraphError, _handle_domain_error)  # type: ignore[arg-type]
    inner_app.add_exception_handler(Exception, _handle_unexpected)  # type: ignore[arg-type]

    # ── Routes ──────────────────────────────────────────────────────────
    from rareoncograph.api.routes import build_api_router

    inner_app.include_router(build_api_router())

    # ── Health endpoint ─────────────────────────────────────────────────
    @inner_app.get("/health", tags=["health"])
    async def health() -> dict[str, Any]:
        from rareoncograph.api.dependencies import get_registry

        reg = get_registry()
        return {
            "status": "ok",
            "version": __version__,
            "timestamp": datetime.datetime.utcnow().isoformat(),
            "services": {
                "neo4j": reg.neo4j_driver is not None,
                "redis": reg.redis_pool is not None,
                "graph_store": reg.graph_store is not None,
                "case_mapper": reg.case_mapper is not None,
                "transfer_reasoner": reg.transfer_reasoner is not None,
                "evidence_engine": reg.evidence_engine is not None,
                "disease_packs": reg.disease_pack_registry is not None,
            },
        }

    @inner_app.get("/ready", tags=["health"])
    async def readiness() -> dict[str, str]:
        return {"status": "ready"}

    return app  # type: ignore[return-value]


def _unwrap_to_fastapi(app: Any) -> FastAPI:
    """Walk the ASGI wrapper chain to find the inner FastAPI instance."""
    current = app
    for _ in range(20):
        if isinstance(current, FastAPI):
            return current
        current = getattr(current, "app", None)
        if current is None:
            break
    raise RuntimeError("Could not find inner FastAPI instance")
