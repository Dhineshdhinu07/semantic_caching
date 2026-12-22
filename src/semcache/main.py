"""Application factory and lifespan.

Build the app with :func:`create_app`; run it with ``uvicorn semcache.main:app``.
"""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from semcache import __version__
from semcache.api.errors import install_error_handlers
from semcache.api.middleware import (
    ConcurrencyLimitMiddleware,
    RateLimitMiddleware,
    RequestContextMiddleware,
)
from semcache.api.routes import admin, health, query, stats
from semcache.config import Settings, get_settings
from semcache.deps import build_app_state
from semcache.logging import configure_logging, get_logger

log = get_logger(__name__)

DASHBOARD_DIST = Path(__file__).resolve().parents[2] / "dashboard" / "dist"


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Build every component before the first request, tear them down after the last."""
    settings: Settings = app.state.settings
    state = await build_app_state(settings)
    app.state.semcache = state
    log.info("startup.complete", version=__version__, env=settings.app.env.value)
    try:
        yield
    finally:
        log.info("shutdown.starting")
        # Drain telemetry before closing the pool it writes to, or the last few
        # seconds of traffic never reach the dashboard.
        with contextlib.suppress(Exception):
            await state.sink.flush()
        await state.aclose()
        log.info("shutdown.complete")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = (settings or get_settings()).calibrated()
    configure_logging(settings.telemetry)

    app = FastAPI(
        title="semcache-gateway",
        description=(
            "Semantic caching and cost-aware model routing for RAG services. "
            "Answers from cache when it is safe to, routes the rest to the cheapest "
            "model that can answer, and reports cost and latency per request."
        ),
        version=__version__,
        lifespan=lifespan,
        root_path=settings.app.root_path,
        docs_url="/docs" if not settings.is_prod else None,
        redoc_url=None,
        openapi_url="/openapi.json" if not settings.is_prod else None,
    )
    app.state.settings = settings

    # Starlette runs the LAST-added middleware outermost, so these are added in
    # reverse of their execution order. Request identity must be outermost, or a
    # shed or rate-limited request has no id to report.
    if settings.security.rate_limit_enabled:
        app.add_middleware(
            RateLimitMiddleware,
            rpm=settings.security.rate_limit_rpm,
            burst=settings.security.rate_limit_burst,
            header=settings.security.api_key_header,
        )
    app.add_middleware(ConcurrencyLimitMiddleware, max_concurrency=settings.app.max_concurrency)
    app.add_middleware(RequestContextMiddleware)

    if settings.app.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.app.cors_origins,
            allow_credentials=False,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Content-Type", settings.security.api_key_header],
            expose_headers=[
                "X-Request-ID",
                "X-Cache",
                "X-Model",
                "X-Cost-USD",
                "X-Saved-USD",
                "X-Similarity",
            ],
        )

    install_error_handlers(app)

    app.include_router(health.router)
    app.include_router(query.router)
    app.include_router(stats.router)
    app.include_router(admin.router)

    # The built dashboard, when present. Absent in a bare checkout and in CI, which
    # must not stop the API from starting.
    if DASHBOARD_DIST.is_dir():
        app.mount(
            "/dashboard",
            StaticFiles(directory=DASHBOARD_DIST, html=True),
            name="dashboard",
        )
    else:
        log.info("dashboard.not_built", path=str(DASHBOARD_DIST))

    return app


app = create_app()
