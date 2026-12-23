"""Liveness, readiness and metrics.

Liveness and readiness are deliberately different. Liveness answers "is this process
alive" — a dead dependency must not get the container killed and restarted, because
restarting does not fix Redis. Readiness answers "should traffic come here".
"""

from __future__ import annotations

from fastapi import APIRouter, Response

from semcache import __version__
from semcache.api.deps import AuthDep, StateDep
from semcache.api.schemas import HealthBody, HealthChecks

router = APIRouter(tags=["health"])


@router.get("/healthz", summary="Liveness probe")
async def healthz() -> dict[str, str]:
    """Always 200 while the process can serve. Checks nothing external, on purpose."""
    return {"status": "ok", "version": __version__}


@router.get("/readyz", summary="Readiness probe")
async def readyz(state: StateDep, response: Response) -> dict[str, object]:
    checks = await state.health_checks()
    # Only the provider is a hard dependency: without a model there is no answer.
    # Redis and Postgres being down degrades cost and reporting, not correctness.
    ready = checks["provider"] and checks["embedder"]
    response.status_code = 200 if ready else 503
    return {"status": "ready" if ready else "not_ready", "checks": checks}


@router.get("/api/v1/health", response_model=HealthBody, summary="Detailed health")
async def health(state: StateDep, auth: AuthDep) -> HealthBody:
    """Operational detail for the dashboard. Authenticated, unlike the probes.

    ``detail`` carries cache counters, the active similarity threshold and whether
    shadow mode is on. That is a useful map of the deployment for anyone deciding how
    to abuse it, so it is not given away to unauthenticated callers. /healthz and
    /readyz stay open: an orchestrator cannot hold a tenant key.
    """
    del auth  # presence is the authorisation; the tenant does not scope health
    checks = await state.health_checks()
    degraded = not all(checks.values())
    return HealthBody(
        status="degraded" if degraded else "ok",
        version=__version__,
        checks=HealthChecks(**checks),
        detail={
            "cache": state.cache.counters.snapshot(),
            "singleflight_coalesced": state.singleflight.coalesced_total,
            "provider": state.settings.provider.backend,
            "embedder": state.embedder.name,
            "shadow_mode": state.settings.cache.shadow_mode,
            "similarity_threshold": state.settings.cache.similarity_threshold,
        },
    )


@router.get("/metrics", include_in_schema=False)
async def metrics(state: StateDep) -> Response:
    payload, content_type = state.metrics.render()
    return Response(content=payload, media_type=content_type)
