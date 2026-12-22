"""Dashboard read API.

Every shape here is mirrored by TypeScript in the dashboard. They are declared as
response models rather than loose dicts so a drift between the two fails at the schema,
not silently as a wrong number on a chart.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Query

from semcache.api.deps import AuthDep, StateDep
from semcache.api.schemas import (
    StatsBucketBody,
    StatsModelBody,
    StatsRecentBody,
    StatsSummaryBody,
    StatsTopSaverBody,
)
from semcache.errors import CacheUnavailableError
from semcache.storage.repositories import PostgresStatsRepository
from semcache.types import TenantId

router = APIRouter(prefix="/api/v1/stats", tags=["stats"])

Bucket = Literal["minute", "hour", "day", "week", "month"]


def _repo(state: StateDep) -> PostgresStatsRepository:
    if state.stats is None:
        raise CacheUnavailableError(
            "Telemetry store is disabled; statistics are unavailable.",
            hint="enable postgres to populate the dashboard",
        )
    return state.stats


def _window(since: datetime | None, until: datetime | None) -> tuple[datetime, datetime]:
    end = until or datetime.now(UTC)
    start = since or (end - timedelta(hours=24))
    return start, end


def _scope(state: StateDep, auth: AuthDep) -> TenantId | None:
    """Scope every query to the caller's tenant.

    A dashboard that could read another tenant's spend would be a data leak, so this
    is never taken from a query parameter.
    """
    return None if not state.settings.security.auth_enabled else auth.tenant_id


@router.get("/summary", response_model=StatsSummaryBody)
async def summary(
    state: StateDep,
    auth: AuthDep,
    since: datetime | None = None,
    until: datetime | None = None,
) -> StatsSummaryBody:
    start, end = _window(since, until)
    data = await _repo(state).summary(_scope(state, auth), since=start, until=end)
    return StatsSummaryBody.model_validate(data)


@router.get("/timeseries", response_model=list[StatsBucketBody])
async def timeseries(
    state: StateDep,
    auth: AuthDep,
    since: datetime | None = None,
    until: datetime | None = None,
    bucket: Bucket = "hour",
) -> list[StatsBucketBody]:
    start, end = _window(since, until)
    rows = await _repo(state).timeseries(_scope(state, auth), since=start, until=end, bucket=bucket)
    return [StatsBucketBody.model_validate(_blank_empty_bucket(r)) for r in rows]


def _blank_empty_bucket(row: dict[str, Any]) -> dict[str, Any]:
    """Null out the rate metrics for a bucket with no traffic.

    The repository returns 0 for these, because a SQL aggregate over no rows is 0.
    A chart cannot tell that from a genuine zero, so it draws a crash to zero and a
    quiet gateway looks like a broken one. The API makes the distinction explicit
    rather than leaving every client to rediscover it.
    """
    if row.get("requests", 0):
        return row
    return {**row, "hit_ratio": None, "p95_ms": None, "avg_ms": None}


@router.get("/models", response_model=list[StatsModelBody])
async def models(
    state: StateDep,
    auth: AuthDep,
    since: datetime | None = None,
    until: datetime | None = None,
) -> list[StatsModelBody]:
    start, end = _window(since, until)
    rows = await _repo(state).model_mix(_scope(state, auth), since=start, until=end)
    return [StatsModelBody.model_validate(r) for r in rows]


@router.get("/recent", response_model=list[StatsRecentBody])
async def recent(
    state: StateDep,
    auth: AuthDep,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
) -> list[StatsRecentBody]:
    """Latest requests. Deliberately NOT windowed — see the dashboard's label."""
    rows = await _repo(state).recent(_scope(state, auth), limit=limit)
    return [StatsRecentBody.model_validate(r) for r in rows]


@router.get("/top-savers", response_model=list[StatsTopSaverBody])
async def top_savers(
    state: StateDep,
    auth: AuthDep,
    since: datetime | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 10,
) -> list[StatsTopSaverBody]:
    start, _ = _window(since, None)
    rows = await _repo(state).top_savers(_scope(state, auth), since=start, limit=limit)
    return [StatsTopSaverBody.model_validate(r) for r in rows]
